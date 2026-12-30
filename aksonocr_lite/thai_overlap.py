"""Opt-in page filter for spurious short OCR rows over the top of printed Thai lines.

The second pass can veto suppression. It never supplies replacement characters.
"""
from __future__ import annotations

from collections import Counter
from copy import copy
from difflib import SequenceMatcher
import math
import re

from .schema import AuditSpan

_NOISE = re.compile(r"[0-9๐-๙?%., ]{1,6}")
_UPPER = re.compile("[ัิีึื็่้๊๋์ํ]")
_CUE = re.compile(r"(?:รัชกาล|พระราม|พระเจ้า|กษัตริย์|ราชวงศ์|ลำดับ|ภาค|หมวด|ชั้น|เล่ม|ข้อ|หน้า|เลข|ที่|พ\.ศ\.)\s*$")


def _rows(block, lines):
    """Reconstruct visual rows only when every line maps exactly, including spaces."""
    parts, pos = [], 0
    for idx in block.line_ids:
        text = lines[idx].text
        if not text.strip():
            continue
        if "\n" in text or "\r" in text:
            return []
        if pos and block.text[pos:pos+1] not in (" ", "\n"):
            return []
        if not pos or block.text[pos] == "\n":
            parts.append([])
        pos += int(pos > 0)
        if not block.text.startswith(text, pos):
            return []
        parts[-1].append(idx)
        pos += len(text)
    return parts if pos == len(block.text) else []


def _nested(small, large):
    x, y, r, b = small
    left, top, right, bottom = large
    height = bottom-top
    return (left <= x < r <= right and r-x <= 0.40*(right-left)
            and 0 < b-y <= 0.60*height
            and min(b, bottom)-max(y, top) >= 0.50*(b-y)
            and (y+b)/2 <= top + 0.42*height)


def _host(line):
    return (len(re.findall("[ก-ฮ]", line.text)) >= 10 and _UPPER.search(line.text)
            and not re.search(r"\d", line.text))


def _crop(image, parent, children):
    x, y, r, b = parent
    pad = max(2, round(0.06*(b-y)))
    top = min(y, *(box[1] for box in children))
    return image[max(0, math.floor(top)-pad):math.ceil(b)+pad,
                 max(0, math.floor(x)-pad):math.ceil(r)+pad]


def _confirmed(main, reading, token):
    text, _, confidence = reading
    if not text or not math.isfinite(confidence) or confidence < 0.70 or not _UPPER.search(text) or re.search(r"\d", text):
        return False
    if token.strip() in text or token.strip() in main:
        return False
    a, b = (s.replace(" ", "") for s in (main, text))
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.80


def _plain_blocks(page):
    """Only unambiguous original text blocks, with exact Markdown and line boundaries."""
    for block in page.blocks:
        if block.label != "text" or block.html or not block.text:
            continue
        if page.markdown.count(block.text) != 1:
            continue
        offset = page.markdown.index(block.text)
        end = offset + len(block.text)
        if (offset and page.markdown[offset-1] != "\n") or (end < len(page.markdown) and page.markdown[end] != "\n"):
            continue
        rows = _rows(block, page.lines)
        if rows:
            yield offset, end, block, rows


def _clear(page, block, i, kind, message):
    line = page.lines[i]
    if hasattr(page, "audit_issues"):
        issue = AuditSpan(kind=kind, severity="low", bbox=line.bbox, text=line.text,
                          line_id=i, block_id=block.id, message=message)
        page.audit_issues.append(issue)
        if line.audit is not None:
            line.audit.spans.append(issue)
        if getattr(page, "audit_summary", None):
            page.audit_summary["total_issues"] = len(page.audit_issues)
            kinds = page.audit_summary.setdefault("issues_by_kind", {})
            kinds[kind] = kinds.get(kind, 0) + 1
    line.text = ""


def suppress(page, image, recognizer):
    """Remove whole non-letter rows only. Keep stable line IDs and a reversible audit trail."""
    stats = Counter()
    blocks = []
    owners = Counter(i for block in page.blocks for i in block.line_ids)
    children = {}
    for offset, end, block, rows in _plain_blocks(page):
        hosts = [i for i in block.line_ids if _host(page.lines[i]) and owners[i] == 1]
        possible = {}
        previous = page.markdown[:offset].rstrip().split("\n")[-1]
        texts = block.text.split("\n")
        for n, ids in enumerate(rows):
            prior = previous
            if texts[n].strip():
                previous = texts[n]
            if _CUE.search(prior) or not all(_NOISE.fullmatch(page.lines[i].text.strip()) for i in ids):
                continue
            pairs = {}
            for idx in ids:
                box = page.lines[idx].bbox
                matches = [j for j in hosts if _nested(box, page.lines[j].bbox)]
                if owners[idx] != 1 or len(matches) != 1:
                    break
                pairs[idx] = matches[0]
            else:
                possible[n] = pairs
                for idx, parent in pairs.items():
                    children.setdefault(parent, []).append(page.lines[idx].bbox)
        if possible:
            blocks.append((offset, end, block, texts, possible))

    if not children:
        return stats, []
    crops = [_crop(image, page.lines[j].bbox, boxes) for j, boxes in children.items()]
    if any(not crop.size for crop in crops):
        return stats, []
    # Do not let second-pass crops become evidence in document-local word confirmation.
    reader = copy(recognizer)
    reader.visual = None
    response = dict(zip(children, reader(crops), strict=True))
    stats["reread_lines"] = len(response)
    stats["candidate_boxes"] = sum(map(len, children.values()))
    removed = []
    for offset, end, block, texts, possible in sorted(blocks, reverse=True, key=lambda t: t[0]):
        if page.markdown[offset:end] != block.text:
            continue
        for n, pairs in sorted(possible.items(), reverse=True):
            if not all(_confirmed(page.lines[j].text, response[j], page.lines[i].text)
                       for i, j in pairs.items()):
                continue
            del texts[n]
            stats["removed_rows"] += 1
            for i, j in pairs.items():
                line = page.lines[i]
                removed.append(dict(line=i, host=j, text=line.text, bbox=line.bbox,
                                    confidence=round(float(response[j][2]), 5)))
                _clear(page, block, i, "thai_overlap", f"Suppressed upper-band noise after re-reading line {j}")
        block.text = "\n".join(texts)
        page.markdown = page.markdown[:offset] + block.text + page.markdown[end:]
    stats["removed_boxes"] = len(removed)
    return stats, removed
