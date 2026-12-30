"""Opt-in, insertion-only recovery from unboxed ink on printed Thai pages.

Detect on the final oriented image. Keep only small immutable proposals while
document-level confirmation runs. Never feed a recovered word back as evidence.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass
from difflib import SequenceMatcher
import math
import re
import statistics
import unicodedata

import cv2
import numpy as np

from .audit import detect_ink_loss
from .schema import AuditSpan, Block, Line
from .thai_names import ThaiNameGuard
from .thai_overlap import _rows


@dataclass(frozen=True)
class Reading:
    bbox: tuple[int, int, int, int]
    text: str
    confidence: float
    votes: int


@dataclass(frozen=True)
class Slot:
    block: int
    offset: int
    line_index: int
    kind: str
    before: bool


def _key(text):
    # Compare compatibility variants (e.g. Sara Am) without rewriting the OCR.
    text = unicodedata.normalize("NFKC", text)
    return "".join(str(int(ch)) if ch.isdecimal() else ch for ch in text.casefold()
                   if ch.isalnum() or unicodedata.category(ch).startswith("M"))


def _intersects(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def _height(page):
    return statistics.median([l.bbox[3]-l.bbox[1] for l in page.lines
                              if len(l.text.strip()) >= 6 and l.bbox[3] > l.bbox[1]] or [32])


def _occupied(box, lines):
    x, y, r, b = box
    for line in lines:
        overlap = _intersects(box, line.bbox)
        if not overlap:
            continue
        # A seed union can span two tiny upper-mark boxes, even when both
        # individual seeds were uncovered. Never admit overlap at the baseline.
        if (overlap > .10*(r-x)*(b-y) or line.bbox[3] > y+.32*(b-y)
                or len(line.text.strip()) > 2):
            return True
    return False


def _seeds(image, page, h):
    """Remove grid lines and every original box, even suppressed or muted boxes."""
    height, width = image.shape[:2]
    spans = detect_ink_loss(image, [dict(label="text", bbox=[0, 0, width, height])],
                            [dict(bbox=l.bbox) for l in page.lines])
    groups = []
    for span in sorted(spans, key=lambda s: s.bbox[0]):
        x, y, r, b = span.bbox
        if not 0.23*h <= b-y <= 1.4*h or r-x < 0.20*h:
            continue
        for g in reversed(groups):
            if 0 <= x-g[2] < 1.05*h and abs(y+b-g[1]-g[3]) < 0.56*h:
                g[:] = [g[0], min(g[1], y), r, max(g[3], b)]
                break
        else:
            groups.append([x, y, r, b])
    for x, y, r, b in groups:
        if r-x < 0.57*h or b-y < 0.30*h or b-y > 1.35*h:
            continue
        core = (x, y, r, b)
        if _occupied(core, page.lines):
            continue
        if any(getattr(k, "bbox", None) and k.label in ("table", "chart", "image", "seal")
               and _intersects(core, k.bbox) for k in page.blocks):
            continue
        yield tuple(round(v) for v in core)


def _cuts(image, box, h, detector):
    """Local detector at a second scale plus independent crops of the same ink."""
    x, y, r, b = box
    H, W = image.shape[:2]
    margin = max(3, round(0.40*h))
    left, top = max(0, x-margin), max(0, y-margin)
    area = image[top:b+margin, left:r+margin]
    scale = min(3., max(1., 72/h))
    zoom = cv2.resize(area, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    quads = detector(zoom, unclip_ratio=1.8)
    nearest = []
    for points in quads:
        q = points / scale + (left, top)
        l, t = q.min(axis=0)
        u, v = q.max(axis=0)
        if (_intersects(box, (l, t, u, v)) >= .60*(r-x)*(b-y) and
                v-t <= 1.65*h and abs((v+t)-(b+y)) < 0.55*h):
            nearest.append((l, t, u, v))
    if len(nearest) != 1:
        return []
    crops = []
    for py, px in ((0.12, 0.08), (0.23, 0.09), (0.32, 0.13)):
        dy, dx = max(2, round(h*py)), max(2, round(h*px))
        crops.append(image[max(y-dy, 0):min(b+dy, H), max(x-dx, 0):min(r+dx, W)])
    l, t, u, v = nearest[0]
    crops.append(image[max(0, round(t)):round(v)+1, max(0, round(l)):round(u)+1])
    return crops if all(c.size for c in crops) else []


def _consensus(box, results):
    votes = defaultdict(list)
    for text, _, conf in results:
        if not text.strip() or not math.isfinite(conf) or conf < .76:
            continue
        value = re.sub(r"\s+", " ", text.strip())
        votes[value.replace(" ", "")].append((float(conf), value))
    if not votes:
        return None
    key = max(votes, key=lambda k: len(votes[k]))
    group = votes[key]
    # For long lines only, choose a complete observed reading with two
    # near-identical witnesses. Never splice characters from different crops.
    if len(group) == 1:
        choices = []
        for candidate, entries in votes.items():
            if (len(candidate) < 24 or not re.fullmatch("[ก-ฮเแโใไ][ก-ฺเ-๎]+", candidate)
                    or entries[0][0] < .92):
                continue
            matches = [SequenceMatcher(None, candidate, k, autojunk=False).ratio()
                       for k, vals in votes.items() if max(vals)[0] >= .88]
            if len(matches) >= 3 and min(matches) >= .92 and sum(s >= .96 for s in matches) >= 3:
                choices.append((sum(matches), entries[0], len(matches)))
        if choices:
            _, (confidence, value), count = max(choices)
            return Reading(box, value, confidence, count)
    num = bool(re.fullmatch("[๐-๙]{2,3}|[0-9]{2,3}", key))
    if num:
        if len(group) < 3 or min(s for s, _ in group) < .81:
            return None
    elif (not re.fullmatch("[ก-ฮเแโใไ][ก-ฺเ-๎]+", key) or len(re.findall("[ก-ฮ]", key)) < 3
          or len(key) < 5 or len(group) < 2 or len(set(key)) < 4):
        return None
    confidence, value = max(group)
    if confidence < .90 or any(k != key and max(v)[0] >= .90 and
                               not (len(group) >= 3 and not num and key.startswith(k))
                               and not (not num and len(key) >= 24 and
                                        SequenceMatcher(None, key, k, autojunk=False).ratio() >= .94)
                               for k, v in votes.items()):
        return None
    return Reading(box, key if num else value, confidence, len(group))


def propose(page, image, detector, recognizer):
    """Pure image pass. No reference text or language-model suggestions."""
    h = _height(page)
    stats = Counter()
    if h < 10 or not any(re.search("[ก-ฮ]", l.text) for l in page.lines):
        return [], stats
    boxes = list(_seeds(image, page, h))
    stats["ink_groups"] = len(boxes)
    reader = copy(recognizer)
    reader.visual = None
    reader.rescorer = None
    found = []
    for box in boxes:
        crops = _cuts(image, box, h, detector)
        if not crops:
            continue
        stats["redetected"] += 1
        candidate = _consensus(box, reader(crops))
        if candidate:
            found.append(candidate)
    stats["agreed"] = len(found)
    return found, stats


def _locate(page, reading, h):
    """Locate a unique row gap, line edge or page number outside all source boxes."""
    x, y, r, b = reading.bbox
    cx, cy = (x+r)/2, (y+b)/2
    is_number = reading.text.isdecimal()
    if not page.markdown or not page.lines or _occupied(reading.bbox, page.lines):
        return None
    if is_number and abs(cx-page.width/2) < .10*page.width:
        if (cy < .30*page.height and all(cy < l.bbox[1] for l in page.lines)
                and 0 < min(l.bbox[1] for l in page.lines)-cy < 2.5*h):
            return Slot(-1, 0, 0, "page_number", True)
    slots = []
    for bi, block in enumerate(page.blocks):
        if block.label not in ("text", "paragraph_title") or block.html or not block.text:
            continue
        if page.markdown.count(block.text) != 1:
            continue
        rows = _rows(block, page.lines)
        if not rows:
            continue
        anchors = []
        start = 0
        for ids, row in zip(rows, block.text.split("\n"), strict=True):
            parts = [i for i in ids if re.search("[ก-ฮ]", page.lines[i].text)
                     and page.lines[i].bbox[3]-page.lines[i].bbox[1] >= 0.5*h]
            if parts:
                boxes = [page.lines[i].bbox for i in parts]
                center = statistics.median((t+v)/2 for _, t, _, v in boxes)
                anchors.append((center, start, ids, row, min(q[0] for q in boxes), max(q[2] for q in boxes)))
                if abs(center-cy) <= .34*h and parts == ids:
                    j = start
                    for pos, i in enumerate(ids):
                        line = page.lines[i]
                        q = line.bbox
                        # A complete missing word to the left, right or between two line fragments.
                        before = r <= q[0] and q[0]-r < 1.80*h and (not pos or page.lines[ids[pos-1]].bbox[2] <= x)
                        after = x >= q[2] and x-q[2] < 1.80*h and pos == len(ids)-1
                        if before or after:
                            offset = j if before else j+len(line.text)
                            prefix = block.text[:offset].rstrip().split("\n")[-1]
                            if is_number:
                                if not re.search(r"(?:มาตรา|ข้อ|หมวด|ส่วนที่)$", prefix):
                                    j += len(line.text)+1
                                    continue
                            elif ThaiNameGuard._name_context(prefix):
                                j += len(line.text)+1
                                continue
                            slots.append(Slot(bi, offset, block.line_ids.index(i)+int(after), "fragment", before))
                        j += len(line.text)+1
            start += len(row)+1
        if is_number or block.label != "text":
            continue
        for (a, start, _, prev, l1, r1), (z, offset, ids, _, l2, r2) in zip(anchors, anchors[1:]):
            # Skipping a numeric or non-Thai row would make the offset ambiguous.
            if (start+len(prev)+1 == offset
                    and 0.63*h < cy-a < 1.75*h and 0.63*h < z-cy < 1.75*h and r-x >= 2*h
                    and max(l1, l2) <= cx <= min(r1, r2) and not ThaiNameGuard._name_context(prev)):
                slots.append(Slot(bi, offset, block.line_ids.index(ids[0]), "row", True))
    return slots[0] if len(slots) == 1 else None


def _duplicate(text, doc_keys, rows, nearby):
    """Reject exact copies, partial copies of existing rows, and near-repeats."""
    key = _key(text)
    if not key or any(key in val for val in doc_keys):
        return True
    if key.isdecimal():
        return False
    for row in rows:
        if len(row) < 4:
            continue
        if row in key and len(row) >= max(5, len(key)*.45):
            return True
        if min(len(row), len(key)) >= 0.72*max(len(row), len(key)):
            if SequenceMatcher(None, key, row, autojunk=False).ratio() >= .84:
                return True
    # An image sliver from the adjacent word can attach to an otherwise good read.
    left, right = nearby
    for n in range(4, len(key)+1):
        if left.endswith(key[:n]) or right.startswith(key[-n:]):
            return True
    for neighbor in nearby:
        if not neighbor:
            continue
        match = SequenceMatcher(None, key, neighbor, autojunk=False).find_longest_match()
        if match.size >= max(4, len(key)*.60):
            return True
    return False


def recover(pages, proposals):
    """Apply to final output only, preserving all old line/character identities."""
    if len(pages) != len(proposals):
        raise ValueError("Missing recovery decisions")
    if not any(proposals):
        return Counter(), []
    doc_keys = [_key(p.markdown) for p in pages]
    originals = doc_keys.copy()
    rows = [_key(t) for p in pages for t in p.markdown.splitlines()]
    stats, edits = Counter(), []
    for page_index, (page, readings) in enumerate(zip(pages, proposals, strict=True)):
        if not readings:
            continue
        planned = []
        for reading in readings:
            slot = _locate(page, reading, _height(page))
            if slot is None:
                stats["uncertain_position"] += 1
                continue
            block = page.blocks[slot.block] if slot.block >= 0 else None
            position = page.markdown.index(block.text)+slot.offset if block else 0
            left, right = page.markdown[:position], page.markdown[position:]
            if ((left and right and not (left[-1].isspace() or right[0].isspace()))
                    or (not reading.text.isdecimal() and ThaiNameGuard._name_context(left.rstrip()[-48:]))
                    or left.rstrip().endswith(tuple("เแโใไ"))
                    or re.match("[ะัาำิ-ฺ็-๎]", right.lstrip())):
                stats["uncertain_position"] += 1
                continue
            planned.append((position, slot, reading))
        positions = Counter(n for n, _, _ in planned)
        for pos, slot, reading in sorted(planned, key=lambda item: -item[0]):
            if positions[pos] != 1 or _occupied(reading.bbox, page.lines):
                stats["ambiguous"] += 1
                continue
            text = reading.text
            nearby = [_key(page.markdown[max(0, pos-120):pos]), _key(page.markdown[pos:pos+120])]
            if _duplicate(text, originals + doc_keys, rows, nearby):
                stats["duplicate"] += 1
                continue
            x, y, r, b = reading.bbox
            line_id = len(page.lines)
            if slot.kind == "page_number":
                addition = text+"\n"
                block_id = 1 + max((getattr(b, "id", i) for i, b in enumerate(page.blocks)), default=-1)
                block = Block(block_id, "number", list(reading.bbox), reading.confidence,
                              -1., text, line_ids=[line_id])
                page.blocks.insert(0, block)
            else:
                block = page.blocks[slot.block]
                sep = "\n" if slot.kind == "row" else " "
                addition = text+sep if slot.before else sep+text
                block.text = block.text[:slot.offset]+addition+block.text[slot.offset:]
                block.line_ids.insert(slot.line_index, line_id)
                if getattr(block, "bbox", None):
                    l, t, u, v = block.bbox
                    block.bbox = [min(l, x), min(t, y), max(u, r), max(v, b)]
            page.lines.append(Line(text, reading.confidence**len(text), list(reading.bbox),
                                   [[x, y], [r, y], [r, b], [x, b]], char_confidence=reading.confidence))
            page.markdown = page.markdown[:pos]+addition+page.markdown[pos:]
            doc_keys[page_index] = _key(page.markdown)
            rows.append(_key(text))
            stats[slot.kind] += 1
            edits.append(dict(page=page_index, offset=pos, kind=slot.kind, inserted=addition,
                              bbox=list(reading.bbox), votes=reading.votes, confidence=round(reading.confidence, 5)))
            if hasattr(page, "audit_issues"):
                page.audit_issues.append(AuditSpan(
                    "thai_recovery", "low", list(reading.bbox), text,
                    f"Uncovered ink, {reading.votes} agreeing crop readings", line_id=line_id, block_id=block.id))
                if page.audit_summary:
                    page.audit_summary["total_issues"] = len(page.audit_issues)
                    kinds = page.audit_summary.setdefault("issues_by_kind", {})
                    kinds["thai_recovery"] = kinds.get("thai_recovery", 0)+1
    return stats, edits
