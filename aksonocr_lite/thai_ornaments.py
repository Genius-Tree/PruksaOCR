"""Conservative, image-backed vetoes for phantom Latin fragments and divider lines."""
from __future__ import annotations

from collections import Counter
from copy import copy
from difflib import SequenceMatcher
import math
import re

import cv2
import numpy as np

from .thai_names import ThaiNameGuard
from .thai_overlap import _CUE, _clear, _confirmed, _crop, _host, _nested, _plain_blocks

# These are allowlists for entire raw OCR rows. Thai letters, vowels, marks,
# URLs, initials with periods and embedded prose must never be stripped.
_LATIN = re.compile("[a-zA-Z]")
_FRAGMENT = re.compile(r"[a-zA-Z0-9๐-๙?%#*, •-]{1,6}")
_STRIP = re.compile(r"[a-zA-Z0-9 ?*#=+_~•·%.,–—-]{8,}")
_INITIALS = re.compile(r"[a-zA-Z]{2}|[A-Z] +[A-Z]")


def _ink(crop):
    if not crop.size:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    if int(gray.max()) - int(gray.min()) < 40:
        return None
    return cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]


def _over_print(image, child, parent):
    """Require a small upper blob directly above a body of ink, with a gap."""
    x, y, r, b = map(int, child)
    bottom = int(parent[3])
    if min(x, y) < 0 or b <= y or bottom <= b or r > image.shape[1] or bottom > image.shape[0]:
        return False
    mask = _ink(image[y:bottom, x:r])
    if mask is None:
        return False
    height = parent[3]-parent[1]
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    for left, top, w, h, area in stats[1:n]:
        if (top+h > b-y+2 or h > 0.35*height or area < 4 or w < 2
                or w > 0.65*height or top+h >= len(mask)-2):
            continue
        # A superscript beside a word has no underlying Thai base in its columns.
        below = mask[top+h:, left:left+w]
        if np.any(below[0]) or np.count_nonzero(below.any(axis=1)) < 0.14*height:
            continue
        if np.count_nonzero(below.any(axis=0)) >= 0.5*w:
            return True
    return False


def _divider(crop):
    """Horizontal rule, fine repeated strokes, or many strongly periodic ornaments."""
    h, w = crop.shape[:2]
    if h < 5 or w < max(160, 12*h):
        return False
    mask = _ink(crop)
    if mask is None:
        return False
    y_ink = mask.mean(axis=1)
    if y_ink.max() >= 0.80:
        # Avoid deleting a name just because it has been underlined.
        residual = mask.copy()
        residual[y_ink >= 0.75] = 0
        if residual.mean() < 0.01:
            return True
        _, _, boxes, _ = cv2.connectedComponentsWithStats(residual)
        blobs = boxes[1:][boxes[1:, 4] >= 3]
        return (len(blobs) >= w/h*2 and np.median(blobs[:, 2]) < 0.30*h
                and np.max(blobs[:, 3], initial=0) <= 0.55*h)
    # For disconnected motifs test repeated ink, not the shared white background.
    if not 0.04 < mask.mean() < 0.55:
        return False
    n, _, boxes, _ = cv2.connectedComponentsWithStats(mask)
    if n < 11 or (boxes[1:, 4] >= 4).sum() < 10:
        return False
    for shift in range(max(4, h//3), min(w//10, h*2, 100)+1):
        a, b = mask[:, :-shift], mask[:, shift:]
        if 2*int((a & b).sum()) > 0.84*(int(a.sum())+int(b.sum())):
            return True
    return False


def _decoration_candidate(text):
    if not _STRIP.fullmatch(text):
        return False
    if not _LATIN.search(text):
        return not any(c.isdigit() for c in text) and len(set(text.replace(" ", ""))) <= 3
    # Veto coherent words, abbreviations and short captions, even on ruled paper.
    if re.search(r"[A-Za-z]{6}|\b[A-Z]{4,}\b|\b[A-Z][a-z]+ +[A-Z][a-z]+\b|[A-Za-z]\.", text):
        return False
    words = text.split()
    # Require repeated erratic case / digit transitions rather than merely short words.
    broken = sum(bool(re.search("[a-z][A-Z]|[0-9][a-zA-Z]|[a-zA-Z][0-9]", t)) for t in words)
    return len(words) >= 8 and broken >= 2 and sum(len(t) <= 2 for t in words) >= len(words)/2


def _art_readback(text, reading):
    trial, _, confidence = reading
    if not math.isfinite(confidence) or (trial.strip() and confidence >= 0.55):
        return False
    if re.search(r"[ก-ฮ]|[A-Za-z]{3}", trial):
        return False
    a, b = (s.replace(" ", "") for s in (text, trial))
    return SequenceMatcher(None, a, b, autojunk=False).ratio() < 0.5


def suppress_artifacts(page, image, recognizer):
    """Run after numeric overlap filtering. Inspect whole rows, never edit glyphs."""
    stats, removed = Counter(), []
    owners = Counter(i for block in page.blocks for i in block.line_ids)
    # Evidence from the second pass must not enter the visual word verifier.
    reader = copy(recognizer)
    reader.visual = None
    candidates = []
    headers = {b.text for b in page.blocks if b.label == "header" and b.text}
    for offset, end, block, rows in _plain_blocks(page):
        texts = block.text.split("\n")
        hosts = [i for i in block.line_ids if _host(page.lines[i]) and owners[i] == 1
                 and not _LATIN.search(page.lines[i].text)]
        for n, ids in enumerate(rows):
            text = texts[n].strip()
            if any(owners[i] != 1 for i in ids):
                continue
            prior = texts[n-1] if n else page.markdown[:offset].rstrip().split("\n")[-1]
            following = texts[n+1] if n+1 < len(texts) else page.markdown[end:].lstrip().split("\n")[0]
            if _CUE.search(prior) or re.search("[A-Za-z]{2}", prior + " " + following):
                continue
            if len(ids) == 1 and _decoration_candidate(text):
                # A separate running header does not start a name in the body.
                if (n or prior not in headers) and ThaiNameGuard._name_context(prior):
                    continue
                x, y, r, b = map(int, page.lines[ids[0]].bbox)
                if min(x, y) < 0 or not _divider(image[y:b, x:r]):
                    continue
                pad = max(2, round((b-y)*0.15))
                crop = image[max(0, y-pad):b+pad, max(0, x-pad):r+pad]
                candidates.append((offset, end, block, n, ids, "divider", None, crop))
                continue
            if (not _LATIN.search(text) or _INITIALS.search(text) or len(text) > 18
                    or ThaiNameGuard._name_context(prior)
                    or not all(_FRAGMENT.fullmatch(page.lines[i].text.strip()) for i in ids)):
                continue
            boxes = [page.lines[i].bbox for i in ids]
            matches = [j for j in hosts if all(_nested(box, page.lines[j].bbox) for box in boxes)]
            if len(matches) != 1:
                continue
            j = matches[0]
            parent = page.lines[j].bbox
            if all(_over_print(image, box, parent) for box in boxes):
                candidates.append((offset, end, block, n, ids, "latin", j, _crop(image, parent, boxes)))
    if not candidates or any(not item[-1].size for item in candidates):
        return stats, removed

    readings = reader([item[-1] for item in candidates])
    approved = {}
    for item, result in zip(candidates, readings, strict=True):
        offset, end, block, n, ids, kind, j, _ = item
        stats[kind + "_rereads"] += 1
        if kind == "divider":
            accept = _art_readback(page.lines[ids[0]].text, result)
        else:
            accept = not _LATIN.search(result[0]) and all(
                _confirmed(page.lines[j].text, result, page.lines[i].text) for i in ids)
        if accept:
            approved.setdefault((offset, end), (block, {}))[1][n] = (ids, kind, j, float(result[2]))
    for (offset, end), (block, decisions) in sorted(approved.items(), reverse=True):
        if page.markdown[offset:end] != block.text:
            continue
        texts = block.text.split("\n")
        for n in sorted(decisions, reverse=True):
            ids, kind, j, conf = decisions[n]
            stats[kind + "_removed_rows"] += 1
            del texts[n]
            for i in ids:
                line = page.lines[i]
                removed.append(dict(kind=kind, line=i, host=j, bbox=line.bbox, text=line.text,
                                    confidence=round(conf, 5)))
                _clear(page, block, i, "thai_"+kind, "Suppressed a visually verified OCR artifact")
        block.text = "\n".join(texts)
        # An isolated separator can be the only line of a block.
        if not texts:
            if page.markdown[end:end+1] == "\n":
                end += 1
            elif offset:
                offset -= 1
        page.markdown = page.markdown[:offset] + block.text + page.markdown[end:]
    return stats, removed
