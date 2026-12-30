"""Geometry-only region metadata and optional transcript coverage checks.

A region contains indices into Page.lines. Every index occurs once. An empty
visual region is useful evidence too. No OCR output is regenerated here.
"""
from __future__ import annotations

from collections import defaultdict
import re
from statistics import median
import unicodedata

import cv2
import numpy as np

KINDS = ("body", "table", "chart", "image", "stamp", "watermark", "header", "footer")
VISUAL = ("chart", "image", "stamp", "watermark")


def native(label, box, height):
    if label in KINDS:
        return label
    if label == "seal":
        return "stamp"
    if label in ("header_image", "footer_image"):
        return label.split("_")[0]
    if label == "number" and len(box) == 4:
        if box[3] < .15*height:
            return "header"
        if box[1] > .85*height:
            return "footer"
    return "body"


def _area(box):
    x, y, r, b = box
    return max(0., r-x)*max(0., b-y)


def _inside(box, outer):
    x, y, r, b = box
    a, t, u, v = outer
    return _area((max(x, a), max(y, t), min(r, u), min(b, v))) / max(1., _area(box))


def _enclose(boxes):
    x, y, r, b = zip(*boxes)
    return [min(x), min(y), max(r), max(b)]


def _region(kind, box, basis):
    return dict(kind=kind, bbox=[round(float(v), 1) for v in box], basis=basis, line_ids=[])


def _stamp_candidates(img):
    """Look for compact, sparse red/purple impressions on light paper."""
    h, w = img.shape[:2]
    scale = min(1., 900/max(h, w))
    thumb = cv2.resize(img, (max(1, round(w*scale)), max(1, round(h*scale))), interpolation=cv2.INTER_AREA)
    hue, sat, val = cv2.split(cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV))
    if np.mean((sat < 45) & (val > 190)) < .68:
        return
    ink = (((hue < 9) | (hue > 139)) & (sat > 52) & (val > 70)).astype("uint8")
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    for contour in cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, dx, dy = cv2.boundingRect(contour)
        if not (.06*h*scale <= dy <= .29*h*scale and .32 <= dx/dy <= 2.6):
            continue
        if .025 < ink[y:y+dy, x:x+dx].mean() < .52:
            yield [x/scale, y/scale, (x+dx)/scale, (y+dy)/scale]


def capture(img, blocks, lines, *, chart_tables=False):
    """Take a compact snapshot while the page is in the OCR coordinate frame."""
    h, w = img.shape[:2]
    result = []
    for b in blocks:
        box = b["bbox"]
        kind = native(b["label"], box, h)
        if kind == "body" or not _area(box):
            continue
        if kind == "image":
            if _area(box) > .72*w*h:
                continue  # photographed page, not an embedded illustration
            inside = [l["text"].strip() for l in lines if _inside(l["bbox"], box) >= .6]
            nums = sum(bool(re.fullmatch(r"[-+−]?\d+(?:[.,]\d+)*%?", t)) for t in inside)
            if nums >= 4 and nums >= .28*len(inside):
                kind = "chart"
        result.append(_region(kind, box, "layout:" + b["label"]))
    for box in _stamp_candidates(img):
        if not any(r["kind"] == "stamp" and _inside(box, r["bbox"]) > .6 for r in result):
            result.append(_region("stamp", box, "ink"))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if chart_tables:
        from .thai_chart_tables import rulings
        for hint in result:
            if hint["kind"] == "chart":
                hint["rules"] = rulings(gray, hint["bbox"])
    for line in lines:
        x, y, r, b = (max(0, int(t)) for t in line["bbox"])
        if r-x < .16*w or b-y < 4:
            continue
        patch = gray[y:b, x:r]
        if not patch.size:
            continue
        dark, light = np.percentile(patch, (2, 90))
        if 158 < dark < 222 and light > 235 and np.mean(patch < 128) < .005:
            result.append(_region("watermark", line["bbox"], "pale_ink"))
    return result


def _tabular(page, available):
    """Recognize repeated, aligned columns in unruled lists."""
    lines = page.lines
    boxes = [lines[i].bbox for i in available]
    if not boxes:
        return
    h = max(1., median(b[3]-b[1] for b in boxes))
    rows = []
    for i in sorted(available, key=lambda j: sum(lines[j].bbox[1::2])):
        x, y, r, b = lines[i].bbox
        middle = (y+b)/2
        if not rows or middle - rows[-1][0] > .52*h:
            rows.append((middle, []))
        rows[-1][1].append(i)
    run = []
    for middle, ids in rows + [(0, [])]:
        cells = sorted(ids, key=lambda j: lines[j].bbox[0])
        starts = [lines[j].bbox[0] for j in cells]
        separated = (len(cells) >= 2 and starts[-1]-starts[0] >= .19*page.width
                     and max(lines[j].bbox[0]-lines[i].bbox[2] for i, j in zip(cells, cells[1:])) > h)
        if run and (not separated or middle-run[-1][0] > 2.4*h
                    or abs(starts[0]-run[0][2][0]) > h
                    or abs(starts[-1]-run[0][2][-1]) > 1.6*h):
            if len(run) >= 4:
                yield [i for _, indices, _ in run for i in indices]
            run = []
        if separated:
            run.append((middle, cells, starts))


def assign(page, hints):
    """Partition the final line IDs, even if grouping changed after detection."""
    regions = [_region(h["kind"], h["bbox"], h["basis"]) for h in hints]
    fallback = {}
    for b in page.blocks:
        for i in b.line_ids:
            fallback.setdefault(i, b)
    buckets = defaultdict(list)
    priority = dict(stamp=4, watermark=3, table=2, chart=2, header=1, footer=1, image=1)
    for i, line in enumerate(page.lines):
        box = line.bbox
        hits = [r for r in regions if _inside(box, r["bbox"]) >= .55]
        if hits:
            hit = max(hits, key=lambda r: (priority[r["kind"]], _inside(box, r["bbox"]), -_area(r["bbox"])))
            hit["line_ids"].append(i)
            continue
        owner = fallback.get(i)
        kind = native(owner.label, owner.bbox, page.height) if owner else "body"
        if kind == "image" and _area(owner.bbox) > .72*page.width*page.height:
            kind = "body"
        x, y, right, bottom = box
        if kind == "body" and right-x < .54*page.width:
            if bottom < .068*page.height and (bottom-y) < .033*page.height:
                kind = "header"
            elif y > .923*page.height:
                kind = "footer"
        buckets[kind, owner.id if owner else None].append(i)

    def add(kind, ids, basis):
        region = _region(kind, _enclose([page.lines[i].bbox for i in ids]), basis)
        region["line_ids"] = sorted(ids)
        regions.append(region)

    body = [i for (k, _), ids in buckets.items() if k == "body" for i in ids]
    transferred = set()
    for row_ids in _tabular(page, body):
        transferred.update(row_ids)
        add("table", row_ids, "aligned_rows")
    for (kind, _), ids in buckets.items():
        left = [i for i in ids if i not in transferred]
        if left:
            add(kind, left, "block_or_margin")
    return regions


def audit_reference(page, reference):
    """Report visually localized text weakly supported by the supplied transcript.

    This is a review queue. A mismatch may come from the reference or the OCR.
    The transcript is never passed to recognition or to the region classifier.
    """
    if page.regions is None:
        raise ValueError("Enable thai_regions before auditing a transcript")

    ref = _transcript(reference)
    findings = []
    for n, region in enumerate(page.regions):
        if region["kind"] not in VISUAL:
            continue
        hits, missing = [], []
        for i in region["line_ids"]:
            text = _compact(page.lines[i].text)
            if len(text) < 2 or not any(c.isalnum() for c in text):
                continue
            hits.append(i)
            grams = [text[j:j+4] for j in range(len(text)-3)] or [text]
            if sum(g in ref for g in grams) < .5*len(grams):
                missing.append(i)
        if missing or (region["kind"] == "chart" and len(hits) >= 4):
            findings.append(dict(region_id=n, kind=region["kind"], line_ids=missing,
                                 checked=len(hits), reason="weak_match" if missing else "check_repeated_values"))
    return findings


def _compact(s):
    return "".join(unicodedata.normalize("NFC", s).casefold().split())


def _transcript(reference):
    ref = _compact(re.sub(r"<[^>]+>", " ", reference))
    if not ref:
        raise ValueError("Missing reference")
    return ref


def audit_body(page, reference):
    """Flag consecutive long lines poorly supported by the reference for manual review.

    Unlike a whole-page alignment, local matches can be anywhere in the transcript.
    No compatibility or phonetic replacements are made.
    """
    if page.regions is None:
        raise ValueError("Enable thai_regions before auditing a transcript")
    ref = _transcript(reference)
    body = {i for region in page.regions if region["kind"] == "body" for i in region["line_ids"]}
    result, run = [], []
    order = [i for block in page.blocks for i in block.line_ids]
    for i in order + [None]:
        text = _compact(page.lines[i].text) if i in body else ""
        if len(text) >= 20:
            total = len(text)-9
            if 4*sum(text[j:j+10] in ref for j in range(total)) < total:
                run.append(i)
                continue
        if len(run) >= 2:
            result.append(dict(line_ids=run, reason="weak_body_coverage"))
        run = []
    return result
