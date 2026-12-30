"""Report cell order and header links by ID only for ruled tables extracted from charts.

Use with a single, upright image and its --thai-chart-tables JSON. The source
page, line strings, Markdown, block order and detected regions stay untouched.
"""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import cv2

from aksonocr_lite.thai_chart_tables import rulings


def _distinct(values, tolerance):
    groups = []
    for value in sorted(values):
        if not groups or value - groups[-1][0] > tolerance:
            groups.append([])
        groups[-1].append(value)
    return [median(g) for g in groups]


def _cells(gray, lines, ids):
    boxes = {i: lines[i]["bbox"] for i in ids}
    x, y, right, bottom = zip(*boxes.values())
    x, y, right, bottom = min(x), min(y), max(right), max(bottom)
    h = max(1., median(b - a for _, a, _, b in boxes.values()))
    if right - x < 4*h or bottom - y < h:
        return []
    rows, columns = rulings(gray, (x-3*h, y-2*h, right+3*h, bottom+2*h))
    centers = {i: ((l+r)/2, (t+b)/2) for i, (l,t,r,b) in boxes.items()}
    # Use internal borders, allowing a separate stub column and a tall wrapped header.
    def internal(rules, lo, hi, start, end, axis):
        marks = [pos for pos, a, b in rules
                 if lo < pos < hi and min(b, end)-max(a, start) >= .62*(end-start)]
        return [v for v in _distinct(marks, .35*h)
                if all(abs(pt[axis]-v) > .20*h for pt in centers.values())]

    xs = internal(columns, x, right, y, bottom, 0)
    ys = internal(rows, y, bottom, x, right, 1)
    if len(xs) < 2 or not ys:
        return []
    groups = defaultdict(list)
    for i, (cx, cy) in centers.items():
        groups[bisect_right(ys, cy), bisect_right(xs, cx)].append(i)
    headers = {c for r, c in groups if r == 0}
    numeric = {c for (r, c), members in groups.items() if r > 0
               and any(ch.isdigit() for i in members for ch in lines[i]["text"])}
    if len(headers & numeric) < 3:
        return []
    # In a data row, a missed ruling could otherwise fuse two columns.
    if any(len(members) > 1 for (r, _), members in groups.items() if r):
        return []
    return [dict(row=r, column=c, line_ids=sorted(members, key=lambda i: (centers[i][1], centers[i][0])))
            for (r,c), members in sorted(groups.items())]


def table_order(page, gray):
    """Return a permutation for downstream consumers. Fail closed on invalid IDs."""
    if gray.ndim != 2 or gray.shape != (page["height"], page["width"]):
        raise ValueError("Expected a grayscale image in the OCR coordinate frame")
    if page.get("rotation") or page.get("dewarped"):
        raise ValueError("Provide an upright page without dewarping")
    lines = page["lines"]
    expected = list(range(len(lines)))
    order = [i for b in page["blocks"] for i in b["line_ids"]]
    ids = [i for r in page["regions"] for i in r["line_ids"]]
    if sorted(order) != expected or sorted(ids) != expected:
        raise ValueError("Invalid page partition")
    result = []
    slots = {i: pos for pos, i in enumerate(order)}
    for n, region in enumerate(page["regions"]):
        if region["kind"] != "table" or region["basis"] not in {"chart_grid", "ruled_chart_grid"}:
            continue
        members = region["line_ids"]
        if len(members) < 6:
            continue
        cells = _cells(gray, lines, members)
        if not cells:
            continue
        sequence = [i for cell in cells for i in cell["line_ids"]]
        for pos, i in zip(sorted(slots[i] for i in members), sequence, strict=True):
            order[pos] = i
        result.append(dict(region_id=n, cells=cells))
    if sorted(order) != expected:
        raise ValueError("Non-permutation")
    return dict(line_order=order, tables=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("json_file", type=Path)
    args = parser.parse_args()
    page, = json.loads(args.json_file.read_text())["pages"]
    image = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if image is None:
        parser.error("Unreadable image")
    print(json.dumps(table_order(page, image)))


if __name__ == "__main__":
    main()
