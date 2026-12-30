"""Recover sparse, ruled tables from chart regions in PruksaOCR JSON.

Pass the exact upright image used for --thai-chart-tables. Only region
membership changes. Empty cells and undetected dashes never create lines.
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

DASHES = frozenset("-‐‑‒–—―−")


def _merge(rules, gap):
    """Collapse double edges of each ruling, keeping its longest segment."""
    marks = []
    for pos, start, stop in sorted(rules):
        if not marks or pos - marks[-1][0] > gap:
            marks.append((pos, start, stop))
        elif stop - start > marks[-1][2] - marks[-1][1]:
            marks[-1] = (pos, start, stop)
    return marks


def _supported(points, ys, xs, stub):
    """Validate headings, series labels and values across the whole grid."""
    cells = defaultdict(list)
    for i, (cx, cy, text) in points.items():
        if not ys[0] < cy < ys[-1]:
            continue
        row, col = bisect_right(ys, cy)-1, bisect_right(xs, cx)-1
        if col == -1 and row and stub <= cx:
            cells[row, col].append((i, text))
        elif 0 <= col < len(xs)-1:
            cells[row, col].append((i, text))

    labels = {col for row, col in cells if not row}
    stubs = {row for row, col in cells if col == -1}
    nr, nc = len(ys)-2, len(xs)-1
    if len(labels) < max(3, .65*nc) or len(stubs) < max(2, .6*nr):
        return set()
    numbers = set()
    dashes = 0
    for (row, col), items in cells.items():
        if not row or col < 0:
            continue
        text = "".join(t.strip() for _, t in items)
        if text and set(text) <= DASHES:
            dashes += 1
        elif any(c.isdigit() for c in text):
            numbers.add((row, col))
    # No populated-final-row requirement. A dash supports a cell but is not a number.
    if len(numbers) < 2 or len({r for r, _ in numbers}) < 2:
        return set()
    if len({c for _, c in numbers} & labels) < 2:
        return set()
    if len(numbers) > .85*nr*nc and not dashes:
        return set()
    return {i for entries in cells.values() for i, _ in entries}


def sparse_ids(gray, lines, region):
    """Find a bottom grid with common verticals crossing several horizontal rows."""
    ids = region["line_ids"]
    if len(ids) < 7:
        return set()
    left, top, right, bottom = region["bbox"]
    width, height = right-left, bottom-top
    boxes = {i: lines[i]["bbox"] for i in ids}
    h = max(1., median(b-t for _, t, _, b in boxes.values()))
    if height < 4*h or width < 6*h:
        return set()
    points = {i: ((x+r)/2, (y+b)/2, lines[i]["text"]) for i, (x,y,r,b) in boxes.items()}
    horizontal, vertical = rulings(gray, (left-h, top, right+h, bottom+h))
    bands = _merge([(y,a,b) for y,a,b in horizontal
                    if y >= top+.22*height and b-a >= .46*width], .35*h)
    for last in range(len(bands)-1, 2, -1):
        floor = bands[last][0]
        if floor < bottom-2.8*h:
            break
        for first in range(max(0, last-24), last-2):
            ceiling, start, end = bands[first]
            ys = [y for y, _, _ in bands[first:last+1]]
            steps = [b-a for a,b in zip(ys[1:], ys[2:])]
            pitch = median(steps)
            if not .62*h <= pitch <= 4*h or any(abs(v-pitch) > .35*pitch for v in steps):
                continue
            if not .55*h <= ys[1]-ceiling <= max(5*h, 3*pitch):
                continue
            columns = _merge([(x,a,b) for x,a,b in vertical
                              if start-h <= x <= end+h and abs(a-ceiling) <= .65*h
                              and b >= floor-.65*h], .45*h)
            if len(columns) < 3:
                continue
            xs = [x for x,_,_ in columns]
            cell = median(b-a for a,b in zip(xs, xs[1:]))
            if cell < .85*h:
                continue
            # A thick outline may hide the top of one divider. Require both a
            # double pitch and a real partial stroke across the data rows.
            gaps = [(a+b)/2 for a,b in zip(xs, xs[1:]) if abs(b-a-2*cell) < .22*cell]
            if len(gaps) == 1 and any(abs(x-gaps[0]) < .12*cell and
                                      a <= ys[1]+.6*h and b >= floor-.65*h
                                      for x,a,b in vertical):
                xs = sorted(xs+gaps)
            if any(abs((b-a)-cell) > .28*cell for a,b in zip(xs,xs[1:])):
                continue
            # A highlighted last column can mask the final border. The shared
            # horizontal rule must reach its expected edge before extrapolating.
            if .82*cell <= end - xs[-1] <= 1.18*cell and xs[-1]+cell <= right+h:
                xs.append(xs[-1]+cell)
            if len(xs) < 4 or xs[-1]-xs[0] < .45*width:
                continue
            stub = median(a for _,a,_ in bands[first+1:last+1])
            if xs[0]-stub < .55*h:
                continue
            selected = _supported(points, ys, xs, stub)
            if selected and any(cy < ceiling-.5*h for _,cy,_ in points.values()):
                return selected
    return set()


def _check(regions, length):
    if sorted(i for r in regions for i in r["line_ids"]) != list(range(length)):
        raise ValueError("Every line ID must belong to exactly one region")


def split_sparse(page, gray):
    """Return a new page sharing the unchanged OCR fields with the input."""
    if gray.ndim != 2 or gray.shape != (page["height"], page["width"]):
        raise ValueError("Image does not match the OCR coordinate frame")
    if page.get("rotation") or page.get("dewarped"):
        raise ValueError("Supply an upright page without dewarping")
    if "regions" not in page:
        raise ValueError("Run PruksaOCR with --thai-chart-tables first")
    lines = page["lines"]
    _check(page["regions"], len(lines))
    regions = []
    for region in page["regions"]:
        ids = sparse_ids(gray, lines, region) if region["kind"] == "chart" else set()
        if not ids:
            regions.append(region)
            continue
        kept = [i for i in region["line_ids"] if i not in ids]
        moved = [i for i in region["line_ids"] if i in ids]
        x, y, r, b = zip(*(lines[i]["bbox"] for i in moved))
        if kept:
            regions.append(dict(region, line_ids=kept))
        regions.append(dict(kind="table", basis="sparse_chart_grid", line_ids=moved,
                            bbox=[min(x), min(y), max(r), max(b)]))
    _check(regions, len(lines))
    return dict(page, regions=regions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("json_file", type=Path)
    args = parser.parse_args()
    data = json.loads(args.json_file.read_text())
    page, = data["pages"]
    gray = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        parser.error("Unreadable image")
    print(json.dumps(dict(data, pages=[split_sparse(page, gray)]), ensure_ascii=False))


if __name__ == "__main__":
    main()
