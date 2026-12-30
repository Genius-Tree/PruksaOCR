"""Extend the table ID view to data rows below multi-level headings."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import json
from pathlib import Path
from statistics import median

import cv2

from tools.thai_body_tables import _numeric, _runs
from tools.thai_cross_block_order import cross_block_order
from tools.thai_sparse_tables import _merge


def _grid(gray, boxes, h):
    """Find the uninterrupted column boundaries through a regular run of rows."""
    left, top, right, bottom = zip(*boxes)
    l, t, r, b = min(left), min(top), max(right), max(bottom)
    x, y = max(0, int(l-4*h)), max(0, int(t-2*h))
    crop = gray[y:int(b+2*h), x:int(r+4*h)]
    rows = _merge([(z+y, a+x, u+x) for z, a, u in _runs(crop, max(24, int(.7*(r-l))))
                   if a+x <= l+.45*h and u+x >= r-.45*h and t-1.8*h <= z+y <= b+1.8*h], .24*h)
    if len(rows) < 5:
        return
    # Use only full-width lines. Partial rules crossing groups of subheadings
    # are not valid separators between data rows.
    first = min(rows, key=lambda row: abs(row[0]-t))
    last = min(rows, key=lambda row: abs(row[0]-b))
    left, right = first[1:]
    ys = [z for z, a, u in rows if first[0] <= z <= last[0]
          and abs(a-left) < .6*h and abs(u-right) < .6*h]
    if len(ys) < 5:
        return
    # A regular tail gives a candidate row pitch even when the heading spans
    # several full rows. Stop before the first tall row.
    gaps = [v-u for u, v in zip(ys, ys[1:])]
    pitch = median(gaps[-3:])
    if not .82*h <= pitch <= 3.8*h:
        return
    start = len(gaps)
    while start > 0 and .70*pitch <= gaps[start-1] <= 1.35*pitch:
        start -= 1
    if start > 3 or len(gaps)-start < 3:
        return
    start = max(1, start)
    # Avoid relying on the vertical borders of a merged header.
    edge = .4*h
    vertical = _merge([(z+x, a+y, u+y) for z, a, u in _runs(crop.T, max(12, int(2*pitch)))
                       if left-edge <= z+x <= right+edge and a+y <= ys[start]+edge
                       and u+y >= ys[-1]-edge], .24*h)
    xs = [z for z, _, _ in vertical]
    if (len(xs) < 5 or max(abs(xs[0]-left), abs(xs[-1]-right)) > edge
            or any(c-a < .82*h for a, c in zip(xs, xs[1:]))):
        return
    return xs, ys[start:]


def _data_rows(lines, ids, gray):
    boxes = {i: lines[i]["bbox"] for i in ids}
    h = max(5., median(v-y for _, y, _, v in boxes.values()))
    grid = _grid(gray, list(boxes.values()), h)
    if grid is None:
        return
    xs, ys = grid
    above, rows = [], [{} for _ in ys[1:]]
    for i, (l, t, r, b) in boxes.items():
        x, y = (l+r)/2, (t+b)/2
        if y < ys[0]:
            above.append((i, y))
            continue
        j, c = bisect_right(ys, y)-1, bisect_right(xs, x)-1
        if not (0 <= j < len(rows) and 0 <= c < len(xs)-1):
            return
        if (c in rows[j] or min(y-ys[j], ys[j+1]-y) < .13*h or min(x-xs[c], xs[c+1]-x) < .12*h
                or l < xs[c]-.45*h or r > xs[c+1]+.45*h):
            return
        rows[j][c] = i
    # A full-width rule may separate consecutive header tiers. Treat leading
    # text-only tiers as fixed, and abstain on an uncertain boundary.
    offset = 0
    while offset < min(2, len(rows)-3):
        if any(_numeric(lines[i]["text"]) for i in rows[offset].values()):
            break
        above.extend((i, (boxes[i][1]+boxes[i][3])/2) for i in rows[offset].values())
        offset += 1
    rows = rows[offset:]
    if len(above) < 3 or max(y for _, y in above)-min(y for _, y in above) < .65*h:
        return
    required = max(2, .45*(len(xs)-1))
    if any(sum(bool(_numeric(lines[i]["text"])) for i in row.values()) < required for row in rows):
        return
    if any(len(a.keys() & b.keys()) < 3 for a, b in zip(rows, rows[1:])):
        return
    cells = [dict(row=j, column=c, line_ids=[i]) for j, row in enumerate(rows) for c, i in sorted(row.items())]
    return [i for i, _ in above], cells


def header_row_order(page, gray):
    """Freeze existing headings and every non-data slot in the previous sidecar."""
    view = cross_block_order(page, gray)
    order = view["line_order"]
    slots = {i: j for j, i in enumerate(order)}
    owners = {i: j for j, block in enumerate(page["blocks"]) for i in block["line_ids"]}
    handled = {t["region_id"] for t in view["tables"]}
    for n, region in enumerate(page["regions"]):
        ids = region["line_ids"]
        if (region["kind"] != "table" or n in handled or len(ids) < 12
                or len({owners[i] for i in ids}) < 2):
            continue
        result = _data_rows(page["lines"], ids, gray)
        if not result:
            continue
        header, cells = result
        data = [cell["line_ids"][0] for cell in cells]
        if len({owners[i] for i in data}) < 2:
            continue
        if sorted(header + data) != sorted(ids):
            raise ValueError("Incomplete data grid")
        for pos, i in zip(sorted(slots[i] for i in data), data, strict=True):
            order[pos] = i
        view["tables"].append(dict(region_id=n, header_ids=sorted(header, key=slots.get), cells=cells))
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("json_file", type=Path, help="One page from tools.thai_detached_tables")
    args = parser.parse_args()
    page, = json.loads(args.json_file.read_text())["pages"]
    gray = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        parser.error("Unreadable image")
    print(json.dumps(header_row_order(page, gray)))


if __name__ == "__main__":
    main()
