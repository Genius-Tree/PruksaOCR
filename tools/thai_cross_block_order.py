"""Row-major table view across original OCR blocks. Never rewrite the source page."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import json
from pathlib import Path
from statistics import median

import cv2

from tools.thai_detached_tables import _cells as grid_members, _rectangles
from tools.thai_table_order import _cells as ruled_cells, table_order


def _detached_cells(page, gray, pending):
    """Match regions to unique image grids. Column zero is outside the left rule."""
    lines = page["lines"]
    h = max(5., median(l["bbox"][3]-l["bbox"][1] for l in lines))
    points = [((x+u)/2, (y+v)/2, u-x, line["text"])
              for line in lines for x, y, u, v in [line["bbox"]]]
    charts = [r["bbox"] for r in page["regions"] if r["kind"] == "chart"]
    found = {}
    for xs, ys in _rectangles(gray, charts, h):
        members = grid_members(points, xs, ys, h)
        for n, ids in pending.items():
            # A partial grid may share cells with a separate table or chart region.
            if ids != members:
                continue
            cells = {}
            for i in ids:
                x, y, _, _ = points[i]
                cell = bisect_right(ys, y)-1, bisect_right(xs, x)
                cells[cell] = i
            if n in found or len(cells) != len(ids):
                found[n] = []
            else:
                found[n] = [dict(row=r, column=c, line_ids=[i])
                            for (r, c), i in sorted(cells.items())]
    return found


def cross_block_order(page, gray):
    """Return only IDs and coordinates. The previous view validates both partitions."""
    view = table_order(page, gray)
    order = view["line_order"]
    slots = {i: j for j, i in enumerate(order)}
    owners = {i: n for n, block in enumerate(page["blocks"]) for i in block["line_ids"]}
    handled = {t["region_id"] for t in view["tables"]}
    detached, candidates = {}, {}
    for n, region in enumerate(page["regions"]):
        ids = region["line_ids"]
        if region["kind"] != "table" or n in handled or len(ids) < 6:
            continue
        if len({owners[i] for i in ids}) < 2:
            continue
        if region["basis"] == "detached_chart_grid":
            detached[n] = set(ids)
        else:
            cells = ruled_cells(gray, page["lines"], ids)
            # Wrapped headers and merged boxes need their own order policy.
            if cells and all(len(cell["line_ids"]) == 1 for cell in cells):
                candidates[n] = cells
    if detached:
        candidates.update(_detached_cells(page, gray, detached))
    for n, cells in sorted(candidates.items()):
        if not cells:
            continue
        ids = page["regions"][n]["line_ids"]
        sequence = [cell["line_ids"][0] for cell in cells]
        if sorted(sequence) != sorted(ids):
            raise ValueError("Invalid table permutation")
        # Reuse only this table's slots, even if another block interrupts it.
        for pos, i in zip(sorted(slots[i] for i in ids), sequence, strict=True):
            order[pos] = i
        view["tables"].append(dict(region_id=n, cells=cells))
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("json_file", type=Path, help="Single-page output of tools.thai_detached_tables")
    args = parser.parse_args()
    page, = json.loads(args.json_file.read_text())["pages"]
    gray = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        parser.error("Unreadable image")
    print(json.dumps(cross_block_order(page, gray)))


if __name__ == "__main__":
    main()
