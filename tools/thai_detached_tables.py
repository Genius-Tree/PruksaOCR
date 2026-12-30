"""Recover existing body lines in ruled tables just below a chart's separate axis."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import json
from pathlib import Path
from statistics import median

import cv2

from tools.thai_body_tables import _numeric, _runs, split_body
from tools.thai_grid_recheck import recheck
from tools.thai_sparse_tables import DASHES, _check, _merge, split_sparse


def _rectangles(gray, charts, h):
    """Look for a grid with independent, nearly equal-length horizontal rules."""
    rows = _merge(_runs(gray, max(24, gray.shape[1] // 5)), .22*h)
    columns = _runs(gray.T, max(9, int(1.2*h)))
    for n, (top, left, right) in enumerate(rows):
        width = right-left
        if width < 7*h:
            continue
        # The chart may end before the table, or include some of its rows.
        if not any(y < top-2*h and top-3*h < b < top+8*h
                   and min(right, r)-max(left, x) >= .68*width
                   and min(right, r)-max(left, x) >= .55*(r-x)
                   for x, y, r, b in charts):
            continue
        ys = [top]
        for y, a, b in rows[n+1:]:
            if y-ys[-1] > 3.2*h:
                break
            if max(abs(a-left), abs(b-right)) < .5*h and y-ys[-1] > .52*h:
                ys.append(y)
        if len(ys) < 3:
            continue
        bottom = ys[-1]
        # Require vertical edges that start here. This excludes arbitrary
        # suffixes of larger tables and the plot's own full-height grid lines.
        dividers = _merge([(x, y, b) for x, y, b in columns
                           if left-.45*h <= x <= right+.45*h and abs(y-top) < .48*h
                           and abs(b-bottom) < .55*h], .26*h)
        xs = [x for x, _, _ in dividers]
        if len(xs) < 4 or max(abs(xs[0]-left), abs(xs[-1]-right)) > .5*h:
            continue
        widths = [b-a for a, b in zip(xs, xs[1:])]
        pitch = median(widths)
        if pitch < 1.05*h or any(abs(w-pitch) > .4*pitch for w in widths):
            continue
        yield xs, ys


def _cells(points, xs, ys, h):
    """Require repeated numeric columns and short row labels against the left edge."""
    rows = [set() for _ in ys[1:]]
    labels, cells = {}, set()
    for i, (x, y, w, text) in enumerate(points):
        if not ys[0] < y < ys[-1]:
            continue
        j = bisect_right(ys, y)-1
        if abs(y-(ys[j]+ys[j+1])/2) > .42*(ys[j+1]-ys[j]):
            continue
        if x < xs[0]:
            if (w <= .32*(xs[-1]-xs[0]) and -.4*h <= xs[0]-x-w/2 <= 1.25*h
                    and any(c.isalpha() for c in text)):
                labels.setdefault(j, []).append(i)
            continue
        if x >= xs[-1]:
            continue
        col = bisect_right(xs, x)-1
        width = xs[col+1]-xs[col]
        if w > 1.35*width or abs(x-(xs[col]+xs[col+1])/2) > .43*width:
            continue
        if _numeric(text):
            rows[j].add(col)
            cells.add(i)
        elif text.strip() in DASHES:
            cells.add(i)
    # Blank cells and fragmentary headers cannot independently establish a table.
    strong = [cols for cols in rows if len(cols) >= max(3, .55*(len(xs)-1))]
    stubs = {i for j, ids in labels.items() if len(ids) == 1 and rows[j] for i in ids}
    if len(strong) < 2 or len(stubs) < 2:
        return set()
    if not any(len(a & b) >= max(2, .4*(len(xs)-1)) for n, a in enumerate(strong) for b in strong[:n]):
        return set()
    return cells | stubs


def detached_tables(page, gray):
    """Group eligible IDs across OCR blocks without changing any source fields."""
    if (gray.ndim != 2 or gray.shape != (page["height"], page["width"])
            or page.get("rotation") or page.get("dewarped")):
        raise ValueError("Expected an upright grayscale image in the OCR coordinate frame")
    regions, lines = page["regions"], page["lines"]
    _check(regions, len(lines))
    charts = [r["bbox"] for r in regions if r["kind"] == "chart"]
    body = {i for r in regions if r["kind"] == "body" for i in r["line_ids"]}
    if not charts or not body or min(gray.shape) < 24:
        return dict(page)
    h = max(5., median(l["bbox"][3]-l["bbox"][1] for l in lines))
    points = [((x+u)/2, (y+v)/2, u-x, line["text"]) for line in lines for x,y,u,v in [line["bbox"]]]
    moved, tables = set(), []
    for xs, ys in _rectangles(gray, charts, h):
        ids = _cells(points, xs, ys, h) & body
        if not ids or not ids.isdisjoint(moved):
            continue
        moved.update(ids)
        x, y, r, b = zip(*(lines[i]["bbox"] for i in ids))
        tables.append(dict(kind="table", basis="detached_chart_grid",
                           bbox=[min(x), min(y), max(r), max(b)], line_ids=sorted(ids)))
    result = []
    for region in regions:
        if moved.isdisjoint(region["line_ids"]):
            result.append(region)
        else:
            keep = [i for i in region["line_ids"] if i not in moved]
            if keep:
                result.append(dict(region, line_ids=keep))
    result.extend(tables)
    _check(result, len(lines))
    return dict(page, regions=result)


def latest_page(page, image, gray):
    return recheck(split_body(split_sparse(page, gray), gray), image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("json_file", type=Path, help="Single-page --thai-chart-tables JSON")
    args = parser.parse_args()
    data = json.loads(args.json_file.read_text())
    page, = data["pages"]
    image = cv2.imread(str(args.image))
    gray = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if gray is None or image is None:
        parser.error("Unreadable image")
    result = detached_tables(latest_page(page, image, gray), gray)
    print(json.dumps(dict(data, pages=[result]), ensure_ascii=False))


if __name__ == "__main__":
    main()
