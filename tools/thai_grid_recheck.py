"""Reassign existing chart or highlighted-column lines to ruled data tables.

Input must be the same upright image used for a one-page --thai-chart-tables run.
Only region membership changes. A native stamp is never eligible.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from tools.thai_body_tables import _runs, _numeric, split_body
from tools.thai_sparse_tables import _check, _merge, split_sparse


def _highlight(image, box):
    """An ink proposal must have a thin red rectangle, not just red pixels."""
    x, y, r, b = map(int, box)
    if x < 0 or y < 0 or r-x < 16 or b-y < 16:
        return None
    tile = image[y:b, x:r]
    if min(tile.shape[:2]) < 16:
        return None
    blue, green, red = tile.astype(np.int16).transpose(2, 0, 1)
    mask = (red-green > 36) & (red-blue > 28)
    cols = np.flatnonzero(mask.mean(axis=0) > .4)
    if len(cols) < 2:
        return None
    left, right = cols[0].item(), cols[-1].item()
    if right-left < 14:
        return None
    frame = mask[:, left:right+1]
    if min(frame[:6].mean(axis=1).max(), frame[-6:].mean(axis=1).max()) < .38:
        return None
    if frame[5:-5, 5:-5].sum() > .15 * frame.sum():
        return None
    return (x+left, y, x+right, b)


def _proposals(gray, bounds, h):
    """Find the transition from the plot baseline to a wider series-label row."""
    left, top, right, bottom = bounds
    width, height = right-left, bottom-top
    x, y = max(0, int(left-1.5*h)), max(0, int(top+.34*height))
    tile = gray[y:int(bottom+h), x:int(right+1.5*h)]
    if min(tile.shape) < 16 or width < 5*h or height < 3*h:
        return
    edges = _merge([(a+y, b+x, c+x) for a, b, c in _runs(tile, int(.42*width))
                    if c-b >= .46*width], .22*h)
    vertical = _runs(tile.T, max(9, int(h)))
    for n, (ceiling, start, end) in enumerate(edges[:-2]):
        if ceiling < top+.4*height or end-start < .50*width:
            continue
        for divider, stub, far in edges[n+1:]:
            if divider-ceiling > 4.8*h:
                break
            if not (.48*h < divider-ceiling and .48*h < start-stub < .48*width
                    and abs(far-end) < .06*width):
                continue
            floors = [a for a, l, r in edges if a > divider+.46*h
                      and abs(l-stub) < .6*h and abs(r-end) < .06*width]
            if not floors or bottom-max(floors) > 2.2*h:
                continue
            # The column boundaries must extend from the header through data.
            divs = _merge([(a+x, l+y, r+y) for a, l, r in vertical
                           if start+.45*h < a+x < end-.45*h and l+y < ceiling+.55*h
                           and r+y >= divider+.42*h], .28*h)
            xs = [start]+[a for a, _, _ in divs]+[end]
            if len(xs) < 3:
                continue
            pitch = (end-start)/(len(xs)-1)
            if pitch < 1.05*h or any(abs(b-a-pitch) > .25*pitch for a,b in zip(xs,xs[1:])):
                continue
            if len(xs) == 3 and not all(any(abs(a+x-edge) < .4*h and l+y <= ceiling+.5*h
                                              and r+y >= divider+.45*h for a,l,r in vertical)
                                        for edge in (start, end)):
                continue
            yield (ceiling, divider, max(floors), stub, start, pitch, len(xs)-1)


def _select(points, grid, h):
    ceiling, divider, floor, stub, start, pitch, count = grid
    headers, values, rows = set(), set(), []
    selected = set()
    for i, (x, y, w, text) in points.items():
        if not ceiling < y < floor or x < stub or x >= start+pitch*count:
            continue
        if x < start:
            # The last scale tick is beside the header, just above the row labels.
            if y > divider and any(c.isalpha() for c in text) and w <= start-stub+.9*h:
                rows.append(y)
                selected.add(i)
            continue
        col = int((x-start) // pitch)
        if abs(x-start-(col+.5)*pitch) > .39*pitch or w > 1.32*pitch:
            continue
        if y < divider:
            headers.add(col)
        elif _numeric(text):
            values.add(col)
        selected.add(i)
    if not rows or len(headers & values) < max(2, .58*count):
        return set()
    if count == 2 and len(selected) < 5:
        return set()
    return selected


def _highlighted_ids(frame, grid, ids, points, selected, table_ids, h):
    """Only a highlighted outer column aligned with adjacent table text is eligible."""
    ceiling, divider, floor, stub, start, pitch, count = grid
    x, y, r, b = frame
    if (count < 4 or abs(r-(start+count*pitch)) > .4*pitch or abs(x-(r-pitch)) > .35*pitch
            or y > ceiling+.5*h or b < floor-.6*h):
        return set()
    anchors = selected & table_ids
    if len(anchors) < 4:
        return set()
    possible = {i for i in ids if i in selected and x <= points[i][0] <= r}
    head = any(points[i][1] < divider for i in possible)
    value = any(points[i][1] > divider and _numeric(points[i][3])
                and sum(abs(points[j][1]-points[i][1]) < .48*h for j in anchors) >= 2 for i in possible)
    if head and value:
        # An ink detector may also include its immediate neighbour. Accept it
        # only when both the neighbouring heading and value share these rows.
        adjacent = {i for i in ids if i in selected and x-pitch < points[i][0] < x}
        aligned = {i for i in adjacent if any(abs(points[i][1]-points[j][1]) < .42*h for j in possible)}
        if any(points[i][1] < divider for i in aligned) and any(
                points[i][1] > divider and _numeric(points[i][3]) for i in aligned):
            possible |= aligned
        return possible
    return set()


def _dense_header(chart, tables, points, h):
    """A chart proposal occupied almost entirely by an existing dense table."""
    if len(chart["line_ids"]) > 3:
        return set()
    x, y, r, b = chart["bbox"]
    for table in tables:
        if table.get("basis") != "chart_grid" or len(table["line_ids"]) < 18:
            continue
        left, top, right, bottom = table["bbox"]
        if max(abs(x-left), abs(y-top), abs(r-right), abs(b-bottom)) > h:
            continue
        peers = [points[i] for i in table["line_ids"]]
        if sum(_numeric(t) > 0 for _, _, _, t in peers) < len(peers)*.5:
            continue
        return {i for i in chart["line_ids"] for cx, cy, w, text in [points[i]]
                if left < cx < right and top-.15*h <= cy < top+2.5*h
                and w < .4*(right-left) and any(c.isalpha() for c in text)
                and sum(abs(cy-py) <= h for _, py, _, _ in peers) >= 2}
    return set()


def recheck(page, image):
    """Take the latest body-table output and consult only pixels and OCR geometry."""
    if (image.ndim != 3 or image.shape != (page["height"], page["width"], 3)
            or page.get("dewarped") or page.get("rotation")):
        raise ValueError("Expected the same upright BGR image in the OCR coordinate frame")
    lines, regions = page["lines"], page["regions"]
    _check(regions, len(lines))
    if not lines:
        return dict(page)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    points = {i: ((x+r)/2, (y+b)/2, r-x, l["text"]) for i,l in enumerate(lines)
              for x,y,r,b in [l["bbox"]]}
    table_regions = [r for r in regions if r["kind"] == "table"]
    tables = {i for v in table_regions for i in v["line_ids"]}
    stamps = []
    for v in regions:
        if v["kind"] == "stamp" and v.get("basis") == "ink" and v["line_ids"]:
            frame = _highlight(image, v["bbox"])
            if frame:
                stamps.append((frame, v["line_ids"]))
    h = max(5., median(l["bbox"][3]-l["bbox"][1] for l in lines))
    moved, new = set(), []
    for chart in regions:
        if chart["kind"] != "chart":
            continue
        owned = set(chart["line_ids"])
        keep = _dense_header(chart, table_regions, points, h)
        for grid in _proposals(gray, chart["bbox"], h):
            selected = _select(points, grid, h)
            if not selected:
                continue
            keep.update(selected & owned)
            for frame, ids in stamps:
                keep.update(_highlighted_ids(frame, grid, ids, points, selected, tables, h))
            break
        keep -= moved
        if keep:
            moved.update(keep)
            x, y, r, b = zip(*(lines[i]["bbox"] for i in keep))
            new.append(dict(kind="table", basis="verified_chart_cells", line_ids=sorted(keep),
                            bbox=[min(x), min(y), max(r), max(b)]))
    result = []
    for region in regions:
        if moved.isdisjoint(region["line_ids"]):
            result.append(region)
        else:
            remain = [i for i in region["line_ids"] if i not in moved]
            if remain:
                result.append(dict(region, line_ids=remain))
    result.extend(new)
    _check(result, len(lines))
    return dict(page, regions=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("json_file", type=Path)
    args = parser.parse_args()
    data = json.loads(args.json_file.read_text())
    page, = data["pages"]
    image = cv2.imread(str(args.image))
    gray = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if image is None or gray is None:
        parser.error("Unreadable image")
    latest = split_body(split_sparse(page, gray), gray)
    print(json.dumps(dict(data, pages=[recheck(latest, image)]), ensure_ascii=False))


if __name__ == "__main__":
    main()
