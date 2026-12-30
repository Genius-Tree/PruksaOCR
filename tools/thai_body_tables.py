"""Find ruled data tables hidden in body regions, preserving every OCR line."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import json
from pathlib import Path
from statistics import median

import cv2
import numpy as np

from tools.thai_sparse_tables import _check, _merge, split_sparse


def _runs(image, length):
    """Segments of parallel contrast edges. Include light rules on dark cells."""
    edges = (cv2.absdiff(image[1:], image[:-1]) >= 8).astype(np.uint8)
    joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((1, 4), np.uint8))
    mask = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    starts = np.nonzero(cv2.subtract(mask, np.pad(mask[:, :-1], ((0, 0), (1, 0)))))
    ends = np.nonzero(cv2.subtract(mask, np.pad(mask[:, 1:], ((0, 0), (0, 1)))))
    return [(int(i), int(a), int(b)) for i, a, b in zip(*starts, ends[1])]


def _numeric(text):
    digits = sum(c.isdigit() for c in text)
    return digits and digits >= .4 * len(text.strip())


def _grid(page, lines, horizontal, vertical, head, h):
    """The plot baseline covers headers. The next rule extends left over row labels."""
    top, left, right = head
    width = right - left
    across = [(y, a, b) for y, a, b in horizontal if top + .35*h < y <= top + 6*h
              and left - .85*width < a < left - .5*h and abs(b-right) < .08*width]
    if not across:
        return
    divider, stub, _ = min(across)
    columns = _merge([(x, a, b) for x, a, b in vertical
                      if left-.55*h <= x <= right+.4*h and abs(a-top) <= .5*h
                      and b > divider+.46*h], .28*h)
    if len(columns) < 3:
        return
    bottom = median(b for _, _, b in columns)
    xs = [x for x, _, b in columns if abs(b-bottom) < .75*h]
    if len(xs) < 3:
        return
    step = median(b-a for a, b in zip(xs, xs[1:]))
    # A left axis can continue down from the plot into the first divider.
    if .82*step < xs[0]-left < 1.18*step:
        axis = [x for x, a, b in vertical if abs(x-left) < .22*step and a < top and b >= bottom-.5*h]
        if axis:
            xs.insert(0, min(axis, key=lambda x: abs(x-left)))
    if .82*step < right-xs[-1] < 1.18*step:
        xs.append(right)
    if (len(xs) < 4 or step < .95*h or abs(left-xs[0]) > .28*step
            or abs(right-xs[-1]) > .28*step
            or any(abs(b-a-step) > .28*step for a, b in zip(xs, xs[1:]))):
        return
    # A detached grid needs chart evidence: a nearby detected plot, or repeated
    # horizontal scale lines ending at the same right edge above the headings.
    plot = any(r["kind"] == "chart" and 0 <= top-r["bbox"][1] and
               -2*h <= top-r["bbox"][3] <= 4*h and
               min(r["bbox"][2], right)-max(r["bbox"][0], left) >= .6*width
               for r in page["regions"])
    ticks = _merge([(y, a, b) for y, a, b in horizontal
                    if top-18*h < y < top-.55*h and b-a > .6*width
                    and abs(b-right) < .06*width and a > stub-h], .38*h)
    scale = [y for x, y, w, text in lines if stub-h <= x < xs[0] and w < 1.3*step
             and top-18*h < y < top and _numeric(text)]
    # Matching a repeated axis label must never duplicate the label itself.
    axis_labels = {text.strip() for x, y, w, text in lines
                   if xs[0] <= x < xs[-1] and top-2*h < y < top and w < 1.4*step}
    repeated = {text.strip() for x, y, w, text in lines if xs[0] <= x < xs[-1]
                and top < y < divider and text.strip() in axis_labels}
    if not plot and len(ticks) < 2 and not (ticks and max(len(scale), len(repeated)) >= 3):
        return
    rules = _merge([(y, a, b) for y, a, b in horizontal
                    if divider <= y <= bottom+2.5*h and abs(a-stub) < .45*h
                    and abs(b-right) < .06*width], .28*h)
    # Some charts show aligned totals immediately below the ruled cells.
    end = max((y for y, _, _ in rules if bottom < y), default=bottom)
    headers, values, stubs = set(), set(), []
    inside, extension = set(), []
    for i, (x, y, w, text) in enumerate(lines):
        if not (stub <= x < xs[-1] and top < y < end):
            continue
        col = bisect_right(xs, x) - 1
        if y < divider:
            if col >= 0 and w <= 1.45*step:
                headers.add(col)
                inside.add(i)
        elif y > bottom + .18*h:
            extension.append((i, col, x, y, text))
        elif col < 0:
            if w <= 1.25*(xs[0]-stub):
                stubs.append(y)
                inside.add(i)
        elif w <= 1.45*step:
            if _numeric(text):
                values.add(col)
            inside.add(i)
    n = len(xs)-1
    if len(headers) < max(3, .62*n) or len(values & headers) < max(2, .4*n) or not stubs:
        return
    for i, col, x, y, text in extension:
        if col >= 0 or not any(c.isalpha() for c in text) or lines[i][2] > 1.25*(xs[0]-stub):
            continue
        aligned = {j for j, c, u, v, t in extension if c >= 0 and abs(y-v) < .35*h
                   and abs(u-(xs[c]+xs[c+1])/2) < .25*step and _numeric(t)}
        if len(aligned) >= max(3, .55*n):
            inside.update(aligned | {i})
    return inside, (stub, top, right, bottom)


def grids(page, gray):
    lines = [((x+u)/2, (y+v)/2, u-x, l["text"]) for l in page["lines"] for x, y, u, v in [l["bbox"]]]
    if len(lines) < 6 or min(gray.shape) < 20:
        return
    h = max(5., median(l["bbox"][3]-l["bbox"][1] for l in page["lines"]))
    horizontal = _runs(gray, max(25, gray.shape[1]//5))
    vertical = _runs(gray.T, max(10, int(1.15*h)))
    used = set()
    for head in horizontal:
        found = _grid(page, lines, horizontal, vertical, head, h)
        if found and not used.intersection(found[0]):
            used.update(found[0])
            yield found


def split_body(page, gray):
    """Run on the previous sparse output. Only body -> table membership may change."""
    if gray.ndim != 2 or gray.shape != (page["height"], page["width"]) or page.get("rotation") or page.get("dewarped"):
        raise ValueError("Supply the upright OCR image in the same coordinate frame")
    _check(page["regions"], len(page["lines"]))
    body = {i for r in page["regions"] if r["kind"] == "body" for i in r["line_ids"]}
    moved, tables = set(), []
    if body:
        for ids, _ in grids(page, gray):
            selected = body & ids
            if selected:
                moved.update(selected)
                x, y, r, b = zip(*(page["lines"][i]["bbox"] for i in selected))
                tables.append(dict(kind="table", basis="body_chart_grid", bbox=[min(x), min(y), max(r), max(b)],
                                   line_ids=sorted(selected)))
    regions = []
    for r in page["regions"]:
        if moved.isdisjoint(r["line_ids"]):
            regions.append(r)
        else:
            retained = [i for i in r["line_ids"] if i not in moved]
            if retained:
                regions.append(dict(r, line_ids=retained))
    regions.extend(tables)
    _check(regions, len(page["lines"]))
    return dict(page, regions=regions)


def dash_candidates(page, gray):
    """Review coordinates only. Never insert marks into text, blocks, or regions."""
    if gray.ndim != 2 or gray.shape != (page["height"], page["width"]) or page.get("rotation") or page.get("dewarped"):
        raise ValueError("Supply the upright OCR image in the same coordinate frame")
    if not page["lines"]:
        return []
    h = median(l["bbox"][3]-l["bbox"][1] for l in page["lines"])
    ink = (gray < 182).astype(np.uint8)
    labels = cv2.connectedComponentsWithStats(ink)[2]
    boxes = [l["bbox"] for l in page["lines"]]
    numbers = [((a+c)/2, (b+d)/2) for l, (a, b, c, d) in zip(page["lines"], boxes)
               if _numeric(l["text"])]
    candidates = []
    for x, y, w, height, n in labels[1:].tolist():
        if not (max(3, .10*h) <= w <= .62*h and w >= 2.25*height and n >= .65*w*height):
            continue
        cx, cy = x + w/2, y + height/2
        if any(a <= cx <= c and b <= cy <= d for a, b, c, d in boxes):
            continue
        # Reject strokes next to other ink, including signs attached to a value.
        r = max(3, round(.25*h))
        if ink[max(0, y-r):y+height+r, max(0, x-r):x+w+r].sum() != n:
            continue
        # Require a numeric neighbour in the row and an aligned OCR box in the column.
        if not any(abs(v-cy) < .5*h and abs(u-cx) < 22*h for u, v in numbers):
            continue
        if any(abs((a+c)/2-cx) < .6*h and abs((b+d)/2-cy) < 12*h for a, b, c, d in boxes):
            candidates.append([x, y, x+w, y+height])
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("json_file", type=Path, help="Single-page --thai-chart-tables output")
    parser.add_argument("--review", type=Path, help="Save unrecognized dash positions separately")
    args = parser.parse_args()
    data = json.loads(args.json_file.read_text())
    page, = data["pages"]
    gray = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        parser.error("Unreadable image")
    result = split_body(split_sparse(page, gray), gray)
    if args.review:
        with args.review.open("x") as out:
            json.dump(dict(dash_candidates=dash_candidates(result, gray)), out)
    print(json.dumps(dict(data, pages=[result]), ensure_ascii=False))


if __name__ == "__main__":
    main()
