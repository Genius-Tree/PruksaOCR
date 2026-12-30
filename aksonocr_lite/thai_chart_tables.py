"""Locate data grids inside charts without modifying or re-reading their text."""
from __future__ import annotations

from statistics import median

import cv2
import numpy as np


def rulings(gray, box):
    """Keep long horizontal and vertical transitions, including white rules on colour."""
    x, y, right, bottom = (max(0, int(v)) for v in box)
    tile = gray[y:bottom, x:right]
    if min(tile.shape) < 12:
        return [], []

    def segments(image):
        edges = (cv2.absdiff(image[1:], image[:-1]) >= 9).astype(np.uint8)
        length = max(12, image.shape[1] // 12)
        joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((1, 4), np.uint8))
        runs = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
        # Keep exact scanlines. Adjacent bar edges can otherwise join into a solid box.
        starts = np.nonzero(cv2.subtract(runs, np.pad(runs[:, :-1], ((0, 0), (1, 0)))))
        ends = np.nonzero(cv2.subtract(runs, np.pad(runs[:, 1:], ((0, 0), (0, 1)))))
        return [(int(i), int(a), int(b)) for i, a, b in zip(*starts, ends[1])]

    return ([(i+y, a+x, b+x) for i, a, b in segments(tile)],
            [(i+x, a+y, b+y) for i, a, b in segments(tile.T)])


def _cx(box):
    return (box[0]+box[2])/2


def _cy(box):
    return (box[1]+box[3])/2


def _aligned(a, b, h):
    # Cells may be centred, left aligned, or right aligned.
    return (abs(_cx(a)-_cx(b)) < .85*h
            or min(abs(a[0]-b[0]), abs(a[2]-b[2])) < .5*h)


def _bands(ids, boxes, h):
    rows = []
    for i in sorted(ids, key=lambda i: _cy(boxes[i])):
        y = _cy(boxes[i])
        if not rows or y-rows[-1][0] > .52*h:
            rows.append((y, []))
        rows[-1][1].append(i)
    return [(y, sorted(row, key=lambda i: _cx(boxes[i]))) for y, row in rows if len(row) >= 3]


def _matching(row, other, boxes, h):
    matches = []
    last = -1
    for i in row:
        valid = [(abs(_cx(boxes[j])-_cx(boxes[i])), idx, j)
                 for idx, j in enumerate(other) if idx > last and _aligned(boxes[i], boxes[j], h)]
        if valid:
            _, last, j = min(valid)
            matches.append((i, j))
    return matches


def _support(rules, start, end, low, high, h):
    marks = []
    for loc, a, b in rules:
        if (low <= loc <= high and min(b, end)-max(a, start) >= .68*(end-start)
                and (not marks or loc-marks[-1] > .45*h)):
            marks.append(loc)
    return len(marks)


def _grid(lines, ids, rules):
    """Require repeated columns and close rows, then validate rules or dense numeric cells."""
    if len(ids) < 8:
        return set()
    boxes = {i: lines[i].bbox for i in ids}
    h = max(1., median(b[3]-b[1] for b in boxes.values()))
    cells = [i for i, (x, y, r, b) in boxes.items() if .5*h <= b-y <= 1.8*h and r-x > .18*h]
    rows = _bands(cells, boxes, h)
    chosen = set()
    for n, (y, row) in enumerate(rows):
        if all(i in chosen for i in row):
            continue
        linked = []
        for v, other in rows[n+1:]:
            if v-y > 2.65*h:
                break
            pairs = _matching(row, other, boxes, h)
            if len(pairs) >= 3:
                linked.append((v, pairs))
        if not linked:
            continue
        v, pairs = max(linked, key=lambda entry: len(entry[1]))
        columns = {i: [i, j] for i, j in pairs}
        row_count = 2
        # Grow the run in both directions, allowing a multiline header and missed cells.
        top, bottom = y, v
        for seq in (reversed(rows[:n]), rows[n+1:]):
            for z, nearby in seq:
                if top <= z <= bottom:
                    continue
                if min(abs(z-top), abs(z-bottom)) > 2.65*h:
                    break
                aligned = _matching([a for a, _ in pairs], nearby, boxes, h)
                if len(aligned) >= max(3, len(pairs)*.68):
                    for a, b in aligned:
                        columns[a].append(b)
                    row_count += 1
                    top, bottom = min(top, z), max(bottom, z)
        if row_count < 3 or bottom-top < 1.65*h:
            continue
        # Two aligned labels near a pie slice do not make a column in a long table.
        stable = [v for v in columns.values() if len(v) >= .6*row_count]
        if len(stable) < 3:
            continue
        linked_ids = [i for column in stable for i in column]
        left = min(boxes[i][0] for i in linked_ids)
        right = max(boxes[i][2] for i in linked_ids)
        if right-left < 5*h:
            continue
        horizontal, vertical = rules
        nh = _support(horizontal, left, right, top-h, bottom+h, h)
        nv = _support(vertical, top, bottom, left, right, h)
        digits = sum(any(c.isdigit() for c in lines[i].text) for i in linked_ids)
        labels = sum(any(c.isalpha() for c in lines[i].text) for i in linked_ids)
        if digits < 3 or not ((nh >= 2 and nv >= 1) or
                              (labels >= 2 and len(linked_ids) >= 12 and digits >= .45*len(linked_ids)
                               and len(linked_ids) >= 1.3*(bottom-top)/h)):
            continue
        chosen.update(i for i in ids if left-.4*h <= _cx(boxes[i]) <= right+.4*h
                      and top-.52*h <= _cy(boxes[i]) <= bottom+.52*h)
    return chosen


def _under_plot(lines, ids, rules, box):
    """Look for a ruled data table sharing the plot's horizontal axis.

    A header may wrap onto many baselines. Use cell borders and a populated
    final row rather than assuming equal text spacing or matching words.
    """
    horizontal, vertical = rules
    if not horizontal or not vertical or len(ids) < 8:
        return set()
    left, top, right, bottom = box
    height, width = bottom-top, right-left
    if min(height, width) <= 0:
        return set()
    h = max(1., median(lines[i].bbox[3]-lines[i].bbox[1] for i in ids))
    # Consider only long edges near the bottom, deduplicating thick lines.
    boundaries = []
    for y, start, end in horizontal:
        if y < top+.45*height or end-start < .5*width:
            continue
        if not boundaries or y-boundaries[-1][0] > .5*h:
            boundaries.append((y, start, end))
    if len(boundaries) < 3:
        return set()
    floor, x0, _ = boundaries[-1]
    last = boundaries[-2][0]
    if bottom-floor > 2*h or not .8*h < floor-last < 3*h:
        return set()
    for ceiling, start, end in boundaries[:-2]:
        edges = []
        for x, y0, y1 in vertical:
            if (start-h <= x <= end+h and abs(y0-ceiling) < .6*h and abs(y1-floor) < .6*h
                    and (not edges or x-edges[-1] > .45*h)):
                edges.append(x)
        if len(edges) < 5 or edges[-1]-edges[0] < .5*width:
            continue
        grid = set()
        labels, values = set(), set()
        for i in ids:
            line = lines[i]
            x, y = _cx(line.bbox), _cy(line.bbox)
            if not ceiling < y < floor:
                continue
            if not edges[0] <= x <= edges[-1]:
                # The series name often occupies an extra cell to the left.
                if x0 <= x < edges[0] and any(yy < y and a <= x for yy, a, _ in boundaries
                                               if yy > ceiling):
                    grid.add(i)
                continue
            grid.add(i)
            col = next(n for n, edge in enumerate(edges) if edge >= x)
            if y > last and any(c.isdigit() for c in line.text):
                values.add(col)
            if y < last:
                labels.add(col)
        if len(values & labels) >= max(4, .65*(len(edges)-1)):
            return grid
    return set()


def split(page, regions, hints):
    """Repartition only chart-owned IDs. Leave the chart extent as context for a child grid."""
    by_box = {tuple(h['bbox']): h['rules'] for h in hints if 'rules' in h}
    output = []
    for region in regions:
        if region['kind'] != 'chart':
            output.append(region)
            continue
        ids = region['line_ids']
        rules = by_box.get(tuple(region['bbox']), ([], []))
        selected = _under_plot(page.lines, ids, rules, region['bbox'])
        basis = 'ruled_chart_grid' if selected else 'chart_grid'
        if not selected:
            selected = _grid(page.lines, ids, rules)
        if not selected:
            output.append(region)
            continue
        remaining = [i for i in ids if i not in selected]
        if remaining:
            output.append(dict(region, line_ids=remaining))
        x, y, r, b = zip(*(page.lines[i].bbox for i in selected))
        output.append(dict(kind='table', basis=basis,
                           bbox=[min(x), min(y), max(r), max(b)],
                           line_ids=[i for i in ids if i in selected]))
    return output
