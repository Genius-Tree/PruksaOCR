"""Group OCR IDs by ruled data cell before ordering rows. Keep the input untouched."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import median

import cv2

from tools.thai_body_tables import _runs
from tools.thai_header_rows import header_row_order
from tools.thai_sparse_tables import _merge

NUMBER = re.compile(r"[-−+]?\d[\d,.]*%?")
PERCENT = re.compile(r"[（(]\s*[-−+]?\d[\d,.]*\s*%?\s*[)）]")


def _row(lines, ids, boxes, xs, top, bottom, h):
    """Require a clear data band. Preserve the input order of stacked fragments."""
    groups = defaultdict(list)
    for i in ids:
        l, t, r, b = boxes[i]
        x, y = (l + r) / 2, (t + b) / 2
        if not top <= y < bottom:
            continue
        c = bisect_right(xs, x) - 1
        if (not 0 <= c < len(xs) - 1 or min(y - top, bottom - y) < .17*h
                or l < xs[c] - .31*h or r > xs[c+1] + .31*h
                or t < top - .31*h or b > bottom + .31*h):
            return
        groups[c].append(i)
    if len(groups) < 3:
        return
    numeric = paired = 0
    wrapped = False
    for c, members in groups.items():
        texts = [lines[i]["text"].strip() for i in members]
        number = NUMBER.fullmatch(texts[0])
        if number and c > 0:
            numeric += 1
        if len(members) == 1:
            continue
        if len(members) > 3:
            return
        for a, b in zip(members, members[1:]):
            l, t, r, v = boxes[a]
            x, y, u, w = boxes[b]
            # Refuse side-by-side fragments, overlapping detections and reversed stacks.
            if min(r, u) <= max(l, x) or y < v - .33*h or y - v > 1.45*h:
                return
        if len(members) == 2 and number and PERCENT.fullmatch(texts[1]):
            paired += 1
        elif (c in (0, len(xs)-2) and all(any(ch.isalpha() for ch in s) for s in texts)):
            wrapped |= c == 0
        else:
            return
    # A stack of numeric column headings is not a data row.
    if numeric < 2 or not (paired or wrapped):
        return
    if not paired and all(re.fullmatch(r"(?:19|20|25|๒๕)\d\d", lines[v[0]]["text"].strip())
                          for c, v in groups.items() if c):
        return
    return dict(sorted(groups.items()))


def _rows(lines, ids, gray):
    boxes = {i: lines[i]["bbox"] for i in ids}
    h = max(5., median(b-t for _, t, _, b in boxes.values()))
    left, top, right, bottom = zip(*boxes.values())
    l, t, r, b = min(left), min(top), max(right), max(bottom)
    if r-l < 4*h or b-t < 3*h:
        return
    x, y = max(0, int(l-4*h)), max(0, int(t-2*h))
    crop = gray[y:int(b+2*h), x:int(r+4*h)]
    rules = _merge([(z+y, a+x, u+x) for z, a, u in _runs(crop, int(.72*(r-l)))
                    if a+x <= l+.38*h and u+x >= r-.38*h and t-1.8*h <= z+y <= b+1.8*h], .22*h)
    if len(rules) < 4:
        return
    vertical = _runs(crop.T, max(12, int(.85*h)))
    partial = _runs(crop, max(24, int(.19*(r-l))))
    bands = []
    for (a, l1, r1), (u, l2, r2) in zip(rules, rules[1:]):
        bands.append(None)
        if not .82*h <= u-a <= 5.5*h or max(abs(l2-l1), abs(r2-r1)) > .33*h:
            continue
        # Matching full-width rules also bound open-sided tables. Internal
        # rulings must span the band and agree with those in a neighboring band.
        marks = _merge([(z+x, p+y, q+y) for z, p, q in vertical
                        if l1+.4*h < z+x < r1-.4*h and p+y <= a+.29*h and q+y >= u-.29*h], .23*h)
        xs = [l1, *(z for z, _, _ in marks), r1]
        if len(xs) >= 4 and min(k-j for j, k in zip(xs, xs[1:])) >= .72*h:
            bands[-1] = xs
    for j, xs in enumerate(bands):
        # First tier and any tiers above the first verified data band stay frozen.
        if not j or not xs:
            continue
        a, u = rules[j][0], rules[j+1][0]
        if u-a < 1.5*h or not any((t+b)/2 < a for _, t, _, b in boxes.values()):
            continue
        if not any(other and len(other) == len(xs) and
                   all(abs(c-d) <= .25*h for c, d in zip(xs, other))
                   for other in bands[j-1:j] + bands[j+1:j+2]):
            continue
        # A horizontal segment inside this band can indicate a merged cell.
        if any(a+.24*h < z+y < u-.24*h and p+x < xs[-1] and q+x > xs[0]
               for z, p, q in partial):
            continue
        if any(xs[0]+.4*h < z+x < xs[-1]-.4*h
               and min(q+y, u)-max(p+y, a) > .47*(u-a)
               and min(abs(z+x-edge) for edge in xs) > .23*h for z, p, q in vertical):
            continue
        groups = _row(lines, ids, boxes, xs, a, u, h)
        if groups:
            yield j, groups


def cell_group_order(page, gray):
    """Only reuse slots belonging to validated rows of the same table."""
    view = header_row_order(page, gray)
    order = view["line_order"]
    slots = {i: j for j, i in enumerate(order)}
    handled = {t["region_id"] for t in view["tables"]}
    for n, region in enumerate(page["regions"]):
        if region["kind"] != "table" or n in handled or len(region["line_ids"]) < 8:
            continue
        ids = sorted(region["line_ids"], key=slots.get)
        rows = list(_rows(page["lines"], ids, gray))
        if not rows:
            continue
        cells = [dict(row=j-rows[0][0], column=c, line_ids=members)
                 for j, groups in rows for c, members in groups.items()]
        sequence = [i for cell in cells for i in cell["line_ids"]]
        moved = set(sequence)
        if len(moved) != len(sequence):
            raise ValueError("Overlapping data bands")
        for pos, i in zip(sorted(slots[i] for i in sequence), sequence, strict=True):
            order[pos] = i
        # Some frozen slots may belong to ordinary data rows, not headings.
        view["tables"].append(dict(region_id=n, fixed_ids=[i for i in ids if i not in moved], cells=cells))
    return view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("json_file", type=Path, help="Single page from tools.thai_detached_tables")
    args = parser.parse_args()
    page, = json.loads(args.json_file.read_text())["pages"]
    gray = cv2.imread(str(args.image), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        parser.error("Unreadable image")
    print(json.dumps(cell_group_order(page, gray)))


if __name__ == "__main__":
    main()
