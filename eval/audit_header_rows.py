"""Isolate data order by splitting only annotated rows. Evaluation-only, no changes to page text."""
from collections import Counter
from copy import deepcopy
from itertools import combinations
import json

import cv2

from eval.bench_header_rows import (ROOT, REPORT, INPUTS, RUNS, base, grid, grid_locations, pairs,
                                    ordered_score, prior, compare, validate, views)
from tools.thai_detached_tables import detached_tables, latest_page


def split_data(page, locations):
    """Preserve every original heading and non-data slot before both systems see the input."""
    ids = [i for b in page["blocks"] for i in b["line_ids"]]
    slots = {i: n for n, i in enumerate(ids)}
    owner = {i: ("native", j) for j,b in enumerate(page["blocks"]) for i in b["line_ids"]}
    for j, loc in enumerate(locations):
        xs = {i: sum(page["lines"][i]["bbox"][::2]) for i in loc}
        midpoint = (min(xs.values()) + max(xs.values())) / 2
        for i, x in xs.items():
            owner[i] = ("grid", j, x >= midpoint)
        arranged = sorted(loc, key=lambda i: (owner[i], slots[i]))
        for n, i in zip(sorted(slots[i] for i in loc), arranged, strict=True):
            ids[n] = i
    blocks, last = [], None
    for i in ids:
        if owner[i] != last:
            blocks.append(dict(line_ids=[]))
            last = owner[i]
        blocks[-1]["line_ids"].append(i)
    return dict(page, blocks=blocks)


def audit(row, raw, ref, original_score):
    k = row["key"]
    path = str(ROOT/(k+".img"))
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    page = detached_tables(latest_page(raw, cv2.imread(path), gray), gray)
    locs = list(grid_locations(row, page))
    ids = {i for loc in locs for i in loc}
    header = {i for t in original_score["grids"] for i in t["headers"]}
    native = original_score["orders"]["baseline"]
    frozen = deepcopy(page)
    fragments = split_data(page, locs)
    a, b, delta = views(fragments, gray, header, base.ground_truth(row, page))
    if page != frozen or sorted(a) != sorted(native) or sorted(b) != sorted(native):
        raise ValueError("Changed text or duplicate ID")
    record = dict(key=k, document=row["document"], changes=delta["slots"], headers=len(header),
                  tables=[], orders=dict(before=a,after=b))
    for m, order in (("before",a), ("after",b)):
        if any(x in header and x != y for x,y in zip(native, order, strict=True)):
            raise ValueError("Header moved from its native slot: " + k)
        record[m] = ordered_score(page, ref, original_score["latest"], dict(line_order=order))
    if any(x not in ids and x != y for x,y in zip(a,b,strict=True)):
        raise ValueError("Change outside the data rows " + k)
    for loc in locs:
        orig = [i for i in native if i in loc]
        wrong = [(x,y) for x,y in combinations(orig,2) if loc[x] > loc[y]]
        freq = Counter(loc.values())
        record["tables"].append(dict(pairs=pairs(native,loc)[0], native=len(wrong),
            same_row=sum(loc[x][0] == loc[y][0] for x,y in wrong),
            multiline=sum(max(freq[loc[x]],freq[loc[y]]) > 1 for x,y in wrong),
            before=pairs(a,loc)[1], after=pairs(b,loc)[1]))
    return record


def main():
    rows, refs = validate()
    data = grid.load(rows, RUNS[1], ROOT, plan=INPUTS)
    main_scores = base.read(REPORT/"header_rows_pages.jsonl")
    scores = []
    for r,s in zip(rows,main_scores,strict=True):
        k = r["key"]
        if k != s["key"]:
            raise ValueError(k)
        scores.append(audit(r,data[k],refs[k],s))
    totals = Counter()
    tables = [g for s in scores for g in s["tables"]]
    for g in tables:
        totals.update(g)
    result = dict(diagnostic="Only annotated data rows split. Original heading slots checked against native order.",
                  counts=dict(totals), better=sum(t["after"]<t["before"] for t in tables),
                  worse=sum(t["after"]>t["before"] for t in tables),
                  headers=sum(s["headers"] for s in scores), paired=compare(scores,"before","after"),
                  scores={m:prior.summarize([dict(s,omission=None) for s in scores],m) for m in ("before","after")},
                  pages=[{k:v for k,v in s.items() if k not in ("before","after")} |
                         {m:s[m]["roles"]["table"]["routed"]["accuracy_pct"] for m in ("before","after")}
                         for s in scores])
    (REPORT/"header_rows_data_only.json").write_text(json.dumps(result,ensure_ascii=False)+"\n")
    print(result["counts"],result["paired"]["table"])


if __name__ == "__main__":
    main()
