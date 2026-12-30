"""Measure table permutations separately on real, simulated and development inputs."""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import json

import cv2

from eval.bench_chart_confirmation import pairs, grid_locations
from eval.bench_detached_tables import base, grid, prior, compare, ordered_score
from eval.prepare_cross_block import (ROOT, REPORT, INPUTS, PLAN, AUDIT, RULE,
                                      prev, sha, read, validate)
from eval.generate_cross_block import MANIFEST, SYNTH

RUNS = ("baseline", "plain_refined")
MODES = ("baseline", "latest", "ordered")
EXTRA = ("split_latest", "split_ordered")


def synthetic():
    rows = read(MANIFEST)
    for row in rows:
        if sha((SYNTH / (row["key"]+".img")).read_bytes()) != row["sha"]:
            raise ValueError("Unexpected synthetic page")
    return rows, {r["key"]: r["reference"] for r in rows}


def split(page):
    """Stress only. Simulate vertical slices in each predicted table at its horizontal midpoint.

    No gold zones, text, or OCR lines are used to determine order beyond box coordinates.
    Keep all non-table slots fixed and represent the resulting runs as separate blocks.
    """
    native = [i for b in page["blocks"] for i in b["line_ids"]]
    owner = {i: ("block", n) for n, b in enumerate(page["blocks"]) for i in b["line_ids"]}
    slots = {i: pos for pos, i in enumerate(native)}
    for n, r in enumerate(page["regions"]):
        if r["kind"] != "table" or len(r["line_ids"]) < 6:
            continue
        ids = sorted(r["line_ids"], key=slots.get)
        boxes = {i: page["lines"][i]["bbox"] for i in ids}
        center = min(b[0] for b in boxes.values()) + max(b[2] for b in boxes.values())
        for i, b in boxes.items():
            owner[i] = ("table", n, b[0]+b[2] >= center)
        for pos, i in zip(map(slots.get, ids), sorted(ids, key=owner.get), strict=True):
            native[pos] = i
    blocks, last = [], None
    for i in native:
        if owner[i] != last:
            blocks.append(dict(line_ids=[]))
            last = owner[i]
        blocks[-1]["line_ids"].append(i)
    return dict(page, blocks=blocks)


def views(page, gray):
    from tools.thai_table_order import table_order
    from tools.thai_cross_block_order import cross_block_order

    original = deepcopy(page)
    before, after = table_order(page, gray), cross_block_order(page, gray)
    if page != original:
        raise ValueError("Mutated page")
    old, new = before["line_order"], after["line_order"]
    owner = {i: n for n, b in enumerate(page["blocks"]) for i in b["line_ids"]}
    regions = {i: n for n, region in enumerate(page["regions"]) for i in region["line_ids"]}
    eligible = {n for n, r in enumerate(page["regions"]) if r["kind"] == "table"
                and len({owner[i] for i in r["line_ids"]}) >= 2}
    if sorted(new) != list(range(len(page["lines"]))):
        raise ValueError("Lost or repeated ID")
    moved = [(a, b) for a, b in zip(old, new, strict=True) if a != b]
    if any(regions[a] != regions[b] or regions[a] not in eligible for a, b in moved):
        raise ValueError("Unexpected slot change")
    return before, after, dict(eligible=len(eligible), accepted=len(after["tables"])-len(before["tables"]),
                               changed=len({regions[a] for a, _ in moved}), slots=len(moved))


def page_score(row, ref, original, raw, path):
    from tools.thai_detached_tables import detached_tables, latest_page

    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    base.verify(original, raw)
    page = detached_tables(latest_page(raw, cv2.imread(str(path)), gray), gray)
    base.verify(original, page)
    latest, ordered, delta = views(page, gray)
    split_latest, split_ordered, diagnostic = views(split(page), gray)
    native = [i for b in original["blocks"] for i in b["line_ids"]]
    orders = dict(baseline=native, latest=latest["line_order"], ordered=ordered["line_order"],
                  split_latest=split_latest["line_order"], split_ordered=split_ordered["line_order"])
    owners = {i: j for j, b in enumerate(page["blocks"]) for i in b["line_ids"]}
    grids = []
    for loc in grid_locations(row, page):
        counts = {m: pairs(ids, loc) for m, ids in orders.items()}
        if len({v[0] for v in counts.values()}) != 1:
            raise ValueError("Changed cell coverage")
        grids.append(dict(lines=len(loc), blocks=len({owners[i] for i in loc}), pairs=counts["baseline"][0],
                          inversions={m: v[1] for m, v in counts.items()}))
    result = dict(key=row["key"], document=row["document"], category=row["group"], omission=None,
                  grids=grids, orders=orders, delta=delta, split_delta=diagnostic,
                  baseline=base.evaluate(row, original, ref["full"], ref["parts"]))
    fixed = base.evaluate(row, page, ref["full"], ref["parts"])
    for mode in (*MODES[1:], *EXTRA):
        result[mode] = ordered_score(page, ref, fixed, dict(line_order=orders[mode]))
    return result


def summarize(scores):
    grids = [g for s in scores for g in s["grids"]]
    multi = [g for g in grids if g["blocks"] > 1]

    def order(subset):
        return dict(count=len(subset), lines=sum(g["lines"] for g in subset), pairs=sum(g["pairs"] for g in subset),
                    inversions={m: sum(g["inversions"][m] for g in subset) for m in (*MODES, *EXTRA)},
                    improved=sum(g["inversions"]["ordered"] < g["inversions"]["latest"] for g in subset),
                    regressed=sum(g["inversions"]["ordered"] > g["inversions"]["latest"] for g in subset))

    def delta(field):
        return dict(pages=sum(s[field]["changed"] > 0 for s in scores),
                    **{k: sum(s[field][k] for s in scores) for k in ("eligible", "accepted", "changed", "slots")})

    return dict(pages=len(scores), documents=len({s["document"] for s in scores}),
                grids=order(grids), multi=order(multi), delta=delta("delta"), split_delta=delta("split_delta"),
                scores={m: prior.summarize(scores, m) for m in (*MODES, *EXTRA)},
                paired=compare(scores, "latest", "ordered"), split_paired=compare(scores, *EXTRA))


def write_csv(scores, path):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        kinds = ("table", "body", "chart", "header", "footer")
        writer.writerow(["page", "document", "group", "mode", "full_pct", "routed_pct",
                         *(k+"_pct" for k in kinds), "pairs", "inversions", "lines", "markdown_sha256"])
        for s in scores:
            for mode in (*MODES, *EXTRA):
                d = s[mode]
                roles = d["roles"]
                writer.writerow([s["key"], s["document"], s["category"], mode, d["full"]["accuracy_pct"],
                                 base.summarize(r["routed"] for r in roles.values())["mean_accuracy_pct"],
                                 *(roles[k]["routed"]["accuracy_pct"] for k in kinds),
                                 sum(g["pairs"] for g in s["grids"]),
                                 sum(g["inversions"][mode] for g in s["grids"]),
                                 sum(v["actual"] for v in roles.values()), d["markdown_sha256"]])


def score(rows, refs, root, inputs, tag):
    inputs_by_mode = [grid.load(rows, m, root, plan=inputs) for m in RUNS]
    scores = []
    for row in rows:
        k = row["key"]
        scores.append(page_score(row, refs[k], *(data[k] for data in inputs_by_mode), root/(k+".img")))
    result = dict(overall=summarize(scores), baseline=prior.BASE, reader=grid.READER,
                  detached_sha256=prev.DETACHED_SHA, order_sha256=grid.ORDER_SHA, candidate_sha256=RULE,
                  selection_sha256=sha(inputs.read_bytes()), fixes_enabled=False)
    if inputs == INPUTS:
        result.update(plan_sha256=sha(PLAN.read_bytes()), screening_sha256=sha(AUDIT.read_bytes()))
    prefix = "cross_block_"+tag
    (REPORT / (prefix+"_results.json")).write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n")
    (REPORT / (prefix+"_pages.jsonl")).write_text("".join(json.dumps(s, ensure_ascii=False)+"\n" for s in scores))
    write_csv(scores, REPORT / (prefix+".csv"))
    print(tag, result["overall"]["delta"], result["overall"]["split_delta"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "score"))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    prev_rows, prev_refs = validate()
    if args.synthetic:
        rows, refs = synthetic()
        root, plan, tag = SYNTH, MANIFEST, "synthetic"
    else:
        rows, refs = prev_rows, prev_refs
        root, plan, tag = ROOT, INPUTS, "real"
    if args.mode == "run":
        grid.run(rows, args.workers, root, RUNS, plan=plan)
    else:
        score(rows, refs, root, plan, tag)


if __name__ == "__main__":
    main()
