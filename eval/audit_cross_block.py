"""Separate retrospective check using the twelve development grids and prior 36-page run."""
from bisect import bisect_right
from collections import Counter, defaultdict
import json

import cv2

from eval.audit_detached_tables import GRIDS
from eval.bench_detached_tables import load, validate, in_box, base, ROOT, REPORT, apply_rules, prior
from eval.bench_cross_block import views, pairs, ordered_score, synthetic, grid, grid_locations, SYNTH, MANIFEST
from eval import prepare_cross_block as panel


def numeric_checks():
    """Exact string check at source coordinates, preserving commas and decimal marks."""
    report = {}
    for tag, (rows, refs), root, inputs in [
            ("real", panel.validate(), panel.ROOT, panel.INPUTS),
            ("synthetic", synthetic(), SYNTH, MANIFEST)]:
        pages = grid.load(rows, "baseline", root, plan=inputs)
        scores = base.read(REPORT / ("cross_block_"+tag+"_pages.jsonl"))
        counts, details = Counter(), []
        for row, score in zip(rows, scores, strict=True):
            if tag == "real" and row["document"] != "1projecta":
                continue
            k = row["key"]
            page = pages[k]
            if score["key"] != k:
                raise ValueError("Invalid key")
            for j, loc in enumerate(grid_locations(row, page)):
                if tag == "real":
                    data = [s.split()[1:] for s in refs[k]["parts"]["table"].splitlines()[1:]]
                    if len(data) != 3 or any(len(d) != 5 for d in data):
                        raise ValueError("Invalid source rows " + k)
                    offset = 1
                else:
                    data, offset = row["grids"][j]["values"], 0
                cells = defaultdict(list)
                for i, pos in loc.items():
                    cells[pos].append(i)
                item = Counter()
                for r, line in enumerate(data):
                    for c, gold in enumerate(line):
                        ids = cells[r+offset, c]
                        exact = []
                        for order in ("baseline", "latest", "ordered"):
                            value = "".join(page["lines"][i]["text"].strip() for i in score["orders"][order]
                                            if i in ids)
                            exact.append(value == gold)
                        if len(set(exact)) != 1:
                            raise ValueError("Changed within-cell value")
                        item["numeric"] += 1
                        item["exact" if exact[0] else "different" if ids else "missing"] += 1
                counts.update(item)
                details.append(dict(key=k, table=j, counts=dict(item)))
        report[tag] = dict(counts=dict(counts), tables=details)
    (REPORT / "cross_block_numeric.json").write_text(json.dumps(report, indent=2)+"\n")


def main():
    numeric_checks()
    rows, refs = validate()
    pages = load(rows, "plain_refined")
    prior_results = base.read(REPORT / "detached_tables_pages.jsonl")
    findings, scores = [], []
    for row, old in zip(rows, prior_results, strict=True):
        k = row["key"]
        path = str(ROOT / (k + ".img"))
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        _, page, _ = apply_rules(pages[k], gray, cv2.imread(path))
        prev, new, delta = views(page, gray)
        if k != old["key"] or prev["line_order"] != old["view"]["line_order"]:
            raise ValueError("Previous order changed")
        after = ordered_score(page, refs[k], old["detached"], new)
        scores.append(dict(document=row["document"], key=k, omission=None, delta=delta, latest=old["detached"],
                           ordered=after, category="development"))
        for j, target in enumerate(row["targets"]):
            if (k, j) not in GRIDS:
                continue
            xs, ys = GRIDS[k, j]
            loc = {}
            for i, line in enumerate(page["lines"]):
                if in_box(page, line["bbox"], target["boxes"][0]):
                    x, y, r, b = line["bbox"]
                    loc[i] = (bisect_right(ys, (y+b)/2)-1, bisect_right(xs, (x+r)/2))
            total, before = pairs(prev["line_order"], loc)
            _, now = pairs(new["line_order"], loc)
            tables = [t for t in new["tables"] if set(page["regions"][t["region_id"]]["line_ids"]) == set(loc)]
            matches = sum(loc[i] == (c["row"], c["column"])
                          for t in tables for c in t["cells"] for i in c["line_ids"])
            findings.append(dict(key=k, target=j, lines=len(loc), cell_matches=matches,
                                 pairs=total, before=before, after=now))
    if {(r["key"], r["target"]) for r in findings} != set(GRIDS):
        raise ValueError("Missing development tables")
    counts = Counter()
    for r in findings:
        counts.update({k: r[k] for k in ("lines", "cell_matches", "pairs", "before", "after")})
    changed = [s["key"] for s in scores if s["delta"]["changed"]]
    if set(changed) != {s["key"] for s in findings}:
        raise ValueError("Unexpected changes in regression suite")
    report = dict(pages=len(scores), changed=changed, counts=dict(counts), tables=findings,
                  scores={mode: prior.summarize(scores, mode) for mode in ("latest", "ordered")})
    (REPORT / "cross_block_development.json").write_text(json.dumps(report, indent=2)+"\n")
    print(counts)


if __name__ == "__main__":
    main()
