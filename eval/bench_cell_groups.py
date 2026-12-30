"""Real PDFs only. Evaluate the same three ID streams against two table transcripts."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import json

import cv2

from eval.bench_cross_block import (RUNS, base, compare, grid, grid_locations, ordered_score,
                                   pairs, prior)
from eval.prepare_cell_groups import (AUDIT, INPUTS, PLAN, REPORT, ROOT, RULE, SELECTION, old,
                                      sha, validate)

MODES = ("baseline", "latest", "grouped")


def cell_audit(row, page, orders, extra):
    """Compare membership to human-reviewed PDF bands, including unruled subrows."""
    from tools.thai_cell_groups import NUMBER, PERCENT

    locations = list(grid_locations(row, page))
    address = {i: (j, *pos) for j, loc in enumerate(locations) for i, pos in loc.items()}
    if len(address) != sum(map(len, locations)):
        raise ValueError("Overlapping annotated areas")
    headings = {i for g in row["grids"] for i, line in enumerate(page["lines"])
                if grid.in_box(page, line["bbox"], g["header"])}
    if headings.intersection(address):
        raise ValueError("Overlap with header " + row["key"])
    slots = {m: {i: j for j, i in enumerate(ids)} for m, ids in orders.items()}
    moved = {i for i, p in slots["latest"].items() if p != slots["grouped"][i]}
    if moved & headings or any(slots["grouped"][i] != slots["baseline"][i] for i in headings):
        raise ValueError("Heading moved " + row["key"])
    if not moved <= address.keys():
        raise ValueError("Unreviewed move " + row["key"])
    truth = defaultdict(list)
    for i in orders["latest"]:
        if i in address:
            truth[address[i]].append(i)
    multi = [v for v in truth.values() if len(v) > 1]
    sequences = [c["line_ids"] for t in extra for c in t["cells"] if len(c["line_ids"]) > 1]
    exact = [v for v in sequences if v in multi]
    text = lambda i: page["lines"][i]["text"].strip()
    paired = [v for v in multi if len(v) == 2 and NUMBER.fullmatch(text(v[0]))
              and PERCENT.fullmatch(text(v[1]))]

    def contiguous(v, m):
        return all(slots[m][b] == slots[m][a]+1 for a, b in zip(v, v[1:]))

    grids = []
    for loc in locations:
        counts = {m: pairs(ids, loc) for m, ids in orders.items()}
        grids.append(dict(lines=len(loc), pairs=counts["latest"][0],
                          inversions={m: n for m, (_, n) in counts.items()}))
    return dict(headers=sorted(headings), slots=len(moved), moved=sorted(moved),
                grids=grids, tables=extra, multi=len(multi), proposed=len(sequences),
                exact=len(exact), mismatches=[v for v in sequences if v not in multi],
                numeric=len(paired), numeric_grouped=sum(v in exact for v in paired),
                contiguous={m: sum(contiguous(v, m) for v in multi) for m in MODES},
                numeric_contiguous={m: sum(contiguous(v, m) for v in paired) for m in MODES})


def views(row, original, raw, path):
    from tools.thai_cell_groups import cell_group_order
    from tools.thai_header_rows import header_row_order
    from tools.thai_detached_tables import detached_tables, latest_page

    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    base.verify(original, raw)
    page = detached_tables(latest_page(raw, cv2.imread(str(path)), gray), gray)
    base.verify(original, page)
    snapshot = deepcopy(page)
    before = header_row_order(page, gray)
    after = cell_group_order(page, gray)
    native = [i for b in original["blocks"] for i in b["line_ids"]]
    orders = dict(baseline=native, latest=before["line_order"], grouped=after["line_order"])
    if page != snapshot or any(sorted(v) != list(range(len(page["lines"]))) for v in orders.values()):
        raise ValueError("Page or line ID partition changed")
    n = len(before["tables"])
    if before["tables"] != after["tables"][:n]:
        raise ValueError("Prior table metadata changed")
    extra = after["tables"][n:]
    allowed = {}
    slots = {i: j for j, i in enumerate(orders["latest"])}
    for t in extra:
        region = page["regions"][t["region_id"]]
        ids = [i for c in t["cells"] for i in c["line_ids"]]
        if region["kind"] != "table" or sorted(ids + t["fixed_ids"]) != sorted(region["line_ids"]):
            raise ValueError("Changed region membership")
        for c in t["cells"]:
            if sorted(c["line_ids"], key=slots.get) != c["line_ids"]:
                raise ValueError("Changed within-cell order")
        allowed.update({i: t["region_id"] for i in ids})
    for a, b in zip(orders["latest"], orders["grouped"], strict=True):
        if a != b and (a not in allowed or allowed[a] != allowed.get(b)):
            raise ValueError("Disallowed slot movement")
    return page, orders, cell_audit(row, page, orders, extra)


def page_score(row, ref, original, raw):
    page, orders, audit = views(row, original, raw, ROOT/(row["key"]+".img"))
    result = dict(key=row["key"], document=row["document"], category=row["group"],
                  omission=None, orders=orders, audit=audit)
    for key, parts in (("pdf", ref["parts"]), ("cells", dict(ref["parts"], table=row["cell_table"]))):
        scores = dict(baseline=base.evaluate(row, original, ref["full"], parts))
        fixed = base.evaluate(row, page, ref["full"], parts)
        for mode in MODES[1:]:
            scores[mode] = ordered_score(page, dict(parts=parts), fixed, dict(line_order=orders[mode]))
        if len({s["markdown_sha256"] for s in scores.values()}) != 1:
            raise ValueError("Changed Markdown")
        result[key] = scores
    return result


def summary(pages):
    audits = [p["audit"] for p in pages]
    grids = [g for a in audits for g in a["grids"]]
    stats = dict(pages=len(pages), documents=len({s["document"] for s in pages}),
                 grids=len(grids), headers=sum(len(a["headers"]) for a in audits),
                 data_lines=sum(g["lines"] for g in grids), pairs=sum(g["pairs"] for g in grids),
                 pages_changed=sum(bool(a["slots"]) for a in audits),
                 grids_improved=sum(g["inversions"]["latest"] > g["inversions"]["grouped"] for g in grids),
                 grids_worse=sum(g["inversions"]["latest"] < g["inversions"]["grouped"] for g in grids))
    for k in ("slots", "proposed", "multi", "exact", "numeric", "numeric_grouped"):
        stats[k] = sum(a[k] for a in audits)
    for k in ("inversions", "contiguous", "numeric_contiguous"):
        part = grids if k == "inversions" else audits
        stats[k] = {m: sum(a[k][m] for a in part) for m in MODES}
    return stats


def write_csv(pages):
    roles = ("table", "body", "chart", "header", "footer")
    with (REPORT/"cell_groups.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["page", "document", "mode", "full_pct", "regions_cell_pct", "regions_pdf_pct",
                    "table_pdf_pct", "table_cell_pct", *(r+"_pct" for r in roles[1:]), "pairs", "inversions",
                    "multi_contiguous", "numeric_contiguous", "lines", "markdown_sha256"])
        for s in pages:
            a = s["audit"]
            for m in MODES:
                c, p = s["cells"][m], s["pdf"][m]
                w.writerow([s["key"], s["document"], m, c["full"]["accuracy_pct"],
                            *(base.summarize(v["routed"] for v in d["roles"].values())["mean_accuracy_pct"]
                              for d in (c, p)), p["roles"]["table"]["routed"]["accuracy_pct"],
                            *(c["roles"][r]["routed"]["accuracy_pct"] for r in roles),
                            sum(g["pairs"] for g in a["grids"]), sum(g["inversions"][m] for g in a["grids"]),
                            a["contiguous"][m], a["numeric_contiguous"][m],
                            len(s["orders"][m]), c["markdown_sha256"]])


def score(rows, refs):
    data = [grid.load(rows, mode, ROOT, plan=INPUTS) for mode in RUNS]
    pages = [page_score(r, refs[r["key"]], *(d[r["key"]] for d in data)) for r in rows]
    report = dict(overall=summary(pages), baseline=prior.BASE, reader=grid.READER,
                  prior_sha256=old.RULE, candidate_sha256=RULE, inputs_sha256=SELECTION,
                  plan_sha256=sha(PLAN.read_bytes()), screening_sha256=sha(AUDIT.read_bytes()),
                  fixes_enabled=False)
    for key in ("pdf", "cells"):
        records = [dict(document=s["document"], category=s["category"], omission=None, **s[key]) for s in pages]
        report[key] = dict(scores={m: prior.summarize(records, m) for m in MODES},
                           paired=compare(records, "latest", "grouped"))
    (REPORT/"cell_groups_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    (REPORT/"cell_groups_pages.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False)+"\n" for p in pages))
    write_csv(pages)
    print(report["overall"])


def replay():
    rows, _ = old.validate()
    data = [grid.load(rows, mode, old.ROOT, plan=old.INPUTS) for mode in RUNS]
    pages = []
    for r in rows:
        k = r["key"]
        _, _, audit = views(r, *(d[k] for d in data), old.ROOT/(k+".img"))
        pages.append(dict(key=k, document=r["document"], audit=audit))
    (REPORT/"cell_groups_development.json").write_text(json.dumps(dict(overall=summary(pages), pages=pages))+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "score", "replay"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    rows, refs = validate()
    if args.mode == "run":
        grid.run(rows, args.workers, ROOT, RUNS, plan=INPUTS)
    elif args.mode == "score":
        score(rows, refs)
    else:
        replay()


if __name__ == "__main__":
    main()
