"""Natural OCR is primary. Keep split-block diagnostics separate, including the development replay."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json

import cv2

from eval.bench_cross_block import (MODES, EXTRA, RUNS, base, compare, grid, grid_locations, ordered_score,
                                    pairs, prior, split, write_csv)
from eval.prepare_header_rows import AUDIT, INPUTS, PLAN, REPORT, ROOT, RULE, SELECTION, old, read, sha, validate


def views(page, gray, headings, truth):
    from tools.thai_cross_block_order import cross_block_order
    from tools.thai_header_rows import header_row_order

    snapshot = deepcopy(page)
    first = cross_block_order(page, gray)
    second = header_row_order(page, gray)
    if page != snapshot:
        raise ValueError("Source page changed")
    a, b = first["line_order"], second["line_order"]
    if sorted(b) != list(range(len(page["lines"]))) or first["tables"] != second["tables"][:len(first["tables"])]:
        raise ValueError("Previous view changed or invalid ID partition")
    blocks = {i: j for j, block in enumerate(page["blocks"]) for i in block["line_ids"]}
    moved = {x for x, y in zip(a, b, strict=True) if x != y}
    allowed, tables = {}, []
    for t in second["tables"][len(first["tables"]):]:
        region = page["regions"][t["region_id"]]
        ids = [i for c in t["cells"] for i in c["line_ids"]]
        if (region["kind"] != "table" or sorted(ids+t["header_ids"]) != sorted(region["line_ids"])
                or len({blocks[i] for i in ids}) < 2):
            raise ValueError("Unverified multi-block table")
        allowed.update({i: t["region_id"] for i in ids})
        tables.append(dict(region=t["region_id"], headers=t["header_ids"], data=ids,
                           changed=len(moved.intersection(ids))))
    if any(x != y and (x not in allowed or allowed[x] != allowed.get(y)) for x, y in zip(a, b, strict=True)):
        raise ValueError("Cross-table movement")
    if moved & headings or any(truth[i] != "table" for i in moved):
        raise ValueError("Annotated header or non-table movement")
    return a, b, dict(tables=tables, slots=len(moved), header_moves=len(moved & headings))


def page_score(row, ref, original, raw, path):
    from tools.thai_detached_tables import detached_tables, latest_page
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    base.verify(original, raw)
    page = detached_tables(latest_page(raw, cv2.imread(str(path)), gray), gray)
    base.verify(original, page)
    truth = base.ground_truth(row, page)
    headers = [{i for i, line in enumerate(page["lines"]) if grid.in_box(page, line["bbox"], g["header"])}
               for g in row["grids"]]
    protected = set().union(*headers)
    latest, ordered, actual = views(page, gray, protected, truth)
    # Reuse the prior split protocol verbatim. This stage does not consume annotations.
    divided = split(page)
    before, after, diagnostic = views(divided, gray, protected, truth)
    native = [i for b in original["blocks"] for i in b["line_ids"]]
    orders = dict(baseline=native, latest=latest, ordered=ordered, split_latest=before, split_ordered=after)
    blocks = {i: j for j, b in enumerate(page["blocks"]) for i in b["line_ids"]}
    grids = []
    for loc, h in zip(grid_locations(row, page), headers, strict=True):
        if not loc or not h or set(loc) & protected:
            raise ValueError("Missing or overlapping truth " + row["key"])
        counts = {m: pairs(seq, loc) for m, seq in orders.items()}
        if len({p for p, _ in counts.values()}) != 1:
            raise ValueError("Inconsistent denominator")
        grids.append(dict(lines=len(loc), headers=sorted(h), blocks=len({blocks[i] for i in loc}),
                          pairs=counts["baseline"][0], inversions={m: n for m, (_, n) in counts.items()}))
    result = dict(key=row["key"], document=row["document"], category=row["group"], omission=None,
                  grids=grids, orders=orders, delta=actual, split_delta=diagnostic,
                  baseline=base.evaluate(row, original, ref["full"], ref["parts"]))
    fixed = base.evaluate(row, page, ref["full"], ref["parts"])
    for m in (*MODES[1:], *EXTRA):
        result[m] = ordered_score(page, ref, fixed, dict(line_order=orders[m]))
    return result


def summary(scores):
    grids = [t for s in scores for t in s["grids"]]
    def results(before, after, field):
        records = [s[field] for s in scores]
        tables = [t for rec in records for t in rec["tables"]]
        return dict(pages=sum(bool(v["slots"]) for v in records), accepted=len(tables),
                    changed=sum(bool(t["changed"]) for t in tables), slots=sum(v["slots"] for v in records),
                    header_moves=sum(v["header_moves"] for v in records),
                    better=sum(g["inversions"][before] > g["inversions"][after] for g in grids),
                    worse=sum(g["inversions"][before] < g["inversions"][after] for g in grids),
                    paired=compare(scores, before, after))
    return dict(pages=len(scores), documents=len({s["document"] for s in scores}),
                tables=len(grids), multi_data=sum(g["blocks"] > 1 for g in grids),
                headers=sum(len(g["headers"]) for g in grids), lines=sum(g["lines"] for g in grids),
                pairs=sum(g["pairs"] for g in grids),
                inversions={m: sum(g["inversions"][m] for g in grids) for m in (*MODES, *EXTRA)},
                scores={m: prior.summarize(scores, m) for m in (*MODES, *EXTRA)},
                natural=results("latest", "ordered", "delta"), split=results(*EXTRA, "split_delta"))


def replay():
    """Reproduce the four development failures using last round's pinned inputs and counts."""
    from tools.thai_detached_tables import detached_tables, latest_page
    from tools.thai_header_rows import header_row_order
    from tools.thai_cross_block_order import cross_block_order
    rows, _ = old.validate()
    pages = grid.load(rows, "plain_refined", old.ROOT, plan=old.INPUTS)
    history = {s["key"]:s for s in read(REPORT/"cross_block_real_pages.jsonl")}
    results = []
    for r in rows:
        if r["document"] != "1seqd":
            continue
        k = r["key"]
        path = str(old.ROOT/(k+".img"))
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        page = split(detached_tables(latest_page(pages[k], cv2.imread(path), gray), gray))
        a = cross_block_order(page, gray)["line_order"]
        b = header_row_order(page, gray)["line_order"]
        loc, = grid_locations(r, page)
        header = {i for i, role in enumerate(base.ground_truth(r, page)) if role == "table" and i not in loc}
        if a != history[k]["orders"]["split_ordered"] or any(x != y and x not in loc for x,y in zip(a,b,strict=True)):
            raise ValueError("Changed legacy sequence or non-data movement")
        results.append(dict(key=k, headers=len(header), lines=len(loc), pairs=pairs(a,loc)[0],
                            before=pairs(a,loc)[1], after=pairs(b,loc)[1]))
    return results


def score(rows, refs):
    pages = [grid.load(rows, mode, ROOT, plan=INPUTS) for mode in RUNS]
    scores = []
    for r in rows:
        k = r["key"]
        scores.append(page_score(r, refs[k], *(d[k] for d in pages), ROOT/(k+".img")))
    report = dict(overall=summary(scores), baseline=prior.BASE, reader=grid.READER,
                  prior_sha256=old.RULE, candidate_sha256=RULE, input_sha256=SELECTION,
                  plan_sha256=sha(PLAN.read_bytes()), screening_sha256=sha(AUDIT.read_bytes()),
                  fixes_enabled=False, split_diagnostic="eval.bench_cross_block.split")
    (REPORT/"header_rows_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    (REPORT/"header_rows_pages.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False)+"\n" for s in scores))
    write_csv(scores, REPORT/"header_rows.csv")
    print(report["overall"]["inversions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "score", "replay"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "replay":
        (REPORT/"header_rows_development.json").write_text(json.dumps(replay(),indent=2)+"\n")
        return
    rows, refs = validate()
    if args.mode == "run":
        grid.run(rows, args.workers, ROOT, RUNS, plan=INPUTS)
    else:
        score(rows, refs)


if __name__ == "__main__":
    main()
