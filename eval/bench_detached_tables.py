"""Compare original, grid-recheck, and detached-table labels on held-out documents."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path

import cv2

from eval import bench_grid_recheck as grid
from eval.bench_grid_recheck import base, prior, labels_for, in_box, ordered_score, compare
from eval.prepare_detached_tables import AUDIT, PLAN, REPORT, ROOT, DETACHED_SHA, sha, validate


MODES = ("baseline", "latest", "detached")
RUNS = ("baseline", "refined", "plain_refined")


def load(rows, mode, root=ROOT):
    return grid.load(rows, mode, root, plan=PLAN)


def changes(row, old, new):
    base.verify({k: v for k, v in old.items() if k != "regions"}, new)
    truth = base.ground_truth(row, old)
    before, after = labels_for(old), labels_for(new)
    moved = [i for i in range(len(before)) if before[i] != after[i]]
    if any((before[i], after[i]) != ("body", "table") for i in moved):
        raise ValueError("Invalid region change")
    return dict(changes=moved, changed_truth=dict(Counter(truth[i] for i in moved)),
                misplaced=sum(t == "table" and a == "body" for t, a in zip(truth, before)))


def apply_rules(raw, gray, image):
    from tools.thai_detached_tables import detached_tables, latest_page
    from tools.thai_table_order import table_order

    original = deepcopy(raw)
    previous = latest_page(raw, image, gray)
    frozen = deepcopy(previous)
    view = table_order(previous, gray)
    candidate = detached_tables(previous, gray)
    if raw != original or frozen != previous or view["line_order"] != table_order(candidate, gray)["line_order"]:
        raise ValueError("Mutation or order change")
    return previous, candidate, view


def targets(row, pages, protected):
    """Count lines spanning distinct original OCR blocks, including mixed blocks."""
    results = []
    before, after = labels_for(protected), labels_for(pages[-1])
    owners = {i: n for n, b in enumerate(protected["blocks"]) for i in b["line_ids"]}
    for target in row["targets"]:
        def inside(page):
            return {i for i, line in enumerate(page["lines"])
                    if any(in_box(page, line["bbox"], box) for box in target["boxes"])}

        ids = inside(protected)
        body = {i for i in ids if before[i] == "body"}
        moved = {i for i in body if after[i] == "table"}
        blocks = {owners[i] for i in body}
        mixed = {b for b in blocks if set(protected["blocks"][b]["line_ids"]) - ids}
        shared = {i for b in mixed for i in protected["blocks"][b]["line_ids"] if i not in ids}
        record = dict(cut=target["index"], lines=len(ids), in_body=len(body), body_blocks=len(blocks),
                      blocks=len({owners[i] for i in ids}), recovered=len(moved), mixed_blocks=len(mixed),
                      neighbours=len(shared), neighbours_reassigned=sum(before[i] != after[i] for i in shared),
                      protected_before=sum(before[i] == "table" for i in ids))
        for mode, page in zip(MODES, pages, strict=True):
            labels = labels_for(page)
            current = inside(page)
            record[mode] = sum(labels[i] == "table" for i in current)
            record[mode + "_lines"] = len(current)
        if record["detached"] - record["protected_before"] != len(moved):
            raise ValueError("Target membership mismatch")
        results.append(record)
    return results


def target_counts(grids):
    return dict(tables=len(grids), affected=sum(g["in_body"] > 0 for g in grids),
                improved=sum(g["recovered"] > 0 for g in grids),
                fixed=sum(0 < g["recovered"] == g["in_body"] for g in grids),
                complete=sum(0 < g["lines"] == g["detached"] for g in grids),
                **{k: sum(g[k] for g in grids) for k in
                   (*MODES, "lines", "in_body", "recovered", "protected_before", "latest_lines",
                    "mixed_blocks", "neighbours", "neighbours_reassigned")})


def summarize(scores):
    targets_all = [t for s in scores for t in s["targets"]]
    return dict(pages=len(scores), documents=len({s["document"] for s in scores}),
                targets=target_counts(targets_all),
                multi_block=target_counts([t for t in targets_all if t["body_blocks"] >= 2]),
                changed_truth=dict(sum((Counter(s["delta"]["changed_truth"]) for s in scores), Counter())),
                changed_pages=sum(bool(s["delta"]["changes"]) for s in scores),
                misplaced=sum(s["delta"]["misplaced"] for s in scores),
                scores={m: prior.summarize(scores, m) for m in MODES})


def write_csv(scores, path):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        kinds = ("table", "chart", "body", "header", "footer")
        writer.writerow(["page", "document", "group", "mode", "full_pct", "correct_boxes", "all_boxes",
                         "routed_pct", *(k+"_pct" for k in kinds), "target_hits", "target_boxes",
                         "body_to_table", "correct_moves", "ocr_identical_to_original"])
        for s in scores:
            for mode in MODES:
                d = s[mode]
                roles = d["roles"]
                t = s["targets"]
                writer.writerow([s["key"], s["document"], s["category"], mode, d["full"]["accuracy_pct"],
                                 sum(r["hits"] for r in roles.values()), sum(r["actual"] for r in roles.values()),
                                 base.summarize(r["routed"] for r in roles.values())["mean_accuracy_pct"],
                                 *(roles[k]["routed"]["accuracy_pct"] for k in kinds),
                                 sum(g[mode] for g in t) if t else "",
                                 sum(g[mode+"_lines"] for g in t) if t else "",
                                 len(s["delta"]["changes"]) if mode == "detached" else "",
                                 s["delta"]["changed_truth"].get("table", 0) if mode == "detached" else "",
                                 mode != "latest" or s["same_reader"]])


def score(rows, refs, root=ROOT, output=REPORT):
    import ocrbench_score as sc
    original, refined, plain = (load(rows, mode, root) for mode in RUNS)
    scores = []
    for row in rows:
        k = row["key"]
        ref = refs[k]
        path = str(root / (k + ".img"))
        gray, image = cv2.imread(path, cv2.IMREAD_GRAYSCALE), cv2.imread(path)
        # The candidate always consumes untouched OCR. The previous benchmark
        # additionally enabled legacy correction options, so evaluate both paths.
        base.verify(original[k], plain[k])
        protected, candidate, view = apply_rules(plain[k], gray, image)
        base.verify(original[k], candidate)
        latest, on_latest, legacy_view = apply_rules(refined[k], gray, image)
        pages = (original[k], latest, candidate)
        record = dict(key=k, id=row["id"], document=row["document"], category=row["group"],
                      omission=None, delta=changes(row, protected, candidate), view=view,
                      legacy_delta=changes(row, latest, on_latest), legacy_view=legacy_view,
                      same_reader=all(latest[f] == original[k][f] for f in ("lines", "blocks", "markdown")),
                      targets=targets(row, pages, protected))
        for m, page, order in (("baseline", original[k], None), ("latest", latest, legacy_view),
                               ("detached", candidate, view), ("protected_before", protected, view),
                               ("on_latest", on_latest, legacy_view)):
            native = base.evaluate(row, page, ref["full"], ref["parts"])
            record[m] = native if order is None else ordered_score(page, ref, native, order)
        scores.append(record)
    groups = {g: summarize([s for s in scores if s["category"] == g])
              for g in sorted({s["category"] for s in scores})}
    reports = {d: summarize([s for s in scores if s["document"] == d])
               for d in sorted({s["document"] for s in scores if s["targets"]})}
    report = dict(overall=summarize(scores), groups=groups, target_reports=reports, baseline=prior.BASE,
                  latest_options=prior.OPTIONS, versions={m: prior.settings(m)[2] for m in RUNS},
                  grid_sha256=grid.GRID_SHA, detached_sha256=DETACHED_SHA, body_sha256=grid.BODY_SHA,
                  order_sha256=grid.ORDER_SHA, sparse_sha256=grid.SPARSE_SHA, plan_sha256=sha(PLAN.read_bytes()),
                  screening_sha256=sha(AUDIT.read_bytes()), scorer_sha256=sha(Path(sc.__file__).read_bytes()),
                  paired={m: compare(scores, m, "detached") for m in ("baseline", "latest", "protected_before")},
                  leave_one_document_out=grid.sensitivity([dict(s, verified=s["detached"]) for s in scores]),
                  controls={m: prior.summarize(scores, m) for m in ("protected_before", "on_latest")},
                  preserved_vs_original=len(scores), latest_same_reader=sum(s["same_reader"] for s in scores))
    (output / "detached_tables_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    (output / "detached_tables_pages.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False)+"\n" for s in scores))
    write_csv(scores, output / "detached_tables.csv")
    print(len(scores), "pages.", report["overall"]["changed_truth"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "score"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    rows, refs = validate()
    if args.mode == "run":
        grid.run(rows, args.workers, ROOT, RUNS, plan=PLAN)
    else:
        score(rows, refs)


if __name__ == "__main__":
    main()
