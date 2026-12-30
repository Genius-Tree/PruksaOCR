"""Run and compare original, previous and sparse table routing on real PDFs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
import json
from multiprocessing import get_context
from pathlib import Path

import cv2

from eval import bench_chart_tables as prior
from eval import bench_modern_regions as base
from eval.bench_chart_confirmation import ordered_score, compare
from eval.prepare_chart_confirmation import ORDER_SHA
from eval.prepare_sparse_tables import AUDIT, PLAN, ROOT, SPARSE_SHA, REPORT, sha, validate


MODES = ("baseline", "latest", "sparse")
RUNS = ("baseline", "refined")
READER = "3886bfd2dc2b37f2c7dee17a00be893c8ed7bdc793f44da266e2352fcd3a7c8b"


def jobs(rows, mode):
    _, _, version = prior.settings(mode)
    if mode == "refined" and version != READER:
        raise ValueError("Frozen reader mismatch")
    cache = ROOT / "runs" / mode / version / sha(PLAN.read_bytes())
    cache.mkdir(exist_ok=True, parents=True)
    groups = defaultdict(list)
    for row in rows:
        groups[row["document"]].append(ROOT / (row["key"] + ".img"))
    return [(paths, cache / (doc + ".json")) for doc, paths in groups.items()]


def run(rows, workers):
    for mode in RUNS:
        tasks = [job for job in jobs(rows, mode) if not job[1].exists()]
        if not tasks:
            continue
        directory, opts, _ = prior.settings(mode)
        policy = "regions" if mode == "refined" else mode
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=base.init,
                                 initargs=(policy, directory, opts)) as pool:
            total = 0
            for n in pool.map(base.run_document, tasks):
                total += n
                print(mode, total, flush=True)


def load(rows, mode):
    result = {}
    for paths, dest in jobs(rows, mode):
        for path, item in zip(paths, json.loads(dest.read_text()), strict=True):
            if path.stem != item["key"] or path.stem in result:
                raise ValueError("Invalid cache")
            result[path.stem] = item["page"]
    return result


def target_stats(row, original, old, new):
    """Use manual plot and table bounds only after prediction. Count existing boxes."""
    from tools.thai_sparse_tables import DASHES

    from aksonocr_lite.thai_regions import native

    lines = old["lines"]
    # Same fallback labels as base.evaluate for the original reader.
    baseline = base.partition(
        [dict(kind=native(b["label"], b["bbox"], original["height"]), line_ids=b["line_ids"])
         for b in original["blocks"]], len(lines))
    previous = base.partition(old["regions"], len(lines))
    current = base.partition(new["regions"], len(lines))

    def inside(cut):
        _, (l, t, r, b) = row["cuts"][cut]
        return {i for i, line in enumerate(lines)
                for x, y, u, v in [line["bbox"]]
                if l <= 500*(x+u)/old["width"] < r and t <= 500*(y+v)/old["height"] < b}

    result = []
    for target in row["targets"]:
        index = target["cut"]
        grid, plot = inside(index), inside(index-1)
        mixed = set()
        for region in old["regions"]:
            ids = set(region["line_ids"])
            if region["kind"] == "chart" and ids & plot:
                mixed.update(ids & grid)
        hits = {i for i in grid if current[i] == "table"}
        missed = {i for i in grid if previous[i] == "chart"}
        marks = {i for i in grid if lines[i]["text"].strip() and set(lines[i]["text"].strip()) <= DASHES}
        result.append(dict(**target, lines=len(grid), baseline=sum(baseline[i] == "table" for i in grid),
                           latest=sum(previous[i] == "table" for i in grid),
                           sparse=len(hits), chart=len(missed), recovered=len(hits & missed),
                           mixed=len(mixed), mixed_recovered=len(mixed & hits),
                           dash_boxes=len(marks), moved_dash_boxes=len(marks & hits & missed)))
    return result


def summarize(scores):
    targets = [grid for s in scores for grid in s["targets"]]
    stats = {field: sum(t[field] for t in targets) for field in
             ("cells", "blank", "dash", "lines", "baseline", "latest", "sparse", "chart", "recovered",
              "mixed", "mixed_recovered", "dash_boxes", "moved_dash_boxes")}
    stats.update(tables=len(targets), affected=sum(t["chart"] > 0 for t in targets),
                 improved=sum(t["recovered"] > 0 for t in targets),
                 mixed_tables=sum(t["mixed"] > 0 for t in targets),
                 fully_recovered=sum(0 < t["mixed"] == t["mixed_recovered"] for t in targets))
    return dict(pages=len(scores), documents=len({s["document"] for s in scores}), targets=stats,
                changed_truth=dict(sum((Counter(s["delta"]["changed_truth"]) for s in scores), Counter())),
                changed_pages=sum(bool(s["delta"]["changes"]) for s in scores),
                scores={m: prior.summarize(scores, m) for m in MODES})


def score(rows, refs):
    import ocrbench_score as sc
    from tools.thai_sparse_tables import split_sparse
    from tools.thai_table_order import table_order

    baseline, latest = (load(rows, mode) for mode in RUNS)
    scores = []
    for row in rows:
        k = row["key"]
        ref = refs[k]
        gray = cv2.imread(str(ROOT / (k + ".img")), cv2.IMREAD_GRAYSCALE)
        before = latest[k]
        base.verify(baseline[k], before)
        frozen = deepcopy(before)
        after = split_sparse(before, gray)
        view = table_order(before, gray)
        if before != frozen or view["line_order"] != table_order(after, gray)["line_order"]:
            raise ValueError("Reader mutation or order change on " + k)
        delta = prior.compare(row, frozen, after)
        record = dict(key=k, id=row["id"], document=row["document"], category=row["group"],
                      omission=None, delta=delta, view=view, targets=target_stats(row, baseline[k], frozen, after))
        for mode, page in zip(MODES, (baseline[k], before, after), strict=True):
            native = base.evaluate(row, page, ref["full"], ref["parts"])
            record[mode] = native if mode == "baseline" else ordered_score(page, ref, native, view)
        if record["latest"]["full"] != record["sparse"]["full"]:
            raise ValueError("Unexpected full-page change")
        scores.append(record)

    main = [s for s in scores if s["category"] != "related"]
    groups = {g: summarize([s for s in scores if s["category"] == g])
              for g in sorted({s["category"] for s in scores})}
    report = dict(primary=summarize(main), groups=groups, baseline=prior.BASE, options=prior.OPTIONS,
                  versions={m: prior.settings(m)[2] for m in RUNS},
                  order_sha256=ORDER_SHA, sparse_sha256=SPARSE_SHA, plan_sha256=sha(PLAN.read_bytes()),
                  screening_sha256=sha(AUDIT.read_bytes()), scorer_sha256=sha(Path(sc.__file__).read_bytes()),
                  paired={m: compare(main, m, "sparse") for m in MODES[:2]})
    (REPORT / "sparse_tables_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (REPORT / "sparse_tables_pages.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in scores))
    with (REPORT / "sparse_tables.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["page", "document", "group", "mode", "full_pct", "correct_boxes", "all_boxes",
                         "routed_pct", "table_pct", "chart_pct", "body_pct", "header_pct", "footer_pct",
                         "target_hits", "target_boxes", "moved_vs_latest"])
        for s in scores:
            for mode in MODES:
                d = s[mode]
                roles = d["roles"]
                t = s["targets"]
                writer.writerow([s["key"], s["document"], s["category"], mode, d["full"]["accuracy_pct"],
                                 sum(r["hits"] for r in roles.values()), sum(r["actual"] for r in roles.values()),
                                 base.summarize(r["routed"] for r in roles.values())["mean_accuracy_pct"],
                                 *(roles[k]["routed"]["accuracy_pct"] for k in ("table", "chart", "body", "header", "footer")),
                                 sum(g[mode] for g in t) if t else "", sum(g["lines"] for g in t) if t else "",
                                 len(s["delta"]["changes"]) if mode == "sparse" else ""])
    print("Main panel:", len(main), "pages.", report["primary"]["changed_truth"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "score"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    rows, refs = validate()
    if args.mode == "run":
        run(rows, args.workers)
    else:
        score(rows, refs)


if __name__ == "__main__":
    main()
