"""Run and compare original, sparse and body table routing on real PDFs."""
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
from eval.prepare_sparse_tables import SPARSE_SHA
from eval.prepare_body_tables import AUDIT, PLAN, ROOT, BODY_SHA, REPORT, sha, validate


MODES = ("baseline", "latest", "body")
RUNS = ("baseline", "refined")
READER = "3886bfd2dc2b37f2c7dee17a00be893c8ed7bdc793f44da266e2352fcd3a7c8b"


def jobs(rows, mode, root=ROOT):
    _, _, version = prior.settings(mode)
    if mode == "refined" and version != READER:
        raise ValueError("Frozen reader mismatch")
    cache = root / "runs" / mode / version / sha(PLAN.read_bytes())
    cache.mkdir(exist_ok=True, parents=True)
    groups = defaultdict(list)
    for row in rows:
        groups[row["document"]].append(root / (row["key"] + ".img"))
    return [(paths, cache / (doc + ".json")) for doc, paths in groups.items()]


def run(rows, workers, root=ROOT):
    for mode in RUNS:
        tasks = [job for job in jobs(rows, mode, root) if not job[1].exists()]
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


def load(rows, mode, root=ROOT):
    result = {}
    for paths, dest in jobs(rows, mode, root):
        for path, item in zip(paths, json.loads(dest.read_text()), strict=True):
            if path.stem != item["key"] or path.stem in result:
                raise ValueError("Invalid cache")
            result[path.stem] = item["page"]
    return result


def in_box(page, box, bounds):
    x, y, r, b = box
    l, t, u, v = bounds
    return l <= 500*(x+r)/page["width"] < u and t <= 500*(y+b)/page["height"] < v


def changes(row, old, new):
    base.verify({k: v for k, v in old.items() if k != "regions"}, new)
    truth = base.ground_truth(row, old)
    a, b = (base.partition(p["regions"], len(truth)) for p in (old, new))
    moved = [i for i in range(len(a)) if a[i] != b[i]]
    if any((a[i], b[i]) != ("body", "table") for i in moved):
        raise ValueError("Unexpected movement outside body")
    return dict(changes=moved, changed_truth=dict(Counter(truth[i] for i in moved)),
                body_to_table=sum(k == "table" and v == "body" for k, v in zip(truth, a)))


def targets(row, pages):
    from aksonocr_lite.thai_regions import native

    result = []
    for index in row["targets"]:
        role, box = row["cuts"][index]
        if role != "table":
            raise ValueError("Bad target annotation")
        counts = dict(cut=index)
        for m, p in zip(MODES, pages, strict=True):
            regions = p.get("regions")
            if regions is None:
                regions = [dict(kind=native(b["label"], b["bbox"], p["height"]), line_ids=b["line_ids"])
                           for b in p["blocks"]]
            kinds = base.partition(regions, len(p["lines"]))
            labels = [kind for l, kind in zip(p["lines"], kinds) if in_box(p, l["bbox"], box)]
            counts[m] = labels.count("table")
            if m == "baseline":
                counts["original_lines"] = len(labels)
            if m == "latest":
                counts["lines"] = len(labels)
                counts["in_body"] = labels.count("body")
        counts["recovered"] = counts["body"] - counts["latest"]
        result.append(counts)
    return result


def summarize(scores):
    grids = [g for s in scores for g in s["targets"]]
    numbers = {k: sum(g[k] for g in grids) for k in
               (*MODES, "original_lines", "lines", "in_body", "recovered")}
    numbers.update(tables=len(grids), affected=sum(g["in_body"] > 0 for g in grids),
                   improved=sum(g["recovered"] > 0 for g in grids),
                   fully_recovered=sum(0 < g["in_body"] == g["recovered"] for g in grids))
    return dict(pages=len(scores), documents=len({s["document"] for s in scores}), targets=numbers,
                changed_truth=dict(sum((Counter(s["delta"]["changed_truth"]) for s in scores), Counter())),
                changed_pages=sum(bool(s["delta"]["changes"]) for s in scores),
                misplaced_in_body=sum(s["delta"]["body_to_table"] for s in scores),
                candidates=sum(len(s["dash_candidates"]) for s in scores),
                scores={m: prior.summarize(scores, m) for m in MODES})


def score(rows, refs, root=ROOT, output=REPORT):
    import ocrbench_score as sc
    from tools.thai_sparse_tables import split_sparse
    from tools.thai_table_order import table_order
    from tools.thai_body_tables import split_body, dash_candidates

    original, refined = (load(rows, mode, root) for mode in RUNS)
    scores = []
    for row in rows:
        k = row["key"]
        ref = refs[k]
        gray = cv2.imread(str(root / (k + ".img")), cv2.IMREAD_GRAYSCALE)
        raw = deepcopy(refined[k])
        latest = split_sparse(refined[k], gray)
        frozen = deepcopy(latest)
        view = table_order(latest, gray)
        new = split_body(latest, gray)
        marks = dash_candidates(new, gray)
        if refined[k] != raw or frozen != latest or view["line_order"] != table_order(new, gray)["line_order"]:
            raise ValueError("Unexpected mutation or order change")
        delta = changes(row, frozen, new)
        pages = (original[k], latest, new)
        record = dict(key=k, id=row["id"], document=row["document"], category=row["group"],
                      omission=None, delta=delta, view=view, targets=targets(row, pages), dash_candidates=marks,
                      same_reader=original[k] == {k: v for k, v in raw.items() if k != "regions"})
        for m, page in zip(MODES, pages, strict=True):
            native = base.evaluate(row, page, ref["full"], ref["parts"])
            record[m] = native if m == "baseline" else ordered_score(page, ref, native, view)
        if record["latest"]["full"] != record["body"]["full"]:
            raise ValueError("Unexpected full-page change")
        scores.append(record)
    groups = {g: summarize([s for s in scores if s["category"] == g])
              for g in sorted({s["category"] for s in scores})}
    report = dict(overall=summarize(scores), groups=groups, baseline=prior.BASE, options=prior.OPTIONS,
                  versions={m: prior.settings(m)[2] for m in RUNS}, body_sha256=BODY_SHA,
                  order_sha256=ORDER_SHA, sparse_sha256=SPARSE_SHA, plan_sha256=sha(PLAN.read_bytes()),
                  screening_sha256=sha(AUDIT.read_bytes()), scorer_sha256=sha(Path(sc.__file__).read_bytes()),
                  paired={m: compare(scores, m, "body") for m in MODES[:2]},
                  identical_to_original=sum(s["same_reader"] for s in scores))
    (output / "body_tables_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (output / "body_tables_pages.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False)+"\n" for s in scores))
    with (output / "body_tables.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["page", "document", "group", "mode", "full_pct", "correct_boxes", "all_boxes",
                         "routed_pct", "table_pct", "chart_pct", "body_pct", "header_pct", "footer_pct",
                         "target_hits", "target_boxes", "moved_vs_latest", "dash_candidates"])
        for s in scores:
            for mode in MODES:
                d = s[mode]
                roles = d["roles"]
                t = s["targets"]
                writer.writerow([s["key"], s["document"], s["category"], mode, d["full"]["accuracy_pct"],
                                 sum(r["hits"] for r in roles.values()), sum(r["actual"] for r in roles.values()),
                                 base.summarize(r["routed"] for r in roles.values())["mean_accuracy_pct"],
                                 *(roles[k]["routed"]["accuracy_pct"] for k in ("table","chart","body","header","footer")),
                                 sum(g[mode] for g in t) if t else "",
                                 sum(g["original_lines" if mode=="baseline" else "lines"] for g in t) if t else "",
                                 len(s["delta"]["changes"]) if mode == "body" else "",
                                 len(s["dash_candidates"]) if mode == "body" else ""])
    print(len(scores), "pages.", report["overall"]["changed_truth"])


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
