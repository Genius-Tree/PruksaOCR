"""Run and compare original, latest and rechecked chart/table routing on real PDFs."""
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
from eval.prepare_body_tables import BODY_SHA
from eval.prepare_grid_recheck import AUDIT, PLAN, ROOT, GRID_SHA, REPORT, sha, validate


MODES = ("baseline", "latest", "verified")
RUNS = ("baseline", "refined")
READER = "3886bfd2dc2b37f2c7dee17a00be893c8ed7bdc793f44da266e2352fcd3a7c8b"


def jobs(rows, mode, root=ROOT, *, plan=PLAN):
    _, _, version = prior.settings(mode)
    if mode in ("refined", "plain_refined") and version != READER:
        raise ValueError("Frozen reader mismatch")
    cache = root / "runs" / mode / version / sha(plan.read_bytes())
    cache.mkdir(exist_ok=True, parents=True)
    groups = defaultdict(list)
    for row in rows:
        groups[row["document"]].append(root / (row["key"] + ".img"))
    return [(paths, cache / (doc + ".json")) for doc, paths in groups.items()]


def run(rows, workers, root=ROOT, modes=RUNS, *, plan=PLAN):
    for mode in modes:
        tasks = [job for job in jobs(rows, mode, root, plan=plan) if not job[1].exists()]
        if not tasks:
            continue
        directory, opts, _ = prior.settings(mode)
        policy = {"refined": "regions", "plain_refined": "plain_regions"}.get(mode, mode)
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=base.init,
                                 initargs=(policy, directory, opts)) as pool:
            total = 0
            for n in pool.map(base.run_document, tasks):
                total += n
                print(mode, total, flush=True)


def load(rows, mode, root=ROOT, *, plan=PLAN):
    result = {}
    for paths, dest in jobs(rows, mode, root, plan=plan):
        for path, item in zip(paths, json.loads(dest.read_text()), strict=True):
            if path.stem != item["key"] or path.stem in result:
                raise ValueError("Invalid cache")
            result[path.stem] = item["page"]
    return result


def in_box(page, box, bounds):
    x, y, r, b = box
    l, t, u, v = bounds
    return l <= 500*(x+r)/page["width"] < u and t <= 500*(y+b)/page["height"] < v


SOURCES = ("chart", "stamp")


def changes(row, old, new):
    base.verify({k: v for k, v in old.items() if k != "regions"}, new)
    truth = base.ground_truth(row, old)
    a, b = (base.partition(p["regions"], len(truth)) for p in (old, new))
    moved = [i for i in range(len(a)) if a[i] != b[i]]
    native_stamps = {i for r in old["regions"] if r["kind"] == "stamp" and r.get("basis") != "ink"
                     for i in r["line_ids"]}
    if any(a[i] not in SOURCES or b[i] != "table" or i in native_stamps for i in moved):
        raise ValueError("Unexpected movement or native stamp reassignment")
    sources = {}
    for src in SOURCES:
        ids = [i for i in moved if a[i] == src]
        sources[src] = dict(misplaced=sum(v == src and t == "table" for t, v in zip(truth, a)),
                            moved=len(ids), recovered=sum(truth[i] == "table" for i in ids))
    return dict(changes=moved, changed_truth=dict(Counter(truth[i] for i in moved)), sources=sources)


def labels_for(page):
    from aksonocr_lite.thai_regions import native

    regions = page.get("regions")
    if regions is None:
        regions = [dict(kind=native(b["label"], b["bbox"], page["height"]), line_ids=b["line_ids"])
                   for b in page["blocks"]]
    return base.partition(regions, len(page["lines"]))


def targets(row, pages):
    result = []
    for grid in row["targets"]:
        counts = dict(cut=grid["index"])
        for m, p in zip(MODES, pages, strict=True):
            kinds = labels_for(p)
            labels = [kind for line, kind in zip(p["lines"], kinds)
                      if any(in_box(p, line["bbox"], box) for box in grid["boxes"])]
            counts[m] = labels.count("table")
            if m == "baseline":
                counts["original_lines"] = len(labels)
            if m == "latest":
                counts["lines"] = len(labels)
                counts["misplaced"] = sum(k in SOURCES for k in labels)
        counts["recovered"] = counts["verified"] - counts["latest"]
        result.append(counts)
    return result


def summarize(scores):
    grids = [g for s in scores for g in s["targets"]]
    numbers = {k: sum(g[k] for g in grids) for k in
               (*MODES, "original_lines", "lines", "misplaced", "recovered")}
    numbers.update(tables=len(grids), affected=sum(g["misplaced"] > 0 for g in grids),
                   improved=sum(g["recovered"] > 0 for g in grids),
                   fully_recovered=sum(0 < g["misplaced"] == g["recovered"] for g in grids))
    return dict(pages=len(scores), documents=len({s["document"] for s in scores}), targets=numbers,
                changed_truth=dict(sum((Counter(s["delta"]["changed_truth"]) for s in scores), Counter())),
                changed_pages=sum(bool(s["delta"]["changes"]) for s in scores),
                sources={src: {k: sum(s["delta"]["sources"][src][k] for s in scores)
                               for k in ("misplaced", "moved", "recovered")} for src in SOURCES},
                scores={m: prior.summarize(scores, m) for m in MODES})


def sensitivity(scores):
    """Repeat paired estimates dropping an entire document at a time."""
    by_document = {}
    for doc in sorted({s["document"] for s in scores}):
        rest = [s for s in scores if s["document"] != doc]
        if not rest:
            continue
        before, after = (prior.summarize(rest, m) for m in MODES[1:])
        def gain(a, b):
            lo, hi = a["mean_accuracy_pct"], b["mean_accuracy_pct"]
            return None if lo is None or hi is None else hi-lo

        by_document[doc] = dict(pages=len(rest),
                                labels_pp=after["label_accuracy_pct"]-before["label_accuracy_pct"],
                                routed_pp=gain(before["routed"], after["routed"]),
                                **{k+"_pp": gain(before["roles"][k]["routed"], after["roles"][k]["routed"])
                                   for k in ("chart", "table")})
    return by_document


def score(rows, refs, root=ROOT, output=REPORT):
    import ocrbench_score as sc
    from tools.thai_sparse_tables import split_sparse
    from tools.thai_table_order import table_order
    from tools.thai_body_tables import split_body
    from tools.thai_grid_recheck import recheck

    original, refined = (load(rows, mode, root) for mode in RUNS)
    scores, safety = [], []
    for row in rows:
        k = row["key"]
        ref = refs[k]
        path = str(root / (k + ".img"))
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        raw = deepcopy(refined[k])
        latest = split_body(split_sparse(refined[k], gray), gray)
        frozen = deepcopy(latest)
        view = table_order(latest, gray)
        new = recheck(latest, cv2.imread(path))
        if refined[k] != raw or frozen != latest or view["line_order"] != table_order(new, gray)["line_order"]:
            raise ValueError("Unexpected mutation or order change")
        delta = changes(row, frozen, new)
        preserved = all(original[k][field] == new[field] for field in ("lines", "blocks", "markdown"))
        if row["group"] == "safety":
            truth = base.ground_truth(row, frozen)
            labels = base.partition(frozen["regions"], len(truth))
            marked = {}
            for name, p in zip(MODES, (original[k], frozen, new), strict=True):
                marked[name] = sum(a == b == "stamp" for a, b in zip(base.ground_truth(row, p), labels_for(p), strict=True))
            safety.append(dict(key=k, document=row["document"], lines=len(truth), changes=delta["changes"],
                               same_reader=original[k] == {key: v for key, v in raw.items() if key != "regions"},
                               assigned_by_mode=marked, original_ocr_preserved=preserved,
                               in_seal=truth.count("stamp"), assigned_stamp=labels.count("stamp"),
                               assigned_in_seal=sum(a == b == "stamp" for a, b in zip(truth, labels)),
                               moved_in_seal=sum(truth[i] == "stamp" for i in delta["changes"])))
            continue
        pages = (original[k], latest, new)
        record = dict(key=k, id=row["id"], document=row["document"], category=row["group"],
                      omission=None, delta=delta, view=view, targets=targets(row, pages),
                      original_ocr_preserved=preserved,
                      same_reader=original[k] == {k: v for k, v in raw.items() if k != "regions"})
        for m, page in zip(MODES, pages, strict=True):
            native = base.evaluate(row, page, ref["full"], ref["parts"])
            record[m] = native if m == "baseline" else ordered_score(page, ref, native, view)
        if record["latest"]["full"] != record["verified"]["full"]:
            raise ValueError("Unexpected full-page change")
        scores.append(record)
    groups = {g: summarize([s for s in scores if s["category"] == g])
              for g in sorted({s["category"] for s in scores})}
    report = dict(overall=summarize(scores), groups=groups, baseline=prior.BASE, options=prior.OPTIONS,
                  versions={m: prior.settings(m)[2] for m in RUNS}, body_sha256=BODY_SHA,
                  grid_sha256=GRID_SHA, safety=safety, leave_one_document_out=sensitivity(scores),
                  order_sha256=ORDER_SHA, sparse_sha256=SPARSE_SHA, plan_sha256=sha(PLAN.read_bytes()),
                  screening_sha256=sha(AUDIT.read_bytes()), scorer_sha256=sha(Path(sc.__file__).read_bytes()),
                  paired={m: compare(scores, m, "verified") for m in MODES[:2]},
                  preserved_vs_original=sum(s["original_ocr_preserved"] for s in scores + safety),
                  identical_to_original=sum(s["same_reader"] for s in scores))
    (output / "grid_recheck_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (output / "grid_recheck_pages.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False)+"\n" for s in scores))
    with (output / "grid_recheck.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["page", "document", "group", "mode", "full_pct", "correct_boxes", "all_boxes",
                         "routed_pct", "table_pct", "chart_pct", "body_pct", "header_pct", "footer_pct",
                         "target_hits", "target_boxes", "moved_vs_latest", "from_chart", "from_stamp"])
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
                                 len(s["delta"]["changes"]) if mode == "verified" else "",
                                 *(s["delta"]["sources"][src]["moved"] if mode == "verified" else ""
                                   for src in SOURCES)])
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
