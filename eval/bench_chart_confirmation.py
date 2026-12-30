"""Frozen real-PDF confirmation. The table-order view is a permutation of line IDs."""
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
from eval.prepare_chart_confirmation import AUDIT, PLAN, ROOT, ORDER_SHA, REPORT, read, sha, validate


MODES = ("baseline", "latest", "refined", "ordered")
RUNS = (*MODES[:3], "plain_refined")
READER = "3886bfd2dc2b37f2c7dee17a00be893c8ed7bdc793f44da266e2352fcd3a7c8b"


def jobs(rows, mode):
    _, _, version = prior.settings(mode)
    if mode in ("refined", "plain_refined") and version != READER:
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
        policy = {"refined": "regions", "plain_refined": "plain_regions"}.get(mode, mode)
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


CELLS = REPORT / "chart_confirmation_cells.json"
CELL_SHA = "1cba9abf06e515fdf3fad90b52d0c38cb4571f0efd16997bc8e3e205a1563136"


def grid_locations(row, page):
    """Assign OCR lines to independent annotated cells, with -1 for row labels."""
    from bisect import bisect_right

    for grid in row["grids"]:
        l, t, r, b = grid["box"]
        locations = {}
        for i, line in enumerate(page["lines"]):
            x, y, u, v = line["bbox"]
            cx, cy = 500 * (x + u) / page["width"], 500 * (y + v) / page["height"]
            if l <= cx < r and t <= cy < b:
                col = bisect_right(grid["x"], cx) - 1
                locations[i] = (bisect_right(grid["y"], cy) - 1, col)
        yield locations


def pairs(order, locations):
    """Within a grid, compare every pair of distinct cell positions in row-major order."""
    from itertools import combinations

    sequence = [locations[i] for i in order if i in locations]
    total = wrong = 0
    for a, b in combinations(sequence, 2):
        if a != b:
            total += 1
            wrong += a > b
    return total, wrong


def links(page, locations, gold, view):
    """Score predicted numeric line -> column header links, including missed cells."""
    cells = defaultdict(set)
    expected = {}
    for g, (positions, truth) in enumerate(zip(locations, gold, strict=True)):
        for line_id, (r, c) in positions.items():
            cells[g, r, c].add(line_id)
        for r, values in enumerate(truth["values"], start=1):
            for c, val in enumerate(values):
                if val not in (None, "-"):
                    expected[g, r, c] = (truth["header"][c], val)

    def compact(s):
        return "".join(s.split())

    def string(ids):
        return compact("".join(page["lines"][i]["text"] for i in ids))

    by_line = {i: k for k in expected for i in cells[k]}
    offered = correct = correct_text = 0
    seen = set()
    for table in view["tables"]:
        headers = {c["column"]: c["line_ids"] for c in table["cells"] if not c["row"]}
        for cell in table["cells"]:
            ids = cell["line_ids"]
            head = headers.get(cell["column"])
            if not head or not cell["row"] or not any(ch.isdigit() for ch in string(ids)):
                continue
            offered += 1
            key = by_line.get(ids[0])
            if not key or key in seen:
                continue
            g, _, col = key
            if cells[key] != set(ids) or cells[g, 0, col] != set(head):
                continue
            seen.add(key)
            correct += 1
            correct_text += (string(head), string(ids)) == tuple(map(compact, expected[key]))
    return dict(numeric_cells=len(expected), proposed=offered, matched=correct, exact=correct_text)


def details(row, before, after, gold, view):
    positions = list(grid_locations(row, before))
    order = [i for b in before["blocks"] for i in b["line_ids"]]
    new = view["line_order"]
    actual = base.ground_truth(row, before)
    labels, revised = (base.partition(p["regions"], len(order)) for p in (before, after))
    parent = {i: n for n, reg in enumerate(before["regions"]) for i in reg["line_ids"]}
    tables = []
    for grid, cell_map in zip(row["grids"], positions, strict=True):
        # Count a true mixed region only if it contains chart text from this plot.
        cut = next(i for i, (_, rect) in enumerate(row["cuts"]) if rect == grid["box"])
        role, (l,t,r,b) = row["cuts"][cut - 1]
        assert role == "chart"
        plot_ids = set()
        for i, line in enumerate(before["lines"]):
            x, y, u, v = line["bbox"]
            cx, cy = 500*(x+u)/before["width"], 500*(y+v)/before["height"]
            if l <= cx < r and t <= cy < b and actual[i] == labels[i] == "chart":
                plot_ids.add(parent[i])
        mixed = [i for i in cell_map if parent[i] in plot_ids]
        total, wrong = pairs(order, cell_map)
        _, now = pairs(new, cell_map)
        tables.append(dict(lines=len(cell_map), prior_table=sum(labels[i]=="table" for i in cell_map),
                           new_table=sum(revised[i]=="table" for i in cell_map),
                           mixed=len(mixed), recovered=sum(revised[i]=="table" for i in mixed),
                           pairs=total, wrong_before=wrong, wrong_after=now))
    return dict(grids=tables, **links(after, positions, gold, view),
                accepted=len(view["tables"]), reordered=order != new)


def ordered_score(page, reference, frozen, view):
    """Apply the ID order only to the routed table stream. Raw page and fixed OCR stay intact."""
    import ocrbench_score as sc

    ids = view["line_order"]
    labels = base.partition(page["regions"], len(page["lines"]))
    native = [i for block in page["blocks"] for i in block["line_ids"]]
    if sorted(ids) != sorted(native) or any(a != b and (labels[a] != "table" or labels[b] != "table")
                                            for a, b in zip(ids, native, strict=True)):
        raise ValueError("Invalid table permutation")
    result = deepcopy(frozen)
    target = "".join(sc.norm(reference["parts"].get("table", "")).split())
    output = "".join("".join(sc.norm(page["lines"][i]["text"]).split())
                     for i in ids if labels[i] == "table")
    result["roles"]["table"]["routed"] = base.metric(target, output)
    return result


def total_details(scores):
    tables = [g for s in scores for g in s["detail"]["grids"]]
    counts = {k: sum(t[k] for t in tables) for k in
              ("lines", "prior_table", "new_table", "mixed", "recovered", "pairs", "wrong_before", "wrong_after")}
    counts.update({k: sum(s["detail"][k] for s in scores)
                   for k in ("numeric_cells", "proposed", "matched", "exact", "accepted", "reordered")})
    counts.update(grids=len(tables), mixed_grids=sum(t["mixed"] > 0 for t in tables),
                  fully_recovered=sum(0 < t["mixed"] == t["recovered"] for t in tables),
                  moved_truth=dict(sum((Counter(s["delta"]["changed_truth"]) for s in scores), Counter())),
                  chart_regions=sum(s["delta"]["chart_regions"] for s in scores),
                  mixed_regions=sum(s["delta"]["mixed_regions"] for s in scores))
    return counts


def overview(scores):
    return {m: prior.summarize(scores, m) for m in MODES}


def compare(scores, before, after):
    paired = base.paired_regions([dict(category="all", document=s["document"],
                                       latest=s[before], regions=s[after]) for s in scores])
    paired["raw_differences"] = sum(s[before]["markdown_sha256"] != s[after]["markdown_sha256"] for s in scores)
    for kind in ("table", "chart"):
        gains = [s[after]["roles"][kind]["routed"]["accuracy_pct"] - s[before]["roles"][kind]["routed"]["accuracy_pct"]
                 for s in scores if s[before]["roles"][kind]["routed"]["chars"]]
        paired[kind] = dict(better=sum(x>0 for x in gains), tied=gains.count(0), worse=sum(x<0 for x in gains))
    return paired


def score(rows, refs):
    import ocrbench_score as sc
    from tools.thai_table_order import table_order

    if sha(CELLS.read_bytes()) != CELL_SHA:
        raise ValueError("Cell labels changed")
    gold = json.loads(CELLS.read_text())
    pages = {m: load(rows, m) for m in RUNS}
    scores = []
    for row in rows:
        k = row["key"]
        ref = refs[k]
        base.verify(pages["baseline"][k], pages["plain_refined"][k])
        before = pages["latest"][k]
        after = pages["refined"][k]
        delta = prior.compare(row, before, after)
        record = dict(key=k, id=row["id"], document=row["document"], category=row["group"],
                      omission=None, delta=delta)
        for m in MODES[:3]:
            record[m] = base.evaluate(row, pages[m][k], ref["full"], ref["parts"])
        gray = cv2.imread(str(ROOT/(k+".img")), cv2.IMREAD_GRAYSCALE)
        raw = deepcopy(after)
        view = table_order(after, gray)
        if after != raw:
            raise ValueError("Table order mutated the input page")
        record["view"] = view
        record["ordered"] = ordered_score(after, ref, record["refined"], view)
        record["detail"] = details(row, before, after, gold.get(k, []), view)
        scores.append(record)

    results = overview(scores)
    groups = {}
    for group in ("control", "embedded"):
        subset = [s for s in scores if s["category"] == group]
        groups[group] = dict(pages=len(subset), detail=total_details(subset), scores=overview(subset))
    report = dict(pages=len(rows), documents=len({s["document"] for s in scores}),
                  baseline=prior.BASE, options=prior.OPTIONS, versions={m: prior.settings(m)[2] for m in RUNS},
                  order_sha256=ORDER_SHA, plan_sha256=sha(PLAN.read_bytes()), cells_sha256=CELL_SHA,
                  scorer_sha256=sha(Path(sc.__file__).read_bytes()),
                  audit_sha256=sha(AUDIT.read_bytes()), invariant_pages=dict(baseline=len(rows), latest=len(rows)),
                  overall=results, groups=groups, detail=total_details(scores),
                  split=compare(scores, "latest", "refined"), order=compare(scores, "refined", "ordered"),
                  baseline_comparison=compare(scores, "baseline", "ordered"))
    (REPORT/"chart_confirmation_results.json").write_text(json.dumps(report, indent=2)+"\n")
    (REPORT/"chart_confirmation_pages.jsonl").write_text(
        "".join(json.dumps(s, ensure_ascii=False)+"\n" for s in scores))
    with (REPORT/"chart_confirmation.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["report", "pages", "mode", "full_pct", "label_pct", "routed_pct", "table_pct",
                         "chart_pct", "mixed_lines", "recovered", "links", "correct_links", "exact", "numeric_cells"])
        for doc in ["all", *sorted({s["document"] for s in scores})]:
            subset = [s for s in scores if doc == "all" or s["document"] == doc]
            detail = total_details(subset)
            for mode, result in overview(subset).items():
                writer.writerow([doc, len(subset), mode, result["full"]["mean_accuracy_pct"],
                                 result["label_accuracy_pct"], result["routed"]["mean_accuracy_pct"],
                                 *[result["roles"][kind]["routed"]["mean_accuracy_pct"] for kind in ("table", "chart")],
                                 detail["mixed"], detail["recovered"] if mode in ("refined", "ordered") else "",
                                 *[detail[k] if mode=="ordered" else "" for k in ("proposed", "matched", "exact")],
                                 detail["numeric_cells"]])
    print(report["detail"])
    for m, result in results.items():
        print(m, result["full"]["mean_accuracy_pct"], result["label_accuracy_pct"],
              result["routed"]["mean_accuracy_pct"], result["roles"]["table"]["routed"]["mean_accuracy_pct"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "score"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    rows, refs = validate()
    prior.snapshots()
    if args.mode == "run":
        run(rows, args.workers)
    else:
        score(rows, refs)


if __name__ == "__main__":
    main()
