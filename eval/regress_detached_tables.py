"""Replay previous table panels as regression cases, never pool them with fresh scores."""
from collections import Counter
import json

import cv2

from eval import bench_body_tables as body, bench_sparse_tables as sparse
from eval import bench_chart_confirmation as confirm, bench_chart_tables as first
from eval import bench_grid_recheck as grid
from eval.bench_detached_tables import apply_rules, changes, REPORT, targets
from eval.review_body_tables import reviewed


def replay(module):
    if module == first:
        rows = first.validate()
    else:
        rows, refs = module.validate()
        if module == body:
            rows, _ = reviewed(rows, refs)
    outputs = module.load(rows, "refined")
    originals = module.load(rows, "baseline") if module == grid else {}
    counts = Counter()
    cases = {}
    for row in rows:
        key = row["key"]
        path = str(module.ROOT / (key + ".img"))
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        old, new, _ = apply_rules(outputs[key], gray, cv2.imread(path))
        delta = changes(row, old, new)
        if delta["changes"]:
            if module == grid and row["targets"]:
                delta["targets"] = targets(row, (originals[key], old, new), old)
            cases[key] = delta
        counts["moved"] += len(delta["changes"])
        counts["correct"] += delta["changed_truth"].get("table", 0)
    return dict(pages=len(rows), moved=dict(counts), changed=cases)


def main():
    if first.settings("refined")[2] != grid.READER:
        raise ValueError("Wrong reader")
    data = {}
    for module in (grid, body, sparse, confirm, first):
        result = replay(module)
        print(module.ROOT, result["pages"], result["moved"], flush=True)
        data[module.ROOT.name] = result
    (REPORT / "detached_tables_regression.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
