"""Replay previous table panels as regression cases, never pool them with fresh scores."""
from collections import Counter
from copy import deepcopy
import json

import cv2

from eval import bench_body_tables as body, bench_sparse_tables as sparse
from eval import bench_chart_confirmation as confirm, bench_chart_tables as first
from eval.bench_grid_recheck import changes, REPORT, READER
from eval.review_body_tables import reviewed
from tools.thai_body_tables import split_body
from tools.thai_sparse_tables import split_sparse
from tools.thai_grid_recheck import recheck


def replay(module):
    if module == first:
        rows = first.validate()
    else:
        rows, refs = module.validate()
        if module == body:
            rows, _ = reviewed(rows, refs)
    outputs = module.load(rows, "refined")
    counts = Counter()
    cases = {}
    for row in rows:
        key = row["key"]
        path = str(module.ROOT / (key + ".img"))
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        old = split_body(split_sparse(outputs[key], gray), gray)
        frozen = deepcopy(old)
        delta = changes(row, frozen, recheck(old, cv2.imread(path)))
        if old != frozen:
            raise ValueError("Unexpected mutation")
        if delta["changes"]:
            cases[key] = delta
        for source, metrics in delta["sources"].items():
            counts[source] += metrics["moved"]
            counts["correct"] += metrics["recovered"]
    return dict(pages=len(rows), moved=dict(counts), changed=cases)


def main():
    if first.settings("refined")[2] != READER:
        raise ValueError("Wrong reader")
    data = {}
    for module in (body, sparse, confirm, first):
        result = replay(module)
        print(module.ROOT, result["pages"], result["moved"], flush=True)
        data[module.ROOT.name] = result
    (REPORT / "grid_recheck_regression.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
