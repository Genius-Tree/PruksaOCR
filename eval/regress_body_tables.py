"""Replay only archived development pages. Keep these results out of the new benchmark."""
import json

import cv2

from eval import bench_body_tables as bench
from eval import bench_sparse_tables as sparse
from eval import bench_chart_confirmation as confirmation
from tools.thai_sparse_tables import split_sparse
from tools.thai_body_tables import split_body


def main():
    results = {}
    for previous in (sparse, confirmation):
        rows, _ = previous.validate()
        pages = previous.load(rows, "refined")
        for row in rows:
            k = row["key"]
            gray = cv2.imread(str(previous.ROOT / (k + ".img")), cv2.IMREAD_GRAYSCALE)
            before = split_sparse(pages[k], gray)
            after = split_body(before, gray)
            delta = bench.changes(row, before, after)
            if k in results:
                raise ValueError("Duplicate key across archives")
            results[k] = delta
    (bench.REPORT / "body_tables_development.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
