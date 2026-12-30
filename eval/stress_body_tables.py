"""Separate stress test: hide predicted region classes without consulting manual labels."""
from collections import Counter
from copy import deepcopy
import json

import cv2

from eval import bench_body_tables as bench
from tools.thai_sparse_tables import split_sparse
from tools.thai_body_tables import split_body


def mask(page, kinds):
    """Drop class evidence only. The detector still sees the unmodified input image."""
    return dict(page, regions=[dict(r, kind="body", basis="masked") if r["kind"] in kinds else r
                               for r in page["regions"]])


def evaluate(row, original, gray, kinds):
    before = mask(original, kinds)
    frozen = deepcopy(before)
    after = split_body(before, gray)
    if before != frozen:
        raise ValueError("Mutated input")
    delta = bench.changes(row, frozen, after)
    targets = bench.targets(row, (original, frozen, after))
    recovered = sum(g["recovered"] for g in targets)
    lost = sum(g["in_body"] for g in targets)
    return dict(document=row["document"], tables=len(targets), body_boxes=lost,
                recovered=recovered, changed_truth=delta["changed_truth"], ids=delta["changes"])


def total(pages):
    rows = list(pages.values())
    return dict(pages=len(rows), affected=sum(bool(p["body_boxes"]) for p in rows),
                improved=sum(bool(p["recovered"]) for p in rows),
                body_boxes=sum(p["body_boxes"] for p in rows), recovered=sum(p["recovered"] for p in rows),
                changed_truth=dict(sum((Counter(p["changed_truth"]) for p in rows), Counter())))


def main():
    rows, _ = bench.validate()
    native = bench.load(rows, "refined")
    cases = {"table": {"table"}, "table_and_chart": {"table", "chart"}}
    results = {label: {} for label in cases}
    for row in rows:
        key = row["key"]
        gray = cv2.imread(str(bench.ROOT / (key + ".img")), cv2.IMREAD_GRAYSCALE)
        page = split_sparse(native[key], gray)
        for label, kinds in cases.items():
            results[label][key] = evaluate(row, page, gray, kinds)
    report = {label: dict(summary=total(pages), pages=pages) for label, pages in results.items()}
    (bench.REPORT / "body_tables_stress.json").write_text(json.dumps(report, indent=2)+"\n")
    for label in cases:
        print(label, report[label]["summary"])


if __name__ == "__main__":
    main()
