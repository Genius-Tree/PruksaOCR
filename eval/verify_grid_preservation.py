"""Verify --thai-chart-tables alone against the original reader with all text fixes off."""
import argparse
import json

import cv2

from eval import bench_grid_recheck as bench


def verify(rows, root, workers):
    bench.run(rows, workers, root, modes=("plain_refined",))
    from tools.thai_body_tables import split_body
    from tools.thai_grid_recheck import recheck
    from tools.thai_sparse_tables import split_sparse

    baseline, plain = (bench.load(rows, mode, root) for mode in ("baseline", "plain_refined"))
    result = {}
    for row in rows:
        key = row["key"]
        path = root / (key + ".img")
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        latest = split_body(split_sparse(plain[key], gray), gray)
        verified = recheck(latest, cv2.imread(str(path)))
        bench.base.verify(baseline[key], verified)
        delta = bench.changes(row, latest, verified)
        result[key] = dict(sha=bench.sha(path.read_bytes()), lines=len(verified["lines"]),
                           markdown_sha256=bench.sha(verified["markdown"].encode()),
                           changes=delta["changes"], changed_truth=delta["changed_truth"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    rows, _ = bench.validate()
    attached = [r for r in rows if r["group"] == "embedded"]
    data = {}
    for dpi in (96, 216, 144):
        subset = rows if dpi == 144 else attached
        root = bench.ROOT if dpi == 144 else bench.ROOT / "embedded" / str(dpi)
        data[dpi] = verify(subset, root, args.workers)
        print(dpi, "dpi", len(subset), "pages identical to baseline outside regions", flush=True)
    (bench.REPORT / "grid_recheck_preservation.json").write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    main()
