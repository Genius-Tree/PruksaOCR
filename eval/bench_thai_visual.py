"""Paired PruksaOCR runs on OpenThaiOCR-Bench-v1. Never use its labels for training."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np


def _init(model):
    global converter
    from aksonocr_lite import Converter

    cv2.setNumThreads(1)
    converter = Converter(device="cpu", thai_visual_path=str(model) if model else None)


def _page(task):
    idx, pid, data = task
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Unreadable page {pid}")
    start = time.perf_counter()
    page = converter.page(img, index=idx)
    return {"id": pid, "output": page.markdown or "", "seconds": time.perf_counter() - start}


def _pages(root):
    import pyarrow.parquet as pq

    index = 0
    for path in sorted((root / "data").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=["id", "image"]):
            for row in batch.to_pylist():
                image = row["image"]
                yield index, row["id"], image["bytes"] if isinstance(image, dict) else image
                index += 1


def run(args):
    tag = "visual" if args.model else "baseline"
    args.output.mkdir(exist_ok=True, parents=True)
    start = time.perf_counter()
    temporary = args.output / f"{tag}.partial"
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.model,)) as pool:
        with temporary.open("w", encoding="utf-8") as out:
            seen = set()
            for row in pool.map(_page, _pages(args.bench_dir)):
                if row["id"] in seen:
                    raise ValueError(f"Duplicate page {row['id']}")
                seen.add(row["id"])
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                if len(seen) % 20 == 0 or len(seen) == 1:
                    print(tag, len(seen), round(time.perf_counter() - start, 1), flush=True)
            if len(seen) != 415:
                raise ValueError(f"Expected 415 distinct pages, found {len(seen)}")
    temporary.replace(args.output / f"{tag}.jsonl")
    print(tag, "complete", round(time.perf_counter() - start, 1))


def score(root, output, strict=False):
    # Use the unmodified scorer from the benchmark, available via PYTHONPATH.
    import ocrbench_score as official
    from rapidfuzz.distance import Levenshtein

    refs = official.load_refs(root)
    expected = {r["id"] for r in refs}
    if len(expected) != 415 or len(refs) != 415:
        raise ValueError("Expected 415 unique reference pages")
    runs = [official.load_preds(output / f"{tag}.jsonl") for tag in ("baseline", "visual")]
    if any(set(r) != expected for r in runs):
        raise ValueError("Both runs must cover exactly the same 415 reference IDs")
    before, after = [official.page_cers(refs, r) for r in runs]
    old_sets, old = official.summary(before)
    new_sets, new = official.summary(after)
    lo, hi = official.paired_ci(after, before, n_boot=10000, seed=7)

    def metrics(ids, a, b):
        return {
            "pages": len(ids),
            "baseline_accuracy_pct": 100 * (1 - a),
            "visual_accuracy_pct": 100 * (1 - b),
            "delta_pp": 100 * (a - b),
            "changed": sum(runs[0][i] != runs[1][i] for i in ids),
            "better": sum(after[i][1] < before[i][1] for i in ids),
            "worse": sum(after[i][1] > before[i][1] for i in ids),
            "same_cer": sum(after[i][1] == before[i][1] for i in ids),
        }

    # Post-hoc diagnostics only. Isolate each differing span against the baseline
    # to distinguish base-letter changes from edits to stacked marks. The effect
    # of several simultaneous changes need not equal the sum of these effects.
    edits = {}
    for row in refs:
        key = row["id"]
        if runs[0][key] == runs[1][key]:
            continue
        truth = official.norm(row["reference"])
        a, b = [official.norm(run[key]) for run in runs]
        original = Levenshtein.distance(a, truth)
        for op, i, j, k, end in Levenshtein.opcodes(a, b):
            if op == "equal":
                continue
            chars = a[i:j] + b[k:end]
            if all(c in "ัิีึืุู่้็์" for c in chars):
                group = "mark_removed" if k == end else "mark_added" if i == j else "mark_replaced"
            elif all("ก" <= c <= "ฮ" for c in chars):
                group = "base"
            else:
                group = "other"
            isolated = Levenshtein.distance(a[:i] + b[k:end] + a[j:], truth)
            counts = edits.setdefault(group, {"better": 0, "worse": 0, "tied": 0})
            counts["better" if isolated < original else "worse" if isolated > original else "tied"] += 1

    result = {
        "overall": metrics(expected, old, new),
        "delta_pp_ci95": [-100 * hi, -100 * lo],
        "isolated_edit_diagnostics": edits,
        "sets": {name: metrics([i for i in expected if before[i][0] == name], old_sets[name], new_sets[name])
                 for name in old_sets},
    }
    if strict:
        from eval.bench_thai_wikisource import substitution_diagnostics

        result["guarded_isolated_substitutions"] = substitution_diagnostics(
            (r["id"], official.norm(r["reference"]), runs[0][r["id"]], runs[1][r["id"]])
            for r in refs)
        result["raw_pages_checked"] = len(refs)
        result["changed_pages"] = {
            i: {"baseline_cer": before[i][1], "visual_cer": after[i][1]}
            for i in sorted(expected) if runs[0][i] != runs[1][i]
        }
        # A short reference can have an outsized impact on the equal-set headline score.
        # Keep every page in the primary metric and report a leave-one-out diagnostic.
        truth = {r["id"]: official.norm(r["reference"]) for r in refs}
        result["normalized_reference_chars"] = sum(map(len, truth.values()))
        result["total_edit_distance"] = {
            tag: sum(Levenshtein.distance(official.norm(run[i]), ref) for i, ref in truth.items())
            for tag, run in zip(("baseline", "visual"), runs)
        }
        if result["changed_pages"]:
            def impact(i):
                return abs(before[i][1] - after[i][1]) / result["sets"][before[i][0]]["pages"]

            key = max(result["changed_pages"], key=impact)
            reduced = [{i: pair for i, pair in data.items() if i != key} for data in (before, after)]
            result["largest_page_effect"] = {
                "id": key,
                "reference_chars": len(truth[key]),
                "delta_pp_without_page": 100 * (official.summary(reduced[0])[1] - official.summary(reduced[1])[1]),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-dir", type=Path, default=Path(".cache/openthaibench_v1"))
    parser.add_argument("--output", type=Path, default=Path(".cache/thai_visual"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--score", action="store_true", help="compare completed runs with ocrbench_score.py")
    parser.add_argument("--strict", action="store_true", help="also reject any unsupported raw output changes")
    args = parser.parse_args()
    if args.score:
        print(json.dumps(score(args.bench_dir, args.output, strict=args.strict), indent=2))
    else:
        run(args)
