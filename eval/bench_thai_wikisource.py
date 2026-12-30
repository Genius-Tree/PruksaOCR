"""Compare default, previous visual rules, and substitutions only on Thai Wikisource."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np

from aksonocr_lite import Converter
from aksonocr_lite.thai_visual import BASES, GROUPS, MARKS, ThaiVisual

# Pre-existing image/reference mismatches listed in the local Wikisource score.json.
EXCLUDED = {"ws4_43040", "ws4_43043", "ws4_43044", "ws4_43046"}
MODES = ("baseline", "previous", "guarded")


class PreviousVisual(ThaiVisual):
    """Original decision rule, solely for the paired comparison."""

    @staticmethod
    def _pair(first, second):
        if not first or not second or first == second:
            return None
        if first[1:] == second[1:] and any(first[0] in g and second[0] in g for g in GROUPS):
            return 0, BASES.index(first[0]), BASES.index(second[0])
        if (first[0] == second[0] and "ก" <= first[0] <= "ฮ"
                and first[1:] in MARKS and second[1:] in MARKS):
            return 1, MARKS.index(first[1:]), MARKS.index(second[1:])
        return None


def _key(value):
    return re.sub(r"[\s_]+", "", unquote(value or "")).lower()


def pages(root, previous):
    import pyarrow.parquet as pq

    columns = ["id", "set", "source_ref", "image_sha256", "reference"]
    old = [row for path in sorted((previous / "data").glob("*.parquet"))
           for row in pq.read_table(path, columns=columns).to_pylist()]
    if len(old) != 415:
        raise ValueError("Expected the 415 original benchmark references to check for overlap")
    old_ids = {r["id"].split("/")[-1] for r in old}
    old_images = {r["image_sha256"] for r in old}
    old_books = {_key(r["source_ref"]).rsplit("/", 1)[0] for r in old if r["set"] == "old_books"}
    old_refs = {_key(r["reference"]) for r in old}
    rows = [json.loads(line) for line in (root / "pages.jsonl").read_text(encoding="utf8").splitlines()]
    selected = [r for r in rows if r["id"] not in EXCLUDED]
    if len(rows) != 300 or len({r["id"] for r in selected}) != 296 or len(selected) != 296:
        raise ValueError("Expected 300 Wikisource pages including four known mismatches")
    seen = set()
    for row in selected:
        digest = hashlib.sha256((root / row["image"]).read_bytes()).hexdigest()
        if (row["id"] in old_ids or digest in old_images or digest in seen
                or _key(row["title"]).rsplit("/", 1)[0] in old_books or _key(row["reference"]) in old_refs):
            raise ValueError(f"Duplicate or overlapping page {row['id']}")
        seen.add(digest)
    return selected


def _init(model):
    global converter, modes
    cv2.setNumThreads(1)
    converter = Converter(device="cpu", thai_visual_path=str(model))
    modes = {"baseline": None, "previous": PreviousVisual(model), "guarded": converter.rec.visual}


def _predict(task):
    idx, pid, path = task
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unreadable page {pid}")
    result = {"id": pid}
    for mode in MODES:
        converter.rec.visual = modes[mode]
        result[mode] = converter.page(image.copy(), index=idx).markdown or ""
    return result


def run(args, refs):
    args.output.mkdir(parents=True, exist_ok=True)
    partial = args.output / "predictions.partial"
    start = time.perf_counter()
    tasks = [(i, r["id"], args.root / r["image"]) for i, r in enumerate(refs)]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.model,)) as pool:
        with partial.open("w", encoding="utf-8") as f:
            for i, result in enumerate(pool.map(_predict, tasks), 1):
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                if i == 1 or i % 20 == 0:
                    print(i, round(time.perf_counter() - start, 1), flush=True)
    partial.replace(args.output / "predictions.jsonl")
    print("complete", len(refs), round(time.perf_counter() - start, 1))


def _edits(before, after):
    """Validate raw Markdown independently of the verifier, before CER normalization."""
    if len(before) != len(after):
        raise ValueError("Output length changed")
    for i, (a, b) in enumerate(zip(before, after)):
        if a == b:
            continue
        if a in "ัิีึืุู" and b in "ัิีึืุู":
            yield i, "vowel"
        elif a in "่้๊๋" and b in "่้๊๋":
            yield i, "tone"
        elif any(a in group and b in group for group in ("ดตค", "นบข", "ชซ", "สล")):
            yield i, "base"
        else:
            raise ValueError(f"Unexpected substitution {a!r} -> {b!r}")


def check_substitutions(before, after):
    return Counter(kind for _, kind in _edits(before, after))


def compare(before, after, books, changed):
    """Paired page accuracy change in percentage points, resampling entire books."""
    delta = 100 * (before - after)
    n_books = int(books.max()) + 1
    sums = np.bincount(books, weights=delta)
    sizes = np.bincount(books)
    sample = np.random.default_rng(7).integers(n_books, size=(10000, n_books))
    draws = sums[sample].sum(1) / sizes[sample].sum(1)
    return {
        "delta_pp": float(delta.mean()),
        "ci95_pp": np.quantile(draws, [.025, .975]).tolist(),
        "equal_book_delta_pp": float((sums / sizes).mean()),
        "changed_pages": changed,
        "better": int((delta > 0).sum()),
        "worse": int((delta < 0).sum()),
        "same_cer": int((delta == 0).sum()),
    }


def substitution_diagnostics(pairs):
    """Check every raw output before normalization and measure isolated edits against the reference."""
    import ocrbench_score as official
    from rapidfuzz.distance import Levenshtein

    by_kind = {kind: {"better": 0, "worse": 0, "tied": 0} for kind in ("base", "vowel", "tone")}
    for key, ref, a, b in pairs:
        if a == b:
            continue
        original = Levenshtein.distance(official.norm(a), ref)
        try:
            for pos, kind in _edits(a, b):
                # Attribute one edit at a time. Multiple edits can interact on the same page.
                isolated = a[:pos] + b[pos] + a[pos+1:]
                distance = Levenshtein.distance(official.norm(isolated), ref)
                outcome = "better" if distance < original else "worse" if distance > original else "tied"
                by_kind[kind][outcome] += 1
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc
    return by_kind


def score(refs, predictions):
    # The local benchmark's original normalization and capped per-page CER.
    import ocrbench_score as official
    from rapidfuzz.distance import Levenshtein

    ids = [r["id"] for r in refs]
    by_id = {r["id"]: r for r in predictions}
    if set(ids) != set(by_id) or len(by_id) != len(predictions):
        raise ValueError("Missing, duplicate or unexpected prediction IDs")
    names, books = np.unique([r["book"] for r in refs], return_inverse=True)
    sizes = np.bincount(books)
    truth = [official.norm(r["reference"]) for r in refs]
    by_kind = substitution_diagnostics((key, ref, by_id[key]["baseline"], by_id[key]["guarded"])
                                       for key, ref in zip(ids, truth))
    report = {
        "pages": len(ids), "books": len(names), "reference_chars": sum(map(len, truth)),
        "page_ids_sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
        "guarded_isolated_substitutions": by_kind,
        "modes": {}, "comparisons": {},
    }
    errors = {}
    for mode in MODES:
        outputs = [official.norm(by_id[key][mode]) for key in ids]
        cer = np.array([official.cer(g, s) for g, s in zip(truth, outputs)])
        errors[mode] = cer
        report["modes"][mode] = {
            "mean_page_cer_pct": 100 * float(cer.mean()),
            "accuracy_pct": 100 * (1 - float(cer.mean())),
            "equal_book_accuracy_pct": 100 * (1 - float((np.bincount(books, weights=cer) / sizes).mean())),
            "total_edit_distance": sum(Levenshtein.distance(g, s) for g, s in zip(truth, outputs)),
        }
    for old, new in (("baseline", "previous"), ("baseline", "guarded"), ("previous", "guarded")):
        changed = sum(by_id[k][old] != by_id[k][new] for k in ids)
        report["comparisons"][f"{new}_vs_{old}"] = compare(errors[old], errors[new], books, changed)
    # Publish page IDs and scores for inspection, without copying any source texts.
    report["changed_pages"] = {
        key: {mode: float(errors[mode][i]) for mode in MODES}
        for i, key in enumerate(ids) if len({by_id[key][m] for m in MODES}) > 1
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/wikisource_oldbooks"))
    parser.add_argument("--previous", type=Path, default=Path(".cache/openthaibench_v1"))
    parser.add_argument("--output", type=Path, default=Path(".cache/thai_visual_wiki"))
    parser.add_argument("--model", type=Path, default=Path("eval/thai_visual_v1.npz"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--score", action="store_true", help="score a completed paired run")
    args = parser.parse_args()
    refs = pages(args.root, args.previous)
    if args.score:
        with (args.output / "predictions.jsonl").open(encoding="utf-8") as f:
            print(json.dumps(score(refs, list(map(json.loads, f))), indent=2))
    else:
        run(args, refs)
