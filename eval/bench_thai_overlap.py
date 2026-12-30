"""Paired, book-held-out benchmark for the opt-in full-line overlap check."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
import re

import cv2
import numpy as np

from aksonocr_lite import Converter
from aksonocr_lite.orient import rotate
from aksonocr_lite.thai_names import ThaiNameGuard
from aksonocr_lite.thai_overlap import suppress
from aksonocr_lite.thai_repeat import confirm
from eval.bench_thai_consonants import consonant_edits, digest, read_rows
from eval.bench_thai_names import cache_path, capture, load_page, write_jsonl
from eval.bench_thai_repeat import selected
from eval.bench_thai_wikisource import compare

MODES = ("baseline", "context", "overlap", "combined")
BASE = Path(".cache")
REPORT = Path(__file__).parent


def dataset(root, *, additional=()):
    args = argparse.Namespace(root=root, bench=Path("../AksonOCR-Lite/.cache/openthaibench_v1"),
                              wiki=BASE / "wikisource_oldbooks", govt=BASE / "thai_consonants",
                              exclude_previous=BASE / "thai_repeat", exclude_pilot=BASE / "thai_bonus")
    prior = [(BASE / key, n) for key, n in (("thai_bonus_final", 143), ("thai_names", 193),
                                           ("thai_names_final", 155), ("thai_names_holdout", 110))]
    groups, omitted = selected(args, exclusions=[*prior, *additional])
    if not groups:
        raise ValueError("Empty holdout")
    return groups, omitted


def check_noise_rows(original, new):
    """Independently check every raw code point, before the scorer normalizes anything."""
    kept = iter(new.split("\n"))
    current = next(kept, None)
    removed = []
    for row in original.split("\n"):
        if current == row:
            current = next(kept, None)
        else:
            if not re.fullmatch(r"[๐-๙0-9?%., ]+", row):
                raise ValueError("Changed a word, mark or unsupported row")
            removed.append(row)
    if current is not None:
        raise ValueError("Introduced text")
    return removed


def evaluate(root, model, groups):
    model_hash = digest(model.read_bytes())
    if model_hash != json.loads((REPORT / "thai_name_results.json").read_text())["model_sha256"]:
        raise ValueError("Expected the frozen verifier used by the preceding experiment")
    reader = Converter(device="cpu").rec
    guard = ThaiNameGuard()
    outputs, edits, substitutions = [], [], []
    counts, decisions = Counter(), Counter()
    for group in groups:
        raw = [load_page(cache_path(root, model_hash, r["sha"]), n) for n, r in enumerate(group)]
        filtered = deepcopy(raw)
        for r, (page, _) in zip(group, filtered, strict=True):
            image = cv2.imread(str(root / r["image"]))
            if image is None:
                raise ValueError(r["id"])
            stats, boxes = suppress(page, rotate(image, page.rotation), reader)
            counts.update(stats)
            edits.extend(dict(id=r["id"], **b) for b in boxes)
        rows = [dict(id=r["id"], baseline=p.markdown, overlap=f.markdown)
                for r, (p, _), (f, _) in zip(group, raw, filtered, strict=True)]
        for pages, before, after in ((raw, "baseline", "context"), (filtered, "overlap", "combined")):
            result = confirm(pages, guard, bonus=True)
            if after == "context":
                decisions.update(result)
            for row, (page, _) in zip(rows, pages, strict=True):
                row[after] = page.markdown
                consonant_edits(row[before], page.markdown)
                for i, (a, b) in enumerate(zip(row[before], page.markdown, strict=True)):
                    if a != b:
                        substitutions.append(dict(id=row["id"], mode=after, offset=i, source=a, target=b))
        for row in rows:
            deleted = check_noise_rows(row["baseline"], row["overlap"])
            if deleted != check_noise_rows(row["context"], row["combined"]):
                raise ValueError(f"Overlap affected document-level name decisions on {row['id']}")
            counts["checked_rows"] += len(deleted)
            counts["removed_visible_chars"] += sum(not c.isspace() for t in deleted for c in t)
        outputs.extend(rows)
    if counts["checked_rows"] != counts["removed_rows"] or counts["removed_boxes"] != len(edits):
        raise ValueError("Unaccounted removal")
    write_jsonl(root / "predictions.jsonl", outputs)
    return outputs, dict(model_sha256=model_hash, overlap_counts=dict(counts), removals=edits,
                         name_decisions=dict(decisions), substitutions=substitutions)


def score(refs, outputs, *, modes=MODES, book_pair=("context", "combined")):
    import ocrbench_score as official
    from rapidfuzz.distance import Levenshtein

    ids = [r["id"] for r in refs]
    if len(set(ids)) != len(ids) or ids != [p["id"] for p in outputs]:
        raise ValueError("Unpaired OCR results")
    truth = [official.norm(r["reference"]) for r in refs]
    names, books = np.unique([r["book"] for r in refs], return_inverse=True)
    nchars = sum(map(len, truth))
    report = dict(pages=len(refs), books=len(names), reference_chars=nchars, modes={}, comparisons={},
                  page_ids_sha256=digest("\n".join(sorted(ids)).encode()))
    errors, costs = {}, {}
    for mode in modes:
        normalized = [official.norm(p[mode]) for p in outputs]
        ds = [Levenshtein.distance(t, p) for t, p in zip(truth, normalized, strict=True)]
        compact = sum(Levenshtein.distance("".join(t.split()), "".join(p.split()))
                      for t, p in zip(truth, normalized, strict=True))
        costs[mode] = ds
        errors[mode] = np.array([min(1., d / len(t)) for t, d in zip(truth, ds, strict=True)])
        report["modes"][mode] = dict(accuracy_pct=100*(1-float(errors[mode].mean())),
                                     edit_distance=sum(ds), micro_cer_pct=100*sum(ds)/nchars,
                                     distance_without_spaces=compact)
    for before, after in combinations(modes, 2):
        delta = compare(errors[before], errors[after], books, sum(p[before] != p[after] for p in outputs))
        delta["edits_saved"] = sum(costs[before])-sum(costs[after])
        report["comparisons"][f"{after}_vs_{before}"] = delta
    manifest = [dict(id=r["id"], title=r["title"], sha=r["sha"], source_url=r["source_url"],
                     reference_sha256=digest(r["reference"].encode()), reference_chars=len(truth[i]),
                     distances={k: costs[k][i] for k in modes}) for i, r in enumerate(refs)]
    before, after = book_pair
    report["per_book"] = [
        dict(book=book, pages=int(sum(books == idx)),
             delta_pp=float(100*(errors[before]-errors[after])[books == idx].mean()))
        for idx, book in enumerate(names.tolist())]
    return report, manifest


def verify_live(root, model, groups, outputs):
    """Compare the opt-in production path against the snapshot replay, byte for byte."""
    live = Converter(device="cpu", thai_visual_path=str(model), thai_context_names=True, thai_overlap=True)
    expected = {r["id"]: r["combined"] for r in outputs}
    for group in groups:
        images = (cv2.imread(str(root / r["image"])) for r in group)
        for row, page in zip(group, live.document(images), strict=True):
            if expected.pop(row["id"]) != page.markdown:
                raise ValueError(f"Live output differs from replay on {row['id']}")
    if expected:
        raise ValueError("Missing live predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "thai_overlap")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-live", action="store_true", help="also re-run Converter.document on the scans")
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = REPORT / "thai_visual_real.npz"
    groups, omitted = dataset(args.root)
    refs = [r for g in groups for r in g]
    print("Selected", len(refs), "scans from", len(groups), "books", omitted, flush=True)
    capture(args.root, refs, model, args.workers, args.resume)
    outputs, details = evaluate(args.root, model, groups)
    if args.verify_live:
        verify_live(args.root, model, groups, outputs)
    result, manifest = score(refs, outputs)
    result.update(details, omitted=dict(omitted), fetched=len(read_rows(args.root / "pages.jsonl")))
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "thai_overlap_pages.jsonl", manifest)
    (args.out / "thai_overlap_results.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(result["modes"], result["comparisons"]["combined_vs_context"], result["overlap_counts"])


if __name__ == "__main__":
    main()
