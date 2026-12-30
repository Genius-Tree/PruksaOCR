"""Repeat the overlap benchmark on new books, with Latin and ornament guardrails."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re

import cv2

from aksonocr_lite import Converter
from aksonocr_lite.orient import rotate
from aksonocr_lite.thai_names import ThaiNameGuard
from aksonocr_lite.thai_ornaments import suppress_artifacts
from aksonocr_lite.thai_overlap import suppress
from aksonocr_lite.thai_repeat import confirm
from eval.bench_thai_consonants import consonant_edits, digest, read_rows
from eval.bench_thai_names import cache_path, capture, load_page, write_jsonl
from eval.bench_thai_overlap import BASE, REPORT, check_noise_rows, dataset, score

MODES = ("baseline", "previous", "expanded")
# Independent of the runtime allowlist. Reject any change to a retained raw row.
_ALLOWED = re.compile(r"[a-zA-Z0-9๐-๙ ?%#*.,+_~•·=–—-]+")


def check_deletions(old, new, boxes):
    kept = iter(new.split("\n") if new else [])
    current = next(kept, None)
    removed = []
    for row in old.split("\n") if old else []:
        if row == current:
            current = next(kept, None)
        elif row.strip() and _ALLOWED.fullmatch(row):
            removed.append(row)
        else:
            raise ValueError("Changed a protected character or a non-artifact row")
    if current is not None:
        raise ValueError("Added text")
    if Counter("".join(removed).replace(" ", "")) != Counter(
            "".join(b["text"] for b in boxes).replace(" ", "")):
        raise ValueError("Removed text differs from recorded boxes")
    return removed


def evaluate(root, model, groups):
    model_hash = digest(model.read_bytes())
    if model_hash != json.loads((REPORT / "thai_overlap_results.json").read_text())["model_sha256"]:
        raise ValueError("Verifier differs from the previous experiment")
    reader = Converter(device="cpu").rec
    guard = ThaiNameGuard()
    outputs, removals, substitutions = [], [], []
    numeric, artifacts, name_counts = Counter(), Counter(), Counter()
    for group in groups:
        latest = [load_page(cache_path(root, model_hash, r["sha"]), i) for i, r in enumerate(group)]
        expanded, rows = [], []
        for r, (page, observations) in zip(group, latest, strict=True):
            image = cv2.imread(str(root / r["image"]))
            if image is None:
                raise ValueError(r["id"])
            image = rotate(image, page.rotation)
            baseline = page.markdown
            stats, prior_boxes = suppress(page, image, reader)
            numeric.update(stats)
            check_noise_rows(baseline, page.markdown)
            removals.extend(dict(id=r["id"], kind="numeric", **b) for b in prior_boxes)
            new = deepcopy(page)
            stats, boxes = suppress_artifacts(new, image, reader)
            artifacts.update(stats)
            removals.extend(dict(id=r["id"], **b) for b in boxes)
            expanded.append((new, observations))
            rows.append(dict(id=r["id"], baseline=baseline, filtered=page.markdown,
                             trial=new.markdown, boxes=boxes))
        name_counts.update(confirm(latest, guard, bonus=True))
        confirm(expanded, guard, bonus=True)
        for row, (old, _), (new, _) in zip(rows, latest, expanded, strict=True):
            a, b, boxes = row.pop("filtered"), row.pop("trial"), row.pop("boxes")
            consonant_edits(a, old.markdown)
            consonant_edits(b, new.markdown)
            for i, (x, y) in enumerate(zip(a, old.markdown, strict=True)):
                if x != y:
                    substitutions.append(dict(id=row["id"], offset=i, source=x, target=y))
            removed = check_deletions(a, b, boxes)
            if check_deletions(old.markdown, new.markdown, boxes) != removed:
                raise ValueError(f"Name or word decision changed on {row['id']}")
            artifacts["verified_rows"] += len(removed)
            artifacts["removed_visible_chars"] += sum(not c.isspace() for t in removed for c in t)
            artifacts["removed_latin_chars"] += sum(c.isascii() and c.isalpha() for t in removed for c in t)
            outputs.append(dict(**row, previous=old.markdown, expanded=new.markdown))
    if artifacts["verified_rows"] != artifacts["latin_removed_rows"] + artifacts["divider_removed_rows"]:
        raise ValueError("Unaccounted removed rows")
    write_jsonl(root / "predictions.jsonl", outputs)
    return outputs, dict(model_sha256=model_hash, previous_counts=dict(numeric), artifact_counts=dict(artifacts),
                         removals=removals, name_decisions=dict(name_counts), substitutions=substitutions)


def verify_live(root, model, groups, outputs):
    live = Converter(device="cpu", thai_visual_path=str(model), thai_context_names=True, thai_ornaments=True)
    expected = {r["id"]: r["expanded"] for r in outputs}
    for group in groups:
        images = (cv2.imread(str(root / r["image"])) for r in group)
        for row, page in zip(group, live.document(images), strict=True):
            if expected.pop(row["id"]) != page.markdown:
                raise ValueError(f"Live output differs from replay on {row['id']}")
    if expected:
        raise ValueError("Missing live predictions")


def sensitivity(refs, outputs, root):
    """Keep the full cohort primary. Identify exact white-page / editorial-note mismatches."""
    skipped = []
    for r in refs:
        if "บางส่วนของงานนี้ปะติดปะต่อขึ้นใหม่" in r["reference"]:
            im = cv2.imread(str(root / r["image"]), cv2.IMREAD_GRAYSCALE)
            if im is not None and im.min() == 255:
                skipped.append(r["id"])
    if not skipped:
        return {}
    subset = [r for r in refs if r["id"] not in skipped]
    results = [p for p in outputs if p["id"] not in skipped]
    report, _ = score(subset, results, modes=MODES, book_pair=("previous", "expanded"))
    return dict(excluded_blank_scans=skipped, pages=len(subset), modes=report["modes"],
                comparisons=report["comparisons"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "thai_ornaments")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-live", action="store_true")
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = REPORT / "thai_visual_real.npz"
    groups, omitted = dataset(args.root, additional=[(BASE / "thai_overlap", 143)])
    refs = [r for g in groups for r in g]
    print("Selected", len(refs), "scans from", len(groups), "books", omitted, flush=True)
    capture(args.root, refs, model, args.workers, args.resume)
    outputs, details = evaluate(args.root, model, groups)
    if args.verify_live:
        verify_live(args.root, model, groups, outputs)
    report, manifest = score(refs, outputs, modes=MODES, book_pair=("previous", "expanded"))
    report.update(details, omitted=dict(omitted), fetched=len(read_rows(args.root / "pages.jsonl")),
                  sensitivity=sensitivity(refs, outputs, args.root))
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "thai_ornaments_pages.jsonl", manifest)
    (args.out / "thai_ornaments_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(report["modes"], report["comparisons"]["expanded_vs_previous"], report["artifact_counts"])


if __name__ == "__main__":
    main()
