"""Read-only paired evaluation of local thresholding and multiscale quote detection."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import re

import cv2

from aksonocr_lite import Converter
from eval.bench_thai_quotes import (BASE, REPORT, EXCLUDE, audit, dataset, digest, layout, read_rows,
                                    score, verified_pairs, write_jsonl)

STEM = "thai_quotes_adaptive"
PRIOR = [*EXCLUDE, (BASE / "thai_quotes", 157), (BASE / "thai_quotes_final", 58)]
MODES = ("baseline", "adaptive_only", "latest", "adaptive")


class ObservedReader(Converter):
    """Record coordinates as passed to the public reader's final layout stage."""

    def _final_order(self, page, quote_pairs=()):
        self.evidence = tuple(quote_pairs)
        before = None if self.cfg.thai_quote_order else deepcopy((page.markdown, page.lines, page.blocks))
        result = super()._final_order(page, quote_pairs)
        if before is not None and before != (result.markdown, result.lines, result.blocks):
            raise ValueError("Detection changed the raw OCR page")
        return result


def init_reader(mode):
    global reader
    cv2.setNumThreads(1)
    options = {}
    if mode in ("latest", "adaptive"):
        options.update(thai_visual_path=str(REPORT / "thai_visual_real.npz"), thai_context_names=True,
                       thai_ornaments=True, thai_recovery=True, thai_reading_order=True,
                       thai_line_segmentation=True, thai_small_boxes=True, thai_quote_order=True)
    reader = ObservedReader(device="cpu", thai_quote_adaptive=mode != "latest", **options)


def read_book(items):
    pages = reader.document(cv2.imread(str(path)) for _, path in items)
    results = []
    for (key, _), p in zip(items, pages, strict=True):
        pairs = [asdict(pair) for pair in reader.evidence]
        row = dict(id=key, audit=audit(p), **layout(p))
        if reader.cfg.thai_quote_adaptive:
            if len(pairs) != len(row["audit"]):
                raise ValueError("Missing or duplicate pair reports")
            row.update(pairs=pairs, width=p.width, rotation=p.rotation)
        results.append(row)
    return results


def run(root, groups, mode, workers):
    tasks = [[(r["id"], root / r["image"]) for r in g] for g in groups]
    with ProcessPoolExecutor(workers, initializer=init_reader, initargs=(mode,)) as pool:
        return [row for book in pool.map(read_book, tasks) for row in book]


def matched_indices(spans, pairs, width):
    """One-to-one match of both ends in a scan scaled to 840 px across."""
    if len({tuple(v) for v in spans}) != len(spans) or width <= 0:
        raise ValueError("Invalid ground truth")
    matched = set()
    for x, r, y in spans:
        if not 0 <= x < r < 840 or y < 0:
            raise ValueError("Bad coordinates")
        def distance(box, pos):
            a, b, c, d = box
            return max(abs((a+c)*420/width-pos), abs((b+d)*420/width-y))
        candidates = [(max(distance(p["opening"], x), distance(p["closing"], r)), i)
                      for i, p in enumerate(pairs) if i not in matched]
        if candidates:
            error, i = min(candidates)
            if error <= 8:
                matched.add(i)
    return matched


def metrics(tp, total, predictions):
    return dict(found=tp, missed=total-tp, extra=predictions-tp, actual=total, reported=predictions,
                recall_pct=100*tp/total if total else None,
                precision_pct=100*tp/predictions if predictions else None)


def measure(sample, results):
    if len({r["id"] for r in sample}) != len(sample) or not sample:
        raise ValueError("Missing or duplicate labels")
    totals = Counter()
    pages = []
    for s in sample:
        row = results[s["id"]]
        if s["width"] != row["width"] or row["rotation"]:
            raise ValueError("Sample orientation mismatch")
        hits = matched_indices(s["spans_840"], row["pairs"], row["width"])
        n = len(s["spans_840"])
        counts = dict(total=n, found=len(hits), reported=len(row["pairs"]), old=row["old"],
                      old_found=sum(i < row["old"] for i in hits))
        totals.update(counts)
        pages.append(dict(id=s["id"], **counts))
    return dict(sample_pages=len(sample), latest=metrics(totals["old_found"], totals["total"], totals["old"]),
                adaptive=metrics(totals["found"], totals["total"], totals["reported"]), pages=pages)


def review(pairs, labels):
    """Keep the all-pages precision audit separate from sampled recall."""
    result = {}
    for name, previous in (("latest", True), ("adaptive", None), ("additional", False)):
        candidates = [p for p in pairs if previous is None or p["previous"] == previous]
        answers = [p for p in labels if previous is None or p["previous"] == previous]
        counts = verified_pairs(candidates, answers)
        counts["precision_pct"] = 100*counts["correct"]/len(answers) if answers else None
        result[name] = counts
    return result


def verify(rows, original, raw, previous, current):
    ids = [r["id"] for r in rows]
    if any([p["id"] for p in group] != ids for group in (raw, previous, current)):
        raise ValueError("Wrong page order")
    outputs, reports = [], {}
    for base, old, new in zip(raw, previous, current, strict=True):
        key = base["id"]
        if original[key] != base["markdown"]:
            raise ValueError(f"Read-only output differs from original on {key}")
        if any(old[k] != new[k] for k in ("markdown", "lines", "order")):
            raise ValueError(f"Adaptive output differs from previous version on {key}")
        n = len(old["audit"])
        if (new["audit"][:n] != old["audit"] or len(new["audit"]) != len(new["pairs"])
                or any(p["marker"] is not None for p in new["pairs"][n:])):
            raise ValueError("Old evidence changed or new evidence enabled moving a box")
        reports[key] = dict(old=n, pairs=new["pairs"], width=new["width"], rotation=new["rotation"])
        outputs.append(dict(id=key, baseline=original[key], adaptive_only=base["markdown"],
                            latest=old["markdown"], adaptive=new["markdown"]))
    return outputs, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modern", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Reuse independent reader outputs in the local cache")
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    stem = "thai_quotes_modern" if args.modern else STEM
    root = BASE / stem
    plan = REPORT / f"{stem}_plan.jsonl"
    sample = REPORT / f"{stem}_sample.jsonl"
    fetched = read_rows(root / "pages.jsonl")
    planned = {p[2] for p in read_rows(plan)}
    if len(planned) != (50 if args.modern else 101) or any(p["title"] not in planned for p in fetched):
        raise ValueError("Unexpected page selection")
    extra = [(BASE / STEM, 100)] if args.modern else []
    groups, omitted = dataset(root, additional=PRIOR+extra)
    refs = [r for group in groups for r in group]
    split = json.loads((BASE / "thai_real" / "split.json").read_text())
    for key, size in (("train", 232), ("dev", 64)):
        used = {v.split("_")[-1] for v in split[key]}
        if len(used) != size or not used.isdisjoint(r["id"].split("_")[-1] for r in refs):
            raise ValueError("Overlapping or incomplete visual split")
    original = {r["id"]: r["baseline"] for r in read_rows(root / "original.jsonl")}
    modes = []
    for mode in MODES[1:]:
        path = root / ("previous.jsonl" if mode == "latest" else mode+".jsonl")
        if not args.resume:
            write_jsonl(path, run(root, groups, mode, args.workers))
        modes.append(read_rows(path))
    outputs, reports = verify(refs, original, *modes)
    labels = read_rows(sample)
    selected = {r["id"] for group in groups
                for r in sorted(group, key=lambda r: (-len(re.findall('[“”"]', r["reference"])), r["page"]))[:2]}
    if selected != {r["id"] for r in labels}:
        raise ValueError("Expected two independently annotated pages per document")
    evaluation = measure(labels, reports)
    report, manifest = score(refs, outputs, modes=MODES, book_pair=("latest", "adaptive"))
    report.update(planned=len(planned), fetched=len(fetched), omitted=omitted, verified_pages=len(refs),
                  sample_audit=evaluation, reports_latest=sum(r["old"] for r in reports.values()),
                  reports_adaptive=sum(len(r["pairs"]) for r in reports.values()),
                  plan_sha256=digest(plan.read_bytes()), sample_sha256=digest(sample.read_bytes()),
                  code_sha256=digest(Path("aksonocr_lite/thai_quote_adaptive.py").read_bytes()))
    pairs = [dict(id=k, previous=i < row["old"], **p) for k, row in reports.items()
             for i, p in enumerate(row["pairs"])]
    reviewed = REPORT / f"{stem}_labels.jsonl"
    report.update(visual_audit=review(pairs, read_rows(reviewed)), labels_sha256=digest(reviewed.read_bytes()))
    write_jsonl(root / "predictions.jsonl", outputs)
    args.out.mkdir(exist_ok=True, parents=True)
    write_jsonl(args.out / f"{stem}_pages.jsonl", manifest)
    write_jsonl(args.out / f"{stem}_pairs.jsonl", pairs)
    (args.out / f"{stem}_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n",
                                                   encoding="utf8")
    print(len(refs), len(groups), omitted, report["modes"], evaluation["latest"], evaluation["adaptive"])


if __name__ == "__main__":
    main()
