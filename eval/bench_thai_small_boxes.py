"""Evaluate raised-marker placement against raw, layout-only and full prior OCR."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from itertools import pairwise
import json
from pathlib import Path
import re
from statistics import median

import cv2

from aksonocr_lite import Converter
from aksonocr_lite.thai_order import _Box, _THAI
from aksonocr_lite.thai_overlap import _plain_blocks
from aksonocr_lite.thai_segmentation import segment
from aksonocr_lite.thai_small_boxes import _MARKER, _target, place_small_boxes
from eval.analyze_thai_errors import char_type
from eval.bench_thai_consonants import digest, read_rows
from eval.bench_thai_names import cache_path, capture, load_page, write_jsonl
from eval.bench_thai_order import BASE, REPORT, checked_order, dataset, evaluate as previous, layout, score
from eval.bench_thai_segmentation import EXCLUDE, verify

MODES = ("baseline", "small_only", "layout", "layout_small", "latest", "small")
PRIOR = [*EXCLUDE, (BASE / "thai_segmentation", 141)]
COHORTS = {"random": ("thai_small_boxes", 240), "minutes": ("thai_small_minutes", 80)}


def review_candidates(page, key):
    """Find right-edge candidates before row and name vetoes, for separate image review."""
    for _, _, _, rows in _plain_blocks(page):
        ids = sum(rows, [])
        boxes = [_Box(i, *page.lines[i].bbox, len(_THAI.findall(page.lines[i].text))) for i in ids]
        heights = [b.h for b in boxes if b.thai >= 2]
        if not heights:
            continue
        h = median(heights)
        for pos, q in enumerate(boxes):
            if _MARKER.fullmatch(page.lines[q.idx].text.strip()):
                t = _target(q, boxes, h)
                if t is not None and pos < ids.index(t.idx):
                    yield dict(id=key, marker=q.idx, host=t.idx)


def check_moves(old, page, edits):
    """Replay from the prior page. Even the count of each separator must match."""
    verify(old, page, edits)
    if Counter(old.markdown) != Counter(page.markdown):
        raise ValueError("Character or separator inventory changed")
    for edit in edits:
        before, after = (sum(edit[key], []) for key in ("before", "after"))
        moved = set()
        for marker, host in edit["moves"]:
            if (marker in moved or not re.fullmatch(r"""[0-9๐-๙]{1,3}|[⁰¹²³⁴⁵⁶⁷⁸⁹*†‡'”’"]{1,2}""",
                                                   old.lines[marker].text.strip())
                    or before.index(marker) >= before.index(host)
                    or after.index(marker) != after.index(host)+1):
                raise ValueError("Unverified marker or placement")
            moved.add(marker)
        if not moved or [i for i in before if i not in moved] != [i for i in after if i not in moved]:
            raise ValueError("Non-marker reading order changed")
        edges = set(pairwise(after))
        for a, b in pairwise(before):
            if (a, b) not in edges and all(re.search("[ก-ฮ]", old.lines[i].text) for i in (a, b)):
                raise ValueError("Interrupted adjacent Thai boxes")


def apply_checked(page, key, mode, counts, moves):
    before = deepcopy(page)
    edits = place_small_boxes(page)
    check_moves(before, page, edits)
    stats = counts[mode]
    stats["lines_checked"] += len(page.lines)
    stats["blocks_checked"] += len(page.blocks)
    stats["changed_blocks"] += len(edits)
    stats["changed_pages"] += bool(edits)
    stats["markers_moved"] += sum(len(e["moves"]) for e in edits)
    stats.update(char_type(c) for c in before.markdown)
    moves[mode].extend(dict(id=key, **e) for e in edits)
    if edits and place_small_boxes(deepcopy(page)):
        raise ValueError(f"Non-idempotent placement on {key}")
    return page.markdown, sum(len(e["moves"]) for e in edits)


def evaluate(root, groups, model):
    ordered = {}
    predictions, _, prior = previous(root, model, groups, collect_ordered=ordered.__setitem__)
    counts = {k: Counter() for k in ("small_only", "layout_small", "small")}
    moves = {k: [] for k in counts}
    refs = [r for group in groups for r in group]
    outputs, layouts, review = [], [], []
    for r, row in zip(refs, predictions, strict=True):
        key = r["id"]
        latest = ordered.pop(key)
        raw, _ = load_page(cache_path(root, prior["model_sha256"], r["sha"]), 0)
        if key != row["id"] or raw.markdown != row["baseline"] or latest.markdown != row["ordered"]:
            raise ValueError("Mismatched OCR snapshots")
        out = dict(id=key, baseline=raw.markdown)
        out["small_only"], _ = apply_checked(deepcopy(raw), key, "small_only", counts, moves)
        raw.width, raw.height = latest.width, latest.height
        checked_order(raw)
        for page, control, treatment in ((raw, "layout", "layout_small"), (latest, "latest", "small")):
            old = deepcopy(page)
            edits = segment(page)
            verify(old, page, edits)
            out[control] = page.markdown
            if control == "latest":
                review.extend(review_candidates(page, key))
            out[treatment], n = apply_checked(page, key, treatment, counts, moves)
        layouts.append(dict(id=key, n=n, **layout(latest)))
        outputs.append(out)
    write_jsonl(root / "predictions.jsonl", outputs)
    write_jsonl(root / "layouts.jsonl", layouts)
    return outputs, layouts, dict(counts=counts, moves=moves, review=review, model_sha256=prior["model_sha256"],
                                  inherited_edits=prior["latest_edits"], inherited_additions=prior["latest_additions"])


def run_live(root, model, groups):
    reader = Converter(device="cpu", thai_visual_path=str(model), thai_context_names=True, thai_ornaments=True,
                       thai_recovery=True, thai_reading_order=True, thai_line_segmentation=True, thai_small_boxes=True)
    for group in groups:
        images = (cv2.imread(str(root / r["image"])) for r in group)
        for r, page in zip(group, reader.document(images), strict=True):
            yield dict(id=r["id"], n=sum(a.kind == "thai_small_boxes" for a in page.audit_issues), **layout(page))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=COHORTS, default="random")
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--original", type=Path)
    v = parser.add_mutually_exclusive_group()
    v.add_argument("--live-results", type=Path)
    v.add_argument("--verify-live", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    stem, planned = COHORTS[args.cohort]
    root = BASE / stem
    exclude = list(PRIOR)
    if args.cohort == "minutes":
        exclude.append((BASE / "thai_small_boxes", 172))
    groups, omitted = dataset(root, additional=exclude)
    refs = [r for g in groups for r in g]
    fetched = read_rows(root / "pages.jsonl")
    plan_path = REPORT / f"{stem}_plan.jsonl"
    plan = read_rows(plan_path)
    titles = {r[2] for r in plan}
    if (len(titles) != planned or len(plan) != planned or any(r["title"] not in titles for r in fetched)):
        raise ValueError("Unplanned cohort")
    print("Selected", len(refs), "scans from", len(groups), "books", omitted, flush=True)
    model = REPORT / "thai_visual_real.npz"
    capture(root, refs, model, args.workers, args.resume)
    outputs, layouts, details = evaluate(root, groups, model)
    if args.original:
        original = {r["id"]: r["baseline"] for r in read_rows(args.original)}
        if any(original[r["id"]] != r["baseline"] for r in outputs):
            raise ValueError("Raw baseline differs from original")
        details["verified_original_pages"] = len(refs)
    if args.live_results or args.verify_live:
        actual = read_rows(args.live_results) if args.live_results else run_live(root, model, groups)
        for a, b in zip(actual, layouts, strict=True):
            if a != b:
                raise ValueError(f"Converter output differs from replay for {b['id']}")
        details["verified_live_pages"] = len(refs)
    report, manifest = score(refs, outputs, modes=MODES, book_pair=("latest", "small"))
    report.update(details, cohort=args.cohort, planned=planned, fetched=len(fetched), omitted=dict(omitted),
                  code_sha256={m: digest((REPORT.parent / f"aksonocr_lite/{m}.py").read_bytes())
                               for m in ("thai_segmentation", "thai_small_boxes")},
                  plan_sha256=digest(plan_path.read_bytes()))
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / f"{stem}_pages.jsonl", manifest)
    (args.out / f"{stem}_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n",
                                                  encoding="utf8")
    print(report["modes"], report["comparisons"]["small_vs_latest"], report["counts"]["small"])


if __name__ == "__main__":
    main()
