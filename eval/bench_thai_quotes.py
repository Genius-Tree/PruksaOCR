"""Paired evaluation of visual quote evidence and optional closing-box order."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import re
from statistics import median

import cv2

from aksonocr_lite import Converter
from aksonocr_lite.thai_quotes import _boxes, _doubles, _opposite, apply_pairs, detect
from aksonocr_lite.thai_segmentation import segment
from aksonocr_lite.thai_small_boxes import place_small_boxes
from eval.analyze_thai_errors import char_type
from eval.bench_thai_consonants import digest, read_rows
from eval.bench_thai_names import cache_path, capture, load_page, write_jsonl
from eval.bench_thai_order import BASE, REPORT, checked_order, dataset, evaluate as previous, layout, score
from eval.bench_thai_recovery import load_image
from eval.bench_thai_segmentation import verify
from eval.bench_thai_small_boxes import PRIOR, check_moves, review_candidates

MODES = ("baseline", "quote_only", "layout", "layout_quotes", "latest", "quotes")
EXCLUDE = [*PRIOR, (BASE / "thai_small_boxes", 172), (BASE / "thai_small_minutes", 64)]


def check_quotes(old, page, edits, pairs):
    """Check text, separators, box membership and evidence for every actual move."""
    verify(old, page, edits)
    if Counter(old.markdown) != Counter(page.markdown):
        raise ValueError("Changed character inventory")
    allowed = {(p.marker, p.host) for p in pairs if p.marker is not None}
    for edit in edits:
        a, b = (sum(edit[k], []) for k in ("before", "after"))
        moved = set()
        for i, j in edit["moves"]:
            if ((i, j) not in allowed or i in moved or a.index(i) >= a.index(j)
                    or b.index(i) != b.index(j)+1 or
                    not re.fullmatch(r"""[0-9๐-๙]{1,3}|[’”'"]{1,2}""", old.lines[i].text.strip())):
                raise ValueError("Unsupported move")
            moved.add(i)
        if not moved or [i for i in a if i not in moved] != [i for i in b if i not in moved]:
            raise ValueError("Body order changed")


def apply_checked(page, pairs, key, mode, stats, moves):
    before = deepcopy(page)
    if apply_pairs(page, pairs) or before.lines != page.lines or before.blocks != page.blocks or before.markdown != page.markdown:
        raise ValueError("Report-only mode modified the page")
    page.audit_issues = []
    page.audit_summary = {}
    edits = apply_pairs(page, pairs, reorder=True)
    check_quotes(before, page, edits, pairs)
    if edits and apply_pairs(deepcopy(page), pairs, reorder=True):
        raise ValueError("Non-idempotent placement")
    counts = stats[mode]
    counts.update(char_type(c) for c in before.markdown)
    counts["lines"] += len(page.lines)
    counts["blocks"] += len(page.blocks)
    counts["pairs"] += len(pairs)
    counts["with_marker"] += sum(p.marker is not None for p in pairs)
    counts["moved"] += sum(len(e["moves"]) for e in edits)
    counts["changed_pages"] += bool(edits)
    moves[mode].extend(dict(id=key, **e) for e in edits)
    return page.markdown


def prior_layout(page):
    before = deepcopy(page)
    verify(before, page, segment(page))
    before = deepcopy(page)
    edits = place_small_boxes(page)
    check_moves(before, page, edits)
    return sum(len(e["moves"]) for e in edits)


def audit(page):
    return [[a.line_id, a.bbox, a.message] for a in page.audit_issues if a.kind == "thai_quote_pair"]


def evaluate(root, groups, model):
    ordered, evidence = {}, {}

    def collect(key, page, image):
        evidence[key] = detect(page, image)

    prior, _, inherited = previous(root, model, groups, collect_ordered=ordered.__setitem__, collect_filtered=collect)
    counts = {k: Counter() for k in ("quote_only", "layout_quotes", "quotes")}
    moves = {k: [] for k in counts}
    results, layouts, pairs, candidates = [], [], [], []
    small_moves = 0
    for r, row in zip((r for g in groups for r in g), prior, strict=True):
        key = r["id"]
        raw, _ = load_page(cache_path(root, inherited["model_sha256"], r["sha"]), 0)
        latest = ordered.pop(key)
        if row["id"] != key or row["baseline"] != raw.markdown or row["ordered"] != latest.markdown:
            raise ValueError("OCR replay mismatch")
        raw_pairs = detect(raw, load_image(root, r, raw))
        result = dict(id=key, baseline=raw.markdown)
        result["quote_only"] = apply_checked(deepcopy(raw), raw_pairs, key, "quote_only", counts, moves)
        checked_order(raw)
        prior_layout(raw)
        result["layout"] = raw.markdown
        result["layout_quotes"] = apply_checked(raw, raw_pairs, key, "layout_quotes", counts, moves)
        small_moves += prior_layout(latest)
        result["latest"] = latest.markdown
        candidates.extend(review_candidates(latest, key))
        observations = evidence.pop(key)
        pairs.extend(dict(id=key, **asdict(p)) for p in observations)
        result["quotes"] = apply_checked(latest, observations, key, "quotes", counts, moves)
        layouts.append(dict(id=key, audit=audit(latest), **layout(latest)))
        results.append(result)
    write_jsonl(root / "predictions.jsonl", results)
    write_jsonl(root / "layouts.jsonl", layouts)
    write_jsonl(root / "pairs.jsonl", pairs)
    return results, layouts, dict(model_sha256=inherited["model_sha256"], counts=counts, moves=moves,
                                  inherited_edits=inherited["latest_edits"], inherited_additions=inherited["latest_additions"],
                                  inherited_small_moves=small_moves, candidates=candidates, pairs=pairs)


def run_live(root, groups, model):
    reader = Converter(device="cpu", thai_visual_path=str(model), thai_context_names=True, thai_ornaments=True,
                       thai_recovery=True, thai_reading_order=True, thai_line_segmentation=True, thai_small_boxes=True,
                       thai_quote_order=True)
    for group in groups:
        images = (cv2.imread(str(root / r["image"])) for r in group)
        for r, page in zip(group, reader.document(images), strict=True):
            yield dict(id=r["id"], audit=audit(page), **layout(page))


def verified_pairs(pairs, labels):
    def key(r):
        return r["id"], tuple(r["opening"]), tuple(r["closing"]), r["host"], r["marker"]
    answers = {key(r): r["matched"] for r in labels}
    if (len(pairs) != len(labels) or len(answers) != len(labels) or set(answers) != set(map(key, pairs))
            or any(v is not None and not isinstance(v, bool) for v in answers.values())):
        raise ValueError("Expected a unique boolean or null label for each detection")
    return dict(total=len(labels), correct=sum(v is True for v in answers.values()),
                wrong=sum(v is False for v in answers.values()), uncertain=sum(v is None for v in answers.values()))


def sample_audit(root, refs, pairs, model_sha, sample):
    """Measure same-row pair recall against independently marked scan positions."""
    by_key = {r["id"]: r for r in refs}
    if not sample or len(set(r["id"] for r in sample)) != len(sample):
        raise ValueError("Missing or duplicated sample")
    reasons = Counter()
    pages = []
    for s in sample:
        key = s["id"]
        r = by_key[key]
        page, _ = load_page(cache_path(root, model_sha, r["sha"]), 0)
        image = load_image(root, r, page)
        if page.rotation or s["width"] != page.width:
            raise ValueError("Unexpected sample orientation or scale")
        h = median(t.h for t in _boxes(page) if t.thai >= 2)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        marks = list(_doubles(mask, h))
        predictions = [p for p in pairs if p["id"] == key]
        hits = 0
        for x, rgt, y in s["spans_840"]:
            def near(rect, expected):
                a, b, c, d = rect
                return (abs((a+c)*420/page.width-expected) <= 8
                        and abs((b+d)*420/page.width-y) <= 8)

            match = next((p for p in predictions if near(p["opening"], x) and near(p["closing"], rgt)), None)
            if match:
                predictions.remove(match)
                hits += 1
                continue
            left = [box for box, opening in marks if opening and near(box, x)]
            right = [box for box, opening in marks if not opening and near(box, rgt)]
            if not left or not right:
                reasons["missing_both" if not left and not right else "missing_one"] += 1
            elif not any(_opposite(a, b, h) for a in left for b in right):
                reasons["incompatible_geometry"] += 1
            else:
                reasons["host_or_pairing"] += 1
        pages.append(dict(id=key, total=len(s["spans_840"]), found=hits, extra=len(predictions)))
    return dict(total=sum(p["total"] for p in pages), found=sum(p["found"] for p in pages),
                misses=dict(reasons), pages=pages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Use the independent name-guard confirmation set")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--original", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--sample", type=Path)
    live = parser.add_mutually_exclusive_group()
    live.add_argument("--live-results", type=Path)
    live.add_argument("--verify-live", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    stem = "thai_quotes_final" if args.final else "thai_quotes"
    args.root = args.root or BASE / stem
    exclude = EXCLUDE + ([(BASE / "thai_quotes", 157)] if args.final else [])
    groups, omitted = dataset(args.root, additional=exclude)
    refs = [r for g in groups for r in g]
    plan = REPORT / f"{stem}_plan.jsonl"
    planned = {r[2] for r in read_rows(plan)}
    fetched = read_rows(args.root / "pages.jsonl")
    if len(planned) != (72 if args.final else 175) or any(r["title"] not in planned for r in fetched):
        raise ValueError("Unplanned page")
    print("Selected", len(refs), "scans from", len(groups), "books", omitted, flush=True)
    model = REPORT / "thai_visual_real.npz"
    capture(args.root, refs, model, args.workers, args.resume)
    outputs, layouts, details = evaluate(args.root, groups, model)
    if args.original:
        original = {r["id"]: r["baseline"] for r in read_rows(args.original)}
        if any(original[r["id"]] != r["baseline"] for r in outputs):
            raise ValueError("Unmodified OCR does not match the baseline")
        details["verified_original_pages"] = len(refs)
    if args.live_results or args.verify_live:
        actual = read_rows(args.live_results) if args.live_results else run_live(args.root, groups, model)
        for a, b in zip(actual, layouts, strict=True):
            if a != b:
                raise ValueError(f"Converter differs from replay for {b['id']}")
        details["verified_live_pages"] = len(refs)
    if args.labels:
        details["visual_audit"] = verified_pairs(details["pairs"], read_rows(args.labels))
    if args.sample:
        details["sample_audit"] = sample_audit(args.root, refs, details["pairs"], details["model_sha256"],
                                               read_rows(args.sample))
    report, manifest = score(refs, outputs, modes=MODES, book_pair=("latest", "quotes"))
    report.update(details, planned=len(planned), plan_sha256=digest(plan.read_bytes()),
                  fetched=len(fetched), omitted=dict(omitted),
                  code_sha256=digest((REPORT.parent / "aksonocr_lite/thai_quotes.py").read_bytes()))
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / f"{stem}_pages.jsonl", manifest)
    (args.out / f"{stem}_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n",
                                                       encoding="utf8")
    print(report["modes"], report["comparisons"]["quotes_vs_latest"], report["counts"]["quotes"])


if __name__ == "__main__":
    main()
