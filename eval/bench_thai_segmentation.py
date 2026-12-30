"""Book-held-out test for regrouping intact Thai boxes, including a separate visual audit."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from itertools import combinations
import json
from pathlib import Path
import re

import cv2

from aksonocr_lite import Converter
from aksonocr_lite.thai_overlap import _rows
from aksonocr_lite.thai_segmentation import segment
from eval.bench_thai_consonants import digest, read_rows
from eval.bench_thai_names import cache_path, capture, load_page, write_jsonl
from eval.bench_thai_order import BASE, REPORT, PRIOR, dataset, evaluate as previous, layout, score

MODES = ("baseline", "segment_only", "latest", "segmented")
EXCLUDE = [*PRIOR, (BASE / "thai_order", 170), (BASE / "thai_order_final", 107)]


def verify(old, page, changes):
    """Replay from old boxes alone. Check raw strings before normalizing any text."""
    if old.lines != page.lines or len(old.blocks) != len(page.blocks):
        raise ValueError("Existing line changed or block lost")
    text = old.markdown
    pending = {e["start"]: e for e in changes}
    if len(pending) != len(changes):
        raise ValueError("Duplicate change")
    for a, b in zip(old.blocks, page.blocks, strict=True):
        if a == b:
            continue
        if a.label != "text" or a.html or old.markdown.count(a.text) != 1:
            raise ValueError("Unmapped edit")
        start = old.markdown.index(a.text)
        e = pending.pop(start)
        if e["end"] != start+len(a.text) or _rows(a, old.lines) != e["before"]:
            raise ValueError("Wrong source mapping")
        if (Counter(a.line_ids) != Counter(b.line_ids)
                or _rows(b, page.lines) != e["after"]
                or Counter(i for row in e["before"] for i in row) != Counter(i for row in e["after"] for i in row)):
            raise ValueError("Box membership changed")
        new = "\n".join(" ".join(old.lines[i].text for i in row) for row in e["after"])
        if new != b.text or len(a.text) != len(new):
            raise ValueError("Unaccounted text or separator")
        expected = deepcopy(a)
        expected.line_ids, expected.text = b.line_ids, new
        if expected != b:
            raise ValueError("Changed layout metadata")
        text = text[:start]+new+text[e["end"]:]
    if (pending or text != page.markdown or
            Counter(old.markdown.replace("\n", " ")) != Counter(page.markdown.replace("\n", " "))):
        raise ValueError("Output contains changes outside the declared partition")


def _pairs(rows, lines):
    """Unordered membership pairs of substantial Thai boxes, independent of reading order."""
    pairs = set()
    for row in rows:
        ids = sorted(i for i in row if len(re.findall("[ก-ฮ]", lines[i].text)) >= 2)
        pairs.update(combinations(ids, 2))
    return pairs


def audit_pairs(changes, lines):
    result = []
    for edit in changes:
        old, new = (_pairs(edit[k], lines) for k in ("before", "after"))
        for pair in sorted(old ^ new):
            result.append(dict(pair=list(pair), same_before=pair in old, same_after=pair in new))
    return result


def summarize_labels(rows, labels):
    key = lambda row: (row["id"], *row["pair"])
    answers = {key(row): row["same_row"] for row in labels}
    if (len(answers) != len(labels) or len(answers) != len(rows) or set(answers) != set(map(key, rows))
            or any(v is not None and not isinstance(v, bool) for v in answers.values())):
        raise ValueError("Expected one boolean or null verdict per changed pair")
    scored = [r for r in rows if answers[key(r)] is not None]
    return dict(total=len(rows), ambiguous=len(rows)-len(scored),
                correct_before=sum(r["same_before"] == answers[key(r)] for r in scored),
                correct_after=sum(r["same_after"] == answers[key(r)] for r in scored))


def evaluate(root, model, groups):
    frozen = {}
    pred, _, inherited = previous(root, model, groups, collect_ordered=frozen.__setitem__)
    outputs, layouts, changes, pairs = [], [], [], []
    counts = Counter()
    refs = [r for group in groups for r in group]
    for r, row in zip(refs, pred, strict=True):
        key = r["id"]
        raw, _ = load_page(cache_path(root, inherited["model_sha256"], r["sha"]), 0)
        old = deepcopy(raw)
        control = segment(raw)
        verify(old, raw, control)
        page = frozen[key]
        before = deepcopy(page)
        edits = segment(page)
        verify(before, page, edits)
        counts["lines_checked"] += len(page.lines)
        counts["blocks_checked"] += len(page.blocks)
        counts["changed_blocks"] += len(edits)
        counts["reordered_pages"] += any(sum(e["before"], []) != sum(e["after"], []) for e in edits)
        for e in edits:
            counts["rows_before_in_changed_blocks"] += len(e["before"])
            counts["rows_after_in_changed_blocks"] += len(e["after"])
            counts["moved_slots"] += sum(a != b for a, b in zip(sum(e["before"], []), sum(e["after"], []), strict=True))
        pairs.extend(dict(id=key, **pair) for pair in audit_pairs(edits, page.lines))
        changes.extend(dict(id=key, **edit) for edit in edits)
        outputs.append(dict(id=key, baseline=row["baseline"], segment_only=raw.markdown,
                            latest=row["ordered"], segmented=page.markdown))
        layouts.append(dict(id=key, n=len(edits), **layout(page)))
    write_jsonl(root / "predictions.jsonl", outputs)
    write_jsonl(root / "layouts.jsonl", layouts)
    write_jsonl(root / "pairs.jsonl", [dict(id=r["id"], pair=r["pair"]) for r in pairs])
    return outputs, layouts, dict(counts=dict(counts), moves=changes, changed_pairs=pairs,
                                  latest_edits=inherited["latest_edits"], latest_additions=inherited["latest_additions"],
                                  model_sha256=inherited["model_sha256"])


def run_live(root, model, groups):
    reader = Converter(device="cpu", thai_visual_path=str(model), thai_context_names=True,
                       thai_ornaments=True, thai_recovery=True, thai_reading_order=True, thai_line_segmentation=True)
    for group in groups:
        images = (cv2.imread(str(root / r["image"])) for r in group)
        for r, p in zip(group, reader.document(images), strict=True):
            yield dict(id=r["id"], n=sum(a.kind == "thai_segmentation" for a in p.audit_issues), **layout(p))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "thai_segmentation")
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--original", type=Path)
    parser.add_argument("--labels", type=Path)
    v = parser.add_mutually_exclusive_group()
    v.add_argument("--verify-live", action="store_true")
    v.add_argument("--live-results", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    groups, omitted = dataset(args.root, additional=EXCLUDE)
    refs = [r for g in groups for r in g]
    print("Selected", len(refs), "scans from", len(groups), "books", omitted, flush=True)
    model = REPORT / "thai_visual_real.npz"
    capture(args.root, refs, model, args.workers, args.resume)
    outputs, layouts, details = evaluate(args.root, model, groups)
    if args.verify_live or args.live_results:
        actual = read_rows(args.live_results) if args.live_results else run_live(args.root, model, groups)
        for a, b in zip(actual, layouts, strict=True):
            if a != b:
                raise ValueError(f"Live segmentation differs from replay for {b['id']}")
        details["verified_live_pages"] = len(layouts)
    if args.original:
        original = {r["id"]: r["baseline"] for r in read_rows(args.original)}
        if any(r["baseline"] != original[r["id"]] for r in outputs):
            raise ValueError("Unmodified OCR does not match the baseline")
        details["verified_original_pages"] = len(outputs)
    if args.labels:
        details["visual_audit"] = summarize_labels(details["changed_pairs"], read_rows(args.labels))
    report, manifest = score(refs, outputs, modes=MODES, book_pair=("latest", "segmented"))
    report.update(details, omitted=dict(omitted), fetched=len(read_rows(args.root / "pages.jsonl")),
                  segmentation_sha256=digest((REPORT.parent / "aksonocr_lite/thai_segmentation.py").read_bytes()))
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "thai_segmentation_pages.jsonl", manifest)
    (args.out / "thai_segmentation_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    print(report["modes"], report["comparisons"]["segmented_vs_latest"], report["counts"])


if __name__ == "__main__":
    main()
