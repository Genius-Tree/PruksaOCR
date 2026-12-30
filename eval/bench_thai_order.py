"""Paired Thai reading-order benchmark. Only frozen line boxes enter the orderer."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import cv2

from aksonocr_lite import Converter
from aksonocr_lite.thai_names import ThaiNameGuard
from aksonocr_lite.thai_order import reorder
from aksonocr_lite.thai_ornaments import suppress_artifacts
from aksonocr_lite.thai_overlap import _rows, suppress
from aksonocr_lite.thai_repeat import confirm
from eval.bench_thai_consonants import consonant_edits, digest, read_rows
from eval.bench_thai_names import cache_path, capture, load_page, write_jsonl
from eval.bench_thai_ornaments import check_deletions
from eval.bench_thai_overlap import BASE, REPORT, check_noise_rows, dataset, score
from eval.bench_thai_recovery import load_image, run_recovery

MODES = ("baseline", "order_only", "latest", "ordered")
PRIOR = [(BASE / "thai_overlap", 143), (BASE / "thai_ornaments", 171), (BASE / "thai_recovery", 164)]


def verify_permutation(before, page, edits):
    """Check exact line objects, ownership, separators, Markdown and every announced move."""
    if before.lines != page.lines or Counter(before.markdown) != Counter(page.markdown):
        raise ValueError("Line or character content changed")
    expected = list(before.blocks)
    text = before.markdown
    changed = {}
    for edit in edits:
        start, end = edit["start"], edit["end"]
        if edit["kind"] == "fragments":
            matches = [b for b in expected if b.text == text[start:end]]
            if len(matches) != 1:
                raise ValueError("Ambiguous source")
            b = matches[0]
            ids = [i for i in b.line_ids if page.lines[i].text.strip()]
            if ids != edit["before"] or Counter(ids) != Counter(edit["after"]):
                raise ValueError("Changed line membership")
            changed[id(b)] = edit["after"]
            new = next(k for k in page.blocks if sorted(k.line_ids) == sorted(b.line_ids))
            text = text[:start]+new.text+text[end:]
        elif edit["kind"] == "paragraphs":
            i, j = edit["indices"]
            a, b = expected[i], expected[j]
            gap = text[start+len(a.text):end-len(b.text)]
            if j != i+1 or gap not in ("\n", "\n\n"):
                raise ValueError("Non-adjacent paragraphs")
            text = text[:start]+text[end-len(b.text):end]+gap+text[start:start+len(a.text)]+text[end:]
            expected[i], expected[j] = b, a
        else:
            raise ValueError("Unknown move")
    if page.markdown != text:
        raise ValueError("Unrecorded Markdown change")
    for old, new in zip(expected, page.blocks, strict=True):
        if id(old) not in changed:
            if old != new:
                raise ValueError("Unrecorded block change")
            continue
        if (old.label != "text" or old.html or (old.bbox, old.label, old.html) != (new.bbox, new.label, new.html)
                or Counter(old.line_ids) != Counter(new.line_ids) or Counter(old.text) != Counter(new.text)):
            raise ValueError("Block contents changed")
        if [i for row in _rows(new, page.lines) for i in row] != changed[id(old)]:
            raise ValueError("Rendered text does not match the declared permutation")


def checked_order(p):
    before = deepcopy(p)
    edits = reorder(p)
    verify_permutation(before, p, edits)
    return edits


def layout(p):
    return dict(markdown=p.markdown, lines=[l.text for l in p.lines], order=[b.line_ids for b in p.blocks])


def evaluate(root, model, groups, *, collect_ordered=None, collect_filtered=None):
    sha = digest(model.read_bytes())
    if sha != json.loads((REPORT / "thai_recovery_results.json").read_text())["model_sha256"]:
        raise ValueError("Expected the frozen verifier from the recovery experiment")
    reader = Converter(device="cpu")
    guard = ThaiNameGuard()
    predictions, layouts, moves, inherited = [], [], [], []
    counts, prior = Counter(), Counter()
    for group in groups:
        captured = [load_page(cache_path(root, sha, r["sha"]), i) for i, r in enumerate(group)]
        pages = [p for p, _ in captured]
        images = [load_image(root, r, p) for r, p in zip(group, pages, strict=True)]
        base, control, filtered = [], [], []
        for p, image in zip(pages, images, strict=True):
            if any(not hasattr(b, "bbox") for b in p.blocks):
                raise ValueError("Missing geometry. Re-run without --resume.")
            base.append(p.markdown)
            raw = deepcopy(p)
            checked_order(raw)
            control.append(raw.markdown)
            _, numeric = suppress(p, image, reader.rec)
            check_noise_rows(base[-1], p.markdown)
            previous = p.markdown
            _, noise = suppress_artifacts(p, image, reader.rec)
            check_deletions(previous, p.markdown, noise)
            prior["removed_boxes"] += len(numeric)+len(noise)
            filtered.append(p.markdown)
            if collect_filtered is not None:
                collect_filtered(group[p.index]["id"], p, image)
        confirm(captured, guard, bonus=True)
        for p, old in zip(pages, filtered, strict=True):
            consonant_edits(old, p.markdown)
            prior["consonants"] += sum(a != b for a, b in zip(old, p.markdown, strict=True))
        _, additions = run_recovery(pages, images, reader)
        inherited.extend(dict(id=group[e["page"]]["id"], **e) for e in additions)
        for p, r, b, c in zip(pages, group, base, control, strict=True):
            latest = p.markdown
            edits = checked_order(p)
            moves.extend(dict(id=r["id"], **e) for e in edits)
            counts["lines_checked"] += len(p.lines)
            counts["blocks_checked"] += len(p.blocks)
            counts.update(e["kind"] for e in edits)
            counts["line_slots_moved"] += sum(x != y for e in edits if e["kind"] == "fragments"
                                               for x, y in zip(e["before"], e["after"], strict=True))
            predictions.append(dict(id=r["id"], baseline=b, order_only=c, latest=latest, ordered=p.markdown))
            layouts.append(dict(id=r["id"], n=len(edits), **layout(p)))
            if collect_ordered is not None:
                collect_ordered(r["id"], deepcopy(p))
    write_jsonl(root / "predictions.jsonl", predictions)
    write_jsonl(root / "layouts.jsonl", layouts)
    return predictions, layouts, dict(model_sha256=sha, counts=dict(counts), moves=moves,
                                      latest_edits=dict(prior), latest_additions=inherited)


def run_live(root, model, groups):
    reader = Converter(device="cpu", thai_visual_path=str(model), thai_context_names=True,
                       thai_ornaments=True, thai_recovery=True, thai_reading_order=True)
    for group in groups:
        images = (cv2.imread(str(root / r["image"])) for r in group)
        for r, p in zip(group, reader.document(images), strict=True):
            yield dict(id=r["id"], n=sum(a.kind == "thai_order" for a in p.audit_issues), **layout(p))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--recheck", action="store_true", help="Replay the first batch used to diagnose row bridging")
    ap.add_argument("--out", type=Path, default=REPORT)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    verify = ap.add_mutually_exclusive_group()
    verify.add_argument("--verify-live", action="store_true")
    verify.add_argument("--live-results", type=Path)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    split = "thai_order" if args.recheck else "thai_order_final"
    args.root = args.root or BASE / split
    earlier = PRIOR if args.recheck else [*PRIOR, (BASE / "thai_order", 170)]
    groups, omitted = dataset(args.root, additional=earlier)
    refs = [r for group in groups for r in group]
    print("Selected", len(refs), "pages from", len(groups), "books", omitted, flush=True)
    model = REPORT / "thai_visual_real.npz"
    capture(args.root, refs, model, args.workers, args.resume)
    outputs, layouts, details = evaluate(args.root, model, groups)
    if args.verify_live or args.live_results:
        actual = read_rows(args.live_results) if args.live_results else run_live(args.root, model, groups)
        for a, b in zip(actual, layouts, strict=True):
            if a != b:
                raise ValueError(f"Live OCR differs from replay for {b['id']}")
        details["verified_live_pages"] = len(layouts)
    report, manifest = score(refs, outputs, modes=MODES, book_pair=("latest", "ordered"))
    report.update(details, omitted=dict(omitted), fetched=len(read_rows(args.root / "pages.jsonl")),
                  order_code_sha256=digest((REPORT.parent / "aksonocr_lite/thai_order.py").read_bytes()))
    args.out.mkdir(parents=True, exist_ok=True)
    name = "thai_order_recheck" if args.recheck else "thai_order"
    write_jsonl(args.out / f"{name}_pages.jsonl", manifest)
    (args.out / f"{name}_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(report["modes"], report["comparisons"]["ordered_vs_latest"], report["counts"])


if __name__ == "__main__":
    main()
