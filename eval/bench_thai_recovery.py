"""Paired recovery benchmark and a separate, controlled missing-row challenge."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re
import unicodedata

import cv2

from aksonocr_lite import Converter
from aksonocr_lite.orient import rotate
from aksonocr_lite.thai_names import ThaiNameGuard
from aksonocr_lite.thai_ornaments import suppress_artifacts
from aksonocr_lite.thai_overlap import _rows, suppress
from aksonocr_lite.thai_recovery import propose, recover
from aksonocr_lite.thai_repeat import confirm
from eval.bench_thai_consonants import consonant_edits, digest, read_rows
from eval.bench_thai_names import cache_path, capture, load_page, write_jsonl
from eval.bench_thai_ornaments import check_deletions
from eval.bench_thai_overlap import BASE, REPORT, check_noise_rows, dataset, score

MODES = ("baseline", "latest", "recovery")


def omission_diagnostics(refs, outputs):
    """Post-score alignment only. A deletion need not indicate missing ink."""
    import ocrbench_score as official
    from rapidfuzz.distance import Levenshtein as Lev
    from eval.analyze_thai_errors import char_type

    counts = Counter()
    for ref, out in zip(refs, outputs, strict=True):
        gold, ocr = official.norm(ref["reference"]), official.norm(out["latest"])
        for op, i, j, a, b in Lev.opcodes(gold, ocr):
            if op == "equal":
                continue
            counts[op] += max(j-i, b-a)
            if op != "delete":
                continue
            gap = gold[i:j]
            counts["deleted_periods"] += gap.count(".")
            if j-i >= 8 and sum(char_type(c) == "consonant" for c in gap) >= 5:
                counts["long_thai_runs"] += 1
                key = _compact(gap)
                if key in _compact(ocr):
                    counts["also_in_ocr"] += 1
                    if _compact(gold).count(key) == 1:
                        counts["unique_in_reference"] += 1
        marks = ["".join(c for c in out[k] if char_type(c) in ("vowel", "tone", "other_thai_mark"))
                 for k in ("baseline", "latest")]
        if marks[0] != marks[1]:
            raise ValueError(f"Existing Thai vowels or marks changed on {out['id']}")
    return dict(counts)


def _compact(text):
    return "".join(str(int(c)) if c.isdecimal() else c for c in unicodedata.normalize("NFC", text).casefold()
                   if c.isalnum() or unicodedata.category(c).startswith("M"))


def verify_additions(before, pages, edits):
    """Replay in insertion order. Invert exactly and reject reuse anywhere in the document."""
    rendered = list(before)
    for e in edits:
        i, pos, added = e["page"], e["offset"], e["inserted"]
        key = _compact(added)
        if not key or any(key in _compact(t) for t in before + rendered):
            raise ValueError("Duplicated existing content")
        old = rendered[i]
        if not 0 <= pos <= len(old) or (pos and pos < len(old) and
                                       not (old[pos].isspace() or old[pos-1].isspace())):
            raise ValueError("Split existing text")
        rendered[i] = old[:pos]+added+old[pos:]
    if rendered != [p.markdown for p in pages]:
        raise ValueError("Unrecorded edit")
    for e in reversed(edits):
        i, pos, added = e["page"], e["offset"], e["inserted"]
        rendered[i] = rendered[i][:pos]+rendered[i][pos+len(added):]
    if rendered != before:
        raise ValueError("Original OCR cannot be recovered")


def mask_one(page):
    """Hide a single interior OCR row and its entire box. Use no reference text."""
    candidates = []
    for bi, block in enumerate(page.blocks):
        if block.label != "text" or block.html or not block.text or page.markdown.count(block.text) != 1:
            continue
        rows = _rows(block, page.lines)
        for n in range(1, len(rows)-1):
            if len(rows[n]) != 1:
                continue
            i = rows[n][0]
            line = page.lines[i]
            if len(re.findall("[ก-ฮ]", line.text)) < 10 or page.markdown.count(line.text) != 1:
                continue
            if sum(b.line_ids.count(i) for b in page.blocks) != 1:
                continue
            candidates.append((abs(n-len(rows)/2), bi, n, i))
    if not candidates:
        return None
    _, bi, n, i = min(candidates)
    block = page.blocks[bi]
    old = block.text
    parts = old.split("\n")
    position = page.markdown.index(old) + sum(len(s)+1 for s in parts[:n])
    hidden = parts.pop(n)
    block.text = "\n".join(parts)
    page.markdown = page.markdown.replace(old, block.text, 1)
    page.lines.pop(i)
    for b in page.blocks:
        b.line_ids = [k-int(k > i) for k in b.line_ids if k != i]
    return position, hidden


def load_image(root, row, page):
    image = cv2.imread(str(root / row["image"]))
    if image is None:
        raise ValueError(row["id"])
    image = rotate(image, page.rotation)
    page.height, page.width = image.shape[:2]
    return image


def run_recovery(pages, images, reader):
    counts, proposals = Counter(), []
    for page, image in zip(pages, images, strict=True):
        candidates, stats = propose(page, image, reader.det, reader.rec)
        proposals.append(candidates)
        counts.update(stats)
    before = [p.markdown for p in pages]
    lines = [[l.text for l in p.lines] for p in pages]
    stats, changes = recover(pages, proposals)
    counts.update(stats)
    verify_additions(before, pages, changes)
    for p, old in zip(pages, lines, strict=True):
        if [l.text for l in p.lines[:len(old)]] != old:
            raise ValueError("Changed an existing OCR line")
    return counts, changes


def challenge(pages, images, reader, group):
    import ocrbench_score as official
    from rapidfuzz.distance import Levenshtein as Lev
    masked = deepcopy(pages)
    hidden = [mask_one(p) for p in masked]
    inputs = [p.markdown for p in masked]
    counts, edits = run_recovery(masked, images, reader)
    results = []
    for i, info in enumerate(hidden):
        if not info:
            continue
        pos, text = info
        additions = [e["inserted"] for e in edits if e["page"] == i and e["offset"] == pos]
        if len(additions) > 1:
            raise ValueError("Multiple edits at a single location")
        restored = additions[0] if additions else ""
        gold = official.norm(group[i]["reference"])
        old = inputs[i]
        new = masked[i].markdown  # Include any wrong-position insertions in the score.
        gain = Lev.distance(gold, official.norm(old))-Lev.distance(gold, official.norm(new))
        results.append(dict(id=group[i]["id"], restored=bool(restored), exact=restored == text+"\n",
                            in_reference=bool(restored) and official.norm(restored) in gold,
                            other_insertions=sum(e["page"] == i and e["offset"] != pos for e in edits),
                            gain=gain, hidden_sha256=digest(text.encode())))
    return results, counts


def evaluate(root, model, groups):
    model_hash = digest(model.read_bytes())
    if model_hash != json.loads((REPORT / "thai_ornaments_results.json").read_text())["model_sha256"]:
        raise ValueError("Verifier differs from the latest experiment")
    reader = Converter(device="cpu")
    guard = ThaiNameGuard()
    outputs, edits, controlled, substitutions, removals = [], [], [], [], []
    total, names, simulated_counts = Counter(), Counter(), Counter()
    for group in groups:
        captured = [load_page(cache_path(root, model_hash, r["sha"]), i) for i, r in enumerate(group)]
        pages = [p for p, _ in captured]
        if any(not hasattr(b, "bbox") for p in pages for b in p.blocks):
            raise ValueError("Missing layout coordinates. Re-run without --resume.")
        images = [load_image(root, r, p) for r, p in zip(group, pages, strict=True)]
        base = [p.markdown for p in pages]
        for p, image, r in zip(pages, images, group, strict=True):
            _, numeric = suppress(p, image, reader.rec)
            check_noise_rows(base[p.index], p.markdown)
            before = p.markdown
            _, noise = suppress_artifacts(p, image, reader.rec)
            check_deletions(before, p.markdown, noise)
            removals.extend(dict(id=r["id"], **box) for box in numeric + noise)
        filtered = [p.markdown for p in pages]
        names.update(confirm(captured, guard, bonus=True))
        latest = [p.markdown for p in pages]
        for r, a, b in zip(group, filtered, latest, strict=True):
            consonant_edits(a, b)
            substitutions.extend(dict(id=r["id"], offset=n, source=x, target=y)
                                 for n, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)
        trial_rows, stats = challenge(pages, images, reader, group)
        controlled.extend(trial_rows)
        simulated_counts.update(stats)
        counts, changes = run_recovery(pages, images, reader)
        total.update(counts)
        edits.extend(dict(id=group[e["page"]]["id"], **e) for e in changes)
        for r, b, t, p in zip(group, base, latest, pages, strict=True):
            outputs.append(dict(id=r["id"], baseline=b, latest=t, recovery=p.markdown))
    write_jsonl(root / "predictions.jsonl", outputs)
    trial = dict(pages=len(controlled), restored=sum(r["restored"] for r in controlled),
                 in_reference=sum(r["in_reference"] for r in controlled),
                 other_insertions=sum(r["other_insertions"] for r in controlled), counts=dict(simulated_counts),
                 exact=sum(r["exact"] for r in controlled), better=sum(r["gain"] > 0 for r in controlled),
                 worse=sum(r["gain"] < 0 for r in controlled), edits_saved=sum(r["gain"] for r in controlled),
                 rows=controlled)
    for k in ["ink_groups", "redetected", "agreed", "duplicate"]:
        total.setdefault(k, 0)
    return outputs, dict(model_sha256=model_hash, counts=dict(total), additions=edits, simulated=trial,
                         latest_substitutions=substitutions, latest_removals=removals, name_decisions=dict(names))


def verify_live(root, model, groups, outputs):
    live = Converter(device="cpu", thai_visual_path=str(model), thai_context_names=True,
                     thai_ornaments=True, thai_recovery=True)
    expected = {r["id"]: r["recovery"] for r in outputs}
    for group in groups:
        images = (cv2.imread(str(root / r["image"])) for r in group)
        for row, page in zip(group, live.document(images), strict=True):
            if expected.pop(row["id"]) != page.markdown:
                raise ValueError(f"Live output differs from replay on {row['id']}")
    if expected:
        raise ValueError("Missing live predictions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE / "thai_recovery")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-live", action="store_true")
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    model = REPORT / "thai_visual_real.npz"
    groups, omitted = dataset(args.root, additional=[(BASE / "thai_overlap", 143), (BASE / "thai_ornaments", 171)])
    refs = [r for g in groups for r in g]
    print("Selected", len(refs), "scans from", len(groups), "books", omitted, flush=True)
    capture(args.root, refs, model, args.workers, args.resume)
    outputs, details = evaluate(args.root, model, groups)
    if args.verify_live:
        verify_live(args.root, model, groups, outputs)
    report, manifest = score(refs, outputs, modes=MODES, book_pair=("latest", "recovery"))
    report.update(details, omitted=dict(omitted), fetched=len(read_rows(args.root / "pages.jsonl")),
                  latest_alignment=omission_diagnostics(refs, outputs))
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "thai_recovery_pages.jsonl", manifest)
    (args.out / "thai_recovery_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(report["modes"], report["comparisons"]["recovery_vs_latest"], report["counts"])
    print({k: v for k, v in report["simulated"].items() if k != "rows"})


if __name__ == "__main__":
    main()
