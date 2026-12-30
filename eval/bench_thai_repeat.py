"""Compare frozen OCR policies on held-out, multi-page Thai Wikisource books."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from itertools import combinations
import json
from pathlib import Path
import re
import time
from urllib.parse import unquote

import cv2
import numpy as np

from aksonocr_lite import Converter
from aksonocr_lite.thai_repeat import _NAME_CONTEXT, confirm
from eval.bench_thai_consonants import consonant_edits, digest, read_rows
from eval.bench_thai_wikisource import compare, substitution_diagnostics

MODES = ("baseline", "consonants", "repeat")
BONUS_MODES = MODES + ("guarded", "bonus")


def book_key(name):
    name = Path(unquote(name).replace("หน้า:", "").replace("_", " ")).stem
    return re.sub(r"\s+", "", re.sub(r" \(\d+\)$", "", name)).casefold()


def selected(args, *, exclusions=()):
    """Exclude prior source books and screen for duplicate IDs, images and transcriptions."""
    import ocrbench_score as scorer
    import pyarrow.parquet as pq
    from rapidfuzz import fuzz, process

    def canon(r):
        return "".join(scorer.norm(r["reference"]).casefold().split())

    wiki = read_rows(args.wiki / "pages.jsonl")
    govt = read_rows(args.govt / "pages.jsonl")
    old = [r for path in sorted((args.bench / "data").glob("*.parquet"))
           for r in pq.read_table(path, columns=["id", "image_sha256", "reference", "source_ref", "set"]).to_pylist()]
    if (len(wiki), len(govt), len(old)) != (300, 401, 415):
        raise ValueError("Incomplete prior data")
    excluded = {book_key(r["book"]) for r in wiki}
    excluded.update(book_key(r["source_ref"].rsplit("/", 1)[0]) for r in old if r["set"] == "old_books")
    ids = {r["id"].rsplit("/", 1)[-1] for r in old + wiki}
    hashes = {digest((args.wiki / r["image"]).read_bytes()) for r in wiki}
    for folder, size in ((args.exclude_previous, 239), (args.exclude_pilot, 154), *exclusions):
        if not folder:
            continue
        previous = read_rows(folder / "pages.jsonl")
        if len(previous) != size:
            raise ValueError(f"Need all {size} pages from {folder}")
        excluded.update(book_key(r["book"]) for r in previous)
        hashes.update(digest((folder / r["image"]).read_bytes()) for r in previous)
        ids.update(r["id"].split("_")[-1] for r in previous)
        wiki.extend(previous)
    # Proofread level can change between snapshots, page IDs stay the same.
    ids.update(i.split("_")[-1] for i in list(ids) if i.startswith(("ws3_", "ws4_")))
    hashes.update(r["id"] for r in govt)
    hashes.update(r["image_sha256"] for r in old)
    texts = list(map(canon, old + wiki + govt))
    # A single gazette scan can be catalogued under two distinct document
    # titles. Reject its entire book before allowing any page to serve as evidence.
    candidates = read_rows(args.root / "pages.jsonl")
    for r in candidates:
        r["sha"] = digest((args.root / r["image"]).read_bytes())
        if r["id"].split("_")[-1] in ids or r["sha"] in hashes:
            excluded.add(book_key(r["book"]))
    for r in candidates:
        r["canonical"] = canon(r)
        if process.extractOne(r["canonical"], texts, scorer=fuzz.ratio, score_cutoff=98):
            excluded.add(book_key(r["book"]))
    books, omitted = defaultdict(list), Counter()
    new_texts = []
    for r in candidates:
        sha, text = r["sha"], r.pop("canonical")
        if r["quality"] != (3 if args.exclude_previous else 4) or not text:
            raise ValueError(r["id"])
        if book_key(r["book"]) in excluded:
            omitted["overlapping_book"] += 1
            continue
        if r["id"] in ids or sha in hashes:
            omitted["duplicate_page"] += 1
            continue
        if process.extractOne(text, new_texts, scorer=fuzz.ratio, score_cutoff=98):
            omitted["near_duplicate_text"] += 1
            continue
        ids.add(r["id"])
        hashes.add(sha)
        new_texts.append(text)
        books[r["book"]].append(r)
    omitted["single_page_book"] = sum(len(rows) == 1 for rows in books.values())
    return [sorted(rows, key=lambda r: r["page"]) for rows in books.values() if len(rows) > 1], omitted


def _init(model):
    global ocr
    cv2.setNumThreads(1)
    ocr = Converter(device="cpu", thai_visual_path=str(model), thai_repeat=True)


def _book(task):
    # No reference text is passed to OCR or the repetition check.
    paths, output, bonus, old_output = task
    cached = None
    if old_output is not None:
        cached = {row["id"]: row for row in json.loads(old_output.read_text())["rows"]}
    pending, preds = [], []
    for index, (key, path) in enumerate(paths):
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(path)
        page, records = ocr._capture(ocr._page, img.copy(), index=index)
        pending.append((page, records))
        if cached is not None:
            if cached[key]["baseline"] != page.markdown:
                raise ValueError(f"Baseline mismatch for {key}")
            latest = cached[key]["consonants"]
        elif not bonus or any(obs and obs.trial for obs in records.values()) or None in records.values():
            latest = ocr._page(img, index=index).markdown
        else:
            latest = page.markdown
        preds.append(dict(id=key, baseline=page.markdown, consonants=latest))
    if bonus:
        for mode in ("guarded", "bonus"):
            extra = [(deepcopy(page), records) for page, records in pending]
            counts = confirm(extra, ocr._repeat_words, bonus=(mode == "bonus"))
            for pred, (page, _) in zip(preds, extra):
                pred[mode] = page.markdown
                consonant_edits(pred["baseline"], pred[mode])
    # Reproduce the original strict policy for comparison only. Both shipped
    # policies now check additional honorifics, including short titles.
    historical = copy(ocr._repeat_words)
    historical._name_context = _NAME_CONTEXT.search
    strict = confirm(pending, historical)
    for pred, (page, _) in zip(preds, pending):
        pred["repeat"] = page.markdown
        if cached is not None and cached[pred["id"]]["repeat"] != page.markdown:
            raise ValueError(f"Required-repeat mismatch for {pred['id']}")
        for mode in MODES[1:]:
            consonant_edits(pred["baseline"], pred[mode])
    output.write_text(json.dumps(dict(counts=counts if bonus else strict, rows=preds),
                                 ensure_ascii=False), encoding="utf8")
    return len(paths)


def output_path(root, group, model, bonus=False):
    fp = digest(model.read_bytes()) + "".join(r["sha"] for r in group)
    return root / ("guarded_bonus_runs" if bonus else "runs") / (digest(fp.encode()) + ".json")


def run(args, groups):
    (args.root / ("guarded_bonus_runs" if args.bonus else "runs")).mkdir(exist_ok=True)
    tasks = []
    for group in groups:
        output = output_path(args.root, group, args.model, args.bonus)
        if args.resume and output.exists():
            continue
        cached = output_path(args.root, group, args.model) if args.recheck else None
        tasks.append(([(r["id"], args.root / r["image"]) for r in group], output, args.bonus, cached))
    start = time.monotonic()
    done = 0
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.model,)) as pool:
        for n, count in enumerate(pool.map(_book, tasks), 1):
            done += count
            print(n, "/", len(tasks), "books", done, "pages", round(time.monotonic() - start, 1), flush=True)


def score(args, groups, omitted):
    import ocrbench_score as official
    from rapidfuzz.distance import Levenshtein

    modes = BONUS_MODES if args.bonus else MODES
    refs, preds, counts = [], [], Counter()
    for group in groups:
        data = json.loads(output_path(args.root, group, args.model, args.bonus).read_text(encoding="utf8"))
        if [r["id"] for r in data["rows"]] != [r["id"] for r in group]:
            raise ValueError("Missing or reordered predictions")
        refs.extend(group)
        preds.extend(data["rows"])
        counts.update(data["counts"])
    ids = [r["id"] for r in refs]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Missing or duplicate page IDs")
    for mode in modes[1:]:
        for row in preds:
            consonant_edits(row["baseline"], row[mode])
    if args.bonus:
        # Attribute only genuinely additional substitutions to the relaxed rule.
        # Confirm the new run retained every edit made under the strict rule.
        for row in preds:
            for before, strict, bonus in zip(row["baseline"], row["guarded"], row["bonus"]):
                if strict != before and strict != bonus:
                    raise ValueError(f"Lost a previously confirmed edit on {row['id']}")
    truth = [official.norm(r["reference"]) for r in refs]
    names, books = np.unique([r["book"] for r in refs], return_inverse=True)
    sizes = np.bincount(books)
    report = {
        "pages": len(ids), "books": len(groups), "omitted": dict(omitted),
        "model_sha256": digest(args.model.read_bytes()),
        "page_ids_sha256": digest("\n".join(sorted(ids)).encode()),
        "reference_chars": sum(map(len, truth)), "raw_pages_checked": len(preds),
        "eligible_line_decisions": dict(counts), "modes": {}, "comparisons": {},
        "isolated_edits_vs_baseline": {},
    }
    if args.bonus:
        extra = substitution_diagnostics(
            (r["id"], ref, r["guarded"], r["bonus"]) for r, ref in zip(preds, truth))
        if sum(extra["base"].values()) != counts["without_witness"]:
            raise ValueError("The new corrections do not match the witness counts")
        report["additional_consonant_edits_vs_guarded"] = extra["base"]
        # Offsets refer to unnormalized Markdown. Keep this audit independent
        # of the human transcription, which may disagree with the scan.
        report["bonus_edits"] = [
            {"id": row["id"], "offset": j, "from": a, "to": b,
             "has_witness": row["guarded"][j] == b}
            for row in preds for j, (a, b) in enumerate(zip(row["baseline"], row["bonus"]))
            if a != b
        ]
        if len(report["bonus_edits"]) != counts["accepted"]:
            raise ValueError("Accepted proposals do not match raw Markdown edits")
    errors = {}
    for mode in modes:
        output = [official.norm(r[mode]) for r in preds]
        cer = np.array([official.cer(t, o) for t, o in zip(truth, output)])
        errors[mode] = cer
        report["modes"][mode] = {
            "accuracy_pct": 100 * (1 - float(cer.mean())),
            "equal_book_accuracy_pct": 100 * (1 - float((np.bincount(books, weights=cer) / sizes).mean())),
            "edit_distance": sum(Levenshtein.distance(t, o) for t, o in zip(truth, output)),
        }
        if mode != "baseline":
            report["isolated_edits_vs_baseline"][mode] = substitution_diagnostics(
                (r["id"], ref, r["baseline"], r[mode]) for r, ref in zip(preds, truth))
    for a, b in combinations(modes, 2):
        diff = compare(errors[a], errors[b], books, sum(r[a] != r[b] for r in preds))
        effects = 100 * np.bincount(books, weights=errors[a] - errors[b])
        diff.update(better_books=int((effects > 0).sum()), worse_books=int((effects < 0).sum()))
        if len(groups) > 1:
            reduced = (effects.sum() - effects) / (len(ids) - sizes)
            j = int(np.argmax(np.abs(reduced - diff["delta_pp"])))
            diff["leave_one_book_out"] = dict(most_influential=str(names[j]),
                                              delta_pp_without_it=float(reduced[j]),
                                              range_pp=[float(reduced.min()), float(reduced.max())])
        report["comparisons"][f"{b}_vs_{a}"] = diff
    report["changed_pages"] = {
        p["id"]: {"book": refs[i]["book"], "page": refs[i]["page"],
                  "cer": {m: float(errors[m][i]) for m in modes}}
        for i, p in enumerate(preds) if len({p[m] for m in modes}) > 1
    }
    if args.manifest:
        with args.manifest.open("w", encoding="utf8") as out:
            for r in refs:
                fields = {k: r[k] for k in ("id", "title", "sha")}
                fields["reference_sha256"] = digest(r["reference"].encode())
                out.write(json.dumps(fields, ensure_ascii=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/thai_repeat"))
    parser.add_argument("--wiki", type=Path, default=Path(".cache/wikisource_oldbooks"))
    parser.add_argument("--bench", type=Path, default=Path("../AksonOCR-Lite/.cache/openthaibench_v1"))
    parser.add_argument("--govt", type=Path, default=Path(".cache/thai_consonants"))
    parser.add_argument("--model", type=Path, default=Path("eval/thai_visual_real.npz"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="reuse completed books in the same experiment")
    parser.add_argument("--bonus", action="store_true", help="include the soft repeat policy")
    parser.add_argument("--recheck", action="store_true", help="verify the previous run and reuse its consonant arm")
    parser.add_argument("--exclude-previous", type=Path, help="evaluate new level-3 books disjoint from prior scans")
    parser.add_argument("--exclude-pilot", type=Path, help="also exclude books from the level-3 pilot")
    parser.add_argument("--score", action="store_true")
    parser.add_argument("--manifest", type=Path, help="write source titles and checksums when scoring")
    args = parser.parse_args()
    groups, omitted = selected(args)
    if args.score:
        print(json.dumps(score(args, groups, omitted), ensure_ascii=False, indent=2))
    else:
        print("books", len(groups), "pages", sum(map(len, groups)), "omitted", omitted, flush=True)
        run(args, groups)
