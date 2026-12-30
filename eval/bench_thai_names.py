"""Audit the name veto and compare two Thai repeat-bonus policies on the same scans."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from aksonocr_lite import Converter
from aksonocr_lite.thai_names import ContextThaiWords, ThaiNameGuard, TitleAwareThaiWords
from aksonocr_lite.thai_repeat import Observation, ThaiWords, _readings, _word, confirm
from eval.bench_thai_consonants import consonant_edits, digest, read_rows
from eval.bench_thai_repeat import selected
from eval.bench_thai_wikisource import compare, substitution_diagnostics


class NamesOnly(ThaiNameGuard):
    """Measure the name classifier separately from the compound boundary check."""
    def splits_word(self, original, trial, start, end):
        return False


def _init(model):
    global ocr
    cv2.setNumThreads(1)
    ocr = Converter(device="cpu", thai_visual_path=str(model), thai_repeat_bonus=True)


def _capture(task):
    """Freeze recognition before either policy runs. No transcription is passed in."""
    source, output = task
    image = cv2.imread(str(source))
    if image is None:
        raise ValueError(source)
    page, records = ocr._capture(ocr._page, image, index=0)
    texts = {line.text for line in page.lines}
    snapshot = {
        "markdown": page.markdown, "rotation": int(page.rotation),
        "lines": [dict(text=line.text, bbox=list(map(float, line.bbox))) for line in page.lines],
        "blocks": [dict(label=b.label, html=bool(b.html), text=b.text, line_ids=b.line_ids,
                        bbox=list(map(float, b.bbox)))
                   for b in page.blocks],
        "observations": {k: asdict(v) for k, v in records.items() if k in texts and v},
    }
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf8")
    temp.replace(output)


def cache_path(root, model_hash, sha):
    return root / "readings" / model_hash / f"{sha}.json"


def capture(root, rows, model, workers, resume):
    model_hash = digest(model.read_bytes())
    tasks = []
    for r in rows:
        source = root / r["image"]
        target = cache_path(root, model_hash, digest(source.read_bytes()))
        target.parent.mkdir(exist_ok=True, parents=True)
        if not resume or not target.exists():
            tasks.append((source, target))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(model,)) as pool:
        for i, _ in enumerate(pool.map(_capture, tasks), 1):
            if i % 10 == 0 or i == len(tasks):
                print(f"{i} / {len(tasks)} scans", flush=True)


def load_page(path, index):
    raw = json.loads(path.read_text(encoding="utf8"))
    records = {k: Observation(**v) for k, v in raw.pop("observations").items()}
    raw["lines"] = [SimpleNamespace(audit=None, **line) for line in raw["lines"]]
    raw["blocks"] = [SimpleNamespace(**block) for block in raw["blocks"]]
    return SimpleNamespace(index=index, **raw), records


def candidates(pages, ids, words):
    """List spans reaching the name gate, without identifying policy decisions."""
    for page, _, i, line, obs, previous in _readings(pages):
        if not obs.trial:
            continue
        target = _word(words, line.text, obs.trial)
        if not target:
            continue
        a, b, word = target
        yield dict(id=ids[page.index], line=i, start=a, end=b, word=word,
                   source=line.text, trial=obs.trial, previous=previous, bbox=line.bbox)


def classify(words, c):
    return words.blocks_edit(c["source"], c["trial"], c["start"], c["end"], c["previous"])


def summarize_labels(records, modes):
    result = {}
    for mode in modes:
        counts = Counter()
        for c in records:
            label = c["label"]
            if label not in ("name", "common", "uncertain"):
                raise ValueError(f"Unknown label for {c['id']}")
            counts[label] += 1
            if c[mode]:
                counts[f"{label}_blocked"] += 1
        result[mode] = dict(counts)
    return result


def evaluate(args, groups, omitted):
    model_hash = digest(args.model.read_bytes())
    policies = {"bonus": ThaiWords()}
    if args.first_pass:
        policies["context"] = ContextThaiWords()
    elif args.before_sites:
        policies["context"] = TitleAwareThaiWords()
    else:
        policies.update(names=NamesOnly(), context=ThaiNameGuard())
    counts = {m: Counter() for m in policies}
    refs, outputs, spans = [], [], []
    for group in groups:
        ids = [r["id"] for r in group]
        pages = [load_page(cache_path(args.root, model_hash, r["sha"]), i)
                 for i, r in enumerate(group)]
        group_spans = list(candidates(pages, ids, policies["bonus"]))
        spans.extend(group_spans)
        if args.inspect:
            continue
        preds = [dict(id=key, baseline=p.markdown) for key, (p, _) in zip(ids, pages)]
        for mode, words in policies.items():
            scoped = words.for_document(pages)
            for c in group_spans:
                c[mode] = classify(scoped, c)
            run = [(deepcopy(p), records) for p, records in pages]
            counts[mode].update(confirm(run, words, bonus=True))
            for pred, (p, _) in zip(preds, run):
                consonant_edits(pred["baseline"], p.markdown)
                pred[mode] = p.markdown
        refs.extend(group)
        outputs.extend(preds)
    if args.inspect:
        for c in spans:
            print(json.dumps(c, ensure_ascii=False))
        return
    labels = {(r["id"], r["line"], r["start"]): r["label"] for r in read_rows(args.labels)}
    index = {row["id"]: row for row in outputs}
    violations = {mode: [] for mode in policies}
    for c in spans:
        c["label"] = labels.pop((c["id"], c["line"], c["start"]))
        if c["label"] in ("name", "uncertain"):
            row = index[c["id"]]
            offset = row["baseline"].index(c["source"])
            for mode in policies:
                if row[mode][offset:offset + len(c["source"])] != c["source"]:
                    violations[mode].append(dict(id=c["id"], line=c["line"], label=c["label"]))
    if labels:
        raise ValueError("Labels without matching candidates")
    if any(v["protected"] != sum(c[k] for c in spans) for k, v in counts.items()):
        raise ValueError("Name gate count mismatch")
    report = score(refs, outputs)
    # The renderer inserts a template deprecation notice above two scans.
    # Retain every page and the original benchmark text for the main result.
    warning = "แม่แบบ {{หัวสลับ 2}} ถูกยกเลิกแล้ว กรุณาใช้แม่แบบ {{หัวสลับ}}  ทดแทน"
    flagged = [r["id"] for r in refs if warning in r["reference"]]
    if flagged:
        clean = [dict(r, reference=r["reference"].replace(warning, "")) for r in refs]
        sensitivity = score(clean, outputs)
        report["without_template_notice"] = dict(
            pages=flagged, modes=sensitivity["modes"], comparisons=sensitivity["comparisons"])
    if len(report["edits"]["context"]) != counts["context"]["accepted"]:
        raise ValueError("Mismatch between accepted corrections and Markdown edits")
    report.update(model_sha256=model_hash, omitted=dict(omitted), protected_edits=violations,
                  name_filter=summarize_labels(spans, policies), decisions=counts,
                  candidates=[{k: v for k, v in c.items()
                               if k in ("id", "line", "start", "end", "label", *policies)} for c in spans])
    if args.probes:
        probes = read_rows(args.probes)
        index = {r["id"]: r for r in refs}
        for c in probes:
            raw = index[c["id"]]["reference"]
            text = raw[c["offset"]:c["offset"] + c["length"]]
            a, b = c["start"], c["end"]
            if digest(text.encode()) != c["sha256"] or not text[a:b]:
                raise ValueError(f"Probe mismatch on {c['id']}")
            for mode, words in policies.items():
                c[mode] = words.blocks_edit(text, text, a, b)
        report["reference_span_checks"] = summarize_labels(probes, policies)
    if args.manifest:
        rows = [dict(id=r["id"], title=r["title"], sha=r["sha"],
                     reference_sha256=digest(r["reference"].encode())) for r in refs]
        write_jsonl(args.manifest, rows)
    prefix = "round1_" if args.first_pass else "before_sites_" if args.before_sites else ""
    write_jsonl(args.root / (prefix + "predictions.jsonl"), outputs)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")


def score(refs, preds):
    import ocrbench_score as official
    from rapidfuzz.distance import Levenshtein

    ids = [r["id"] for r in refs]
    if not ids or len(ids) != len(set(ids)) or ids != [p["id"] for p in preds]:
        raise ValueError("Missing, duplicated or reordered predictions")
    truth = [official.norm(r["reference"]) for r in refs]
    names, books = np.unique([r["book"] for r in refs], return_inverse=True)
    report = dict(pages=len(ids), books=len(names), raw_pages_checked=len(ids),
                  reference_chars=sum(map(len, truth)), modes={}, comparisons={}, edits={},
                  page_ids_sha256=digest("\n".join(sorted(ids)).encode()))
    errors = {}
    for mode in preds[0]:
        if mode == "id":
            continue
        normalized = [official.norm(p[mode]) for p in preds]
        errors[mode] = np.array([official.cer(t, p) for t, p in zip(truth, normalized)])
        report["modes"][mode] = dict(accuracy_pct=100 * (1 - float(errors[mode].mean())),
                                     edit_distance=sum(Levenshtein.distance(t, p)
                                                       for t, p in zip(truth, normalized)))
        if mode == "baseline":
            continue
        report["modes"][mode]["isolated_edits"] = substitution_diagnostics(
            (p["id"], ref, p["baseline"], p[mode]) for p, ref in zip(preds, truth))
        report["edits"][mode] = [
            {"id": p["id"], "offset": j, "from": a, "to": b}
            for p in preds for j, (a, b) in enumerate(zip(p["baseline"], p[mode])) if a != b
        ]
    comparisons = [("baseline", "bonus"), ("baseline", "context"), ("bonus", "context")]
    if "names" in errors:
        comparisons.extend([("bonus", "names"), ("names", "context")])
    for before, after in comparisons:
        report["comparisons"][f"{after}_vs_{before}"] = compare(
            errors[before], errors[after], books, sum(p[before] != p[after] for p in preds))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/thai_names_holdout"))
    dataset = parser.add_mutually_exclusive_group()
    dataset.add_argument("--pilot", action="store_true", help="use the earlier name development collection")
    dataset.add_argument("--validation", action="store_true", help="use the second development collection")
    parser.add_argument("--first-pass", action="store_true", help="reproduce the initial pilot rule")
    parser.add_argument("--before-sites", action="store_true", help="measure the rule before monument protection")
    parser.add_argument("--wiki", type=Path, default=Path(".cache/wikisource_oldbooks"))
    parser.add_argument("--bench", type=Path, default=Path("../AksonOCR-Lite/.cache/openthaibench_v1"))
    parser.add_argument("--govt", type=Path, default=Path(".cache/thai_consonants"))
    parser.add_argument("--exclude-previous", type=Path, default=Path(".cache/thai_repeat"))
    parser.add_argument("--exclude-pilot", type=Path, default=Path(".cache/thai_bonus"))
    parser.add_argument("--exclude-bonus", type=Path, default=Path(".cache/thai_bonus_final"))
    parser.add_argument("--model", type=Path, default=Path("eval/thai_visual_real.npz"))
    parser.add_argument("--labels", type=Path, default=Path("eval/thai_name_labels.jsonl"))
    parser.add_argument("--probes", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true", help="reuse captured pages from this run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true", help="list candidates for blind annotation")
    mode.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if (args.first_pass and not args.pilot) or (args.before_sites and not args.validation):
        parser.error("Historical policies are available only for their development collections")
    exclusions = [(args.exclude_bonus, 143)]
    if args.pilot:
        args.root = Path(".cache/thai_names")
        args.labels = Path("eval/thai_name_pilot_labels.jsonl")
    else:
        exclusions.append((Path(".cache/thai_names"), 193))
        if args.validation:
            args.root = Path(".cache/thai_names_final")
            args.labels = Path("eval/thai_name_validation_labels.jsonl")
        else:
            exclusions.append((Path(".cache/thai_names_final"), 155))
    groups, omitted = selected(args, exclusions=exclusions)
    if args.inspect or args.score:
        evaluate(args, groups, omitted)
    else:
        capture(args.root, [r for group in groups for r in group], args.model, args.workers, args.resume)
