"""Paired, image-only Modern Thai OCR v1. No reference text enters either reader."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys

import cv2
from rapidfuzz.distance import LCSseq, Levenshtein as Lev

from eval.analyze_thai_errors import CLASSES, analyze, reorder

STEM = "modern_thai_v1"
REPORT = Path(__file__).parent
ROOT = Path(".cache") / STEM
ORIGINAL = Path(".cache/thai_quotes/orig")
BASE = "73c04dc88b04fa7f05c05b12d6d847b4f875aa13"
PLAN = REPORT / f"{STEM}_plan.jsonl"
SIZES = dict(government=30, business=20, forms_tables=20, receipts=15, photos=10, old_books=5)
MODES = ("baseline", "latest")
OPTIONS = dict(thai_context_names=True, thai_ornaments=True, thai_recovery=True,
               thai_reading_order=True, thai_line_segmentation=True, thai_small_boxes=True,
               thai_quote_order=True, thai_quote_adaptive=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    with path.open(encoding="utf8") as f:
        return list(map(json.loads, f))


def check_inputs(items):
    if Counter(r["category"] for r in items) != SIZES:
        raise ValueError("Wrong page mix")
    for key in ("id", "sha", "reference_sha256"):
        if len({r[key] for r in items}) != len(items):
            raise ValueError("Duplicate " + key)
    if [{k: v for k, v in r.items() if k != "reference"} for r in items] != read(PLAN):
        raise ValueError("Changed holdout")
    for r in items:
        if sha((ROOT / r["image"]).read_bytes()) != r["sha"] or sha(r["reference"].encode()) != r["reference_sha256"]:
            raise ValueError("Mismatched input " + r["id"])


def fingerprint(mode):
    root = ORIGINAL if mode == "baseline" else Path(".")
    paths = sorted(p for p in (root / "aksonocr_lite").rglob("*")
                   if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."))
    files = {str(p.relative_to(root)): sha(p.read_bytes()) for p in paths}
    if mode == "baseline":
        tree = subprocess.check_output(["git", "ls-tree", "-r", BASE, "aksonocr_lite"], text=True)
        for line in tree.splitlines():
            spec, path = line.split("\t")
            data = (root / path).read_bytes()
            if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != spec.split()[-1]:
                raise ValueError("Changed original " + path)
    else:
        files["verifier"] = sha((REPORT / "thai_visual_real.npz").read_bytes())
        files["options"] = OPTIONS
    return sha(json.dumps(files, sort_keys=True).encode())


def init(mode):
    global reader, current
    cv2.setNumThreads(1)
    root = ORIGINAL if mode == "baseline" else Path(".")
    sys.path.insert(0, str(root.resolve()))
    import aksonocr_lite
    if Path(aksonocr_lite.__file__).resolve().parent != (root / "aksonocr_lite").resolve():
        raise RuntimeError("Wrong reader")
    current = mode
    opts = {} if mode == "baseline" else dict(OPTIONS, thai_visual_path=str(REPORT / "thai_visual_real.npz"))
    reader = aksonocr_lite.Converter(device="cpu", **opts)


def original(images):
    carry = None
    for i, image in enumerate(images):
        page = reader.page(image, index=i, _table_carry=carry)
        carry = reader._last_table_carry
        yield page


def run_document(job):
    tasks, target = job
    images = (cv2.imread(str(ROOT / path)) for _, path in tasks)
    pages = original(images) if current == "baseline" else reader.document(images)
    result = [dict(id=key, output=p.markdown, lines=[line.text for line in p.lines],
                   rotation=p.rotation) for (key, _), p in zip(tasks, pages, strict=True)]
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False))
    tmp.replace(target)
    return len(result)


def targets(items, mode):
    directory = ROOT / mode / fingerprint(mode) / sha(PLAN.read_bytes())
    directory.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for r in items:
        groups[r["document"]].append((r["id"], r["image"]))
    return [(group, directory / (group[0][0] + ".json")) for group in groups.values()]


def run(items, mode, workers):
    jobs = [(g, t) for g, t in targets(items, mode) if not t.exists()]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=init, initargs=(mode,)) as pool:
        done = 0
        for n in pool.map(run_document, jobs):
            done += n
            print(mode, done, "new pages", flush=True)


def long_gaps(ref, pred, lines, cost):
    """Check whether apparent omissions occur elsewhere, without filling any gaps."""
    trial, _ = reorder(ref, pred, cost)
    spans = ["".join(ref[i:j].split()) for op, i, j, _, _ in Lev.opcodes(ref, trial)
             if op == "delete" and j-i >= 20]
    windows = [span[i:i+10] for span in spans for i in range(len(span)-9)]
    text = "".join(pred.split())
    boxes = "".join(lines.split())
    return dict(spans=len(spans), windows=len(windows), in_output=sum(w in text for w in windows),
                in_lines=sum(w in boxes for w in windows))


def evaluate(r, output, norm):
    ref, pred = norm(r["reference"]), norm(output["output"])
    if not ref:
        raise ValueError("Empty reference")
    cost = Lev.distance(ref, pred)
    detail = analyze(dict(id=r["id"], dataset=STEM, subset=r["category"], ref=ref, pred=pred,
                          sha=r["sha"], cost=cost))
    raw = detail["raw"]
    by_op = {op: {k: v for (o, k), v in raw.items() if o == op}
             for op in ("insert", "delete", "replace")}
    digits = ["".join(c for c in s if c.isdecimal()) for s in (ref, pred)]
    numbers = [re.findall(r"\d+(?:[.,]\d+)*", s) for s in (ref, pred)]
    nospace = ["".join(s.split()) for s in (ref, pred)]
    return dict(distance=cost, accuracy_pct=100*(1-min(1, cost/len(ref))),
                gaps=long_gaps(ref, pred, norm(" ".join(output.get("lines", []))), cost),
                counts=dict(detail["counts"]), raw=by_op, output_sha256=sha(output["output"].encode()),
                reference_chars=len(ref), output_chars=len(pred), rotation=output["rotation"],
                reference_numbers=len(numbers[0]), output_numbers=len(numbers[1]),
                ordered_numbers=LCSseq.similarity(*numbers),
                matched_numbers=sum((Counter(numbers[0]) & Counter(numbers[1])).values()),
                digits=len(digits[0]), digit_distance=Lev.distance(*digits),
                digit_inventory_gap=max(len(d) for d in digits)-sum((Counter(digits[0]) & Counter(digits[1])).values()),
                nonspace_chars=len(nospace[0]), nonspace_distance=Lev.distance(*nospace),
                long_insert=detail["details"]["long_insert"], long_delete=detail["details"]["long_delete"])


def summarize(data):
    def total(key):
        return sum(d[key] for d in data)

    n, cost = len(data), total("distance")
    counts, loss = Counter(), Counter()
    matrix = defaultdict(Counter)
    for d in data:
        counts.update(d["counts"])
        for op, parts in d["raw"].items():
            matrix[op].update(parts)
        for key, value in d["counts"].items():
            loss[key] += 100 * value / max(d["distance"], d["reference_chars"]) / n
    score = statistics.mean(d["accuracy_pct"] for d in data)
    if sum(counts.values()) != cost or abs(sum(loss.values()) + score - 100) > 1e-8:
        raise ValueError("Error totals do not reconcile")
    classes = {key: dict(count=counts[key], share_pct=100*counts[key]/cost if cost else 0,
                         loss_pp=loss[key]) for key in CLASSES}
    return dict(accuracy_pct=score, distance=cost, reference_chars=total("reference_chars"),
                micro_cer_pct=100*cost/total("reference_chars"),
                nonspace_cer_pct=100*total("nonspace_distance")/total("nonspace_chars"),
                exact_pages=sum(d["distance"] == 0 for d in data),
                capped_pages=sum(d["distance"] > d["reference_chars"] for d in data),
                reference_numbers=total("reference_numbers"), output_numbers=total("output_numbers"),
                matched_numbers=total("matched_numbers"), ordered_numbers=total("ordered_numbers"),
                digits=total("digits"), digit_distance=total("digit_distance"),
                digit_cer_pct=100*total("digit_distance")/total("digits") if total("digits") else None,
                digit_pages=sum(bool(d["digits"]) for d in data),
                exact_digit_pages=sum(d["digits"] > 0 and not d["digit_distance"] for d in data),
                same_digit_inventory_pages=sum(d["digits"] > 0 and not d["digit_inventory_gap"] for d in data),
                long_insert=total("long_insert"), long_delete=total("long_delete"),
                gaps={key: sum(d["gaps"][key] for d in data) for key in data[0]["gaps"]},
                classes=classes, raw=dict(matrix))


def bootstrap(rows, draws=5000):
    """Paired resampling by input document within each stratum, retaining the page mix."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["category"]][r["document"]].append(r["delta_pp"])
    if not any(r["delta_pp"] for r in rows):
        return [0., 0.]
    rng = random.Random(2901)
    estimates = [0.] * draws
    for docs in groups.values():
        pairs = [(sum(x), len(x)) for x in docs.values()]
        weight = sum(size for _, size in pairs)/len(rows)
        for i in range(draws):
            sums, sizes = zip(*rng.choices(pairs, k=len(pairs)))
            estimates[i] += weight * sum(sums)/sum(sizes)
    estimates.sort()
    return [estimates[int(draws*.025)], estimates[int(draws*.975)]]


def compare(rows):
    data = {m: summarize([r[m] for r in rows]) for m in MODES}
    return dict(pages=len(rows), inputs=len({r["document"] for r in rows}), **data,
                delta_pp=data["latest"]["accuracy_pct"]-data["baseline"]["accuracy_pct"],
                ci95_pp=bootstrap(rows), improved=sum(r["delta_pp"] > 0 for r in rows),
                worse=sum(r["delta_pp"] < 0 for r in rows), tied=sum(r["delta_pp"] == 0 for r in rows),
                raw_changed=sum(r["baseline"]["output_sha256"] != r["latest"]["output_sha256"] for r in rows))


def report(items):
    import ocrbench_score as scorer

    results = {}
    for mode in MODES:
        results[mode] = {}
        for group, file in targets(items, mode):
            rows = json.loads(file.read_text())
            if [r["id"] for r in rows] != [k for k, _ in group]:
                raise ValueError("Mismatched predictions")
            results[mode].update({r["id"]: r for r in rows})
    pages = []
    for r in items:
        scores = {m: evaluate(r, results[m][r["id"]], scorer.norm) for m in MODES}
        pages.append(dict(id=r["id"], category=r["category"], document=r["document"],
                          reference_figure="<figure" in r["reference"].lower(),
                          reference_table="<table" in r["reference"].lower(), **scores,
                          delta_pp=scores["latest"]["accuracy_pct"]-scores["baseline"]["accuracy_pct"]))
    output = dict(plan_sha256=sha(PLAN.read_bytes()), baseline_commit=BASE,
                  reader_fingerprints={m: fingerprint(m) for m in MODES}, options=OPTIONS,
                  verifier_sha256=sha((REPORT/"thai_visual_real.npz").read_bytes()),
                  scorer_sha256=sha(Path(scorer.__file__).read_bytes()),
                  screening=json.loads((ROOT/"audit.json").read_text()), overall=compare(pages),
                  modern=compare([r for r in pages if r["category"] != "old_books"]),
                  groups={k: compare([r for r in pages if r["category"] == k]) for k in SIZES})
    typhoon = [r for r in pages if r["id"].startswith("ty_")]
    output["diagnostics"] = {f"{field}_{value}": compare([r for r in typhoon if r[field] == value])
                             for field in ("reference_figure", "reference_table") for value in (False, True)}
    for category in ("business", "forms_tables"):
        for flag in (False, True):
            subset = [r for r in typhoon if r["category"] == category and r["reference_figure"] == flag]
            m = summarize([r["latest"] for r in subset])
            output["diagnostics"][f"{category}_figure_{flag}"] = dict(
                pages=len(subset), latest_accuracy_pct=m["accuracy_pct"], insert=m["classes"]["insert"]["count"])
    (REPORT / f"{STEM}_results.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    (REPORT / f"{STEM}_pages.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in pages))
    with (REPORT / f"{STEM}_errors.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "mode", "error", "count", "share_pct", "group_loss_pp", "overall_loss_pp"])
        for label, group in [("overall", output["overall"]), ("modern", output["modern"]), *output["groups"].items()]:
            print(label, *(round(group[m]["accuracy_pct"], 5) for m in MODES),
                  group["improved"], group["worse"], group["tied"])
            for mode in MODES:
                for error, stats in group[mode]["classes"].items():
                    writer.writerow([label, mode, error, stats["count"], stats["share_pct"], stats["loss_pp"],
                                     stats["loss_pp"]*group["pages"]/len(pages)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=[*MODES, "score"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    items = read(ROOT / "inputs.jsonl")
    check_inputs(items)
    if args.mode == "score":
        report(items)
    else:
        run(items, args.mode, args.workers)


if __name__ == "__main__":
    main()
