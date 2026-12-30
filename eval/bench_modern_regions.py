"""Read-only evaluation of document regions. Inputs to workers are image paths only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import csv
import json
from multiprocessing import get_context
from pathlib import Path
import statistics
import sys
import warnings

import cv2
from rapidfuzz.distance import Levenshtein as Lev

from eval.bench_modern_thai import (BASE, OPTIONS, ORIGINAL, REPORT, bootstrap,
                                    fingerprint, read, sha)

ROOT = Path(".cache/modern_regions")
LABELS = REPORT / "modern_regions_labels.jsonl"
PREVIOUS = ROOT / "latest"
MODES = ("baseline", "latest", "regions")


def version(mode):
    if mode == "baseline":
        return fingerprint(mode)
    if mode != "latest":
        return fingerprint("latest")
    if not (PREVIOUS / "aksonocr_lite").exists():
        warnings.warn("No frozen latest reader. Using current code with thai_regions disabled. "
                      "Check the fingerprint before comparing with the published benchmark.", stacklevel=2)
        return fingerprint("latest")
    files = {str(p.relative_to(PREVIOUS)): sha(p.read_bytes())
             for p in (PREVIOUS / "aksonocr_lite").rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")}
    files["verifier"] = sha((REPORT / "thai_visual_real.npz").read_bytes())
    files["options"] = OPTIONS
    digest = sha(json.dumps(files, sort_keys=True).encode())
    saved = json.loads((REPORT / "modern_thai_v1_results.json").read_text())
    if digest != saved["reader_fingerprints"]["latest"]:
        raise ValueError("Unexpected previous reader")
    return digest


def init(mode, reader_root=None, overrides=None):
    global converter, implementation
    cv2.setNumThreads(1)
    source = ORIGINAL if mode == "baseline" else Path(".")
    if mode == "latest" and (PREVIOUS / "aksonocr_lite").exists():
        source = PREVIOUS
    if reader_root is not None:
        source = reader_root
    sys.path.insert(0, str(source.resolve()))
    import aksonocr_lite
    if Path(aksonocr_lite.__file__).resolve().parent != (source / "aksonocr_lite").resolve():
        raise RuntimeError("Incorrect reader import")
    options = {} if mode in ("baseline", "plain_regions") else dict(OPTIONS, thai_visual_path=str(REPORT/"thai_visual_real.npz"))
    if mode in ("regions", "plain_regions"):
        options["thai_regions"] = True
    elif mode == "latest" and source == Path("."):
        # The fallback control must retain the pre-regions schema even on newer checkouts.
        options["thai_regions"] = False
    options.update(overrides or {})
    converter = aksonocr_lite.Converter(device="cpu", **options)
    implementation = mode


def run_document(job):
    paths, dest = job
    images = (cv2.imread(str(path)) for path in paths)

    def original():
        carry = None
        for i, img in enumerate(images):
            p = converter.page(img, index=i, _table_carry=carry)
            carry = converter._last_table_carry
            yield p

    pages = original() if implementation == "baseline" else converter.document(images)
    outputs = []
    for path, page in zip(paths, pages, strict=True):
        if page.rotation or page.dewarped:
            raise ValueError(f"Annotation frame mismatch: {path}")
        obj = page.to_dict()
        obj.pop("timings")
        outputs.append(dict(key=path.stem, page=obj))
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(outputs, ensure_ascii=False))
    temp.replace(dest)
    return len(outputs)


def targets(rows, mode):
    directory = ROOT / "runs" / mode / version(mode) / sha(LABELS.read_bytes())
    directory.mkdir(parents=True, exist_ok=True)
    docs = defaultdict(list)
    for r in rows:
        path = ROOT / (r["key"] + ".img")
        if sha(path.read_bytes()) != r["sha"]:
            raise ValueError("Image changed")
        docs[r.get("document", r["id"])].append(path)
    return [(paths, directory/(paths[0].stem+".json")) for paths in docs.values()]


def load(rows, mode):
    results = {}
    for paths, dest in targets(rows, mode):
        for src, obj in zip(paths, json.loads(dest.read_text()), strict=True):
            if src.stem != obj["key"] or src.stem in results:
                raise ValueError("Predictions out of order")
            results[src.stem] = obj["page"]
    return results


def split_reference(row, transcript):
    """Independent spatial labels index nonblank source lines. Never consult predictions."""
    lines = [s for s in transcript.splitlines() if s.strip()]
    assigned = {}
    table = False
    for n, line in enumerate(lines):
        if "<table" in line.lower():
            table = True
        if table:
            assigned[n] = "table"
        if "</table>" in line.lower():
            table = False
    if table:
        raise ValueError("Unclosed table")
    for role, span in row["spans"].items():
        indices = range(len(lines))[slice(*span)] if len(span) == 2 else range(len(lines))[span[0]:]
        if not indices or role not in row["zones"]:
            raise ValueError("Empty or unlocated reference span")
        for n in indices:
            if n in assigned:
                raise ValueError("Double-counted reference line")
            assigned[n] = role
    text = defaultdict(list)
    for n, line in enumerate(lines):
        text[assigned.get(n, "body")].append(line)
    for role, extra in row.get("supplement", {}).items():
        if role not in row["zones"] or role in text:
            raise ValueError("Supplement must have a distinct, annotated zone")
        text[role].append(extra)
    return {k: "\n".join(v) for k, v in text.items()}


def ground_truth(row, page):
    zones = [(k, box) for k, boxes in row["zones"].items() for box in boxes]
    labels = []
    for line in page["lines"]:
        a, b, c, d = line["bbox"]
        x, y = 500*(a+c)/page["width"], 500*(b+d)/page["height"]
        matches = {role for role, (l, t, r, bot) in zones if l <= x < r and t <= y < bot}
        if len(matches) > 1:
            raise ValueError("Conflicting annotation at " + row["key"])
        labels.append(next(iter(matches), "body"))
    return labels


def partition(regions, size):
    labels = [None]*size
    for r in regions:
        for i in r["line_ids"]:
            if not 0 <= i < size or labels[i] is not None:
                raise ValueError("Invalid or duplicate assignment")
            labels[i] = r["kind"]
    if None in labels:
        raise ValueError("Unassigned OCR line")
    return labels


def verify(old, new):
    """Compare all serialized public fields except timings, including raw Markdown and boxes."""
    if old != {k: v for k, v in new.items() if k != "regions"}:
        raise ValueError("Region detection changed the reader output")
    partition(new["regions"], len(old["lines"]))


def metric(ref, result):
    cost = Lev.distance(ref, result)
    return dict(chars=len(ref), predicted=len(result), edits=cost,
                accuracy_pct=100*(1-min(1, cost/len(ref))) if ref else None)


def evaluate(row, page, reference, parts=None):
    from types import SimpleNamespace
    from aksonocr_lite.thai_regions import KINDS, native, audit_reference, audit_body
    import ocrbench_score as sc

    fixed = ground_truth(row, page)
    regions = page.get("regions")
    if regions is None:
        regions = [dict(kind=native(b["label"], b["bbox"], page["height"]), line_ids=b["line_ids"])
                   for b in page["blocks"]]
    routed = partition(regions, len(page["lines"]))
    if not set(routed + fixed) <= set(KINDS):
        raise ValueError("Unknown class")
    order = list(chain.from_iterable(b["line_ids"] for b in page["blocks"]))
    if sorted(order) != list(range(len(fixed))):
        raise ValueError("Reader blocks do not partition the lines")
    if parts is None:
        parts = split_reference(row, reference)
    result = {}
    for role in KINDS:
        def line_text(labels):
            # Apply the same native block/line order to both partitions.
            return "".join("".join(sc.norm(page["lines"][i]["text"]).split())
                           for i in order if labels[i] == role)
        ref = "".join(sc.norm(parts.get(role, "")).split())
        omitted = role in row.get("skip_text", [])
        result[role] = dict(actual=fixed.count(role), assigned=routed.count(role),
                            hits=sum(x == y == role for x, y in zip(fixed, routed)),
                            fixed=None if omitted else metric(ref, line_text(fixed)),
                            routed=None if omitted else metric(ref, line_text(routed)))
    shell = SimpleNamespace(regions=regions, lines=[SimpleNamespace(text=l["text"]) for l in page["lines"]])
    shell.blocks = [SimpleNamespace(line_ids=b["line_ids"]) for b in page["blocks"]]
    flags = audit_reference(shell, reference)
    body_review = audit_body(shell, reference)
    return dict(full=metric(sc.norm(reference), sc.norm(page["markdown"])),
                markdown_sha256=sha(page["markdown"].encode()), roles=result, reviews=flags, body_review=body_review,
                confusion=dict(Counter(x+"->"+y for x, y in zip(fixed, routed) if x != y)))


def summarize(metrics):
    usable = [m for m in metrics if m is not None]
    scored = [m["accuracy_pct"] for m in usable if m["chars"]]
    chars = sum(m["chars"] for m in usable)
    edits = sum(m["edits"] for m in usable)
    return dict(samples=len(scored), chars=chars, edits=edits,
                extras_without_reference=sum(m["edits"] for m in usable if not m["chars"]),
                mean_accuracy_pct=statistics.mean(scored) if scored else None,
                pooled_cer_pct=100*edits/chars if chars else None)


def detection(hits, predicted, actual):
    return dict(hits=hits, predicted=predicted, actual=actual,
                precision_pct=100*hits/predicted if predicted else None,
                recall_pct=100*hits/actual if actual else None,
                f1_pct=200*hits/(actual+predicted) if actual+predicted else None)


def aggregate(scores, mode):
    from aksonocr_lite.thai_regions import KINDS
    docs = [s[mode] for s in scores]
    roles = {}
    for kind in KINDS:
        values = [d["roles"][kind] for d in docs]
        roles[kind] = dict(
            labels=detection(*(sum(v[k] for v in values) for k in ("hits", "assigned", "actual"))),
            fixed=summarize(v["fixed"] for v in values), routed=summarize(v["routed"] for v in values))
    all_lines = sum(r["labels"]["actual"] for r in roles.values())
    correct = sum(r["labels"]["hits"] for r in roles.values())
    known = [(s["omission"], bool(s[mode]["reviews"])) for s in scores if s["omission"] is not None]
    confusion = Counter()
    for d in docs:
        confusion.update(d["confusion"])
    return dict(full=summarize(d["full"] for d in docs), lines=all_lines,
                correct=correct, label_accuracy_pct=100*correct/all_lines,
                roles=roles, confusion=dict(confusion.most_common()),
                coverage=detection(sum(a and b for a, b in known), sum(b for _, b in known),
                                   sum(a for a, _ in known)),
                reviewed_pages=sum(bool(d["reviews"]) for d in docs),
                unknown_pages=len(scores)-len(known),
                **{k: summarize(r[k] for d in docs for r in d["roles"].values())
                   for k in ("fixed", "routed")})


def paired_regions(scores, draws=5000):
    """Paired cluster bootstrap. Keep pages from a single document together."""
    import random

    groups = defaultdict(lambda: defaultdict(list))
    for s in scores:
        before, after = (s[m]["roles"] for m in ("latest", "regions"))
        gain = sum(after[k]["hits"]-v["hits"] for k, v in before.items())
        count = sum(v["actual"] for v in before.values())
        deltas = [after[k]["routed"]["accuracy_pct"]-v["routed"]["accuracy_pct"]
                  for k, v in before.items() if v["routed"] and v["routed"]["chars"]]
        groups[s["category"]][s["document"]].append((gain, count, sum(deltas), len(deltas)))
    rng = random.Random(2901)
    clusters = [list(docs.values()) for docs in groups.values()]
    samples = [[], []]
    for _ in range(draws):
        rows = [r for g in clusters for doc in rng.choices(g, k=len(g)) for r in doc]
        a, b, c, d = map(sum, zip(*rows))
        samples[0].append(100*a/b)
        samples[1].append(c/d)
    gains = [row[0] for g in clusters for doc in g for row in doc]
    intervals = []
    for values in samples:
        values.sort()
        intervals.append([values[int(draws*.025)], values[int(draws*.975)]])
    return dict(labels_ci95_pp=intervals[0], routed_ci95_pp=intervals[1],
                labels_improved=sum(x > 0 for x in gains), labels_worse=sum(x < 0 for x in gains),
                labels_tied=gains.count(0))


def score(rows):
    import ocrbench_score as sc
    refs = json.loads((ROOT / "references.json").read_text())
    audit = json.loads((REPORT / "modern_regions_screening.json").read_text())
    if [a["id"] for a in audit["checks"]] != [r["id"] for r in rows]:
        raise ValueError("Missing screening records")
    data = {m: load(rows, m) for m in MODES}
    control = load(rows, "plain_regions")
    scores = []
    for row in rows:
        key = row["key"]
        if sha(refs[key].encode()) != row["reference_sha256"]:
            raise ValueError("Reference changed")
        verify(data["latest"][key], data["regions"][key])
        verify(data["baseline"][key], control[key])
        # Manual positives: independent transcription of missing visual text or the
        # untranscribable scatter graph. Ambiguous seals/emblems are left ungraded.
        missing = bool(row.get("supplement")) or "chart" in row.get("skip_text", [])
        omitted = True if missing else (None if row.get("skip_text") else False)
        modes = {m: evaluate(row, data[m][key], refs[key]) for m in MODES}
        scores.append(dict(id=row["id"], key=key, document=row.get("document", row["id"]),
                           category=row["group"], omission=omitted, **modes))
    overall = {m: aggregate(scores, m) for m in MODES}
    comparisons = {}
    for mode in MODES[:2]:
        differences = [dict(category=r["category"], document=r["document"],
                            delta_pp=r["regions"]["full"]["accuracy_pct"] - r[mode]["full"]["accuracy_pct"])
                       for r in scores]
        comparisons[mode] = dict(
            improved=sum(r["delta_pp"] > 0 for r in differences),
            worse=sum(r["delta_pp"] < 0 for r in differences),
            tied=sum(r["delta_pp"] == 0 for r in differences),
            ci95_pp=bootstrap(differences),
            changed=sum(r[mode]["markdown_sha256"] != r["regions"]["markdown_sha256"] for r in scores))
    grouped = {}
    for category in sorted({r["category"] for r in scores}):
        group = [r for r in scores if r["category"] == category]
        grouped[category] = {m: summarize(r[m]["full"] for r in group) for m in MODES}
    out = dict(invariant_pages=dict(baseline=len(control), latest=len(scores)), pages=len(scores), documents=len({r["document"] for r in scores}),
               reference_sha256=sha(LABELS.read_bytes()), scorer_sha256=sha(Path(sc.__file__).read_bytes()),
               baseline=BASE, latest_options=OPTIONS, fingerprints={m: version(m) for m in MODES},
               overall=overall, groups=grouped, regions_vs=comparisons, paired=paired_regions(scores))
    (REPORT / "modern_regions_results.json").write_text(json.dumps(out, indent=2)+"\n")
    (REPORT / "modern_regions_pages.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False)+"\n" for s in scores))
    with (REPORT / "modern_regions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mode", "kind", "actual_lines", "assigned", "correct", "precision_pct",
                         "recall_pct", "f1_pct", "samples", "reference_chars", "fixed_accuracy_pct",
                         "routed_accuracy_pct", "routed_cer_pct", "extras_without_reference"])
        for mode, values in overall.items():
            print(mode, values["full"], values["label_accuracy_pct"], values["coverage"])
            for kind, r in values["roles"].items():
                d, a, b = r["labels"], r["fixed"], r["routed"]
                writer.writerow([mode, kind, d["actual"], d["predicted"], d["hits"], d["precision_pct"],
                                 d["recall_pct"], d["f1_pct"], a["samples"], a["chars"], a["mean_accuracy_pct"],
                                 b["mean_accuracy_pct"], b["pooled_cer_pct"], b["extras_without_reference"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=[*MODES, "plain_regions", "score"])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    rows = read(LABELS)
    if args.mode == "score":
        score(rows)
        return
    jobs = [job for job in targets(rows, args.mode) if not job[1].exists()]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=init,
                             initargs=(args.mode,)) as pool:
        count = 0
        for n in pool.map(run_document, jobs):
            count += n
            print(count, "pages", flush=True)


if __name__ == "__main__":
    main()
