"""Reconcile archived baseline page predictions and audit original PruksaOCR errors."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics

from rapidfuzz.distance import Levenshtein as Lev

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent / ".cache"
OPEN = ROOT.parent.parent / "AksonOCR-Lite/.cache/openthaibench_v1"
SETS = (
    ("openthaibench", "thai_visual_real", 415),
    ("wikisource_oldbooks", "thai_visual_wikisource", 296),
    ("thai_consonants", "thai_visual_consonants", 401),
    ("thai_repeat", "thai_repeat", 231),
    ("thai_bonus", "thai_bonus_pilot", 154),
    ("thai_bonus_final", "thai_bonus", 143),
    ("thai_names", "thai_name_pilot", 193),
    ("thai_names_final", "thai_name_validation", 144),
    ("thai_names_holdout", "thai_name", 110),
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(encoding="utf8") as handle:
        return list(map(json.loads, handle))


def index(items):
    lookup = {r["id"]: r for r in items}
    if len(lookup) != len(items):
        raise ValueError("Duplicate page ID")
    return lookup


def source_records(key, stem, bench):
    """Read each page once. A rescore or a policy change is not another scan."""
    d = CACHE / key
    if key == "openthaibench":
        import pyarrow.parquet as pq
        cols = ["id", "set", "reference", "image_sha256"]
        pages = [r for f in sorted((bench / "data").glob("*.parquet"))
                 for r in pq.read_table(f, columns=cols).to_pylist()]
        preds = index(rows(CACHE / "thai_visual/baseline.jsonl"))
        if preds != index(rows(CACHE / "thai_real/test/baseline.jsonl")):
            raise ValueError("Inconsistent OpenThaiOCR baseline archives")
        if set(index(pages)) != preds.keys():
            raise ValueError("Incomplete OpenThaiOCR predictions")
        for r in pages:
            yield r, preds[r["id"]]["output"], r["image_sha256"], r["set"]
        return
    meta = index(rows(d / "pages.jsonl"))
    if key == "wikisource_oldbooks":
        predictions = rows(CACHE / "thai_visual_wiki/predictions.jsonl")
        if set(meta) - set(index(predictions)) != set(read(ROOT / f"{stem}_results.json")["excluded_ids"]):
            raise ValueError("Unexpected Wikisource exclusions")
    elif key in ("thai_repeat", "thai_bonus", "thai_bonus_final"):
        predictions = [r for f in sorted((d / "guarded_bonus_runs").glob("*.json"))
                       for r in read(f)["rows"]]
    else:
        predictions = rows(d / "predictions.jsonl")
    saved = ROOT / f"{stem}_pages.jsonl"
    manifest = index(rows(saved)) if saved.exists() else {}
    preds = index(predictions)
    if manifest and manifest.keys() != preds.keys():
        raise ValueError(f"Manifest differs from predictions for {key}")
    for pid, pred in preds.items():
        r = meta[pid]
        gov = key == "thai_consonants"
        fingerprint = sha((d / "images" / pid if gov else d / r["image"]).read_bytes())
        if gov and pid != fingerprint:
            raise ValueError(f"Scan changed for {pid}")
        if manifest:
            info = manifest[pid]
            if (info["sha"] != fingerprint or info["reference_sha256"] != sha(r["reference"].encode())
                    or r["title"] != info["title"]):
                raise ValueError(f"Manifest mismatch on {pid}")
        yield r, pred["baseline"], fingerprint, r["subset"] if gov else f"wiki_L{r['quality']}"


def load_pages(bench=OPEN):
    import ocrbench_score as scorer
    pages = []
    for key, stem, size in SETS:
        archive = read(ROOT / f"{stem}_results.json")
        report = archive.get("score", archive.get("open_thai_ocr_bench_v1", archive))
        group = []
        for r, output, fingerprint, subset in source_records(key, stem, bench):
            truth, text = scorer.norm(r["reference"]), scorer.norm(output)
            if not truth:
                raise ValueError(f"Empty reference on {r['id']}")
            group.append(dict(dataset=key, subset=subset, id=r["id"], sha=fingerprint,
                              ref=truth, pred=text, cost=Lev.distance(truth, text),
                              markdown=output,
                              warning="แม่แบบ {{" in r["reference"]))
        ids_hash = sha("\n".join(sorted(p["id"] for p in group)).encode())
        if len(group) != size or ids_hash != report["page_ids_sha256"]:
            raise ValueError(f"Unexpected page selection for {key}")
        total = sum(p["cost"] for p in group)
        if key == "openthaibench":
            expected = report["overall"]["baseline_accuracy_pct"]
            calculated = 100 * (1 - statistics.mean(
                statistics.mean(min(1, p["cost"] / len(p["ref"])) for p in group if p["subset"] == subset)
                for subset in scorer.SETS))
        else:
            base = report.get("overall", report)["modes"]["baseline"]
            if total != base.get("edit_distance", base.get("total_edit_distance")):
                raise ValueError(f"Changed total distance for {key}")
            expected = base["accuracy_pct"]
            calculated = 100 * (1 - statistics.mean(min(1, p["cost"] / len(p["ref"])) for p in group))
        if abs(calculated - expected) > 1e-8:
            raise ValueError(f"Baseline no longer matches {key} ({calculated} vs {expected})")
        pages.extend(group)
    return pages


def unique_windows(s, k):
    positions = {}
    for i in range(len(s) - k + 1):
        token = s[i:i+k]
        positions[token] = -1 if token in positions else i
    return positions


def anchors(truth, text, k):
    """Exact, non-overlapping spans. Repeated strings and low-diversity filler do not anchor."""
    t = unique_windows(truth, k)
    hits = []
    for token, i in unique_windows(text, k).items():
        j = t.get(token, -1)
        if i < 0 or j < 0:
            continue
        if hits and i <= hits[-1][1] and j - i == hits[-1][2] - hits[-1][0]:
            hits[-1][1] = i + k
        else:
            hits.append([i, i+k, j])
    a, b = bytearray(len(text)), bytearray(len(truth))
    chosen = []
    for i, end, j in sorted(hits, key=lambda m: m[0]-m[1]):
        n = end-i
        if any(a[i:end]) or any(b[j:j+n]) or len(set(text[i:end].strip())) < 6:
            continue
        a[i:end] = b[j:j+n] = b"1"*n
        chosen.append((i, end, j))
    return sorted(chosen)


def reorder(truth, text, cost, k=20):
    """A diagnostic using reference order, never a production correction.

    Only permute existing OCR pieces, either exact spans alone or spans with
    adjacent unmatched text. Charge only observed reductions of edit distance.
    """
    if cost < 10:
        return text, 0
    spans = anchors(truth, text, k)
    order = sorted(range(len(spans)), key=lambda i: spans[i][2])
    if order == list(range(len(spans))):
        return text, 0
    starts, stops, _ = zip(*spans)
    fixed = [text[i:j] for i, j in zip(starts, stops)]
    gaps = [text[i:j] for i, j in zip(stops, starts[1:])]
    mid = [(i+j)//2 for i, j in zip(stops, starts[1:])]
    options = ["".join(fixed[j] + gap for j, gap in zip(order, gaps + [""]))]
    for edges in (starts[1:], stops[:-1], mid):
        cuts = [starts[0], *edges, stops[-1]]
        options.append("".join(text[cuts[j]:cuts[j+1]] for j in order))
    options = {text[:starts[0]] + x + text[stops[-1]:] for x in options}
    best_dist, best = min((Lev.distance(truth, trial), trial) for trial in options)
    if cost - best_dist < 10:
        return text, 0
    if Counter(text) != Counter(best):
        raise ValueError("Reordering changed character inventory")
    return best, cost - best_dist


def char_type(ch):
    if ch in "ะัาำิีึืุูเแโใไๅฤฦ":
        return "vowel"
    if ch in "่้๊๋":
        return "tone"
    if "ก" <= ch <= "ฮ":
        return "consonant"
    if ch in "ฺ็์ํ๎":
        return "other_thai_mark"
    if ch.isdecimal():
        return "digit"
    if ch.isspace():
        return "space"
    if ch.isalpha() and ch not in "ๆฯ":
        return "other_letter"
    return "symbol"


def changes(truth, text):
    """Direction is reference -> OCR. Alignment is one optimal edit path."""
    edits = Lev.editops(truth, text)
    for op, i, j in edits:
        ref = truth[i] if op != "insert" else ""
        got = text[j] if op != "delete" else ""
        yield op, ref, got, i, j


# Inspected against the underlying images. Do not remove these from the primary result.
MISMATCHED = {
    "docbench/parliament_spec_year_61_00001149_p0005",
    "docbench/parliament_spec_year_62_00001312_p0002",
    "docbench/parliament_spec_year_62_00001312_p0035",
    "docbench/parliament_spec_year_60_00001155_p0070",
    "wikisource_l4/ws4_59307",
}
FILL = re.compile(r"(?:[.·…_]\s*){6,}")
CHAR_TYPES = ("consonant", "vowel", "tone", "other_thai_mark", "digit", "space", "other_letter", "symbol")
OPS = ("replace", "delete", "insert")
CLASSES = ("insert", "delete", "order") + CHAR_TYPES
GROUPS = ("ดตค", "นบข", "ชซ", "สล")


def tally(truth, text):
    matrix = Counter()
    for op, x, y, _, _ in changes(truth, text):
        matrix[op, char_type(x or y)] += 1
    return matrix


def collapse(matrix, order=0):
    counts = Counter(order=order)
    for (op, kind), count in matrix.items():
        counts[kind if op == "replace" else op] += count
    return counts


def local_details(ref, output):
    """Single edits flanked by >=3 exact characters on both sides; pure long gaps."""
    ops = list(Lev.opcodes(ref, output))
    details = Counter()
    pairs = Counter()
    for n, (op, i, end, j, stop) in enumerate(ops):
        if op == "equal":
            continue
        size = max(end-i, stop-j)
        if op in ("insert", "delete") and size >= 20:
            details["long_" + op] += size
        if op == "replace":
            for x, y in zip(ref[i:end], output[j:stop]):
                if any(x in g and y in g for g in GROUPS):
                    details["four_groups"] += 1
                if char_type(x) == char_type(y):
                    details["same_" + char_type(x)] += 1
        if size != 1 or n == 0 or n + 1 == len(ops):
            continue
        left, right = ops[n-1], ops[n+1]
        if (left.tag == right.tag == "equal" and left.src_end-left.src_start >= 3
                and right.src_end-right.src_start >= 3):
            x, y = ref[i:end], output[j:stop]
            details["isolated_" + op] += 1
            if op == "replace":
                details["isolated_" + char_type(x)] += 1
                if char_type(x) == char_type(y) == "consonant":
                    pairs[x+y] += 1
                if any(x in g and y in g for g in GROUPS):
                    details["isolated_four_groups"] += 1
    return details, pairs


def analyze(page):
    ref, pred = page["ref"], page["pred"]
    raw = tally(ref, pred)
    trial, gain = reorder(ref, pred, page["cost"])
    remaining = raw if gain == 0 else tally(ref, trial)
    counts = collapse(remaining, gain)
    if sum(raw.values()) != page["cost"] or sum(counts.values()) != page["cost"]:
        raise ValueError(f"Unreconciled error counts for {page['id']}")
    details, pairs = local_details(ref, trial)
    return dict(id=page["id"], dataset=page["dataset"], subset=page["subset"],
                sha=page["sha"], reference_chars=len(ref), output_chars=len(pred),
                distance=page["cost"], counts=counts, details=details, pairs=pairs,
                ref_types=Counter(map(char_type, ref)), raw=raw, adjusted=remaining)


def summed(results, field):
    total = Counter()
    for r in results:
        total.update(r[field])
    return total


def aggregate(results):
    chars = sum(r["reference_chars"] for r in results)
    error = sum(r["distance"] for r in results)
    page_cer = statistics.mean(min(1, r["distance"] / r["reference_chars"]) for r in results)
    totals = summed(results, "counts")
    summary = {
        "pages": len(results), "reference_chars": chars, "output_chars": sum(r["output_chars"] for r in results),
        "distance": error, "exact_pages": sum(not r["distance"] for r in results),
        "pages_above_cap": sum(r["distance"] > r["reference_chars"] for r in results),
        "micro_cer_pct": 100 * error / chars, "mean_page_accuracy_pct": 100 * (1-page_cer),
        "reference_by_type": dict(summed(results, "ref_types")),
        "categories": {}, "details": dict(summed(results, "details")),
    }
    for label in CLASSES:
        x = totals[label]
        summary["categories"][label] = dict(
            count=x, error_share_pct=100*x/max(1, error), per_100_ref=100*x/chars,
            affected_pages=sum(r["counts"][label] > 0 for r in results),
            page_gain_if_removed_pp=100 * (page_cer - statistics.mean(
                min(1, (r["distance"]-r["counts"][label]) / r["reference_chars"]) for r in results)))
    for key in ("raw", "adjusted"):
        grid = summed(results, key)
        summary[key] = {c: {op: grid[op, c] for op in OPS} for c in CHAR_TYPES}
    return summary


def sensitivity(pages):
    options = {}
    for k in (12, 20, 32):
        gain = [reorder(p["ref"], p["pred"], p["cost"], k)[1] for p in pages]
        options[str(k)] = {"saved": sum(gain), "pages": sum(g > 0 for g in gain)}
    return options


def match_spans(text, fragments):
    """Use only complete, exact mappings of normalized fragments to OCR offsets."""
    start, spans = 0, []
    for idx, part in fragments:
        if not part:
            continue
        if text[start:start+1] == " ":
            start += 1
        if not text.startswith(part, start):
            return None
        end = start + len(part)
        spans.append((start, end, idx))
        start = end
    return spans if start == len(text) else None


def overlaps_larger(box, boxes):
    """Narrower, at most 60% as high and at least half covered by a single larger box."""
    x, y, r, b = box
    area = (r-x)*(b-y)
    for left, top, right, bottom in boxes:
        if (b-y) > 0.6*(bottom-top) or (r-x) >= (right-left):
            continue
        intersection = max(0, min(r, right)-max(x, left))*max(0, min(b, bottom)-max(y, top))
        if intersection >= 0.5*area > 0:
            return True
    return False


def line_stats(spans, extra):
    c = Counter(pages=1, insert=sum(extra))
    for i, j, _ in spans:
        if j-i < 4:
            continue
        n = sum(extra[i:j])
        if n >= 0.8*(j-i):
            c["mostly_extra_lines"] += 1
            c["mostly_extra_chars"] += n
        if n == j-i:
            c["fully_extra_lines"] += 1
            c["fully_extra_chars"] += n
    for key in ("mostly_extra", "fully_extra"):
        c[key + "_pages"] = int(c[key + "_lines"] > 0)
    return c


def box_stats(spans, boxes, extra, correct, max_chars=None):
    c = Counter(pages=1, insert=sum(extra))
    for i, j, idx in spans:
        if max_chars is not None and j-i > max_chars:
            continue
        if overlaps_larger(boxes[idx], boxes):
            c["boxes"] += 1
            c["chars"] += j-i
            c["extra"] += sum(extra[i:j])
            c["correct"] += sum(correct[i:j])
            c["fully_extra_boxes"] += int(sum(extra[i:j]) == j-i)
    c["affected_pages"] = int(c["boxes"] > 0)
    return c


def regions(pages, results):
    """Explore concentrations in original output, without deleting or rewriting a line."""
    import ocrbench_score as scorer
    by_line, all_boxes, short_boxes = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    models = {k: read(ROOT / f"{s}_results.json")["model_sha256"]
              for k, s, _ in SETS if k.startswith("thai_names")}
    for page, result in zip(pages, results):
        if result["counts"]["order"]:
            continue  # Avoid a shifted edit path when mapping to physical coordinates.
        text, key = page["pred"], page["dataset"]
        extra, correct = bytearray(len(text)), bytearray([1])*len(text)
        for op, _, _, _, j in changes(page["ref"], text):
            if op != "delete":
                correct[j] = 0
                extra[j] = int(op == "insert")
        parts = enumerate(map(scorer.norm, page["markdown"].splitlines()))
        lines = match_spans(text, parts)
        if lines is not None:
            stats = line_stats(lines, extra)
            by_line[key].update(stats)
            for col in ("fully_extra_chars", "mostly_extra_chars"):
                result[col] = stats[col]
        if key not in models:
            continue
        saved = read(CACHE / key / "readings" / models[key] / (page["sha"] + ".json"))
        if saved["markdown"] != page["markdown"]:
            raise ValueError(f"Snapshot does not match baseline on {page['id']}")
        ids = [idx for b in saved["blocks"] for idx in b["line_ids"]]
        parts = ((idx, scorer.norm(saved["lines"][idx]["text"])) for idx in ids)
        spans = match_spans(text, parts)
        if spans is None or len(ids) != len(set(ids)):
            continue
        boxes = [line["bbox"] for line in saved["lines"]]
        all_boxes[key].update(box_stats(spans, boxes, extra, correct))
        stats = box_stats(spans, boxes, extra, correct, max_chars=6)
        short_boxes[key].update(stats)
        result["short_box_extra"] = stats["extra"]
        result["short_box_correct"] = stats["correct"]
    return {label: {"overall": sum(group.values(), Counter()), "by_dataset": dict(group)}
            for label, group in [("lines", by_line), ("overlapping_boxes", all_boxes),
                                 ("short_overlapping_boxes", short_boxes)]}


def run(bench, out):
    pages = load_pages(bench)
    index(pages)
    if len({r["sha"] for r in pages}) != len(pages):
        raise ValueError("Repeated image across test suites")
    results = [analyze(p) for p in pages]
    main = aggregate(results)
    report = dict(baseline_commit=read(ROOT / "thai_visual_real_results.json")["baseline_commit"],
                  overall=main, unique_reference_strings=len({p["ref"] for p in pages}),
                  by_dataset={}, by_subset={}, order_by_window=sensitivity(pages),
                  regions=regions(pages, results))
    for key in ("dataset", "subset"):
        for name in sorted({r[key] for r in results}):
            report["by_" + key][name] = aggregate([r for r in results if r[key] == name])
    if not MISMATCHED.issubset({p["id"] for p in pages}):
        raise ValueError("Unexpected page IDs for sensitivity check")
    usable = [r for r in results if r["id"] not in MISMATCHED]
    without_filler = []
    for p, r in zip(pages, results):
        if p["id"] in MISMATCHED:
            continue
        t, s = FILL.sub("", p["ref"]), FILL.sub("", p["pred"])
        if not t:
            raise ValueError("Entire reference removed by filler sensitivity check")
        if t != p["ref"] or s != p["pred"]:
            r = analyze(dict(p, ref=t, pred=s, cost=Lev.distance(t, s)))
        without_filler.append(r)
    report["sensitivity"] = dict(
        mismatched_reference_ids=sorted(MISMATCHED),
        template_notice_ids=[p["id"] for p in pages if p["warning"]],
        without_five=aggregate(usable), without_five_and_fillers=aggregate(without_filler),
        without_first_wiki=aggregate([r for r in results if r["dataset"] != "wikisource_oldbooks"]),
        high_error=aggregate([r for r in results if 2*r["distance"] >= r["reference_chars"]]),
        below_half=aggregate([r for r in results if 2*r["distance"] < r["reference_chars"]]))
    report["isolated_consonant_pairs"] = [
        dict(reference=x, ocr=y, count=n) for (x, y), n in
        sorted(summed(results, "pairs").items(), key=lambda p: (-p[1], p[0]))[:30]]
    out.mkdir(parents=True, exist_ok=True)
    (out / "thai_error_analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    columns = ["id", "dataset", "subset", "sha", "reference_chars", "output_chars", "distance"]
    detail = ["long_insert", "long_delete", "four_groups", "isolated_four_groups"]
    region_cols = ["fully_extra_chars", "mostly_extra_chars", "short_box_extra", "short_box_correct"]
    with (out / "thai_error_pages.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns + ["uncapped_cer_pct", "review_reference"] + ["raw_" + o for o in OPS]
                        + list(CLASSES) + detail + region_cols)
        for r in sorted(results, key=lambda r: (-r["distance"], r["id"])):
            writer.writerow([r[k] for k in columns] + [round(100*r["distance"]/r["reference_chars"], 6),
                            int(r["id"] in MISMATCHED)] + [sum(r["raw"][o,c] for c in CHAR_TYPES) for o in OPS]
                            + [r["counts"][k] for k in CLASSES] + [r["details"][k] for k in detail]
                            + [r.get(k, "") for k in region_cols])
    print(len(results), "pages,", main["distance"], "edits,", main["reference_chars"], "reference characters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=OPEN)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.bench, args.out)
