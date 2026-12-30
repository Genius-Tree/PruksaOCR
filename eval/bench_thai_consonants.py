"""Compare default, real-scan + LM, and consonant-only OCR on new Thai government pages."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from aksonocr_lite import Converter
from aksonocr_lite.thai_visual import ThaiVisual
from eval.bench_thai_wikisource import check_substitutions, compare, substitution_diagnostics

REVISION = "5720d909d4a5bbc2c4c43ed2205eb500663a7ded"
SPLITS = {"google_docs": 1, "saraban_6types": 2, "data": 3}
MODES = ("baseline", "latest", "consonants")


def read_rows(path):
    with path.open(encoding="utf8") as f:
        return list(map(json.loads, f))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(root, wiki, bench):
    """Select only by metadata and duplicate checks. Runs before seeing any new OCR."""
    import ocrbench_score as official
    import pyarrow.parquet as pq
    from rapidfuzz import fuzz, process

    def canonical(text):
        return "".join(official.norm(text).casefold().split())

    old = read_rows(wiki / "pages.jsonl")
    sources = [r for f in sorted((bench / "data").glob("*.parquet"))
               for r in pq.read_table(f, columns=["reference", "image_sha256"]).to_pylist()]
    if len(old) != 300 or len(sources) != 415:
        raise ValueError("Need all prior Wikisource and OpenThaiOCR-Bench pages")
    hashes = {digest((wiki / r["image"]).read_bytes()) for r in old}
    hashes.update(r["image_sha256"] for r in sources)
    texts = [canonical(r["reference"]) for r in old + sources]
    meta = json.loads((root / "govern.json").read_text())
    if meta["sha"] != REVISION:
        raise ValueError("Unexpected dataset revision")
    files = {r["rfilename"]: r for r in meta["siblings"]}
    pages, seen, exclusions = [], set(), Counter()
    (root / "images").mkdir(exist_ok=True)
    for source, n in SPLITS.items():
        for i in range(n):
            filename = f"{source}/test-{i:05}-of-{n:05}.parquet"
            path = root / filename
            h = hashlib.sha256()
            with path.open("rb") as f:
                for buf in iter(lambda: f.read(2**20), b""):
                    h.update(buf)
            if h.hexdigest() != files[filename]["lfs"]["sha256"]:
                raise ValueError(f"Invalid file {filename}")
            pf = pq.ParquetFile(path)
            cols = ["image", "sha256", "doc_id", "gt_status", "ground_truth_text"]
            if "page_num" in pf.schema_arrow.names:
                cols.append("page_num")
            for batch in pf.iter_batches(batch_size=8, columns=cols):
                for r in batch.to_pylist():
                    if r["gt_status"] != "human_verified":
                        exclusions[r["gt_status"]] += 1
                        continue
                    ref = r["ground_truth_text"] or ""
                    text = canonical(ref)
                    image = r["image"]["bytes"]
                    sha = digest(image)
                    key = (r["sha256"], r.get("page_num", 1))
                    if not text:
                        exclusions["empty_reference"] += 1
                        continue
                    if key in seen or sha in hashes:
                        exclusions["duplicate_page"] += 1
                        continue
                    if process.extractOne(text, texts, scorer=fuzz.ratio, score_cutoff=98):
                        exclusions["duplicate_text"] += 1
                        continue
                    seen.add(key)
                    hashes.add(sha)
                    texts.append(text)
                    (root / "images" / sha).write_bytes(image)
                    pages.append(dict(id=sha, subset=source, document=r["sha256"], page=key[1],
                                      reference=ref))
            print(filename, len(pages), flush=True)
    with (root / "pages.jsonl").open("w", encoding="utf8") as out:
        for r in pages:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    (root / "exclusions.json").write_text(json.dumps(exclusions, indent=2))
    print("Selected", len(pages), "pages", len({r["document"] for r in pages}), "documents", exclusions)


class Probe:
    """Run both verifiers on the same OCR tensors, returning the unmodified baseline."""

    def __init__(self, variants):
        self.variants = variants
        self.active = set()

    def propose(self, *args):
        for mode, verifier in self.variants.items():
            if verifier.propose(*args) is not None:
                self.active.add(mode)
        return None


def _init(model):
    global converter, variants
    cv2.setNumThreads(1)
    converter = Converter(device="cpu")
    lm = converter.rec.rescorer
    variants = {m: ThaiVisual(model, lm, consonants_only=m == "consonants") for m in MODES[1:]}


def _predict(task):
    idx, path, full = task
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(path)
    probe = Probe(variants)
    converter.rec.visual = None if full else probe
    original = converter.page(image.copy(), index=idx).markdown or ""
    result = {"id": path.name, "baseline": original, "rerun": []}
    for mode, verifier in variants.items():
        # Without any proposed edit, all text and downstream layout are identical.
        # Always run a full pass for pages with proposals and every 20th control.
        if full or mode in probe.active or idx % 20 == 0:
            converter.rec.visual = verifier
            output = converter.page(image.copy(), index=idx).markdown or ""
            if not full and mode not in probe.active and output != original:
                raise ValueError(f"Inconsistent no-op control {path.name}")
            result["rerun"].append(mode)
            result[mode] = output
        else:
            result[mode] = original
    return result


def run(root, model, workers, full):
    pages = read_rows(root / "pages.jsonl")
    tasks = [(i, root / "images" / r["id"], full) for i, r in enumerate(pages)]
    start = time.perf_counter()
    temp = root / "predictions.partial"
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(model,)) as pool:
        with temp.open("w", encoding="utf8") as f:
            for i, row in enumerate(pool.map(_predict, tasks), 1):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if i == 1 or i % 20 == 0 or i == len(tasks):
                    print(i, "/", len(tasks), round(time.perf_counter() - start, 1), flush=True)
    temp.replace(root / "predictions.jsonl")


def consonant_edits(before, after):
    """Validate raw codepoints independently of model logic, including leading vowels."""
    counts = check_substitutions(before, after)
    if counts["vowel"] or counts["tone"]:
        raise ValueError("Consonant-only mode altered a Thai vowel or tone")
    return counts["base"]


def score(pages, predictions):
    import ocrbench_score as official
    from rapidfuzz.distance import Levenshtein

    ids = [p["id"] for p in pages]
    rows = {r["id"]: r for r in predictions}
    if (not ids or len(ids) != len(set(ids)) or len(rows) != len(predictions)
            or rows.keys() != set(ids)):
        raise ValueError("Missing, duplicate or unexpected page")
    n_changes = 0
    for key in ids:
        try:
            n_changes += consonant_edits(rows[key]["baseline"], rows[key]["consonants"])
        except ValueError as exc:
            raise ValueError(f"{key}: {exc}") from exc

    truth = [official.norm(p["reference"]) for p in pages]
    distances = {}
    errors = {}
    edits = {}
    for mode in MODES:
        outputs = [official.norm(rows[key][mode]) for key in ids]
        distances[mode] = np.array([Levenshtein.distance(ref, out) for ref, out in zip(truth, outputs)])
        errors[mode] = np.array([official.cer(ref, out) for ref, out in zip(truth, outputs)])
        if mode != "baseline":
            edits[mode] = substitution_diagnostics(
                (key, ref, rows[key]["baseline"], rows[key][mode]) for key, ref in zip(ids, truth))

    def summary(indices):
        docs, grouped = np.unique([pages[i]["document"] for i in indices], return_inverse=True)
        result = {"pages": len(indices), "documents": len(docs), "modes": {}, "comparisons": {}}
        for mode in MODES:
            result["modes"][mode] = {
                "accuracy_pct": 100 * (1 - float(errors[mode][indices].mean())),
                "edit_distance": int(distances[mode][indices].sum()),
            }
        for a, b in (("baseline", "latest"), ("baseline", "consonants"), ("latest", "consonants")):
            changed = sum(rows[ids[i]][a] != rows[ids[i]][b] for i in indices)
            diff = compare(errors[a][indices], errors[b][indices], grouped, changed)
            diff["equal_document_delta_pp"] = diff.pop("equal_book_delta_pp")
            # A single word can repeat across pages of one document. Measure how
            # sensitive the paired difference is to removing any one document.
            gains = 100 * np.bincount(grouped, weights=errors[a][indices] - errors[b][indices])
            sizes = np.bincount(grouped)
            diff["better_documents"] = int((gains > 0).sum())
            diff["worse_documents"] = int((gains < 0).sum())
            if len(docs) > 1 and np.any(gains):
                reduced = (gains.sum() - gains) / (len(indices) - sizes)
                j = int(np.argmax(np.abs(reduced - diff["delta_pp"])))
                diff["leave_one_document_out"] = {
                    "most_influential": str(docs[j]), "pages": int(sizes[j]),
                    "delta_pp_without_it": float(reduced[j]),
                    "range_pp": [float(reduced.min()), float(reduced.max())],
                }
            result["comparisons"][f"{b}_vs_{a}"] = diff
        return result

    return {
        "overall": summary(list(range(len(ids)))),
        "sets": {s: summary([i for i, r in enumerate(pages) if r["subset"] == s]) for s in SPLITS},
        "normalized_reference_chars": sum(map(len, truth)),
        "raw_pages_checked": len(ids),
        "consonant_changes": n_changes,
        "isolated_edits_vs_baseline": edits,
        "page_ids_sha256": digest("\n".join(sorted(ids)).encode()),
        "full_replays": dict(Counter(mode for r in predictions for mode in r["rerun"])),
        "changed_pages": {
            key: {"subset": pages[i]["subset"], "cer": {m: float(errors[m][i]) for m in MODES}}
            for i, key in enumerate(ids) if len({rows[key][m] for m in MODES}) > 1
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/thai_consonants"))
    parser.add_argument("--wiki", type=Path, default=Path(".cache/wikisource_oldbooks"))
    parser.add_argument("--bench", type=Path, default=Path("../AksonOCR-Lite/.cache/openthaibench_v1"))
    parser.add_argument("--model", type=Path, default=Path("eval/thai_visual_real.npz"))
    parser.add_argument("--workers", type=int, default=4)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--score", action="store_true")
    action.add_argument("--full", action="store_true", help="repeat full-page inference even on unchanged pages")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.root, args.wiki, args.bench)
    elif args.score:
        result = score(read_rows(args.root / "pages.jsonl"), read_rows(args.root / "predictions.jsonl"))
        result.update(revision=REVISION, model_sha256=digest(args.model.read_bytes()),
                      excluded=json.loads((args.root / "exclusions.json").read_text()))
        print(json.dumps(result, indent=2))
    else:
        run(args.root, args.model, args.workers, args.full)
