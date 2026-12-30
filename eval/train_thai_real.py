"""Train a local visual verifier on Thai Wikisource scans, without benchmark supervision."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from aksonocr_lite import Converter
from aksonocr_lite.models import model_path
from aksonocr_lite.thai_visual import BASES, MARKS, ThaiVisual, alternatives, features, peaks, windows
from eval.bench_thai_wikisource import pages
from eval.train_thai_visual import fit


def split_books(rows):
    """Group numbered volumes before splitting, also checking duplicate transcripts."""
    groups = {}
    for row in rows:
        book = re.sub(r" \(\d+\)$", "", Path(row["book"]).stem).casefold()
        groups.setdefault(book, []).append(row)
    keys = sorted(groups, key=lambda s: hashlib.sha256(s.encode()).digest())
    dev = set(keys[::5])
    result = {"train": [], "dev": []}
    for key, group in groups.items():
        result["dev" if key in dev else "train"].extend(group)
    transcripts = [{re.sub(r"\s", "", row["reference"]) for row in group} for group in result.values()]
    if transcripts[0] & transcripts[1]:
        raise ValueError("Repeated transcription across partitions")
    return result


class Capture:
    """Observe the exact CTC peaks available to the visual verifier. Never change a reading."""

    def __init__(self):
        self.lines = []

    def propose(self, x, width, timesteps, p, ids, confidence, chars):
        steps = list(peaks(ids, confidence))
        tokens = [chars[ids[t]] for t in steps]
        if len(tokens) < 3 or not any(t and "ก" <= t[0] <= "ฮ" for t in tokens):
            return
        samples = windows(x, steps, width, timesteps)
        crops = np.rint(np.clip((samples + 1) * 127.5, 0, 255)).astype(np.uint8)
        top = np.argpartition(-p[steps], 5, axis=1)[:, :5]
        prob = np.take_along_axis(p[steps], top, axis=1)
        order = np.argsort(-prob, axis=1)
        self.lines.append(("".join(tokens), crops, np.take_along_axis(top, order, 1),
                           np.take_along_axis(prob, order, 1), ids[steps]))


def _init():
    global converter
    cv2.setNumThreads(1)
    converter = Converter(device="cpu")


def extract(task):
    path, target = task
    capture = Capture()
    converter.rec.visual = capture
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(path)
    page = converter.page(image)
    # Exclude discarded orientations, duplicates and boxes omitted from the Markdown.
    used, values, lens = set(), [], []
    for text, crops, top, prob, greedy in capture.lines:
        if text not in page.markdown or text in used or np.any(top[:, 0] != greedy):
            continue
        used.add(text)
        values.append((crops, top, prob))
        lens.append(len(crops))
    if values:
        x, ids, probs = (np.concatenate(v) for v in zip(*values))
        np.savez_compressed(target, x=x, ids=ids, probs=probs, lengths=lens)
    else:
        np.savez(target, lengths=[])
    return len(values)


def collect(args, partitions):
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {name: [r["id"] for r in rows] for name, rows in partitions.items()}
    (args.output / "split.json").write_text(json.dumps(manifest, indent=2))
    tasks = [(args.root / row["image"], args.output / (row["id"] + ".npz"))
             for split in partitions.values() for row in split]
    total = 0
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        for n, count in enumerate(pool.map(extract, tasks), 1):
            total += count
            if n % 25 == 0 or n == len(tasks):
                print(n, "pages", total, "lines", flush=True)


def reference_clusters(text):
    # Keep stacked marks and sara am on their base, just as in rec_charset.json.
    return re.findall(r"[ก-ฮ][ัำิ-ฺ็-๎]*|.", "".join(text.split()))


def labels_for(tokens, reference):
    """Align by surrounding context only, without assuming the OCR token is correct."""
    positions = [i for i, token in enumerate(tokens) if token.strip()]
    words = [tokens[i] for i in positions]
    labels = [None] * len(tokens)
    if len(words) < 7:
        return labels
    # Prefer 3+3 neighbors, retaining at least one anchor on either side at line ends.
    for j in range(1, len(words) - 1):
        if not "ก" <= words[j][0] <= "ฮ":
            continue
        start = max(0, min(j - 3, len(words) - 7))
        left, right = words[start:j], words[j+1:start+7]
        matches = [k for k in reference[1].get(left[-1], ())
                   if k >= len(left) and reference[0][k-len(left):k] == left
                   and reference[0][k+1:k+1+len(right)] == right]
        if len(matches) == 1:
            labels[positions[j]] = reference[0][matches[0]]
    return labels


def indexed_reference(text):
    clusters = reference_clusters(text)
    starts = {}
    for k, token in enumerate(clusters[:-1]):
        starts.setdefault(token, []).append(k+1)
    return clusters, starts


def lines(rows, root):
    with open(model_path("rec_charset.json"), encoding="utf8") as f:
        chars = np.asarray(json.load(f)["chars"])
    for row in rows:
        reference = indexed_reference(row["reference"])
        with np.load(root / (row["id"] + ".npz")) as data:
            if not len(data["lengths"]):
                continue
            x = data["x"].astype(np.float32) / 127.5 - 1
            top, probs = chars[data["ids"]], data["probs"]
            start = 0
            for end in np.cumsum(data["lengths"]):
                tokens = top[start:end, 0].tolist()
                labels = labels_for(tokens, reference)
                yield row["id"], x[start:end], top[start:end], probs[start:end], labels
                start = end


def training_set(rows, root):
    crops, labels, wrong, eligible = [], [], [], []
    for _, x, top, _, truth in lines(rows, root):
        for pos, target in enumerate(truth):
            if not target or not "ก" <= target[0] <= "ฮ" or target[1:] not in MARKS:
                continue
            predicted = str(top[pos, 0])
            base = BASES.find(target[0])
            # Unrelated, unmarked consonants do not train either substitution task.
            if base < 0 and len(target) == 1 and len(predicted) == 1:
                continue
            crops.append(x[pos])
            labels.append((base, MARKS.index(target[1:])))
            wrong.append(predicted != target)
            eligible.append(alternatives(predicted, target) is not None)
    if not any(eligible):
        raise ValueError("No aligned, correctable errors found")
    inputs = np.concatenate([features(np.stack(crops[i:i+500])) for i in range(0, len(crops), 500)])
    return inputs, np.array(labels), np.array(wrong), np.array(eligible)


def train(rows, root):
    x, y, wrong, eligible = training_set(rows, root)
    counts = dict(crops=len(x), mistakes=int(wrong.sum()), substitutions=int(eligible.sum()))
    print(counts, flush=True)
    # Keep correctly read negatives. Give real mistakes 3x and in-scope mistakes 6x weight.
    repeats = 1 + 2 * wrong + 3 * eligible
    model = fit(np.repeat(x, repeats, axis=0), np.repeat(y, repeats, axis=0), epochs=28)
    np.savez_compressed(root / "real.npz", **model, require_lm=True)
    (root / "counts.json").write_text(json.dumps(counts, indent=2))


def validate(rows, root, baseline_path=None):
    """Replay uncertain peaks on development books. Never infer a label for an unmatched crop."""
    visual = ThaiVisual(root / "real.npz", Converter(device="cpu").rec.rescorer)
    counts = Counter()
    outcomes = {key: Counter() for key in ("pixels", "confirmed")}
    isolated = {key: Counter() for key in outcomes}
    if baseline_path:
        import ocrbench_score as official
        from rapidfuzz.distance import Levenshtein

        refs = {row["id"]: official.norm(row["reference"]) for row in rows}
        with baseline_path.open(encoding="utf8") as f:
            baseline = {r["id"]: r["baseline"] for r in map(json.loads, f) if r["id"] in refs}
        if baseline.keys() != refs.keys():
            raise ValueError("Missing development page predictions")
    for key, x, top, probs, truth in lines(rows, root):
        counts["lines"] += 1
        tokens = top[:, 0].tolist()
        candidates = []
        for i in np.flatnonzero((probs[:, 0] < .98) & (probs[:, 1] >= .02)):
            second = str(top[i, 1])
            pair = alternatives(tokens[i], second)
            if pair:
                cost = math.log(probs[i, 0] / probs[i, 1])
                candidates.append((i, i, second, cost, pair))
        if not candidates:
            continue
        counts["candidates"] += len(candidates)
        heads = visual.logits(x[[c[0] for c in candidates]])
        confirmed = visual._confirmed(tokens, candidates, heads)
        for n, (_, i, second, cost, (head, a, b)) in enumerate(candidates):
            scores = heads[head][n]
            if scores.argmax() != b or scores[b] - scores[a] <= cost:
                continue
            outcome = ("unaligned" if truth[i] is None else "fixed" if second == truth[i]
                       else "harmed" if tokens[i] == truth[i] else "still_wrong")
            trial = "".join(tokens[:i] + [second] + tokens[i+1:])
            modes = ("pixels", "confirmed") if confirmed == trial else ("pixels",)
            for mode in modes:
                outcomes[mode][outcome] += 1
            if baseline_path:
                # Score a single edit in context even if the six adjacent tokens did not align.
                line, page = "".join(tokens), baseline[key]
                effect = "ambiguous_line"
                if page.count(line) == 1:
                    old = Levenshtein.distance(official.norm(page), refs[key])
                    new = Levenshtein.distance(official.norm(page.replace(line, trial, 1)), refs[key])
                    effect = "better" if new < old else "worse" if new > old else "tied"
                for mode in modes:
                    isolated[mode][effect] += 1
    result = {**counts, **outcomes}
    if baseline_path:
        result["isolated_page_edits"] = isolated
    print(result)
    (root / "dev.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/wikisource_oldbooks"))
    parser.add_argument("--previous", type=Path, default=Path(".cache/openthaibench_v1"))
    parser.add_argument("--output", type=Path, default=Path(".cache/thai_real"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dev-baseline", type=Path, help="optional Wikisource predictions.jsonl for edit diagnostics")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="fit from previously extracted training scans")
    mode.add_argument("--validate", action="store_true", help="evaluate decisions on cached development crops")
    args = parser.parse_args()
    parts = split_books(pages(args.root, args.previous))
    for key, rows in parts.items():
        print(key, len(rows), "pages", len(set(r["book"] for r in rows)), "books")
    if args.train:
        train(parts["train"], args.output)
    elif args.validate:
        validate(parts["dev"], args.output, args.dev_baseline)
    else:
        collect(args, parts)
