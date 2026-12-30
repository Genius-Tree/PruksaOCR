"""Paired offline benchmark for frozen PySR consonant verifier (A/B/C/D).

Compares on fresh, screened, unseen documents using frozen CTC captures from A:
  A  baseline     default Converter(device="cpu", mode="standard")
  B  visual_prev  previous ThaiVisual (eval/thai_visual_real.npz, consonants_only=True)
  C  pysr         frozen symbolic equations from eval/thai_pysr_models.json
  D  linear       frozen class-balanced Ridge control from eval/thai_pysr_models.json

Emitted OCR is never mutated. Every candidate edit passes the identical LM and
ThaiNameGuard gate across B/C/D and is checked with raw codepoint validation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time
from types import SimpleNamespace
from urllib.parse import unquote

import cv2
import numpy as np
from PIL import Image

from aksonocr_lite import Converter
from aksonocr_lite.models import model_path
from aksonocr_lite.thai_names import ThaiNameGuard
from aksonocr_lite.thai_repeat import _word
from aksonocr_lite.thai_visual import ThaiVisual, alternatives, features, peaks, windows
from eval.bench_thai_consonants import consonant_edits
from eval.train_thai_pysr import equation, scale
from eval.train_thai_real import indexed_reference, labels_for

ROOT = Path(".cache/thai_pysr")
MODELS_PATH = Path("eval/thai_pysr_models.json")
SPLIT_PATH = Path("eval/thai_pysr_split.json")
PREV_VISUAL = Path("eval/thai_visual_real.npz")
BENCH_DIR = Path("../AksonOCR-Lite/.cache/openthaibench_v1")
OUT_JSON = Path("eval/thai_pysr_results.json")
OUT_PAGES = Path("eval/thai_pysr_pages.jsonl")
CATEGORIES = ("general", "tables", "old_books", "photos", "charts")
METHODS = ("baseline", "visual_prev", "pysr", "linear")
GATE = 0.98
FLOOR = 0.02


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def book_key(value: str) -> str:
    s = unquote(str(value or ""))
    s = Path(s).stem
    s = re.sub(r" \(\d+\)$", "", s)
    return re.sub(r"[\s_]+", "", s).casefold()


def canonical_text(text: str) -> str:
    import ocrbench_score as official

    return "".join(official.norm(text).casefold().split())


def load_prior_index(bench_dir: Path) -> tuple[set[str], set[str], set[str], list[str]]:
    """Collect image hashes, IDs, normalized book keys, and texts from all prior datasets."""
    hashes: set[str] = set()
    ids: set[str] = set()
    books: set[str] = set()
    texts: list[str] = []

    if SPLIT_PATH.exists():
        for r in json.loads(SPLIT_PATH.read_text(encoding="utf8")):
            ids.add(str(r["id"]))
            if r.get("book"):
                books.add(book_key(r["book"]))

    rc1_csv = Path("eval/release_rc1.csv")
    if rc1_csv.exists():
        import csv

        with rc1_csv.open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                ids.add(r["page"])
                if r.get("image_sha256"):
                    hashes.add(r["image_sha256"])

    # External 415-page OpenThaiOCR-Bench-v1
    if (bench_dir / "data").exists():
        import pyarrow.parquet as pq

        for f in sorted((bench_dir / "data").glob("*.parquet")):
            for r in pq.read_table(f, columns=["id", "set", "source_ref", "image_sha256", "reference"]).to_pylist():
                pid = str(r["id"])
                ids.add(pid)
                ids.add(pid.split("/")[-1])
                if r.get("image_sha256"):
                    hashes.add(r["image_sha256"])
                if r.get("set") == "old_books" and r.get("source_ref"):
                    books.add(book_key(r["source_ref"].rsplit("/", 1)[0]))
                if r.get("reference"):
                    texts.append(canonical_text(r["reference"]))

    # Prior eval plans / inputs
    for pat in ("*_plan.jsonl", "*_inputs.jsonl"):
        for p in sorted(Path("eval").glob(pat)):
            for line in p.read_text(encoding="utf8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if isinstance(r, list) and r:
                    books.add(book_key(str(r[0])))
                elif isinstance(r, dict):
                    for k in ("id", "key", "page"):
                        if r.get(k):
                            ids.add(str(r[k]))
                    for k in ("book", "source", "document"):
                        if r.get(k):
                            books.add(book_key(str(r[k])))
                    if r.get("sha"):
                        hashes.add(str(r["sha"]))
                    if r.get("image_sha256"):
                        hashes.add(str(r["image_sha256"]))

    # Prior .cache pages.jsonl files (excluding thai_pysr itself)
    cache_lists = list(Path(".cache").glob("*/pages.jsonl")) + list(Path(".cache").glob("*/*/pages.jsonl"))
    for p in sorted(cache_lists):
        if "thai_pysr" in p.parts:
            continue
        root = p.parent
        for line in p.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("id"):
                ids.add(str(r["id"]))
            if r.get("book"):
                books.add(book_key(r["book"]))
            if r.get("title"):
                books.add(book_key(str(r["title"]).rsplit("/", 1)[0]))
            if r.get("sha"):
                hashes.add(str(r["sha"]))
            if r.get("image") and (root / r["image"]).is_file():
                hashes.add(sha_file(root / r["image"]))
            if r.get("reference"):
                texts.append(canonical_text(r["reference"]))

    # Modern Thai v1 planned items if present
    planned = Path(".cache/modern_thai_v1/planned.json")
    if planned.exists():
        for item in json.loads(planned.read_text(encoding="utf8")):
            if isinstance(item, list) and len(item) >= 2:
                books.add(book_key(str(item[1])))

    # Deduplicate prior canonical texts
    uniq_texts = [t for t in dict.fromkeys(texts) if len(t) >= 20]
    return hashes, ids, books, uniq_texts


def screen_candidates(root: Path, bench_dir: Path) -> tuple[list[dict], dict]:
    """Load and screen fresh Wikisource and ThaiOCRBench pages against all prior sets."""
    from rapidfuzz import fuzz, process

    prior_hashes, prior_ids, prior_books, prior_texts = load_prior_index(bench_dir)
    cand_kind = {}
    cand_path = root / "candidates.json"
    if cand_path.exists():
        for kind, _book, _num, title, _key in json.loads(cand_path.read_text(encoding="utf8")):
            cand_kind[title] = "old_books" if kind == "books" else "general"

    candidates = []
    # 1. Wikisource fresh pages
    wiki_jsonl = root / "wiki/pages.jsonl"
    if wiki_jsonl.exists():
        for line in wiki_jsonl.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            img_path = root / "wiki" / r["image"]
            raw = img_path.read_bytes()
            candidates.append(
                dict(
                    id=str(r["id"]),
                    source="wikisource",
                    document=book_key(r["book"]),
                    book=str(r["book"]),
                    title=str(r.get("title", "")),
                    initial_category=cand_kind.get(r.get("title", ""), "general"),
                    image_path=str(img_path),
                    image_sha256=sha_bytes(raw),
                    reference=str(r["reference"]),
                    exif_camera=False,
                )
            )

    # 2. Fresh ThaiOCRBench pages
    fresh_path = root / "fresh.json"
    if fresh_path.exists():
        fresh = json.loads(fresh_path.read_text(encoding="utf8"))
        for k, r in sorted(fresh.items()):
            img_path = root / f"{k}.img"
            raw = img_path.read_bytes()
            im = Image.open(BytesIO(raw))
            has_cam = bool(im.getexif().get(272))
            candidates.append(
                dict(
                    id=str(r["id"]),
                    source="thaiocrbench_fresh",
                    document=str(r["id"]),
                    book=str(r["id"]),
                    title=str(r["id"]),
                    initial_category="photos" if has_cam else None,
                    image_path=str(img_path),
                    image_sha256=sha_bytes(raw),
                    reference=str(r["ref"]),
                    exif_camera=has_cam,
                )
            )

    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()
    kept_texts: list[str] = []
    kept: list[dict] = []
    exclusions = Counter()
    excluded_items = []

    for c in candidates:
        ctext = canonical_text(c["reference"])
        reason = None
        if not ctext:
            reason = "empty_reference"
        elif c["id"] in prior_ids or c["id"].replace("ty_", "") in prior_ids:
            reason = "prior_id"
        elif c["image_sha256"] in prior_hashes:
            reason = "prior_image_sha256"
        elif c["source"] == "wikisource" and c["document"] in prior_books:
            reason = "prior_book"
        elif c["id"] in seen_ids or c["image_sha256"] in seen_hashes:
            reason = "duplicate_within_test"
        elif len(ctext) >= 20 and process.extractOne(ctext, prior_texts, scorer=fuzz.ratio, score_cutoff=98):
            reason = "near_duplicate_prior_text"
        elif len(ctext) >= 20 and kept_texts and process.extractOne(ctext, kept_texts, scorer=fuzz.ratio, score_cutoff=98):
            reason = "near_duplicate_within_test"

        if reason:
            exclusions[reason] += 1
            excluded_items.append(dict(id=c["id"], source=c["source"], reason=reason))
            continue
        seen_ids.add(c["id"])
        seen_hashes.add(c["image_sha256"])
        kept_texts.append(ctext)
        kept.append(c)

    screening = dict(
        candidates=len(candidates),
        kept=len(kept),
        excluded_total=len(excluded_items),
        exclusions_by_reason=dict(exclusions),
        excluded_items=excluded_items,
        prior_counts=dict(
            image_sha256=len(prior_hashes),
            ids=len(prior_ids),
            books=len(prior_books),
            canonical_texts=len(prior_texts),
        ),
    )
    return kept, screening


class CTCProbe:
    """Non-mutating CTC observer returning None so OCR output is unchanged."""

    def __init__(self):
        self.lines: dict[str, dict | None] = {}
        self.all_lines: list[dict] = []

    def propose(self, x, width, timesteps, p, ids, confidence, chars):
        steps = list(peaks(ids, confidence))
        tokens = [chars[ids[t]] for t in steps]
        text = "".join(tokens)
        cands = []
        cand_steps = []
        for pos, t in enumerate(steps):
            first = tokens[pos]
            if confidence[t] >= GATE or not first or not "ก" <= first[0] <= "ฮ":
                continue
            runner = int(np.argpartition(p[t], -2)[-2])
            if runner == ids[t] or p[t, runner] < FLOOR:
                continue
            second = chars[runner]
            pair = alternatives(first, second)
            if pair is not None and pair[0] == 0:
                cost = math.log(float(confidence[t]) / float(p[t, runner]))
                cands.append(
                    dict(
                        pos=pos,
                        char_pos=sum(len(tok) for tok in tokens[:pos]),
                        first=first,
                        second=second,
                        key=first[0] + second[0],
                        a=int(pair[1]),
                        b=int(pair[2]),
                        cost=float(cost),
                        p1=float(confidence[t]),
                        p2=float(p[t, runner]),
                    )
                )
                cand_steps.append(t)
        feats = None
        patches = None
        if cand_steps:
            patches = windows(x, cand_steps, width, timesteps)
            feats = features(patches)
        rec = dict(text=text, tokens=tokens, candidates=cands, features=feats, patches=patches)
        self.all_lines.append(rec)
        # Disallow ambiguous duplicate line texts
        if text in self.lines:
            self.lines[text] = None
        else:
            self.lines[text] = rec
        return None


def page_category(item: dict, page_dict: dict) -> str:
    if item["initial_category"] is not None:
        return item["initial_category"]
    kinds = {r.get("kind") for r in (page_dict.get("regions") or [])}
    if "chart" in kinds:
        return "charts"
    if "table" in kinds:
        return "tables"
    return "general"


def strip_timings(page_dict: dict) -> dict:
    return {k: v for k, v in page_dict.items() if k != "timings"}


def build_shell_page(pd: dict, index: int):
    return SimpleNamespace(
        index=index,
        markdown=pd["markdown"],
        lines=[SimpleNamespace(text=l["text"], bbox=l["bbox"]) for l in pd["lines"]],
        blocks=[
            SimpleNamespace(id=b["id"], label=b["label"], html=bool(b.get("html")), text=b["text"], line_ids=b["line_ids"])
            for b in pd["blocks"]
        ],
        regions=pd.get("regions") or [],
    )


def apply_line_edit_in_page_dict(pd: dict, line_idx: int, old_text: str, new_text: str) -> bool:
    """Apply a single line edit to a copied page dict if unambiguous."""
    if pd["lines"][line_idx]["text"] != old_text:
        return False
    if pd["markdown"].count(old_text) != 1:
        return False
    new_md = pd["markdown"].replace(old_text, new_text, 1)
    # Check raw codepoints strictly
    consonant_edits(old_text, new_text)
    consonant_edits(pd["markdown"], new_md)
    pd["lines"][line_idx]["text"] = new_text
    pd["markdown"] = new_md
    for b in pd["blocks"]:
        if line_idx in b["line_ids"] and b["text"].count(old_text) == 1:
            b["text"] = b["text"].replace(old_text, new_text, 1)
    return True


def score_candidate_matrix(method: str, key: str, feat: np.ndarray, patch: np.ndarray, cand: dict, ctx: dict) -> tuple[bool, float]:
    """Return (pixel_accept, score) for a single candidate."""
    if method == "visual_prev":
        logits = ctx["visual"].logits(patch[None])[0][0]
        margin = float(logits[cand["b"]] - logits[cand["a"]])
        ok = bool(int(logits.argmax()) == cand["b"] and margin > cand["cost"])
        return ok, margin
    if method == "visual_prev_cutoff":
        cut = ctx["models"]["previous"]["cutoff"]
        if cut is None:
            return False, float("-inf")
        logits = ctx["visual"].logits(patch[None])[0][0]
        margin = float(logits[cand["b"]] - logits[cand["a"]])
        ok = bool(int(logits.argmax()) == cand["b"] and np.isfinite(margin) and margin >= cut)
        return ok, margin
    entry = ctx["models"]["pairs"].get(key)
    variant = ctx["variant"]
    if not entry or "variants" not in entry:
        return False, float("-inf")
    v = entry["variants"][variant]
    if method == "pysr":
        spec = v["symbolic"]
        cut = spec["cutoff"]
        if cut is None:
            return False, float("-inf")
        x = scale(feat[None].astype(float), v)
        s = float(equation(spec["expression"], x)[0])
        return bool(np.isfinite(s) and s >= cut), s
    if method == "linear":
        spec = v["linear"]
        cut = spec["cutoff"]
        if cut is None:
            return False, float("-inf")
        x = scale(feat[None].astype(float), v)
        coef = np.asarray(spec["coef"], dtype=float)
        s = float(coef[0] + (x @ coef[1:])[0])
        return bool(np.isfinite(s) and s >= cut), s
    raise ValueError(f"Unknown method: {method}")


def select_line_edit(rec: dict, method: str, ctx: dict, scoped_guard, previous: str) -> tuple[str | None, dict | None, dict]:
    """Run pixel scorer + shared LM + ThaiNameGuard gate on one line.

    Returns (trial_text_or_None, chosen_candidate_or_None, meta).
    """
    cands = rec["candidates"]
    if not cands:
        return None, None, dict(candidates=0, pixel_pass=0, lm_pass=0, guard_blocked=0, outside_word=0, split_word=0)
    rescorer = ctx["rescorer"]
    tokens = rec["tokens"]
    original = rec["text"]
    meta = dict(candidates=len(cands), pixel_pass=0, lm_pass=0, guard_blocked=0, outside_word=0, split_word=0)

    if sum("ก" <= c <= "๎" for c in original) < rescorer.min_thai:
        return None, None, meta

    lm = rescorer.lm
    original_score = None
    best_gain = 0.0
    best_trial = None
    best_cand = None
    oov_orig = None

    for idx, c in enumerate(cands):
        ok, _sc = score_candidate_matrix(method, c["key"], rec["features"][idx], rec["patches"][idx], c, ctx)
        if not ok:
            continue
        meta["pixel_pass"] += 1
        pos = c["pos"]
        trial = "".join(tokens[:pos]) + c["second"] + "".join(tokens[pos + 1 :])
        if oov_orig is None:
            oov_orig = rescorer.oov(original)
        if rescorer.oov(trial) > oov_orig:
            continue
        if original_score is None:
            original_score = lm.logp(lm.start, original)[0]
        gain = lm.logp(lm.start, trial)[0] - original_score
        if gain > max(2.0, c["cost"], best_gain):
            meta["lm_pass"] += 1
            best_gain = gain
            best_trial = trial
            best_cand = c

    if best_trial is None:
        return None, None, meta

    target = _word(scoped_guard, original, best_trial)
    if target is None:
        meta["outside_word"] += 1
        return None, None, meta
    w_start, w_end, _w = target
    if scoped_guard.blocks_edit(original, best_trial, w_start, w_end, previous):
        meta["guard_blocked"] += 1
        return None, None, meta
    if scoped_guard.splits_word(original, best_trial, w_start, w_end):
        meta["split_word"] += 1
        return None, None, meta
    return best_trial, best_cand, meta


def region_routed_text(pd: dict, kind: str) -> str:
    """Concatenate lines routed to `kind` according to A's fixed regions."""
    parts = []
    for r in pd.get("regions") or []:
        if r.get("kind") == kind:
            for lid in r.get("line_ids") or []:
                t = pd["lines"][lid]["text"]
                if t:
                    parts.append(t)
    return "\n".join(parts)


def clustered_bootstrap_ci(num_diff: np.ndarray, denom: np.ndarray, docs: np.ndarray, n_boot: int = 10000, seed: int = 7) -> dict:
    """Paired bootstrap 95% CI of pooled CER difference (after - before), clustered by document."""
    n_docs = int(docs.max()) + 1
    d_sum = np.bincount(docs, weights=num_diff, minlength=n_docs)
    r_sum = np.bincount(docs, weights=denom, minlength=n_docs)
    point = float(d_sum.sum() / max(r_sum.sum(), 1.0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_docs, size=(n_boot, n_docs))
    draws = d_sum[idx].sum(axis=1) / np.maximum(r_sum[idx].sum(axis=1), 1.0)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    lodo = None
    if n_docs > 1:
        loo = []
        for j in range(n_docs):
            rem = r_sum.sum() - r_sum[j]
            if rem > 0:
                loo.append(float((d_sum.sum() - d_sum[j]) / rem))
        if loo:
            lodo = dict(min=min(loo), max=max(loo))
    return dict(delta_cer=point, delta_pp=-100.0 * point, ci95_cer=[float(lo), float(hi)],
                ci95_acc_pp=[-100.0 * float(hi), -100.0 * float(lo)], leave_one_doc_out_cer=lodo)


def dev_ceiling_summary(root: Path, models: dict) -> dict:
    """Compute development and training ceiling from frozen .npz files."""
    out = {}
    for name in ("train", "dev"):
        p = root / f"{name}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        by_pair = {}
        for k in sorted(set(z["pair"].tolist())):
            m = z["pair"] == k
            y = z["y"][m]
            prob = z["prob"][m]
            uncertain = (prob[:, 0] < GATE) & (prob[:, 1] >= FLOOR)
            by_pair[k] = dict(
                total=int(m.sum()),
                positives=int(y.sum()),
                uncertain_positives=int((y & uncertain).sum()),
            )
        base_errors = int(models["data"][name]["base_errors"])
        unc_pos = int(models["data"][name]["uncertain_positives"])
        out[name] = dict(
            **models["data"][name],
            ceiling_recall_vs_base_errors=round(unc_pos / max(base_errors, 1), 6),
            by_pair=by_pair,
        )
    return out


def timing_benchmark(items: list[dict], captures: dict[str, dict], ctx: dict, n_pages: int = 16) -> dict:
    """Warm up and measure interleaved CPU latency (median/p95) for A/B/C/D."""
    cv2.setNumThreads(1)
    # Stratify up to 16 pages across categories
    by_cat = defaultdict(list)
    for it in items:
        by_cat[it["category"]].append(it)
    chosen = []
    for cat in CATEGORIES:
        bucket = sorted(by_cat[cat], key=lambda x: x["id"])
        if bucket:
            step = max(1, len(bucket) // 4)
            chosen.extend(bucket[::step][:4])
    chosen = chosen[:n_pages]
    if not chosen:
        return {}

    conv = Converter(device="cpu", mode="standard")
    guard = ThaiNameGuard()
    imgs = {}
    for it in chosen:
        img = cv2.imread(it["image_path"])
        if img is None:
            raise ValueError(it["image_path"])
        imgs[it["id"]] = img

    # Warm up
    w_it = chosen[0]
    conv.page(imgs[w_it["id"]].copy())
    w_cap = captures[w_it["id"]]
    w_shell = build_shell_page(w_cap["page"], 0)
    w_scoped = guard.for_document([(w_shell, {})])
    for m in METHODS[1:]:
        for rec in w_cap["obs"].values():
            if rec:
                select_line_edit(rec, m, ctx, w_scoped, "")

    total_ms = {m: [] for m in METHODS}
    scorer_ms = {m: [] for m in METHODS}

    for r in range(2):
        order = METHODS if r % 2 == 0 else tuple(reversed(METHODS))
        for it in chosen:
            img = imgs[it["id"]]
            cap = captures[it["id"]]
            shell = build_shell_page(cap["page"], 0)
            scoped = guard.for_document([(shell, {})])
            for m in order:
                if m == "baseline":
                    t0 = time.perf_counter()
                    _ = conv.page(img.copy()).to_dict()
                    dt = (time.perf_counter() - t0) * 1000.0
                    total_ms[m].append(dt)
                    scorer_ms[m].append(0.0)
                else:
                    t0 = time.perf_counter()
                    _ = conv.page(img.copy()).to_dict()
                    ts0 = time.perf_counter()
                    for rec in cap["obs"].values():
                        if rec:
                            select_line_edit(rec, m, ctx, scoped, "")
                    ts1 = time.perf_counter()
                    total_ms[m].append((ts1 - t0) * 1000.0)
                    scorer_ms[m].append((ts1 - ts0) * 1000.0)

    def stats(xs):
        arr = np.asarray(xs, dtype=float)
        return dict(median_ms=round(float(np.median(arr)), 3), p95_ms=round(float(np.percentile(arr, 95)), 3),
                    mean_ms=round(float(arr.mean()), 3))

    return dict(
        pages=len(chosen),
        runs_per_page_per_method=2,
        threads=os.environ.get("AKSONOCR_THREADS", "default"),
        total_ms={m: stats(total_ms[m]) for m in METHODS},
        verifier_only_ms={m: stats(scorer_ms[m]) for m in METHODS},
    )


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--bench-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--models", type=Path, default=MODELS_PATH)
    parser.add_argument("--prev-visual", type=Path, default=PREV_VISUAL)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--out-pages", type=Path, default=OUT_PAGES)
    parser.add_argument("--timing", action="store_true", help="run interleaved CPU timing on 16 pages")
    parser.add_argument("--verify-unprobed-all", action="store_true", default=True)
    args = parser.parse_args(argv)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("AKSONOCR_THREADS", "2")
    cv2.setNumThreads(1)

    import ocrbench_score as official
    from rapidfuzz.distance import Levenshtein

    print("1/4 Screening candidate test pages...", flush=True)
    items, screening = screen_candidates(args.root, args.bench_dir)
    print(f"    Candidates: {screening['candidates']}, kept: {screening['kept']}, excluded: {screening['excluded_total']}", flush=True)
    if not items:
        raise RuntimeError("No unseen test pages remained after screening")

    print("2/4 Initializing Converter, checking unprobed == probed invariance & capturing CTC...", flush=True)
    models = json.loads(args.models.read_text(encoding="utf8"))
    variant = models["variant"]
    conv = Converter(device="cpu", mode="standard")
    rescorer = conv.rec.rescorer
    if rescorer is None:
        raise RuntimeError("Expected active Thai LM rescorer on default Converter")
    visual_prev = ThaiVisual(args.prev_visual, rescorer, consonants_only=True)
    ctx = dict(models=models, variant=variant, rescorer=rescorer, visual=visual_prev)
    base_guard = ThaiNameGuard()

    captures = {}
    unprobed_checked = 0
    for idx, it in enumerate(items):
        img = cv2.imread(it["image_path"])
        if img is None:
            raise ValueError(f"Unreadable image {it['image_path']}")
        probe = CTCProbe()
        conv.rec.visual = probe
        pd_probed = conv.page(img.copy(), index=idx).to_dict()
        conv.rec.visual = None
        # Mandatory preservation check: verify probed A == unprobed Converter(device="cpu") on every page
        pd_plain = conv.page(img.copy(), index=idx).to_dict()
        if strip_timings(pd_probed) != strip_timings(pd_plain):
            raise AssertionError(f"Probed vs unprobed output mismatch on {it['id']}")
        unprobed_checked += 1
        it["category"] = page_category(it, pd_plain)
        captures[it["id"]] = dict(page=pd_plain, obs=probe.lines, all_lines=probe.all_lines)
        if (idx + 1) % 25 == 0 or idx + 1 == len(items):
            print(f"    Captured & verified {idx + 1}/{len(items)} pages", flush=True)

    print("3/4 Running 4-way paired replay (A/B/C/D) with shared LM + ThaiNameGuard...", flush=True)
    # Group pages by document for ThaiNameGuard scoping
    docs_map = defaultdict(list)
    for it in items:
        docs_map[it["document"]].append(it)

    # Track per-page outputs and edit stats
    outputs: dict[str, dict[str, dict]] = {m: {} for m in METHODS}
    edit_outcomes: dict[str, Counter] = {m: Counter() for m in METHODS}
    pair_outcomes: dict[str, dict[str, Counter]] = {m: defaultdict(Counter) for m in METHODS}
    gate_stats: dict[str, Counter] = {m: Counter() for m in METHODS}
    base_consonant_errors = 0
    base_aligned_consonants = 0
    base_eligible_pairs = 0
    base_eligible_positives = 0
    region_edit_counts: dict[str, Counter] = {m: Counter() for m in METHODS}

    for doc_key, doc_items in sorted(docs_map.items()):
        shell_pages = [(build_shell_page(captures[it["id"]]["page"], i), {}) for i, it in enumerate(doc_items)]
        scoped = base_guard.for_document(shell_pages)

        for it in doc_items:
            pid = it["id"]
            pd_base = captures[pid]["page"]
            obs = captures[pid]["obs"]
            ref_idx = indexed_reference(it["reference"])

            # Map line_id -> region kind from A
            line_region = {}
            for r in pd_base.get("regions") or []:
                for lid in r.get("line_ids") or []:
                    line_region[lid] = r.get("kind", "unknown")

            # Count baseline aligned consonant errors & eligible candidate ceiling
            line_truths = {}
            for b in pd_base["blocks"]:
                if b["label"] != "text" or b.get("html"):
                    continue
                for lid in b["line_ids"]:
                    ltxt = pd_base["lines"][lid]["text"]
                    rec = obs.get(ltxt)
                    if not rec:
                        continue
                    truth = labels_for(rec["tokens"], ref_idx)
                    line_truths[lid] = truth
                    for ti, t in enumerate(truth):
                        if t and "ก" <= t[0] <= "ฮ":
                            base_aligned_consonants += 1
                            if rec["tokens"][ti] and rec["tokens"][ti][0] != t[0]:
                                base_consonant_errors += 1
                    for c in rec["candidates"]:
                        base_eligible_pairs += 1
                        if truth[c["pos"]] == c["second"]:
                            base_eligible_positives += 1

            for m in METHODS:
                pd_m = deepcopy(pd_base)
                if m != "baseline":
                    for b in pd_m["blocks"]:
                        if b["label"] != "text" or b.get("html"):
                            continue
                        prev = ""
                        for lid in b["line_ids"]:
                            orig_line = pd_base["lines"][lid]["text"]
                            rec = obs.get(orig_line)
                            if orig_line and rec and b["text"].count(orig_line) == 1 and pd_base["markdown"].count(orig_line) == 1:
                                trial, chosen, meta = select_line_edit(rec, m, ctx, scoped, prev)
                                gate_stats[m].update(meta)
                                if trial is not None and chosen is not None:
                                    apply_line_edit_in_page_dict(pd_m, lid, orig_line, trial)
                                    region_edit_counts[m][line_region.get(lid, "unknown")] += 1
                                    truth = line_truths.get(lid)
                                    gt = truth[chosen["pos"]] if truth else None
                                    if gt is None:
                                        outcome = "unaligned"
                                    elif chosen["second"] == gt:
                                        outcome = "wrong_to_right"
                                    elif chosen["first"] == gt:
                                        outcome = "right_to_wrong"
                                    else:
                                        outcome = "wrong_to_wrong"
                                    edit_outcomes[m][outcome] += 1
                                    pair_outcomes[m][chosen["key"]][outcome] += 1
                                    gate_stats[m]["accepted"] += 1
                                else:
                                    edit_outcomes[m]["abstained"] += meta["candidates"]
                            elif rec and rec["candidates"]:
                                edit_outcomes[m]["abstained"] += len(rec["candidates"])
                            prev = orig_line
                    # Strict page-level validation
                    consonant_edits(pd_base["markdown"], pd_m["markdown"])
                outputs[m][pid] = pd_m

    # Score full-page CER, page-mean accuracy, and region-routed metrics
    ref_norms = {it["id"]: official.norm(it["reference"]) for it in items}
    dists = {m: [] for m in METHODS}
    cers = {m: [] for m in METHODS}
    ref_lens = [len(ref_norms[it["id"]]) for it in items]
    doc_names, doc_ids = np.unique([it["document"] for it in items], return_inverse=True)

    page_rows = []
    for i, it in enumerate(items):
        pid = it["id"]
        rn = ref_norms[pid]
        row = dict(
            id=pid,
            source=it["source"],
            document_sha256=sha_bytes(it["document"].encode()),
            category=it["category"],
            image_sha256=it["image_sha256"],
            ref_chars=len(rn),
            lines=len(outputs["baseline"][pid]["lines"]),
            regions=dict(Counter(r.get("kind", "unknown") for r in (outputs["baseline"][pid].get("regions") or []))),
        )
        for m in METHODS:
            on = official.norm(outputs[m][pid]["markdown"])
            d = int(Levenshtein.distance(on, rn))
            c = min(1.0, d / max(len(rn), 1))
            dists[m].append(d)
            cers[m].append(c)
            row[f"dist_{m}"] = d
            row[f"cer_{m}"] = round(c, 6)
            row[f"md_sha_{m}"] = sha_bytes(outputs[m][pid]["markdown"].encode())
            if m != "baseline":
                row[f"edits_{m}"] = int(sum(a != b for a, b in zip(outputs["baseline"][pid]["markdown"], outputs[m][pid]["markdown"])))
        page_rows.append(row)

    def summarize_subset(indices: list[int]) -> dict:
        if not indices:
            return dict(pages=0, documents=0, ref_chars=0)
        sub_docs, sub_doc_ids = np.unique([items[i]["document"] for i in indices], return_inverse=True)
        rlen = np.asarray([ref_lens[i] for i in indices], dtype=float)
        res = dict(pages=len(indices), documents=len(sub_docs), ref_chars=int(rlen.sum()), methods={}, comparisons={})
        for m in METHODS:
            dm = np.asarray([dists[m][i] for i in indices], dtype=float)
            cm = np.asarray([cers[m][i] for i in indices], dtype=float)
            pooled_cer = float(dm.sum() / max(rlen.sum(), 1.0))
            res["methods"][m] = dict(
                edit_distance=int(dm.sum()),
                pooled_cer=pooled_cer,
                pooled_acc_pct=100.0 * (1.0 - pooled_cer),
                page_mean_acc_pct=100.0 * (1.0 - float(cm.mean())),
            )
        for a, b in (("baseline", "visual_prev"), ("baseline", "pysr"), ("baseline", "linear"),
                     ("visual_prev", "pysr"), ("linear", "pysr")):
            da = np.asarray([dists[a][i] for i in indices], dtype=float)
            db = np.asarray([dists[b][i] for i in indices], dtype=float)
            ci = clustered_bootstrap_ci(db - da, rlen, sub_doc_ids)
            ci["better_pages"] = int((db < da).sum())
            ci["worse_pages"] = int((db > da).sum())
            ci["tied_pages"] = int((db == da).sum())
            res["comparisons"][f"{b}_minus_{a}"] = ci
        return res

    # Region-kind breakdown (using A's fixed region assignment)
    region_summary = {}
    all_kinds = sorted({r.get("kind", "unknown") for it in items for r in (outputs["baseline"][it["id"]].get("regions") or [])})
    for kind in all_kinds:
        idxs_with = [i for i, it in enumerate(items) if any(r.get("kind") == kind for r in (outputs["baseline"][it["id"]].get("regions") or []))]
        region_summary[kind] = dict(
            pages_with_region=len(idxs_with),
            edits={m: int(region_edit_counts[m][kind]) for m in METHODS[1:]},
            page_level_summary=summarize_subset(idxs_with),
        )

    # Worse pages inspection (IDs & numeric stats only, no raw text leaked)
    worse_pages = {m: [] for m in METHODS[1:]}
    for i, it in enumerate(items):
        for m in METHODS[1:]:
            if dists[m][i] > dists["baseline"][i]:
                worse_pages[m].append(dict(
                    id=it["id"], category=it["category"],
                    dist_baseline=dists["baseline"][i], dist_method=dists[m][i],
                    delta_dist=dists[m][i] - dists["baseline"][i],
                ))

    timing = timing_benchmark(items, captures, ctx) if args.timing else {}

    # Precision / recall diagnostics
    diagnostics = {}
    for m in METHODS[1:]:
        eo = edit_outcomes[m]
        accepted = int(gate_stats[m]["accepted"])
        w2r = int(eo["wrong_to_right"])
        diagnostics[m] = dict(
            accepted_edits=accepted,
            outcomes=dict(eo),
            gate=dict(gate_stats[m]),
            precision_w2r_over_proposed=round(w2r / max(accepted, 1), 6) if accepted else None,
            recall_w2r_over_base_errors=round(w2r / max(base_consonant_errors, 1), 6) if base_consonant_errors else None,
            by_pair={k: dict(v) for k, v in sorted(pair_outcomes[m].items())},
        )

    report = dict(
        git_commit=git_head(),
        models_sha256=sha_file(args.models),
        split_sha256=sha_file(SPLIT_PATH),
        prev_visual_sha256=sha_file(args.prev_visual),
        rec_onnx_sha256=sha_file(Path(model_path("rec.onnx"))),
        lm_sha256=sha_file(Path("aksonocr_lite/data/thai_lm.npz")),
        pysr_version=models["version"],
        variant=variant,
        selected_pairs={
            k: dict(
                expression=v["variants"][variant]["symbolic"]["expression"],
                size=v["variants"][variant]["symbolic"]["size"],
                cutoff=v["variants"][variant]["symbolic"]["cutoff"],
                dev_tp=v["variants"][variant]["symbolic"]["tp"],
                dev_fp=v["variants"][variant]["symbolic"]["fp"],
                linear_cutoff=v["variants"][variant]["linear"]["cutoff"],
                linear_dev_tp=v["variants"][variant]["linear"]["tp"],
                linear_dev_fp=v["variants"][variant]["linear"]["fp"],
            )
            for k, v in models["pairs"].items()
            if "variants" in v and v["variants"][variant]["symbolic"]["cutoff"] is not None
        },
        previous_dev_cutoff=models["previous"],
        screening=screening,
        unprobed_invariance_checked_pages=unprobed_checked,
        dev_ceiling=dev_ceiling_summary(args.root, models),
        test_ceiling=dict(
            aligned_consonants=base_aligned_consonants,
            base_consonant_errors=base_consonant_errors,
            eligible_pairs=base_eligible_pairs,
            eligible_positives=base_eligible_positives,
            ceiling_recall_vs_base_errors=round(base_eligible_positives / max(base_consonant_errors, 1), 6),
        ),
        overall=summarize_subset(list(range(len(items)))),
        by_category={cat: summarize_subset([i for i, it in enumerate(items) if it["category"] == cat]) for cat in CATEGORIES},
        by_region_kind=region_summary,
        diagnostics=diagnostics,
        worse_pages=worse_pages,
        timing=timing,
    )

    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    args.out_pages.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in page_rows), encoding="utf8")
    print("4/4 Done! Wrote", args.out_json, "and", args.out_pages, flush=True)
    print("Overall:", json.dumps(report["overall"]["methods"], indent=2))
    print("Comparisons:", json.dumps(report["overall"]["comparisons"], indent=2))
    print("Diagnostics accepted:", {m: report["diagnostics"][m]["accepted_edits"] for m in METHODS[1:]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
