"""Sealed unseen 142-page confirmation and 32-pair interleaved CPU timing for layout/orphan fixes.

Compares current `aksonocr_lite` against the frozen `b536bac`/`e9d707a` reader archived under
`.cache/layout_fixes_eval/base_src`:
  1. Unseen 142-page confirmation: uses the leak-screened pages in `.cache/thai_pysr/` and the
     frozen baseline rows in `eval/thai_pysr_pages.jsonl` (verifies 4 pages bit-exact against `base_src`).
  2. Interleaved CPU timing: 16 stratified RC1 pages x 2 reversed trials (32 pairs, 64 runs)
     using two persistent single-threaded CPU worker subprocesses (`base` vs `new`).

Writes metadata, hashes, statistics, and timings only — no raw document text or images.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
OTB_SCORER_DIR = ROOT_DIR / ".cache" / "openthaibench_v1"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rapidfuzz.distance import Levenshtein  # noqa: E402


def _official():
    if str(OTB_SCORER_DIR) not in sys.path:
        sys.path.insert(0, str(OTB_SCORER_DIR))
    import ocrbench_score as official

    return official

from eval.bench_region_time import sample as timing_sample  # noqa: E402
from eval.bench_release import digest  # noqa: E402
from eval.bench_thai_pysr import (  # noqa: E402
    BENCH_DIR,
    CATEGORIES,
    ROOT as PYSR_ROOT,
    clustered_bootstrap_ci,
    screen_candidates,
)

BASE_REV = "e9d707a"
BASE_SRC = ROOT_DIR / ".cache" / "layout_fixes_eval" / "base_src"
BASE_PAGES_JSONL = ROOT_DIR / "eval" / "thai_pysr_pages.jsonl"
OUT_JSON = ROOT_DIR / "eval" / "layout_fixes_results.json"
OUT_PAGES = ROOT_DIR / "eval" / "layout_fixes_unseen_pages.jsonl"

_WORKER_BOOTSTRAP = r"""
import os, sys

_cwd_norm = os.path.realpath(os.getcwd())
_pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
_pp_real = {os.path.realpath(p) for p in _pp}
sys.path[:] = _pp + [
    p for p in sys.path
    if p != "" and os.path.realpath(p) != _cwd_norm and os.path.realpath(p) not in _pp_real
]

import aksonocr_lite

_exp = os.environ.get("AKSONOCR_EXPECTED_PKG_DIR")
if _exp:
    _pkg_file = getattr(aksonocr_lite, "__file__", None)
    _actual = os.path.realpath(os.path.dirname(_pkg_file)) if _pkg_file else None
    if _actual != os.path.realpath(_exp):
        raise RuntimeError(
            f"Loaded aksonocr_lite from {_actual!r}, expected {os.path.realpath(_exp)!r}"
        )
"""

_WORKER_CODE = _WORKER_BOOTSTRAP + r"""
import hashlib, json
from time import perf_counter_ns
import cv2

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["AKSONOCR_THREADS"] = os.environ.get("AKSONOCR_THREADS", "2")
cv2.setNumThreads(1)

from aksonocr_lite import Converter

reader = Converter(device="cpu", mode="standard")
for raw_line in sys.stdin:
    req = json.loads(raw_line)
    if req.get("cmd") == "quit":
        break
    img = cv2.imread(req["path"])
    if img is None:
        raise ValueError(req["path"])
    start = perf_counter_ns()
    page = reader.page(img)
    obj = page.to_dict()
    encoded = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    ms = (perf_counter_ns() - start) / 1e6
    regions = obj.get("regions") or []
    ids = [i for r in regions for i in r["line_ids"]]
    valid_regions = sorted(ids) == list(range(len(obj["lines"])))
    obj_no_t = {k: v for k, v in obj.items() if k != "timings"}
    page_sha = hashlib.sha256(
        json.dumps(obj_no_t, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    md_sha = hashlib.sha256((obj.get("markdown") or "").encode("utf-8")).hexdigest()
    resp = {
        "ms": ms,
        "bytes": len(encoded),
        "lines": len(obj["lines"]),
        "valid_regions": valid_regions,
        "page_sha256": page_sha,
        "md_sha256": md_sha,
    }
    if req.get("need_md"):
        resp["markdown"] = obj.get("markdown") or ""
    sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
    sys.stdout.flush()
"""

_proc_conv = None


def _ensure_base_src(base_src: Path, rev: str) -> None:
    marker = base_src / "aksonocr_lite" / "__init__.py"
    if marker.exists():
        return
    base_src.mkdir(parents=True, exist_ok=True)
    archive = subprocess.Popen(["git", "archive", rev, "aksonocr_lite"], stdout=subprocess.PIPE, cwd=ROOT_DIR)
    assert archive.stdout is not None
    subprocess.check_call(["tar", "-xf", "-", "-C", str(base_src)], stdin=archive.stdout)
    rc = archive.wait()
    if rc != 0:
        raise RuntimeError(f"git archive {rev} failed with {rc}")


def _worker_env(pythonpath: str, expected_pkg_root: Path | str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["AKSONOCR_THREADS"] = os.environ.get("AKSONOCR_THREADS", "2")
    env["PYTHONPATH"] = pythonpath
    env["PYTHONSAFEPATH"] = "1"
    root: Path | str | None = expected_pkg_root
    if root is None:
        pp_entries = [p for p in pythonpath.split(os.pathsep) if p]
        if pp_entries:
            root = pp_entries[0]
    if root is not None:
        root_path = Path(root)
        if not root_path.is_absolute():
            root_path = ROOT_DIR / root_path
        env["AKSONOCR_EXPECTED_PKG_DIR"] = os.path.realpath(root_path / "aksonocr_lite")
    else:
        env.pop("AKSONOCR_EXPECTED_PKG_DIR", None)
    return env


def _spawn_worker(pythonpath: str, expected_pkg_root: Path | str | None = None) -> subprocess.Popen[str]:
    env = _worker_env(pythonpath, expected_pkg_root)
    return subprocess.Popen(
        [sys.executable, "-c", _WORKER_CODE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
        cwd=ROOT_DIR,
    )


def _rpc(proc: subprocess.Popen[str], payload: dict) -> dict:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("Worker exited unexpectedly")
    return json.loads(line)


def _close_worker(proc: subprocess.Popen[str]) -> None:
    try:
        if proc.stdin:
            proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            proc.stdin.flush()
        proc.wait(timeout=15)
    except Exception:
        proc.kill()


def _init_new_proc() -> None:
    global _proc_conv
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("AKSONOCR_THREADS", "2")
    cv2.setNumThreads(1)
    from aksonocr_lite import Converter

    _proc_conv = Converter(device="cpu", mode="standard")


def _run_unseen_one(task: dict) -> dict:
    img = cv2.imread(task["image_path"])
    if img is None:
        raise ValueError(f"Could not read {task['image_path']}")
    pd = _proc_conv.page(img).to_dict()
    regions = pd.get("regions") or []
    ids = [i for r in regions for i in r["line_ids"]]
    valid_regions = sorted(ids) == list(range(len(pd["lines"])))
    md = pd.get("markdown") or ""
    md_sha = hashlib.sha256(md.encode("utf-8")).hexdigest()
    official = _official()
    rn = official.norm(task["reference"])
    pn = official.norm(md)
    dist = int(Levenshtein.distance(pn, rn))
    ref_chars = len(rn)
    return {
        "id": task["id"],
        "source": task["source"],
        "category": task["category"],
        "document_sha256": task["document_sha256"],
        "image_sha256": task["image_sha256"],
        "ref_chars": ref_chars,
        "lines_new": len(pd["lines"]),
        "dist_new": dist,
        "cer_new": min(1.0, dist / max(ref_chars, 1)),
        "md_sha_new": md_sha,
        "valid_regions": valid_regions,
    }


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT_DIR).strip()


def _page_mean_bootstrap(
    acc_diff_pp: np.ndarray, docs: np.ndarray, n_boot: int = 10000, seed: int = 7
) -> dict:
    n_docs = int(docs.max()) + 1
    d_sum = np.bincount(docs, weights=acc_diff_pp, minlength=n_docs)
    c_sum = np.bincount(docs, minlength=n_docs).astype(float)
    point = float(d_sum.sum() / max(c_sum.sum(), 1.0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_docs, size=(n_boot, n_docs))
    draws = d_sum[idx].sum(axis=1) / np.maximum(c_sum[idx].sum(axis=1), 1.0)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(
        delta_pp=point,
        ci95_pp=[float(lo), float(hi)],
    )


def _summarize_subset(rows: list[dict]) -> dict:
    doc_keys = sorted({r["document_sha256"] for r in rows})
    doc_map = {k: idx for idx, k in enumerate(doc_keys)}
    docs = np.array([doc_map[r["document_sha256"]] for r in rows], dtype=np.int64)
    denom = np.array([r["ref_chars"] for r in rows], dtype=float)
    num_diff = np.array([r["dist_new"] - r["dist_base"] for r in rows], dtype=float)
    base_acc_pp = np.array([100.0 * (1.0 - r["cer_base"]) for r in rows], dtype=float)
    new_acc_pp = np.array([100.0 * (1.0 - r["cer_new"]) for r in rows], dtype=float)
    acc_diff_pp = new_acc_pp - base_acc_pp
    pooled = clustered_bootstrap_ci(num_diff, denom, docs, n_boot=10000, seed=7)
    page_ci = _page_mean_bootstrap(acc_diff_pp, docs, n_boot=10000, seed=7)
    return dict(
        pages=len(rows),
        documents=len(doc_keys),
        ref_chars=int(denom.sum()),
        pooled_cer_base=float(sum(r["dist_base"] for r in rows) / max(denom.sum(), 1.0)),
        pooled_cer_new=float(sum(r["dist_new"] for r in rows) / max(denom.sum(), 1.0)),
        pooled_delta_cer=pooled["delta_cer"],
        pooled_delta_pp=pooled["delta_pp"],
        pooled_ci95_cer=pooled["ci95_cer"],
        pooled_ci95_acc_pp=pooled["ci95_acc_pp"],
        leave_one_doc_out_cer=pooled["leave_one_doc_out_cer"],
        page_mean_acc_base_pct=float(base_acc_pp.mean()),
        page_mean_acc_new_pct=float(new_acc_pp.mean()),
        page_mean_delta_pp=page_ci["delta_pp"],
        page_mean_ci95_pp=page_ci["ci95_pp"],
        better=int((acc_diff_pp > 0).sum()),
        worse=int((acc_diff_pp < 0).sum()),
        tied=int((acc_diff_pp == 0).sum()),
        changed=int(sum(1 for r in rows if r["md_sha_new"] != r["md_sha_base"])),
    )


def run_unseen_confirmation(workers: int) -> tuple[dict, list[dict]]:
    official = _official()
    print("1/3 Verifying baseline and screening 142 sealed unseen pages...", flush=True)
    items, screening = screen_candidates(PYSR_ROOT, BENCH_DIR)
    base_rows = [json.loads(l) for l in BASE_PAGES_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    base_by_id = {r["id"]: r for r in base_rows}
    if len(items) != len(base_rows) or {it["id"] for it in items} != set(base_by_id):
        raise ValueError(f"Unseen set mismatch: screened={len(items)} vs frozen={len(base_rows)}")

    tasks = []
    for it in items:
        br = base_by_id[it["id"]]
        if it["image_sha256"] != br["image_sha256"]:
            raise ValueError(f"SHA mismatch on {it['id']}")
        rn_len = len(official.norm(it["reference"]))
        if rn_len != br["ref_chars"]:
            raise ValueError(f"ref_chars mismatch on {it['id']}: {rn_len} != {br['ref_chars']}")
        tasks.append(
            dict(
                id=it["id"],
                source=br["source"],
                category=br["category"],
                document_sha256=br["document_sha256"],
                image_sha256=it["image_sha256"],
                image_path=it["image_path"],
                reference=it["reference"],
            )
        )

    # Spot-check 4 pages bit-exact against archived base_src (`e9d707a` == `b536bac` aksonocr_lite)
    spot_ids = []
    seen_cats = set()
    for t in sorted(tasks, key=lambda x: x["id"]):
        if t["category"] not in seen_cats:
            seen_cats.add(t["category"])
            spot_ids.append(t)
        if len(spot_ids) == 4:
            break
    base_worker = _spawn_worker(f"{BASE_SRC}{os.pathsep}{ROOT_DIR}")
    try:
        for t in spot_ids:
            br = base_by_id[t["id"]]
            resp = _rpc(base_worker, {"path": str((ROOT_DIR / t["image_path"]).resolve()), "need_md": True})
            dist_b = int(Levenshtein.distance(official.norm(resp["markdown"]), official.norm(t["reference"])))
            if resp["md_sha256"] != br["md_sha_baseline"] or dist_b != br["dist_baseline"]:
                raise ValueError(
                    f"Baseline spot-check mismatch on {t['id']}: "
                    f"sha {resp['md_sha256']} vs {br['md_sha_baseline']}, dist {dist_b} vs {br['dist_baseline']}"
                )
    finally:
        _close_worker(base_worker)
    print(f"    Baseline spot-check passed: {len(spot_ids)}/{len(spot_ids)} bit-exact against {BASE_REV}", flush=True)

    print(f"2/3 Running current branch on {len(tasks)} sealed unseen pages ({workers} workers)...", flush=True)
    t0 = time.perf_counter()
    new_results = {}
    with ProcessPoolExecutor(workers, initializer=_init_new_proc) as pool:
        for idx, res in enumerate(pool.map(_run_unseen_one, tasks), 1):
            new_results[res["id"]] = res
            if idx % 36 == 0 or idx == len(tasks):
                print(f"    {idx}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    page_rows = []
    invalid_regions = []
    for t in sorted(tasks, key=lambda x: x["id"]):
        br = base_by_id[t["id"]]
        nr = new_results[t["id"]]
        if not nr["valid_regions"]:
            invalid_regions.append(t["id"])
        cer_base = min(1.0, br["dist_baseline"] / max(br["ref_chars"], 1))
        page_rows.append(
            dict(
                id=t["id"],
                source=br["source"],
                category=br["category"],
                document_sha256=br["document_sha256"],
                image_sha256=br["image_sha256"],
                ref_chars=br["ref_chars"],
                lines_base=br["lines"],
                lines_new=nr["lines_new"],
                dist_base=br["dist_baseline"],
                dist_new=nr["dist_new"],
                cer_base=round(cer_base, 6),
                cer_new=round(nr["cer_new"], 6),
                delta_acc_pp=round(100.0 * (cer_base - nr["cer_new"]), 4),
                md_sha_base=br["md_sha_baseline"],
                md_sha_new=nr["md_sha_new"],
                valid_regions=nr["valid_regions"],
            )
        )
    if invalid_regions:
        raise ValueError(f"Invalid region membership on unseen pages: {invalid_regions}")

    by_cat = defaultdict(list)
    for r in page_rows:
        by_cat[r["category"]].append(r)
    cat_summary = {cat: _summarize_subset(by_cat[cat]) for cat in CATEGORIES if by_cat.get(cat)}
    changed_pages = [
        dict(
            id=r["id"],
            category=r["category"],
            delta_acc_pp=r["delta_acc_pp"],
            acc_base_pct=round(100.0 * (1.0 - r["cer_base"]), 2),
            acc_new_pct=round(100.0 * (1.0 - r["cer_new"]), 2),
            lines_base=r["lines_base"],
            lines_new=r["lines_new"],
            dist_base=r["dist_base"],
            dist_new=r["dist_new"],
            ref_chars=r["ref_chars"],
        )
        for r in page_rows
        if r["md_sha_new"] != r["md_sha_base"]
    ]
    changed_pages.sort(key=lambda x: -x["delta_acc_pp"])

    summary = dict(
        screening=dict(
            candidates=screening["candidates"],
            kept=screening["kept"],
            excluded_total=screening["excluded_total"],
            exclusions_by_reason=screening["exclusions_by_reason"],
            excluded_items=screening["excluded_items"],
        ),
        baseline_spot_check=dict(rev=BASE_REV, pages=[t["id"] for t in spot_ids], exact_match=len(spot_ids)),
        region_membership_valid=len(page_rows),
        overall=_summarize_subset(page_rows),
        by_category=cat_summary,
        changed_pages=changed_pages,
        elapsed_s=round(time.perf_counter() - t0, 2),
    )
    return summary, page_rows


def run_interleaved_timing() -> dict:
    print("3/3 Running 32-pair interleaved CPU timing (16 RC1 pages x 2 reversed trials)...", flush=True)
    images = list(timing_sample())
    for _cat, key, path, expected in images:
        if digest(path) != expected:
            raise ValueError(f"Timing image SHA mismatch on {key}")

    base_worker = _spawn_worker(f"{BASE_SRC}{os.pathsep}{ROOT_DIR}")
    new_worker = _spawn_worker(str(ROOT_DIR))
    rows = []
    try:
        # Warm up both workers on the first sample image
        warm_path = str(images[0][2].resolve())
        _rpc(base_worker, {"path": warm_path})
        _rpc(new_worker, {"path": warm_path})

        seen_shas: dict[tuple[str, str], str] = {}
        for index, (category, key, path, _expected) in enumerate(images):
            abs_path = str(path.resolve())
            for trial in range(2):
                new_first = bool((trial + index) % 2)
                order = (("new", new_worker), ("base", base_worker)) if new_first else (("base", base_worker), ("new", new_worker))
                row = dict(category=category, page=key, trial=trial, new_first=new_first)
                for name, worker in order:
                    resp = _rpc(worker, {"path": abs_path})
                    if not resp["valid_regions"]:
                        raise ValueError(f"Invalid region membership on {name}/{key}")
                    prev_sha = seen_shas.get((name, key))
                    if prev_sha is None:
                        seen_shas[(name, key)] = resp["page_sha256"]
                    elif prev_sha != resp["page_sha256"]:
                        raise ValueError(f"Non-deterministic output on {name}/{key}")
                    row[f"{name}_ms"] = round(resp["ms"], 3)
                    row[f"{name}_bytes"] = resp["bytes"]
                    row[f"{name}_lines"] = resp["lines"]
                row["diff_ms"] = round(row["new_ms"] - row["base_ms"], 3)
                rows.append(row)
            print(f"    {key} ({len(rows)}/32 pairs)", flush=True)
    finally:
        _close_worker(base_worker)
        _close_worker(new_worker)

    base_arr = np.array([r["base_ms"] for r in rows], dtype=float)
    new_arr = np.array([r["new_ms"] for r in rows], dtype=float)
    diff_arr = new_arr - base_arr
    summary = dict(
        pages=len(images),
        pairs=len(rows),
        runs=len(rows) * 2,
        threads=os.environ.get("AKSONOCR_THREADS", "2"),
        deterministic_repeatability_ok=True,
        region_membership_valid=len(rows) * 2,
        base_mean_ms=round(float(base_arr.mean()), 2),
        new_mean_ms=round(float(new_arr.mean()), 2),
        base_median_ms=round(float(np.median(base_arr)), 2),
        new_median_ms=round(float(np.median(new_arr)), 2),
        base_p95_ms=round(float(np.percentile(base_arr, 95)), 2),
        new_p95_ms=round(float(np.percentile(new_arr, 95)), 2),
        total_change_pct=round(float(100.0 * (new_arr.mean() / base_arr.mean() - 1.0)), 3),
        median_pair_diff_ms=round(float(np.median(diff_arr)), 2),
        mean_pair_diff_ms=round(float(diff_arr.mean()), 2),
        mean_json_byte_diff=round(float(statistics.mean(r["new_bytes"] - r["base_bytes"] for r in rows)), 1),
    )
    return dict(summary=summary, rows=rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON)
    parser.add_argument("--out-pages", type=Path, default=OUT_PAGES)
    args = parser.parse_args(argv)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("AKSONOCR_THREADS", "2")
    _ensure_base_src(BASE_SRC, BASE_REV)

    unseen, page_rows = run_unseen_confirmation(args.workers)
    timing = run_interleaved_timing()

    result = dict(
        base_rev=BASE_REV,
        new_rev=_git_head(),
        threads=os.environ.get("AKSONOCR_THREADS", "2"),
        unseen_142=unseen,
        timing_32_pairs=timing,
    )
    args.out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with args.out_pages.open("w", encoding="utf-8") as fh:
        for r in page_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    ov = unseen["overall"]
    ts = timing["summary"]
    print("\n=== SEALED UNSEEN 142-PAGE SUMMARY ===")
    print(
        f"  Pooled CER : {ov['pooled_cer_base']:.6f} -> {ov['pooled_cer_new']:.6f} "
        f"({ov['pooled_delta_pp']:+.4f} pp, CI95=[{ov['pooled_ci95_acc_pp'][0]:+.4f}, {ov['pooled_ci95_acc_pp'][1]:+.4f}])"
    )
    print(
        f"  Page-mean  : {ov['page_mean_acc_base_pct']:.3f}% -> {ov['page_mean_acc_new_pct']:.3f}% "
        f"({ov['page_mean_delta_pp']:+.3f} pp, CI95=[{ov['page_mean_ci95_pp'][0]:+.3f}, {ov['page_mean_ci95_pp'][1]:+.3f}]) "
        f"| B/W/T={ov['better']}/{ov['worse']}/{ov['tied']} | changed={ov['changed']}"
    )
    for cp in unseen["changed_pages"]:
        print(
            f"    {cp['id']:16s} [{cp['category']:9s}] {cp['acc_base_pct']:6.2f}% -> {cp['acc_new_pct']:6.2f}% "
            f"({cp['delta_acc_pp']:+7.3f} pp) lines {cp['lines_base']}->{cp['lines_new']}"
        )
    print("\n=== 32-PAIR INTERLEAVED CPU TIMING SUMMARY ===")
    print(
        f"  base mean={ts['base_mean_ms']:.2f} ms (med={ts['base_median_ms']:.2f}, p95={ts['base_p95_ms']:.2f}) | "
        f"new mean={ts['new_mean_ms']:.2f} ms (med={ts['new_median_ms']:.2f}, p95={ts['new_p95_ms']:.2f}) | "
        f"change={ts['total_change_pct']:+.3f}% | med pair diff={ts['median_pair_diff_ms']:+.2f} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
