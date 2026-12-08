"""Phase 0 Baseline & Failure-Taxonomy Benchmark Runner.

Evaluates AksonOCR-Lite (and optionally OpenThai2.2-OCR-Text for head-to-head + dual-engine
error-catch analysis) across:
  1. Public reproducible stress suite (`eval/synth_stress.py` — 600 financial lines, 6 conditions)
  2. Local exact-GT financial benchmarks (read-only from external dir if present:
     `synth_num.pkl`, `s3_num_gate.pkl`, `s3_row_gate.pkl`)
  3. Local held-out real scanned books (`lines150.pkl`, books 3 & 7 — AGGREGATED METRICS ONLY;
     zero private text is ever logged, printed, or written to disk!)

Usage:
    python -m eval.run_phase0 --out eval/phase0_results.json --with-openthai
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .metrics import (
    evaluate_predictions,
    expected_calibration_error,
    extract_strict_num_stream,
    norm_nospace,
    selective_prediction_metrics,
)
from .synth_stress import generate_stress_dataset
from .telemetry import LineTelemetry, TelemetryRecognizer


def _decode_img(raw: bytes | np.ndarray) -> np.ndarray:
    if isinstance(raw, np.ndarray):
        return raw
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def _load_openthai22(cache_dir: Path):
    """Download (~8 MB, Apache-2.0) and load iapp/OpenThai2.2-OCR-Text-20261127 line recognizer on ONNX CPU."""
    from huggingface_hub import snapshot_download

    local_dir = snapshot_download(
        "iapp/OpenThai2.2-OCR-Text-20261127",
        local_dir=str(cache_dir),
        ignore_patterns=["dewarp/*", "*.png", "*.jpg", "*.gif"],
    )
    if local_dir not in sys.path:
        sys.path.insert(0, local_dir)
    # Inspect available runtime entrypoints cleanly
    import importlib
    for mod_name in ("runtime.line_engine", "line_engine"):
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "LineOCR"):
                return mod.LineOCR(local_dir, threads=min(os.cpu_count() or 4, 8))
        except Exception:  # noqa: BLE001
            continue
    raise RuntimeError(f"Could not locate LineOCR entrypoint in {local_dir}")


def _run_openthai(ot_engine, crops: list[np.ndarray], batch: int = 128) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for i in range(0, len(crops), batch):
        res = ot_engine.recognize(crops[i:i + batch])
        for item in res:
            if isinstance(item, tuple):
                out.append((str(item[0]), float(item[1]) if len(item) > 1 else 1.0))
            else:
                out.append((str(item), 1.0))
    return out


def _score_signals(
    tels: list[LineTelemetry],
    any_err: np.ndarray,
    num_err: np.ndarray,
    has_num: np.ndarray,
    ot_texts: list[str] | None = None,
) -> dict:
    """Compare baseline vs Phase-1 candidate risk signals on both ANY error and NUMERIC/./, error."""
    prod_conf = np.array([t.prod_conf for t in tels])
    char_conf = np.array([t.char_conf for t in tels])
    min_char = np.array([t.min_char_conf for t in tels])
    min_marg = np.array([t.min_margin for t in tels])
    min_num_c = np.array([t.min_num_conf for t in tels])
    min_num_m = np.array([t.min_num_margin for t in tels])
    min_dc_m = np.array([t.min_dotcomma_margin for t in tels])
    blk_any = np.array([t.max_blank_any_alt for t in tels])
    blk_num = np.array([t.max_blank_num_alt for t in tels])
    blk_dc = np.array([t.max_blank_dotcomma_alt for t in tels])
    fmt_bad = np.array([1.0 if t.format_anomaly else 0.0 for t in tels])

    # Composite zero-ML CTC numeric risk score: combines worst numeric/char margin, blank drop, and format anomaly
    ctc_num_risk = np.maximum.reduce([
        1.0 - min_num_m,
        1.0 - min_dc_m,
        blk_num,
        1.5 * blk_dc,
        0.5 * (1.0 - min_char),
        0.85 * fmt_bad,
    ])
    ctc_any_risk = np.maximum.reduce([
        1.0 - min_marg,
        1.0 - min_char,
        blk_any,
        0.85 * fmt_bad,
    ])

    signals: dict[str, np.ndarray] = {
        "baseline_1_minus_char_conf": 1.0 - char_conf,
        "baseline_1_minus_prod_conf": 1.0 - prod_conf,
        "1_minus_min_char_conf": 1.0 - min_char,
        "1_minus_min_margin": 1.0 - min_marg,
        "1_minus_min_num_margin": 1.0 - min_num_m,
        "blank_num_runner_up": blk_num,
        "ctc_composite_num_risk": ctc_num_risk,
        "ctc_composite_any_risk": ctc_any_risk,
    }

    if ot_texts is not None:
        ak_all = [norm_nospace(t.text) for t in tels]
        ot_all = [norm_nospace(s) for s in ot_texts]
        dis_any = np.array([1.0 if a != o else 0.0 for a, o in zip(ak_all, ot_all)])
        ak_num = [extract_strict_num_stream(t.text) for t in tels]
        ot_num = [extract_strict_num_stream(s) for s in ot_texts]
        dis_num = np.array([1.0 if a != o else 0.0 for a, o in zip(ak_num, ot_num)])

        signals["openthai22_disagree_num"] = dis_num + 0.01 * ctc_num_risk
        signals["dual_ctc_plus_openthai22_num"] = ctc_num_risk + 0.35 * dis_num
        signals["dual_ctc_plus_openthai22_any"] = ctc_any_risk + 0.35 * dis_any

    res: dict[str, dict] = {"any_error": {}, "num_error_on_num_lines": {}, "calibration_ece_pct": {}}
    res["calibration_ece_pct"] = {
        "char_conf_vs_any_exact": expected_calibration_error(char_conf, ~any_err),
        "prod_conf_vs_any_exact": expected_calibration_error(prod_conf, ~any_err),
        "min_char_conf_vs_any_exact": expected_calibration_error(min_char, ~any_err),
        "min_num_conf_vs_num_exact": expected_calibration_error(min_num_c[has_num], ~num_err[has_num]) if has_num.any() else 0.0,
    }
    for name, sc in signals.items():
        res["any_error"][name] = selective_prediction_metrics(sc, any_err)
        if has_num.any():
            res["num_error_on_num_lines"][name] = selective_prediction_metrics(sc[has_num], num_err[has_num])
    return res


def _strip_private(ev: dict) -> dict:
    return {k: v for k, v in ev.items() if not k.startswith("_")}


def eval_suite(
    name: str,
    crops: list[np.ndarray],
    refs: list[str],
    rec: TelemetryRecognizer,
    ot_engine=None,
    subgroups: list[str] | None = None,
    allow_examples: bool = False,
) -> dict:
    t0 = time.perf_counter()
    tels = rec(crops)
    dt = time.perf_counter() - t0
    hyps = [t.text for t in tels]

    ev = evaluate_predictions(refs, hyps)
    ot_texts: list[str] | None = None
    ot_ev: dict | None = None
    ot_dt = 0.0
    if ot_engine is not None:
        t1 = time.perf_counter()
        ot_out = _run_openthai(ot_engine, crops)
        ot_dt = time.perf_counter() - t1
        ot_texts = [x[0] for x in ot_out]
        ot_ev = _strip_private(evaluate_predictions(refs, ot_texts))

    sig = _score_signals(tels, ev["_per_line_any_err"], ev["_per_line_num_err"], ev["_per_line_has_num"], ot_texts)

    out: dict = {
        "name": name,
        "n": len(crops),
        "akson_sec": round(dt, 2),
        "akson_ms_per_line": round(1000.0 * dt / max(len(crops), 1), 2),
        "akson": _strip_private(ev),
        "error_catch": sig,
    }
    if ot_ev is not None:
        out["openthai22_sec"] = round(ot_dt, 2)
        out["openthai22"] = ot_ev
        # Oracle union / agreement accuracy on numeric stream
        has_num = ev["_per_line_has_num"]
        ak_ok = ~ev["_per_line_num_err"]
        ot_num_ok = np.array([
            extract_strict_num_stream(r) == extract_strict_num_stream(o)
            for r, o in zip(refs, ot_texts)
        ])
        agree = np.array([
            extract_strict_num_stream(a) == extract_strict_num_stream(o)
            for a, o in zip(hyps, ot_texts)
        ])
        m = has_num
        if m.any():
            ag_m = m & agree
            out["dual_agreement_num"] = {
                "num_lines": int(m.sum()),
                "agree_rate_pct": round(100.0 * ag_m.sum() / m.sum(), 2),
                "accuracy_when_agree_pct": round(100.0 * (ak_ok & ag_m).sum() / max(ag_m.sum(), 1), 3),
                "both_wrong_same_count": int((~ak_ok & ag_m).sum()),
                "akson_err_caught_by_disagree_pct": round(
                    100.0 * ((~ak_ok) & m & (~agree)).sum() / max(((~ak_ok) & m).sum(), 1), 2
                ),
                "akson_err_where_openthai_right_pct": round(
                    100.0 * ((~ak_ok) & m & ot_num_ok).sum() / max(((~ak_ok) & m).sum(), 1), 2
                ),
                "oracle_either_right_pct": round(100.0 * ((ak_ok | ot_num_ok) & m).sum() / m.sum(), 2),
            }

    if subgroups is not None:
        by_sub = {}
        for g in sorted(set(subgroups)):
            idx = [i for i, s in enumerate(subgroups) if s == g]
            sub_ev = _strip_private(evaluate_predictions([refs[i] for i in idx], [hyps[i] for i in idx]))
            entry = {"akson": sub_ev}
            if ot_texts is not None:
                entry["openthai22"] = _strip_private(evaluate_predictions([refs[i] for i in idx], [ot_texts[i] for i in idx]))
            by_sub[g] = entry
        out["by_subgroup"] = by_sub

    # Only include example error strings for PUBLIC synthetic datasets (NEVER private customer data)
    if allow_examples:
        examples = []
        for i in range(len(refs)):
            if ev["_per_line_num_err"][i]:
                t = tels[i]
                examples.append({
                    "subgroup": subgroups[i] if subgroups else "",
                    "ref": refs[i],
                    "akson": hyps[i],
                    "openthai22": ot_texts[i] if ot_texts else None,
                    "char_conf": round(t.char_conf, 4),
                    "min_num_margin": round(t.min_num_margin, 4),
                    "max_blank_dc": round(t.max_blank_dotcomma_alt, 4),
                    "max_blank_num": round(t.max_blank_num_alt, 4),
                    "fmt_anom": t.format_reasons,
                    "worst_tok": t.worst_token,
                    "worst_alts": t.worst_token_alts,
                    "worst_blank_alt": t.worst_blank_alt,
                })
                if len(examples) >= 30:
                    break
        out["sample_num_errors"] = examples

    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Phase 0 Verifiable Thai OCR baseline & failure analysis")
    ap.add_argument("--out", default="eval/phase0_results.json")
    ap.add_argument("--local-eval-dir", default="")
    ap.add_argument("--with-openthai", action="store_true")
    ap.add_argument("--openthai-dir", default=".cache/openthai22")
    ap.add_argument("--stress-n", type=int, default=100)
    ap.add_argument("--max-local", type=int, default=0, help="0 = full set, >0 = cap per local set")
    args = ap.parse_args()

    rec = TelemetryRecognizer(device="cpu")
    ot_engine = None
    if args.with_openthai:
        print("Loading iapp/OpenThai2.2-OCR-Text-20261127 (Apache-2.0)...", file=sys.stderr)
        ot_engine = _load_openthai22(Path(args.openthai_dir))

    results: dict = {"suites": {}, "ablations": {}}

    # 1. Public reproducible stress benchmark
    print("Running Suite 1: public synth_stress...", file=sys.stderr)
    stress = generate_stress_dataset(n_per_condition=args.stress_n)
    stress_crops = [s.img_bgr for s in stress]
    stress_refs = [s.label for s in stress]
    stress_conds = [s.condition for s in stress]
    results["suites"]["synth_stress"] = eval_suite(
        "synth_stress", stress_crops, stress_refs, rec, ot_engine=ot_engine,
        subgroups=stress_conds, allow_examples=True,
    )

    # Quick preprocessing ablation on synth_stress (no training!)
    print("Running Preprocessing Ablations on synth_stress...", file=sys.stderr)
    for label, interp, pad_x in [
        ("baseline_linear", cv2.INTER_LINEAR, 0),
        ("adaptive_area_cubic", -1, 0),
        ("adaptive_plus_pad4", -1, 4),
    ]:
        ab_rec = TelemetryRecognizer(device="cpu", interp=interp, pad_x=pad_x)
        ab_tels = ab_rec(stress_crops)
        ab_ev = _strip_private(evaluate_predictions(stress_refs, [t.text for t in ab_tels]))
        results["ablations"][label] = {
            "cer_pct": ab_ev["cer_pct"],
            "exact_nospace_pct": ab_ev["exact_nospace_pct"],
            "num_stream_em_pct": ab_ev["num_stream_em_pct"],
            "num_token_f1_pct": ab_ev["num_token_f1_pct"],
            "numeric_error_breakdown": ab_ev["numeric_error_breakdown"],
        }

    # 2. Local exact-GT synthetic financial datasets (read-only)
    ldir = Path(args.local_eval_dir)
    for pkl_name, suite_name in [
        ("synth_num.pkl", "synth_num"),
        ("s3_num_gate.pkl", "s3_num_gate"),
        ("s3_row_gate.pkl", "s3_row_gate"),
    ]:
        p = ldir / pkl_name
        if not p.exists():
            continue
        print(f"Running Suite: {suite_name} ({p})...", file=sys.stderr)
        rows = pickle.load(open(p, "rb"))
        if args.max_local > 0:
            rows = rows[:args.max_local]
        crops = [_decode_img(r["img"]) for r in rows]
        refs = [r["label"] for r in rows]
        subg = [("unseen" if r.get("unseen") else "seen") for r in rows] if "unseen" in rows[0] else None
        results["suites"][suite_name] = eval_suite(
            suite_name, crops, refs, rec, ot_engine=ot_engine,
            subgroups=subg, allow_examples=True,
        )

    # 3. Real scanned held-out books 3 & 7 (STRICTLY aggregated metrics only — NO customer text saved!)
    p_real = ldir / "lines150.pkl"
    if p_real.exists():
        print(f"Running Suite: real150_heldout_b3_b7 ({p_real}) [aggregated stats only]...", file=sys.stderr)
        all_rows = pickle.load(open(p_real, "rb"))
        rows = [r for r in all_rows if r.get("book") in (3, 7)]
        if args.max_local > 0:
            rows = rows[:args.max_local]
        crops = [_decode_img(r["img"]) for r in rows]
        refs = [r["label"] for r in rows]
        subg = [f"book_{r['book']}" for r in rows]
        results["suites"]["real150_heldout_b3_b7"] = eval_suite(
            "real150_heldout_b3_b7", crops, refs, rec, ot_engine=ot_engine,
            subgroups=subg, allow_examples=False,  # NEVER store private text!
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Phase 0 results to {out_path}", file=sys.stderr)

    # Print concise executive summary to stdout
    print("\n=== PHASE 0 SUMMARY ===")
    for sname, s in results["suites"].items():
        ak = s["akson"]
        ot_s = f" | OT2.2 Num-EM={s['openthai22']['num_stream_em_pct']:5.2f}%" if "openthai22" in s else ""
        ec = s["error_catch"]["num_error_on_num_lines"]
        b_r5 = ec.get("baseline_1_minus_char_conf", {}).get("recall_at_review_budget", {}).get("5%", "-")
        c_r5 = ec.get("ctc_composite_num_risk", {}).get("recall_at_review_budget", {}).get("5%", "-")
        d_r5 = ec.get("dual_ctc_plus_openthai22_num", {}).get("recall_at_review_budget", {}).get("5%", "-")
        b_auc = ec.get("baseline_1_minus_char_conf", {}).get("auroc", "-")
        c_auc = ec.get("ctc_composite_num_risk", {}).get("auroc", "-")
        d_auc = ec.get("dual_ctc_plus_openthai22_num", {}).get("auroc", "-")
        print(
            f"{sname:24s} n={s['n']:5d} | Akson CER={ak['cer_pct']:6.3f}% Num-EM={ak['num_stream_em_pct']:6.2f}%{ot_s}"
            f" | Catch@5% (charConf→CTC→Dual): {b_r5}→{c_r5}→{d_r5} | AUROC: {b_auc}→{c_auc}→{d_auc}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
