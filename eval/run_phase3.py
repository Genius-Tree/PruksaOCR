"""Phase 3 Production 5-Gate Benchmark Runner (18,942 Lines: Synthetic + Unseen Fonts + Real Scans).

Evaluates AksonNum-H64 (SVTRv2-CTC H=64 stride-4) head-to-head and in Zero-Halu Dual/Specialist modes
against AksonOCR-Lite official `rec.onnx` (H=48 stride-8) and `OpenThai2.2-OCR-Text` across:
  1. `synth_stress`          : 600 public financial stress lines (6 conditions)
  2. `synth_num`             : 1,500 budget cells (exact GT)
  3. `s3_num_gate`           : 8,000 seen + unseen font numeric cells (exact GT)
  4. `s3_row_gate`           : 3,000 multi-column financial rows (exact GT)
  5. `real150_heldout_b3_b7` : 5,842 real scans (Book 3 1-bit + Book 7 color JPEG, reported combined AND separately;
                               STRICTLY aggregated metrics only — zero customer text printed or stored!)

Usage:
    python -m eval.run_phase3 --model-dir .cache/akson_num_h64 --out eval/phase3_results.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import cv2
import numpy as np

from aksonocr_lite.audit import (
    THAI_DIGITS,
    CTCAnalyzer,
    check_numeric_syntax,
    has_digits,
    line_has_mixed_thai_arabic,
    strict_num_stream,
)
from aksonocr_lite.num_h64 import AksonNumH64Recognizer
from aksonocr_lite.rec import Recognizer
from .metrics import evaluate_predictions, selective_prediction_metrics
from .run_phase0 import _decode_img, _load_openthai22, _run_openthai
from .synth_stress import generate_stress_dataset


def _load_suites(ext_dir: Path | None) -> list[tuple[str, list[np.ndarray], list[str], list[dict]]]:
    suites: list[tuple[str, list[np.ndarray], list[str], list[dict]]] = []
    # 1. Public synth_stress (600 lines)
    st = generate_stress_dataset(seed=2026)
    suites.append(("synth_stress", [s.img_bgr for s in st], [s.label for s in st], [{"cond": s.condition} for s in st]))

    if ext_dir is None or not ext_dir.exists():
        return suites

    def _load_pkl_pairs(path: Path) -> tuple[list[np.ndarray], list[str], list[dict]]:
        rows = pickle.loads(path.read_bytes())
        imgs, refs, meta = [], [], []
        for r in rows:
            if isinstance(r, dict):
                raw = r.get("img") if "img" in r else r.get("png")
                lbl = r.get("label") if "label" in r else r.get("text", "")
                imgs.append(_decode_img(raw))
                refs.append(str(lbl))
                meta.append({k: v for k, v in r.items() if k not in ("img", "png", "label", "text", "hyp", "ref")})
            else:
                imgs.append(_decode_img(r[0]))
                refs.append(str(r[1]))
                meta.append({})
        return imgs, refs, meta

    for name, fname in [
        ("synth_num", "synth_num.pkl"),
        ("s3_num_gate", "s3_num_gate.pkl"),
        ("s3_row_gate", "s3_row_gate.pkl"),
    ]:
        p = ext_dir / fname
        if p.exists():
            imgs, refs, meta = _load_pkl_pairs(p)
            suites.append((name, imgs, refs, meta))

    p_real = ext_dir / "lines150.pkl"
    if p_real.exists():
        rows = pickle.loads(p_real.read_bytes())
        for label, books in [
            ("real150_heldout_b3_b7", {3, 7}),
            ("real150_book3_1bit", {3}),
            ("real150_book7_colorjpeg", {7}),
        ]:
            sub = [r for r in rows if r.get("book") in books]
            imgs = [_decode_img(r["img"]) for r in sub]
            refs = [str(r["label"]) for r in sub]
            suites.append((label, imgs, refs, [{"book": r.get("book")} for r in sub]))
    return suites


def _run_suite(
    name: str,
    imgs: list[np.ndarray],
    refs: list[str],
    rec_ak: Recognizer,
    rec_h64: AksonNumH64Recognizer,
    ot_engine=None,
) -> dict:
    t0 = time.perf_counter()
    ak_det = rec_ak.recognize_detailed(imgs, collect_audit=True)
    dt_ak = time.perf_counter() - t0

    t0 = time.perf_counter()
    h64_det = rec_h64.recognize_detailed(imgs, collect_audit=True)
    dt_h64 = time.perf_counter() - t0

    ak_texts = [r[0] for r in ak_det]
    ak_cconfs = np.array([r[2] for r in ak_det], dtype=np.float64)
    ak_auds = [r[3] or {} for r in ak_det]
    h64_texts = [r["text"] for r in h64_det]
    h64_auds = [r["audit"] or {} for r in h64_det]

    ev_ak = evaluate_predictions(refs, ak_texts)
    ev_h64 = evaluate_predictions(refs, h64_texts)

    # Conservative Zero-Halu Specialist Rescue (Phase 4A: syntax anomaly, low margin on short cell, OR
    # blank-frame dropped-decimal cue confirmed by H64 at >=0.95/0.92, with mixed-script OOD guard).
    spec_texts = []
    n_rescued = 0
    n_broke_ok = 0
    for ref_t, ak_t, ak_a, h_t, h_det, h_a in zip(refs, ak_texts, ak_auds, h64_texts, h64_det, h64_auds):
        ak_num = strict_num_stream(ak_t)
        h_num = strict_num_stream(h_t)
        ak_has_th = any(c in THAI_DIGITS for c in ak_t)
        h_spurious_mixed = (not ak_has_th) and line_has_mixed_thai_arabic(h_t)
        h_c = float(h_det["char_confidence"])
        h_is_dash = h_t.strip() in ("-", "–", "—")
        h_conf_ok = h_is_dash or (h_c >= 0.78)
        h_empty_num_ok = bool(h_num) or h_is_dash or (h_c >= 0.90 and len(ak_t) <= 10)
        low_m_ctx_ok = (len(ak_t) >= 4) or h_is_dash or any(c in ".," for c in (ak_num + h_num))
        if ak_num != h_num and h_t and not check_numeric_syntax(h_t) and not h_spurious_mixed and h_conf_ok and h_empty_num_ok:
            ak_bad = bool(check_numeric_syntax(ak_t))
            ak_m = min(float(ak_a.get("min_num_margin", 1.0)), float(ak_a.get("min_dotcomma_margin", 1.0)))
            h_m = min(float(h_a.get("min_num_margin", 1.0)), float(h_a.get("min_dotcomma_margin", 1.0)))
            ak_blank_dc = float(ak_a.get("max_blank_dotcomma_alt", 0.0))
            ak_dropped_dot = bool(
                ak_blank_dc >= 0.15
                and len(ak_t) <= 24
                and ak_num
                and any(
                    a in "0123456789๐๑๒๓๔๕๖๗๘๙" and b == "." and c in "0123456789๐๑๒๓๔๕๖๗๘๙"
                    for a, b, c in zip(h_t, h_t[1:], h_t[2:])
                )
                and h_num.count(".") == ak_num.count(".") + 1
                and h_num.replace(".", "") == ak_num.replace(".", "")
                and h_c >= 0.90
                and h_m >= 0.92
            )
            if (ak_bad and h_m >= 0.75) or (ak_m < 0.60 and h_m >= 0.90 and len(ak_t) <= 24 and low_m_ctx_ok) or ak_dropped_dot:
                spec_texts.append(h_t)
                n_rescued += 1
                if strict_num_stream(ak_t) == strict_num_stream(ref_t) and strict_num_stream(h_t) != strict_num_stream(ref_t):
                    n_broke_ok += 1
                continue
        spec_texts.append(ak_t)
    ev_spec = evaluate_predictions(refs, spec_texts)

    # Selective prediction (Audit Error-Catching on Akson primary numeric errors)
    has_num = ev_ak["_per_line_has_num"]
    num_err = ev_ak["_per_line_num_err"]
    mask = has_num

    ak_risk = np.array([float(a.get("risk_score", 0.0)) for a in ak_auds], dtype=np.float64)
    base_risk = 1.0 - ak_cconfs
    dis_h64 = np.array(
        [1.0 if strict_num_stream(a) != strict_num_stream(h) else 0.0 for a, h in zip(ak_texts, h64_texts)],
        dtype=np.float64,
    )
    h64_margin_ok = np.array(
        [min(float(h.get("min_num_margin", 1.0)), float(h.get("min_dotcomma_margin", 1.0))) for h in h64_auds],
        dtype=np.float64,
    )
    # Smooth fusion with H64 confidence-weighted disagreement (P3) and Phase 4A dual-agreement damping
    dual_h64_risk = ak_risk + (0.30 + 0.25 * h64_margin_ok) * dis_h64
    p4a_dual_risk = dual_h64_risk.copy()
    for idx_i, (ak_t, ak_a, h_det, hm) in enumerate(zip(ak_texts, ak_auds, h64_det, h64_margin_ok)):
        if (
            dis_h64[idx_i] == 0.0
            and strict_num_stream(ak_t)
            and not check_numeric_syntax(ak_t)
            and hm >= 0.85
            and float(h_det["char_confidence"]) >= 0.85
            and float(ak_a.get("max_blank_dotcomma_alt", 0.0)) < 0.12
            and float(ak_a.get("max_blank_num_alt", 0.0)) < 0.25
        ):
            p4a_dual_risk[idx_i] = ak_risk[idx_i] * 0.35

    audit_cmp = {
        "baseline_char_conf": selective_prediction_metrics(base_risk[mask], num_err[mask]),
        "p1_ctc_only": selective_prediction_metrics(ak_risk[mask], num_err[mask]),
        "p3_dual_h64": selective_prediction_metrics(dual_h64_risk[mask], num_err[mask]),
        "p4a_dual_h64_damped": selective_prediction_metrics(p4a_dual_risk[mask], num_err[mask]),
    }

    # Agreement precision when Akson H=48 and AksonNum-H64 agree on strict numeric stream
    agree_m = mask & (dis_h64 == 0.0)
    agree_prec = round(100.0 * float((~num_err[agree_m]).mean()), 2) if agree_m.any() else 100.0
    agree_cov = round(100.0 * float(agree_m.sum()) / max(int(mask.sum()), 1), 2)

    ot_summary = None
    if ot_engine is not None:
        ot_res = _run_openthai(ot_engine, imgs)
        ot_texts = [t for t, _ in ot_res]
        ev_ot = evaluate_predictions(refs, ot_texts)
        dis_ot = np.array(
            [1.0 if strict_num_stream(a) != strict_num_stream(o) else 0.0 for a, o in zip(ak_texts, ot_texts)],
            dtype=np.float64,
        )
        dual_ot_risk = ak_risk + 0.35 * dis_ot
        triple_risk = ak_risk + (0.30 + 0.25 * h64_margin_ok) * dis_h64 + 0.25 * dis_ot
        audit_cmp["p1_dual_ot22"] = selective_prediction_metrics(dual_ot_risk[mask], num_err[mask])
        audit_cmp["p3_triple_h64_ot22"] = selective_prediction_metrics(triple_risk[mask], num_err[mask])
        ot_summary = {
            "cer_pct": ev_ot["cer_pct"],
            "exact_nospace_pct": ev_ot["exact_nospace_pct"],
            "num_stream_em_pct": ev_ot["num_stream_em_pct"],
        }

    def _compact(ev: dict) -> dict:
        bd = ev["numeric_error_breakdown"]
        return {
            "cer_pct": ev["cer_pct"],
            "exact_nospace_pct": ev["exact_nospace_pct"],
            "num_stream_em_pct": ev["num_stream_em_pct"],
            "hallucination_rate_pct": ev["hallucination_rate_pct"],
            "dot_comma_swap": int(bd.get("dot_to_comma", 0)) + int(bd.get("comma_to_dot", 0)),
            "punct_drop_ins": int(bd.get("drop_dot", 0)) + int(bd.get("drop_comma", 0)) + int(bd.get("ins_dot", 0)) + int(bd.get("ins_comma", 0)),
            "digit_sub": int(bd.get("digit_sub", 0)) + int(bd.get("thai_arabic_digit_swap", 0)),
        }

    return {
        "suite": name,
        "n_lines": len(refs),
        "n_num_lines": int(mask.sum()),
        "akson_h48": _compact(ev_ak),
        "akson_num_h64": _compact(ev_h64),
        "specialist_rescue": {**_compact(ev_spec), "n_rescued": n_rescued, "n_broke_ok": n_broke_ok},
        "openthai22": ot_summary,
        "agree_coverage_pct": agree_cov,
        "agree_num_precision_pct": agree_prec,
        "latency_ms_per_line": {
            "akson_h48": round(1000.0 * dt_ak / max(len(imgs), 1), 2),
            "akson_num_h64": round(1000.0 * dt_h64 / max(len(imgs), 1), 2),
        },
        "audit_selective_prediction": audit_cmp,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run Phase 3 5-gate evaluation for AksonNum-H64")
    ap.add_argument("--model-dir", default=".cache/akson_num_h64")
    ap.add_argument("--ext-dir", default="")
    ap.add_argument("--out", default="eval/phase3_results.json")
    ap.add_argument("--with-openthai", action="store_true")
    a = ap.parse_args(argv)

    rec_ak = Recognizer("cpu", flip="auto")
    rec_ak.analyzer = CTCAnalyzer(rec_ak.chars, risk_threshold=0.25)
    rec_h64 = AksonNumH64Recognizer(model_dir=a.model_dir, device="cpu", flip="auto")
    ot_engine = _load_openthai22(Path(".cache/openthai22")) if a.with_openthai else None

    suites = _load_suites(Path(a.ext_dir) if a.ext_dir else None)
    results = []
    for name, imgs, refs, _meta in suites:
        r = _run_suite(name, imgs, refs, rec_ak, rec_h64, ot_engine=ot_engine)
        results.append(r)
        ak = r["akson_h48"]
        h64 = r["akson_num_h64"]
        sp = r["specialist_rescue"]
        aud = r["audit_selective_prediction"]
        print(
            f"{name:24s} ({r['n_lines']:5d}/{r['n_num_lines']:4d} num) | "
            f"Num-EM: H48={ak['num_stream_em_pct']:5.2f}% H64={h64['num_stream_em_pct']:5.2f}% Spec={sp['num_stream_em_pct']:5.2f}% (+{sp['n_rescued']:3d}, broke={sp['n_broke_ok']}) | "
            f"AUROC: CTC={aud['p1_ctc_only']['auroc']:.4f} Damped={aud['p4a_dual_h64_damped']['auroc']:.4f} | "
            f"Agree={r['agree_coverage_pct']:.1f}%@{r['agree_num_precision_pct']:.2f}% | "
            f"ms/l: H48={r['latency_ms_per_line']['akson_h48']:.2f} H64={r['latency_ms_per_line']['akson_num_h64']:.2f}",
            flush=True,
        )

    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Phase 3 results -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
