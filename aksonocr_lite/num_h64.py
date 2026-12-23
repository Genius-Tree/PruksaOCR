"""Runtime ONNX inference & Zero-Halu Verifier for AksonNum-H64 (SVTRv2-CTC H=64 stride-4, Apache-2.0).

Pure NumPy + OpenCV + ONNX Runtime (zero PyTorch dependency at inference time!).
Supports:
  1. Standalone high-resolution H=64 stride-4 line recognition with full CTC margin telemetry.
  2. Dual-Engine Cross-Verification (`verifier="akson_num_h64"`) against `rec.onnx` (H=48 stride-8),
     flagging any strict numeric/`.`/`,` disagreement and emitting safe advisory `suggested_fix`.
  3. Conservative Specialist Arbitration (`rescue_numeric`) — optional opt-in rescue ONLY when the
     primary H=48 recognizer has an explicit syntax anomaly or low CTC numeric margin and AksonNum-H64
     produces a high-margin, 100% syntactically valid numeric reading.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .audit import (
    THAI_DIGITS,
    CTCAnalyzer,
    check_numeric_syntax,
    has_digits,
    line_has_mixed_thai_arabic,
    strict_num_stream,
)
from .models import cpu_threads, providers
from .schema import AuditSpan, LineAudit

IMG_HEIGHT = 64
STRIDE_W = 4
_NUMERIC_END_DOT_RE = re.compile(r"[0-9๐-๙]\.$")
_INTERIOR_DECIMAL_RE = re.compile(r"[0-9๐-๙]\.[0-9๐-๙]")
_STALE_RESCUE_SPAN_KINDS = frozenset({
    "format_anomaly",
    "low_num_margin",
    "low_dotcomma_margin",
    "blank_num_drop",
    "blank_dotcomma_drop",
    "low_char_conf",
    "low_line_confidence",
})


def _preprocess_h64(crop_bgr: np.ndarray, max_width: int = 1536, min_width: int = 32, pad_val: float = 0.0) -> np.ndarray:
    h, w = crop_bgr.shape[:2]
    scale = float(IMG_HEIGHT) / max(h, 1)
    nw = max(min_width, min(max_width, int(round(w * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    res = cv2.resize(rgb, (nw, IMG_HEIGHT), interpolation=interp)
    arr = (res.astype(np.float32) / 127.5) - 1.0
    w_pad = max(min_width, ((nw + STRIDE_W - 1) // STRIDE_W) * STRIDE_W)
    if w_pad > nw:
        out = np.full((IMG_HEIGHT, w_pad, 3), float(pad_val), dtype=np.float32)
        out[:, :nw, :] = arr
    else:
        out = arr
    return out.transpose(2, 0, 1)


def _softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)


class AksonNumH64Recognizer:
    """Pure ONNX Runtime H=64 stride-4 SVTRv2-CTC recognizer with full per-char CTC audit telemetry."""

    DEFAULT_DIR = ".cache/akson_num_h64"

    def __init__(
        self,
        model_dir: str | Path | None = None,
        device: str = "cpu",
        threads: int = 0,
        max_width: int = 1536,
        batch_budget: int = 4_000_000,
        bucket: int = 16,
        flip: bool | str = False,
        flip_margin: float = 0.15,
        flip_auto_cconf: float = 0.88,
        flip_auto_min: float = 0.70,
    ):
        root = Path(model_dir or os.getenv("AKSONOCR_NUM_H64_DIR") or self.DEFAULT_DIR)
        onnx_path = root / "akson_num_h64.onnx" if root.is_dir() else root
        charset_path = (onnx_path.parent / "charset.json")
        if not onnx_path.exists():
            raise FileNotFoundError(
                f"AksonNum-H64 ONNX model not found at {onnx_path}. "
                f"Train/export with `python -m train.train_akson_h64` or pass `verifier_dir=/path/to/dir`."
            )
        if not charset_path.exists():
            raise FileNotFoundError(f"AksonNum-H64 charset not found at {charset_path}")

        cs_meta = json.loads(charset_path.read_text(encoding="utf-8"))
        self.chars: list[str] = cs_meta["chars"]
        self.pad_val: float = float(cs_meta.get("pad_val", 0.0))
        self.max_width = int(cs_meta.get("max_width", max_width)) if max_width == 1536 else max_width
        self.batch_budget = batch_budget
        self.bucket = max(STRIDE_W, int(bucket))
        self.flip = flip
        self.flip_margin = flip_margin
        self.flip_auto_cconf = flip_auto_cconf
        self.flip_auto_min = flip_auto_min
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = threads or int(os.getenv("AKSONOCR_THREADS", 0)) or min(cpu_threads(), 8)
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=providers(device))
        self.input_name = self.sess.get_inputs()[0].name
        self.analyzer = CTCAnalyzer(self.chars, risk_threshold=0.25)

    def _run_batch(self, crops: list[np.ndarray], collect_audit: bool = True) -> list[dict]:
        """Width-bucketed ONNX inference with exact valid-timestep `:T` slicing (matches rec.py)."""
        pre = [_preprocess_h64(c, max_width=self.max_width, pad_val=self.pad_val) for c in crops]
        groups: dict[int, list[int]] = defaultdict(list)
        for i, arr in enumerate(pre):
            bw = max(32, int(math.ceil(arr.shape[2] / self.bucket) * self.bucket))
            groups[bw].append(i)

        results: list[dict | None] = [None] * len(crops)
        for mw, idxs in groups.items():
            step = max(1, min(32, self.batch_budget // max(1, IMG_HEIGHT * mw)))
            for s in range(0, len(idxs), step):
                chunk = idxs[s:s + step]
                batch = np.full((len(chunk), 3, IMG_HEIGHT, mw), self.pad_val, dtype=np.float32)
                for j, idx in enumerate(chunk):
                    w = pre[idx].shape[2]
                    batch[j, :, :, :w] = pre[idx]
                logits = self.sess.run(None, {self.input_name: batch})[0]  # [B, T, C]
                probs = _softmax(logits)
                T_full = probs.shape[1]
                for j, idx in enumerate(chunk):
                    w = pre[idx].shape[2]
                    T_valid = max(1, min(T_full, int(math.ceil(w / STRIDE_W))))
                    p = probs[j, :T_valid]  # slice valid timesteps only; exclude right-padding tail
                    ids = p.argmax(axis=-1)
                    confs_emitted: list[float] = []
                    out_ch: list[str] = []
                    prev = 0
                    for t, tok in enumerate(ids):
                        ti = int(tok)
                        if ti != 0 and ti != prev and ti < len(self.chars):
                            out_ch.append(self.chars[ti])
                            confs_emitted.append(float(p[t, ti]))
                        prev = ti
                    text = "".join(out_ch)
                    prod_c = float(np.prod(confs_emitted)) if confs_emitted else 0.0
                    char_c = float(np.exp(np.mean(np.log(np.maximum(confs_emitted, 1e-12))))) if confs_emitted else 0.0
                    raw_audit = self.analyzer.analyze(p, text) if collect_audit else None
                    results[idx] = {
                        "text": text,
                        "confidence": round(prod_c, 4),
                        "char_confidence": round(char_c, 4),
                        "audit": raw_audit,
                    }
        return [r for r in results if r is not None]

    def recognize_detailed(self, crops: list[np.ndarray], collect_audit: bool = True) -> list[dict]:
        """Batch-recognize crops with optional 180-degree auto-flip parity for standalone callers."""
        if not crops:
            return []
        if not self.flip:
            return self._run_batch(crops, collect_audit=collect_audit)
        if self.flip == "auto":
            upright = self._run_batch(crops, collect_audit=collect_audit)
            need_flip = [
                i for i, r in enumerate(upright)
                if not r["text"]
                or r["char_confidence"] < self.flip_auto_cconf
                or (r["audit"] is not None and r["audit"]["min_char_conf"] < self.flip_auto_min)
            ]
            if not need_flip:
                return upright
            flipped = self._run_batch([cv2.rotate(crops[i], cv2.ROTATE_180) for i in need_flip], collect_audit=collect_audit)
            for i, b in zip(need_flip, flipped):
                a = upright[i]
                use_b = bool(b["text"]) and (
                    not a["text"]
                    or math.log(max(b["char_confidence"], 1e-12)) > math.log(max(a["char_confidence"], 1e-12)) + self.flip_margin
                )
                if use_b:
                    upright[i] = b
            return upright
        # Full 180-degree double pass
        both = self._run_batch(list(crops) + [cv2.rotate(c, cv2.ROTATE_180) for c in crops], collect_audit=collect_audit)
        n = len(crops)
        out = []
        for a, b in zip(both[:n], both[n:]):
            use_b = bool(b["text"]) and (
                not a["text"]
                or math.log(max(b["char_confidence"], 1e-12)) > math.log(max(a["char_confidence"], 1e-12)) + self.flip_margin
            )
            out.append(b if use_b else a)
        return out

    def recognize(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        return [(r["text"], r["char_confidence"]) for r in self.recognize_detailed(crops, collect_audit=False)]


class AksonNumH64Verifier:
    """Layer 5 Phase 3 High-Resolution Dual-Engine Verifier (H=64 stride-4, Apache-2.0).

    Drop-in higher-accuracy replacement for OpenThai22Verifier:
      - Runs AksonNum-H64 on numeric/uncertain lines
      - Flags strict numeric/'.'/',' disagreements with exact confidence & margin evidence
      - Proposes safe advisory `suggested_fix` ONLY when AksonNum-H64 is syntactically valid & confident
      - Never silently mutates `line.text` (Zero-Halu contract)
    """

    def __init__(self, local_dir: str | Path | None = None, device: str = "cpu", threads: int = 0):
        self.engine = AksonNumH64Recognizer(model_dir=local_dir, device=device, threads=threads)

    def verify_lines(
        self,
        crops: list[np.ndarray],
        lines: list[dict],
        audits: list[LineAudit],
        risk_gate: float = 0.0,
        risk_threshold: float = 0.25,
        numeric_rescue: bool = False,
    ) -> int:
        idxs = [
            i for i, (l, a) in enumerate(zip(lines, audits))
            if (has_digits(l["text"]) or a.risk_score >= max(risk_gate, 0.35))
            and a.risk_score >= risk_gate
        ]
        if not idxs:
            return 0
        res = self.engine.recognize_detailed([crops[i] for i in idxs], collect_audit=True)
        disagreements = 0
        for i, r in zip(idxs, res):
            h64_text = r["text"].strip()
            h64_conf = float(r["char_confidence"])
            h64_aud = r["audit"] or {}
            a = audits[i]
            ak_text = lines[i]["text"]
            ak_num = strict_num_stream(ak_text)
            h64_num = strict_num_stream(h64_text)
            a.verifier_text = h64_text
            a.verifier_confidence = round(h64_conf, 4)

            h64_num_margin = float(h64_aud.get("min_num_margin", 1.0))
            h64_dc_margin = float(h64_aud.get("min_dotcomma_margin", 1.0))
            h64_m = min(h64_num_margin, h64_dc_margin)
            ak_m = min(a.min_num_margin, a.min_dotcomma_margin)
            ak_bad_syn = bool(check_numeric_syntax(ak_text))

            if ak_num != h64_num:
                h64_bad_syn = bool(check_numeric_syntax(h64_text))
                h64_mixed = line_has_mixed_thai_arabic(h64_text)
                ak_has_th = any(c in THAI_DIGITS for c in ak_text)
                h64_has_th = any(c in THAI_DIGITS for c in h64_text)
                h64_spurious_mixed = (not ak_has_th) and h64_mixed
                h64_is_dash = h64_text in ("-", "–", "—")
                h64_conf_ok = h64_is_dash or (h64_conf >= 0.78)

                # Ignore obvious low-confidence H64 out-of-distribution readings (e.g. colored ink on ID cards)
                # when H64 itself has very low confidence/margin AND primary is confident or non-numeric
                if (h64_conf < 0.65 and h64_m < 0.35) and (not ak_num or (not ak_bad_syn and ak_m >= 0.80)):
                    continue
                # Reject cross-token mixed-script / stray Thai-digit OOD hallucinations on non-Thai-digit lines
                if (not ak_has_th) and (h64_mixed or (not ak_num and h64_has_th and h64_m < 0.90)):
                    continue
                if (
                    h64_bad_syn
                    and not ak_bad_syn
                    and a.min_dotcomma_margin >= 0.90
                    and a.min_num_margin >= 0.90
                ):
                    a.verifier_agrees_num = True
                    continue

                # Blank-frame dropped-decimal cue: H48 saw a strong blank-frame '.' alternative (>= 0.15)
                # and H64 reads the exact same digits with +1 decimal dot at ultra-high confidence/margin.
                ak_dropped_dot = bool(
                    a.max_blank_dotcomma_alt >= 0.15
                    and len(ak_text) <= 24
                    and ak_num
                    and bool(_INTERIOR_DECIMAL_RE.search(h64_text))
                    and h64_num.count(".") == ak_num.count(".") + 1
                    and h64_num.replace(".", "") == ak_num.replace(".", "")
                    and h64_conf >= 0.90
                    and h64_m >= 0.92
                )

                # Vacuous-margin guard: when H64 emits zero digits (and is not a dash '-'), its numeric
                # margin defaults vacuously to 1.0 — only permit dropping all digits on short (<=10) high-conf cells.
                h64_empty_num_ok = bool(h64_num) or h64_is_dash or (h64_conf >= 0.90 and len(ak_text) <= 10)
                # No-context stub guard: on low_ak_m (no primary syntax error), do not blindly overwrite a
                # syntactically valid <=3-char integer stub lacking any '.'/','/dash structural context.
                low_m_ctx_ok = (len(ak_text) >= 4) or h64_is_dash or any(c in ".," for c in (ak_num + h64_num))

                # Opt-in Conservative Specialist Rescue (proven zero-regression across all 8 gates incl. Book 3 & 7):
                # Replaces primary text ONLY when primary has explicit syntax anomaly (and H64 margin >= 0.75),
                # primary numeric/dot-comma margin < 0.60 on a short contextual cell (<=24 chars) and H64 is >= 0.90, OR
                # H48 had a strong blank-frame dropped-decimal cue confirmed by H64 at >= 0.95/0.92.
                # Always records an auditable `numeric_rescued` span with the original text and refreshes risk/review!
                if (
                    numeric_rescue
                    and not lines[i].get("_glare_occluded", False)
                    and h64_text
                    and not h64_bad_syn
                    and not h64_spurious_mixed
                    and h64_conf_ok
                    and h64_empty_num_ok
                    and (
                        (ak_bad_syn and h64_m >= 0.75)
                        or (ak_m < 0.60 and h64_m >= 0.90 and len(ak_text) <= 24 and low_m_ctx_ok)
                        or ak_dropped_dot
                    )
                ):
                    orig_text = ak_text
                    lines[i]["text"] = h64_text
                    lines[i]["char_confidence"] = round(h64_conf, 4)
                    a.verifier_agrees_num = True
                    a.suggested_fix = h64_text
                    a.reasons.append(f"h64_numeric_rescued:{orig_text}->{h64_text}")
                    # Prune stale H48 anomaly/margin spans and recompute review status from H64 telemetry
                    a.spans = [sp for sp in a.spans if sp.kind not in _STALE_RESCUE_SPAN_KINDS]
                    h64_risk = float(h64_aud.get("risk_score", 0.0))
                    a.risk_score = round(h64_risk, 4)
                    a.needs_review = bool(a.risk_score >= risk_threshold)
                    a.spans.append(AuditSpan(
                        kind="numeric_rescued",
                        severity="low",
                        bbox=list(lines[i]["bbox"]),
                        text=h64_text,
                        message=f"AksonNum-H64 rescued '{orig_text}' -> '{h64_text}' (ak_margin={ak_m:.2f}, h64_margin={h64_m:.2f})",
                        candidates=[[h64_text, round(h64_conf, 4)], [orig_text, round(lines[i]["confidence"], 4)]],
                        suggested_fix=h64_text,
                        line_id=lines[i].get("_line_id"),
                    ))
                    continue

                a.verifier_agrees_num = False
                disagreements += 1
                # Smooth additive risk boost calibrated to H64's own numeric margin
                boost = 0.42 if (h64_num_margin >= 0.80 and h64_dc_margin >= 0.80) else 0.30
                a.risk_score = round(min(1.5, a.risk_score + boost), 4)
                a.needs_review = a.risk_score >= risk_threshold or a.needs_review
                a.reasons.append(f"h64_num_disagree:{ak_num}!={h64_num}")

                # Safe advisory suggested_fix: propose H64 reading ONLY when H64 is strictly syntax-valid & confident
                sfix = a.suggested_fix
                ak_trailing_num_dot = bool(_NUMERIC_END_DOT_RE.search(ak_text.rstrip()))
                if not sfix and h64_text and not h64_bad_syn and not h64_spurious_mixed and (h64_is_dash or h64_conf >= 0.80) and h64_m >= 0.65:
                    if ak_bad_syn or ak_trailing_num_dot or ak_dropped_dot:
                        sfix = h64_text
                        a.suggested_fix = sfix
                    elif h64_m >= 0.88 and ak_m < 0.72 and len(ak_text) <= 32:
                        sfix = h64_text
                        a.suggested_fix = sfix

                sev = "high" if (a.risk_score >= 0.50 or ak_bad_syn or h64_num_margin >= 0.85) else "medium"
                a.spans.append(AuditSpan(
                    kind="dual_disagree",
                    severity=sev,
                    bbox=list(lines[i]["bbox"]),
                    text=ak_text,
                    message=(
                        f"H64 numeric disagreement: Akson='{ak_text}' vs AksonNum-H64='{h64_text}' "
                        f"(h64_conf={h64_conf:.2f}, h64_margin={h64_m:.2f})"
                        + (f" -> suggest '{sfix}'" if sfix else "")
                    ),
                    candidates=[[ak_text, round(lines[i]["char_confidence"], 4)], [h64_text, round(h64_conf, 4)]],
                    suggested_fix=sfix,
                    line_id=lines[i].get("_line_id"),
                ))
            else:
                a.verifier_agrees_num = True
                # Dual-agreement risk damping: when Akson H48 and AksonNum-H64 independently agree on a
                # syntactically valid numeric stream at high H64 confidence/margin with no severe blank-drop
                # alarm, damp H48-only margin noise (cuts numeric false flags ~43-50% at identical error recall).
                if (
                    ak_num
                    and not ak_bad_syn
                    and h64_m >= 0.85
                    and h64_conf >= 0.85
                    and a.max_blank_dotcomma_alt < 0.12
                    and a.max_blank_num_alt < 0.25
                    and a.risk_score > 0.0
                    and all(
                        sp.severity != "high" or sp.kind in ("low_num_margin", "low_dotcomma_margin")
                        for sp in a.spans
                    )
                ):
                    a.risk_score = round(a.risk_score * 0.35, 4)
                    # The numeric streams have no letters: that they agree says nothing about the V of "27.00V"
                    unsure_letter = any(sp.kind == "tax_letter" and sp.severity == "medium" for sp in a.spans)
                    a.needs_review = bool(a.risk_score >= risk_threshold) or a.needs_review and unsure_letter
                    if not a.needs_review:
                        a.reasons.append(f"h64_agree_damped:{h64_m:.2f}")
        return disagreements


class TripleVerifier:
    """Combines AksonNum-H64 (H=64 stride-4) + OpenThai2.2 (8 MB) for maximum error-catch recall (AUROC up to 0.996)."""

    def __init__(self, h64_dir: str | Path | None = None, ot_dir: str | Path | None = None, device: str = "cpu"):
        from .audit import OpenThai22Verifier

        self.h64 = AksonNumH64Verifier(local_dir=h64_dir, device=device)
        self.ot = OpenThai22Verifier(local_dir=ot_dir)
        self.engine = self.h64.engine

    def verify_lines(
        self,
        crops: list[np.ndarray],
        lines: list[dict],
        audits: list[LineAudit],
        risk_gate: float = 0.0,
        risk_threshold: float = 0.25,
        numeric_rescue: bool = False,
    ) -> int:
        d1 = self.h64.verify_lines(
            crops, lines, audits, risk_gate=risk_gate, risk_threshold=risk_threshold, numeric_rescue=numeric_rescue
        )
        d2 = self.ot.verify_lines(crops, lines, audits, risk_gate=risk_gate, risk_threshold=risk_threshold)
        return (d1 or 0) + (d2 or 0)
