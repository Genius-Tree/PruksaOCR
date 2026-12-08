"""Read-only CTC diagnostic telemetry wrapper around AksonOCR-Lite's rec.onnx.

Extracts fine-grained signals needed to evaluate 'ผิดต้องเจอ' (error detection) in Phase 0
without altering core inference behavior:
  - Baseline signals: `prod_conf` (Line.confidence), `char_conf` (Line.char_confidence)
  - Per-character worst-case signals: `min_char_conf`, `min_margin` (p1 - p2)
  - Numeric/punctuation-focused signals: `min_num_conf`, `min_num_margin`, `min_dotcomma_margin`
  - Silent-drop signals (blank-frame runner-up): `max_blank_num_alt`, `max_blank_dotcomma_alt`
  - Deterministic format check: `format_anomaly`
  - Exact x-span localization and top-3 alternatives for the most uncertain emitted or blank frame
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np

from aksonocr_lite.rec import H, MAX_W, Recognizer
from .metrics import ALL_DIGITS, DOT_COMMA, NUM_STREAM_CHARS, has_numeric_format_anomaly


def _prep(img: np.ndarray, interp: int = cv2.INTER_LINEAR, pad_x: int = 0) -> np.ndarray:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if pad_x > 0:
        img = cv2.copyMakeBorder(img, 0, 0, pad_x, pad_x, cv2.BORDER_REPLICATE)
    h, w = img.shape[:2]
    W = min(MAX_W, max(8, int(math.ceil(H * w / max(h, 1)))))
    if interp == -1:  # adaptive: INTER_AREA when shrinking, INTER_CUBIC when enlarging
        flag = cv2.INTER_AREA if H < h else cv2.INTER_CUBIC
    else:
        flag = interp
    x = cv2.resize(img, (W, H), interpolation=flag).astype(np.float32) / 255.0
    return ((x - 0.5) / 0.5).transpose(2, 0, 1)


@dataclass
class LineTelemetry:
    text: str
    prod_conf: float
    char_conf: float
    min_char_conf: float
    min_margin: float
    min_num_conf: float
    min_num_margin: float
    min_dotcomma_conf: float
    min_dotcomma_margin: float
    max_blank_any_alt: float
    max_blank_num_alt: float
    max_blank_dotcomma_alt: float
    format_anomaly: bool
    format_reasons: list[str]
    worst_token: str
    worst_token_x0: float
    worst_token_x1: float
    worst_token_alts: list[tuple[str, float]]
    worst_blank_x: float
    worst_blank_alt: tuple[str, float]


class TelemetryRecognizer:
    """Runs AksonOCR-Lite's rec.onnx and returns full CTC telemetry for every crop."""

    def __init__(self, device: str = "cpu", budget: int = 3_000_000, bucket: int = 16,
                 interp: int = cv2.INTER_LINEAR, pad_x: int = 0):
        self.rec = Recognizer(device=device, budget=budget, flip=False, bucket=bucket)
        self.chars = self.rec.chars
        self.interp = interp
        self.pad_x = pad_x

        self.is_num = np.array([bool(c) and all(ch in NUM_STREAM_CHARS for ch in c) for c in self.chars], dtype=bool)
        self.is_digit = np.array([bool(c) and all(ch in ALL_DIGITS for ch in c) for c in self.chars], dtype=bool)
        self.is_dotcomma = np.array([c in DOT_COMMA for c in self.chars], dtype=bool)
        self.num_or_dotcomma_idx = np.where(self.is_digit | self.is_dotcomma)[0]
        self.dotcomma_idx = np.where(self.is_dotcomma)[0]

    def __call__(self, crops: list[np.ndarray]) -> list[LineTelemetry]:
        if not crops:
            return []
        xs = [_prep(c, interp=self.interp, pad_x=self.pad_x) for c in crops]
        groups: dict[int, list[int]] = defaultdict(list)
        for i, x in enumerate(xs):
            groups[int(math.ceil(x.shape[2] / self.rec.bucket) * self.rec.bucket)].append(i)
        out: list[LineTelemetry | None] = [None] * len(xs)
        for W, idx in groups.items():
            step = max(1, self.rec.budget // (H * W))
            for s in range(0, len(idx), step):
                part = idx[s:s + step]
                batch = np.zeros((len(part), 3, H, W), np.float32)
                for t, k in enumerate(part):
                    batch[t, :, :, : xs[k].shape[2]] = xs[k]
                probs = self.rec.sess.run(None, {self.rec.input: batch})[0]
                for t, k in enumerate(part):
                    T = max(1, int(math.ceil(xs[k].shape[2] / W * probs.shape[1])))
                    out[k] = self._analyze(probs[t, :T])
        return out  # type: ignore[return-value]

    def _analyze(self, p: np.ndarray) -> LineTelemetry:
        """Analyze (T, V) CTC probability matrix for one line."""
        T = p.shape[0]
        ids = p.argmax(-1)
        top1 = p[np.arange(T), ids]

        # Extract top-2 probability per frame for margin = p1 - p2
        part2 = np.partition(p, -2, axis=-1)[:, -2]
        margins = top1 - part2

        txt: list[str] = []
        confs: list[float] = []
        emitted_margins: list[float] = []
        num_confs: list[float] = []
        num_margins: list[float] = []
        dc_confs: list[float] = []
        dc_margins: list[float] = []

        worst_prob = 2.0
        worst_tok = ""
        worst_x0 = worst_x1 = 0.0
        worst_alts: list[tuple[str, float]] = []

        max_blank_any = 0.0
        max_blank_num = 0.0
        max_blank_dc = 0.0
        worst_blank_x = 0.0
        worst_blank_alt: tuple[str, float] = ("", 0.0)

        t = 0
        prev = 0
        while t < T:
            c = int(ids[t])
            if c == 0:
                # Blank frame: check runner-up probabilities for SILENT DROPS (especially '.' ',' digits!)
                # Ignore runner-up if it merely repeats the immediately adjacent emitted class
                prev_c = int(ids[t - 1]) if t > 0 else 0
                next_c = int(ids[t + 1]) if t + 1 < T else 0

                # Highest non-blank alternative (excluding adjacent repeat)
                row = p[t]
                # Check dot/comma specifically (cannot be confused with blank repeat unless adjacent is same)
                for dc_i in self.dotcomma_idx:
                    if dc_i != prev_c and dc_i != next_c:
                        v = float(row[dc_i])
                        if v > max_blank_dc:
                            max_blank_dc = v
                        if v > max_blank_num:
                            max_blank_num = v
                            worst_blank_x = (t + 0.5) / max(T, 1)
                            worst_blank_alt = (self.chars[dc_i], round(v, 4))

                # Check all digit + dot/comma alternatives on blank frames
                if len(self.num_or_dotcomma_idx) > 0:
                    sub = row[self.num_or_dotcomma_idx]
                    best_local = int(np.argmax(sub))
                    cand_i = int(self.num_or_dotcomma_idx[best_local])
                    v = float(sub[best_local])
                    if cand_i != prev_c and cand_i != next_c and v > max_blank_num:
                        max_blank_num = v
                        worst_blank_x = (t + 0.5) / max(T, 1)
                        worst_blank_alt = (self.chars[cand_i], round(v, 4))

                # Overall non-blank runner-up
                alt_any = float(part2[t])
                if alt_any > max_blank_any:
                    # Only count if top-2 class isn't adjacent repeat
                    top2_idx = int(np.argpartition(row, -2)[-2])
                    if top2_idx != 0 and top2_idx != prev_c and top2_idx != next_c:
                        max_blank_any = alt_any

                prev = 0
                t += 1
                continue

            if c != prev:
                # Span of consecutive identical class c: [t, t2]
                t2 = t
                while t2 + 1 < T and int(ids[t2 + 1]) == c:
                    t2 += 1
                # Peak frame within this character span (most informative frame for margin & alternatives)
                tb = t + int(np.argmax(top1[t:t2 + 1]))
                q_first = float(top1[t])      # matches Recognizer._decode exactly
                q_peak = float(top1[tb])
                m_peak = float(margins[tb])

                ch = self.chars[c]
                txt.append(ch)
                confs.append(q_first)
                emitted_margins.append(m_peak)

                if self.is_num[c]:
                    num_confs.append(q_peak)
                    num_margins.append(m_peak)
                if self.is_dotcomma[c]:
                    dc_confs.append(q_peak)
                    dc_margins.append(m_peak)

                if q_peak < worst_prob:
                    worst_prob = q_peak
                    worst_tok = ch
                    worst_x0 = t / max(T, 1)
                    worst_x1 = (t2 + 1) / max(T, 1)
                    top3 = np.argsort(-p[tb])[:3]
                    worst_alts = [(self.chars[int(j)] if j != 0 else "<blank>", round(float(p[tb, j]), 4)) for j in top3]

                prev = c
                t = t2 + 1
                continue

            t += 1

        text = "".join(txt)
        if not confs:
            prod_conf = char_conf = min_char = min_marg = 0.0
        else:
            arr = np.asarray(confs, dtype=np.float64)
            prod_conf = float(np.prod(arr))
            char_conf = float(np.exp(np.log(np.clip(arr, 1e-12, 1.0)).mean()))
            min_char = float(arr.min())
            min_marg = float(min(emitted_margins))

        fmt_bad, fmt_reasons = has_numeric_format_anomaly(text)
        return LineTelemetry(
            text=text,
            prod_conf=prod_conf,
            char_conf=char_conf,
            min_char_conf=min_char,
            min_margin=min_marg,
            min_num_conf=float(min(num_confs)) if num_confs else 1.0,
            min_num_margin=float(min(num_margins)) if num_margins else 1.0,
            min_dotcomma_conf=float(min(dc_confs)) if dc_confs else 1.0,
            min_dotcomma_margin=float(min(dc_margins)) if dc_margins else 1.0,
            max_blank_any_alt=max_blank_any,
            max_blank_num_alt=max_blank_num,
            max_blank_dotcomma_alt=max_blank_dc,
            format_anomaly=fmt_bad,
            format_reasons=fmt_reasons,
            worst_token=worst_tok,
            worst_token_x0=round(worst_x0, 4),
            worst_token_x1=round(worst_x1, 4),
            worst_token_alts=worst_alts,
            worst_blank_x=round(worst_blank_x, 4),
            worst_blank_alt=worst_blank_alt,
        )
