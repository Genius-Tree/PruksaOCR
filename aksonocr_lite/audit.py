"""5-Layer Zero-Halu Audit Engine for Verifiable Thai Financial & Document OCR.

Layers:
  1. Per-character CTC probability & margin (p1 - p2) telemetry with exact x-span localization
  2. Blank-frame runner-up detector (catches silently dropped '.', ',', and digits)
  3. Deterministic numeric syntax auditor (comma grouping, multi-dot amounts, mixed Thai/Arabic digits, % split)
  4. Page/table Ink-Loss detector (catches un-boxed ink/cells) + Accounting Table Arithmetic Cross-Check
     (column vertical sums, subtotal + 7% VAT = grand total, qty * unit_price = amount)
  5. Optional Dual-Engine Cross-Verifier (iapp/OpenThai2.2-OCR-Text, Apache-2.0) — flags numeric
     disagreements with both candidates and NEVER silently hallucinates or overwrites grounded digits.
"""
from __future__ import annotations

import html as html_mod
import os
import re
import statistics
import sys
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

import cv2
import numpy as np

from .schema import AuditSpan, LineAudit

ARABIC_DIGITS = set("0123456789")
THAI_DIGITS = set("๐๑๒๓๔๕๖๗๘๙")
ALL_DIGITS = ARABIC_DIGITS | THAI_DIGITS
DOT_COMMA = set(".,")
NUM_STREAM_CHARS = ALL_DIGITS | set(".,-%/฿")
_THAI_TO_ARABIC = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")

_DIGIT_SPAN_RE = re.compile(r"[0-9๐-๙][0-9๐-๙.,]*[0-9๐-๙]|[0-9๐-๙]")
_DOUBLE_DOT_COMMA_RE = re.compile(r"[.,]{2,}")
_DATE_OR_SECTION_RE = re.compile(
    r"^(?:\d{1,2}\.\d{1,2}\.(?:\d{2}|\d{4})|\d{1,2}(?:\.\d{1,2}){2,4})$"
)
_THAI_DATE_OR_SECTION_RE = re.compile(
    r"^(?:[๐-๙]{1,2}\.[๐-๙]{1,2}\.(?:[๐-๙]{2}|[๐-๙]{4})|[๐-๙]{1,2}(?:\.[๐-๙]{1,2}){2,4})$"
)
# Numeric token parser for accounting arithmetic (handles (1,250.00), -1,250.00, ฿1,250.00)
_ACCOUNTING_NUM_RE = re.compile(
    r"^\s*(?:฿|\$)?\s*(\()?\s*([+-])?\s*([0-9]{1,3}(?:,[0-9]{3})*(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?)\s*(\))?\s*(?:บาท|baht)?\s*$",
    re.I,
)

_TOTAL_KEYWORDS = (
    "รวมทั้งสิ้น", "ยอดรวม", "รวมสุทธิ", "รวมเงิน", "รวมทั้งหมด", "รวมเป็นเงิน",
    "สุทธิ", "รวม", "grand total", "net total", "subtotal", "sub-total", "total",
)
_SUBTOTAL_KEYWORDS = ("รวมย่อย", "รวมเป็นเงิน", "ราคาก่อนภาษี", "มูลค่าสินค้า", "subtotal", "sub-total")
_GRAND_TOTAL_KEYWORDS = ("รวมทั้งสิ้น", "รวมทั้งหมด", "รวมสุทธิ", "ยอดรวมทั้งหมด", "grand total", "net total")
# VAT itself: "vat" as a word of its own (not "private", nor the note "(VAT included)"), 7% as a rate (not the end
# of "68.7%")
_VAT_WORD_RE = re.compile(r"ภาษีมูลค่าเพิ่ม|(?<![a-z(])vat(?![a-z]|\s*incl)")
_VAT_RATE_RE = re.compile(r"(?<![0-9๐-๙.,])[7๗]\s?%")
# Sums that name no total word: the amount before VAT, the amount after a deduction
_SUM_BY_POSITION_RE = re.compile(
    r"(?:ก่อน|before|excl\w*\.?)\s*(?:ภาษีมูลค่าเพิ่ม|vat)|(?:ราคา|มูลค่า|ยอด|เงิน)ก่อนภาษี|หลังหักส่วนลด|after discount"
)
# Printed without a minus sign, yet taken off the sum
_DEDUCTION_KEYWORDS = ("ส่วนลด", "discount", "หัก ณ ที่จ่าย", "เงินมัดจำ", "withholding", "deposit")
# "รวม 5 รายการ (รวม 26 หน่วย)": says how many items the amount covers, whether or not they are printed above it
_COUNTED_TOTAL_RE = re.compile(r"รวม\s*([0-9]+)\s*รายการ")
_ORDINAL_HEAD_RE = re.compile(r"^(?:ลำดับ(?:ที่)?|ที่|ข้อ(?:ที่)?|no\.?|item(?: no\.?)?|#)$")
_UNIT_HEAD_RE = re.compile(r"^(?:หน่วย(?:นับ)?|unit)$")
_QTY_KEYWORDS = ("จำนวน", "qty", "quantity", "หน่วย")
_PRICE_KEYWORDS = ("ราคาต่อหน่วย", "หน่วยละ", "unit price", "price")
_AMT_KEYWORDS = ("จำนวนเงิน", "เป็นเงิน", "รวมเงิน", "มูลค่า", "amount", "total")
_NON_ADDITIVE_COL_KEYWORDS = ("ร้อยละ", "%", "เฉลี่ย", "อัตรา", "สัดส่วน", "rate", "ratio", "avg", "average", "mean", "percent")
_PCT_COL_KEYWORDS = ("ร้อยละ", "%", "percent")
_NON_ADDITIVE_ROW_KEYWORDS = ("เฉลี่ย", "average", "mean", "avg")
_CARRY_KEYWORDS = ("ยอดยกมา", "ยอดยกไป", "(ต่อ)", "ต่อจากหน้า", "brought forward", "carried forward")
# Footnote markers printed against a figure ('-950.00*', '† 1,200', '350¹'): the cell is still that number.
_FOOTNOTE_MARK_RE = re.compile(r"^[*†‡⁰¹²³⁴-⁹]+\s*|\s*[*†‡⁰¹²³⁴-⁹]+$")
# A tax letter printed right after a price ("27.00V", "42.50N"; H is an N misread): the cell is still that number.
# No other letters: "5.50A", "2.35B" and "900.00M" are not prices.
AFTER_PRICE = r"(?<=\.[0-9]{2})[VNH]"
_TAX_LETTER_RE = re.compile(AFTER_PRICE + "$")
_DASH_CHARS = frozenset({"-", "–", "—"})


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "").replace("\u0e4d\u0e32", "\u0e33")
    return re.sub(r"\s+", " ", s).strip()


def strict_num_stream(s: str) -> str:
    """Digits (Arabic + Thai) plus '.' and ',' only — core accounting comparison key."""
    return "".join(ch for ch in _norm(s) if ch in ALL_DIGITS or ch in DOT_COMMA)


def has_digits(s: str) -> bool:
    return any(ch in ALL_DIGITS for ch in s)


def line_has_mixed_thai_arabic(s: str) -> bool:
    """True when a line contains both Arabic (0-9) and Thai (๐-๙) digits anywhere across tokens."""
    has_ar = any(ch in ARABIC_DIGITS for ch in s)
    if not has_ar:
        return False
    return any(ch in THAI_DIGITS for ch in s)


# ------------------------------------------------------------------ Geometry helper
def project_x_span_to_quad(poly: list[list[float]] | np.ndarray, u0: float, u1: float,
                           flipped_180: bool = False) -> list[float]:
    """Map a normalized horizontal span [u0, u1] inside a line crop back to page pixel bbox [x0, y0, x1, y1]."""
    pts = np.asarray(poly, dtype=np.float32).reshape(4, 2)
    u0 = float(np.clip(u0, 0.0, 1.0))
    u1 = float(np.clip(u1, u0, 1.0))
    if flipped_180:
        u0, u1 = 1.0 - u1, 1.0 - u0
    # Guard against degenerate zero-width span
    if u1 - u0 < 0.01:
        mid = 0.5 * (u0 + u1)
        u0, u1 = max(0.0, mid - 0.01), min(1.0, mid + 0.01)
    tl, tr, br, bl = pts[0], pts[1], pts[2], pts[3]
    corners = np.stack([
        tl + u0 * (tr - tl),
        tl + u1 * (tr - tl),
        bl + u1 * (br - bl),
        bl + u0 * (br - bl),
    ])
    return [
        round(float(corners[:, 0].min()), 1),
        round(float(corners[:, 1].min()), 1),
        round(float(corners[:, 0].max()), 1),
        round(float(corners[:, 1].max()), 1),
    ]


_THAI_ID_FMT_RE = re.compile(
    r"(?<![0-9๐-๙])([0-9๐-๙])[ -]([0-9๐-๙]{4})[ -]([0-9๐-๙]{5})[ -]([0-9๐-๙]{2})[ -]([0-9๐-๙])(?![0-9๐-๙])"
)
_THAI_ID_LABELED_RE = re.compile(
    r"(?:ประจำตัวประชาชน|ผู้เสียภาษี|tax\s*id|identification\s*number)[^0-9๐-๙]{0,14}([0-9๐-๙]{13})(?![0-9๐-๙])",
    re.IGNORECASE,
)
_THAI_TO_ARABIC = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")


def validate_thai_13digit_id(digits: str) -> bool:
    """Official Thai 13-digit National ID / Tax ID Mod-11 check digit validator."""
    d = digits.translate(_THAI_TO_ARABIC)
    if len(d) != 13 or not d.isdigit():
        return False
    total = sum(int(d[i]) * (13 - i) for i in range(12))
    check = (11 - (total % 11)) % 10
    return check == int(d[12])


# ------------------------------------------------------------------ Layer 3: Deterministic numeric syntax
def check_numeric_syntax(text: str) -> list[tuple[str, str, str]]:
    """Return list of (code, severity, token) for deterministic numeric/punctuation syntax anomalies."""
    findings: list[tuple[str, str, str]] = []
    t = _norm(text)
    if not has_digits(t):
        return findings

    # Official Mod-11 checksum check on formatted 1-4-5-2-1 Thai National ID / Tax ID
    for m in _THAI_ID_FMT_RE.finditer(t):
        raw_tok = m.group(0)
        d13 = "".join(m.groups())
        if not validate_thai_13digit_id(d13):
            findings.append(("invalid_thai_id_checksum", "high", raw_tok))
    for m in _THAI_ID_LABELED_RE.finditer(t):
        d13 = m.group(1)
        if not validate_thai_13digit_id(d13):
            findings.append(("invalid_thai_id_checksum", "high", d13))

    for tok in _DIGIT_SPAN_RE.findall(t):
        has_ar = any(c in ARABIC_DIGITS for c in tok)
        has_th = any(c in THAI_DIGITS for c in tok)
        if has_ar and has_th:
            findings.append(("mixed_thai_arabic_digits", "high", tok))
        if _DOUBLE_DOT_COMMA_RE.search(tok):
            findings.append(("double_punct", "high", tok))
            continue
        if "," in tok:
            if "." in tok:
                parts = tok.split(".")
                if len(parts) > 2:
                    findings.append(("mixed_multi_dot_comma", "high", tok))
                    continue
                int_part, frac_part = parts
                if "," in frac_part:
                    findings.append(("comma_in_decimal", "high", tok))
                    continue
            else:
                int_part = tok
            groups = int_part.split(",")
            if len(groups[0]) == 0 or len(groups[0]) > 3:
                findings.append(("bad_leading_comma_group", "high", tok))
            elif any(len(g) != 3 for g in groups[1:]):
                findings.append(("bad_comma_group", "high", tok))
        elif tok.count(".") >= 2 and not (_DATE_OR_SECTION_RE.match(tok) or _THAI_DATE_OR_SECTION_RE.match(tok)):
            findings.append(("multi_dot_amount", "high", tok))
        elif tok.count(".") == 1:
            int_part, frac_part = tok.split(".")
            if len(int_part) <= 3 and len(frac_part) == 3 and int_part not in ("0", "๐"):
                findings.append(("possible_comma_as_dot", "medium", tok))
    return findings


# ------------------------------------------------------------------ Layer 1 & 2: CTC Analyzer
def _same_figures(a: str, b: str) -> bool:
    """Both strings carry the same figures (digit runs with their '.' and ','), in the same order."""
    return _DIGIT_SPAN_RE.findall(a) == _DIGIT_SPAN_RE.findall(b)


def _carry_figures(edited: str, target: str) -> str | None:
    """Rewrite `target` with the figures of `edited`, one for one. None unless both have as many figures and
    the result is free of numeric syntax anomalies."""
    src = _DIGIT_SPAN_RE.findall(edited)
    spans = list(_DIGIT_SPAN_RE.finditer(target))
    if len(src) != len(spans):
        return None
    out, pos = [], 0
    for m, fig in zip(spans, src):
        out.append(target[pos:m.start()])
        out.append(fig)
        pos = m.end()
    out.append(target[pos:])
    res = "".join(out)
    return None if check_numeric_syntax(res) else res


class CTCAnalyzer:
    """Fast per-line CTC posterior analyzer producing LineAudit with localized suspicious spans."""

    def __init__(
        self,
        chars: list[str],
        risk_threshold: float = 0.25,
        num_margin_flag: float = 0.65,
        dotcomma_margin_flag: float = 0.75,
        blank_dc_flag: float = 0.04,
        blank_num_flag: float = 0.10,
    ):
        self.chars = chars
        self.risk_threshold = risk_threshold
        self.num_margin_flag = num_margin_flag
        self.dotcomma_margin_flag = dotcomma_margin_flag
        self.blank_dc_flag = blank_dc_flag
        self.blank_num_flag = blank_num_flag

        self.is_num = np.array([bool(c) and all(ch in NUM_STREAM_CHARS for ch in c) for c in chars], dtype=bool)
        self.is_digit = np.array([bool(c) and all(ch in ALL_DIGITS for ch in c) for c in chars], dtype=bool)
        self.is_dotcomma = np.array([c in DOT_COMMA for c in chars], dtype=bool)
        self.num_or_dc_idx = np.where(self.is_digit | self.is_dotcomma)[0]
        self.dc_idx = np.where(self.is_dotcomma)[0]
        self.dot_idx = chars.index(".") if "." in chars else -1
        self.comma_idx = chars.index(",") if "," in chars else -1
        self.dash_idx = np.where([c in _DASH_CHARS for c in chars])[0]
        self.non_dash_mask = np.ones(len(chars), dtype=bool)
        if len(self.dash_idx) > 0:
            self.non_dash_mask[self.dash_idx] = False

    def _propose_safe_fix(self, p: np.ndarray, text: str, syntax_findings: list[tuple[str, str, str]]) -> str | None:
        """Propose an advisory 1-click numeric fix ONLY when syntax is invalid AND CTC posteriors confirm the fix.
        Never mutates `text` directly — strictly populated into `suggested_fix`."""
        if not syntax_findings or self.dot_idx < 0 or self.comma_idx < 0:
            return None
        T = p.shape[0]
        ids = p.argmax(-1)
        top1 = p[np.arange(T), ids]

        # Build emitted cluster sequence aligned with peak frame index
        seq: list[tuple[str, int, int]] = []  # (cluster, peak_t, span_start_t)
        blank_dots: list[tuple[int, float]] = []  # (insert_before_seq_idx, p_dot)
        t = 0
        prev = 0
        while t < T:
            c = int(ids[t])
            if c == 0:
                v_dot = float(p[t, self.dot_idx])
                if v_dot >= 0.02:
                    blank_dots.append((len(seq), v_dot))
                prev = 0
                t += 1
                continue
            if c != prev:
                t2 = t
                while t2 + 1 < T and int(ids[t2 + 1]) == c:
                    t2 += 1
                tb = t + int(np.argmax(top1[t:t2 + 1]))
                seq.append((self.chars[c], tb, t))
                prev = c
                t = t2 + 1
                continue
            t += 1

        greedy = "".join(s[0] for s in seq)
        if greedy != text and not _same_figures(greedy, text):
            return None  # the emitted text is not this path with other letters: no lattice-indexed edit

        def _emit(cand: str) -> str | None:
            """`cand` edits the greedy path; the same edit on the emitted text (which the language model may
            have re-read: other letters, the same figures)."""
            return cand if greedy == text else _carry_figures(cand, text)

        # Candidate 1: swap '.' <-> ',' at CTC-supported positions (handles 687.105.61, 47,400.453.83, 92,42, 78.238)
        swappable: list[tuple[int, str, float]] = []
        for idx, (ch, tb, _) in enumerate(seq):
            if ch == "." and float(p[tb, self.comma_idx]) >= 0.015:
                swappable.append((idx, ",", float(p[tb, self.comma_idx])))
            elif ch == "," and float(p[tb, self.dot_idx]) >= 0.015:
                swappable.append((idx, ".", float(p[tb, self.dot_idx])))

        best_cand: tuple[float, str] | None = None
        # Try single '.' <-> ',' flip first
        for idx, repl, alt_p in swappable:
            cand = "".join(repl if i == idx else s[0] for i, s in enumerate(seq))
            if not check_numeric_syntax(cand):
                if best_cand is None or alt_p > best_cand[0]:
                    best_cand = (alt_p, cand)
        # Try 2-position flip (e.g. 43.122.994.44 -> 43,122,994.44)
        if best_cand is None and 2 <= len(swappable) <= 6:
            for a_i in range(len(swappable)):
                for b_i in range(a_i + 1, len(swappable)):
                    i1, r1, p1 = swappable[a_i]
                    i2, r2, p2 = swappable[b_i]
                    cand = "".join(r1 if i == i1 else (r2 if i == i2 else s[0]) for i, s in enumerate(seq))
                    if not check_numeric_syntax(cand):
                        sc = p1 * p2
                        if best_cand is None or sc > best_cand[0]:
                            best_cand = (sc, cand)
        if best_cand is not None:
            return _emit(best_cand[1])

        # Candidate 2: insert dropped '.' from blank-frame runner-up (e.g. 571,98256 -> 571,982.56)
        if any(code == "bad_comma_group" for code, _, _ in syntax_findings):
            for ins_pos, v_dot in sorted(blank_dots, key=lambda x: -x[1]):
                cand = "".join(s[0] for s in seq[:ins_pos]) + "." + "".join(s[0] for s in seq[ins_pos:])
                if not check_numeric_syntax(cand):
                    return _emit(cand)
        return None

    def _dotcomma_margin_given_syntax(self, row: np.ndarray, c: int, text: str, off: int) -> float | None:
        """Margin of an emitted '.' / ',' once number syntax has ruled out its runner-up.

        On low-DPI scans the two marks are a few pixels apart, so '.' at p=0.7 against ',' at p=0.3 is common.
        In '160,861.42' that doubt is not real: '160,861,42' is not a number. When the emitted figure is
        well-formed and swapping in the runner-up would break it, the runner-up is impossible, and what is left
        is the recognizer's posterior without it. Returns None when syntax does not settle the question
        ('1,234' against '1.234' are both numbers), so the caller keeps the raw margin.
        """
        if self.dot_idx < 0 or self.comma_idx < 0:
            return None
        alt = self.comma_idx if c == self.dot_idx else self.dot_idx
        order = np.argsort(-row)[:3]
        if len(order) < 2 or int(order[0]) != c or int(order[1]) != alt:
            return None
        tok_m = next((m for m in _DIGIT_SPAN_RE.finditer(text) if m.start() <= off < m.end()), None)
        if tok_m is None:
            return None  # trailing or free-standing mark: no figure around it to reason about
        tok = tok_m.group(0)
        k = off - tok_m.start()
        swapped = tok[:k] + self.chars[alt] + tok[k + 1:]
        if check_numeric_syntax(tok) or not any(sev == "high" for _, sev, _ in check_numeric_syntax(swapped)):
            return None
        third = float(row[order[2]]) if len(order) > 2 else 0.0
        return (float(row[c]) - third) / max(1.0 - float(row[alt]), 1e-6)

    def analyze(self, p: np.ndarray, text: str) -> dict:
        """Analyze (T, V) CTC probability array -> raw audit dict (page projection happens in pipeline)."""
        T = p.shape[0]
        if not text:
            return {
                "risk_score": 1.0,
                "needs_review": True,
                "has_numeric": False,
                "min_char_conf": 0.0,
                "min_margin": 0.0,
                "min_num_conf": 0.0,
                "min_num_margin": 0.0,
                "min_dotcomma_margin": 0.0,
                "max_blank_num_alt": 0.0,
                "max_blank_dotcomma_alt": 0.0,
                "reasons": ["empty_recognition"],
                "raw_spans": [{
                    "kind": "empty_recognition",
                    "severity": "high",
                    "u0": 0.0,
                    "u1": 1.0,
                    "text": "",
                    "message": "detected text box produced empty recognition — possible dropped number/text",
                    "candidates": [],
                }],
            }
        ids = p.argmax(-1)
        top1 = p[np.arange(T), ids]
        part2 = np.partition(p, -2, axis=-1)[:, -2] if p.shape[1] >= 2 else np.zeros(T, np.float32)
        margins = top1 - part2

        confs: list[float] = []
        emitted_margins: list[float] = []
        num_confs: list[float] = []
        num_margins: list[float] = []
        dc_margins: list[float] = []

        max_blank_any = 0.0
        max_blank_num = 0.0
        max_blank_dc = 0.0
        raw_spans: list[dict] = []

        # Character offset of every emitted cluster in the greedy path, for the '.' / ',' syntax check. The
        # language model may have re-read letters of `text`, never its figures, so the check runs on the greedy
        # path whenever both carry the same figures.
        offs: list[int] = []
        greedy: list[str] = []
        cur_off = 0
        prev_id = 0
        for cid in ids:
            cid = int(cid)
            if cid != 0 and cid != prev_id:
                ch_g = self.chars[cid]
                offs.append(cur_off)
                cur_off += len(ch_g)
                greedy.append(ch_g)
            prev_id = cid
        greedy_text = "".join(greedy)
        aligned = greedy_text == text or _same_figures(greedy_text, text)
        n_emitted = 0

        t = 0
        prev = 0
        while t < T:
            c = int(ids[t])
            if c == 0:
                prev_c = int(ids[t - 1]) if t > 0 else 0
                next_c = int(ids[t + 1]) if t + 1 < T else 0
                row = p[t]

                best_dc_v, best_dc_i = 0.0, -1
                for dc_i in self.dc_idx:
                    if dc_i != prev_c and dc_i != next_c:
                        v = float(row[dc_i])
                        if v > best_dc_v:
                            best_dc_v, best_dc_i = v, int(dc_i)
                if best_dc_v > max_blank_dc:
                    max_blank_dc = best_dc_v
                if best_dc_v >= self.blank_dc_flag and best_dc_i >= 0:
                    raw_spans.append({
                        "kind": "blank_dotcomma_drop",
                        "severity": "high" if best_dc_v >= 0.12 else "medium",
                        "u0": t / max(T, 1),
                        "u1": (t + 1) / max(T, 1),
                        "text": "",
                        "message": f"possible dropped '{self.chars[best_dc_i]}' (blank p={float(row[0]):.2f}, alt p={best_dc_v:.2f})",
                        "candidates": [["<blank>", round(float(row[0]), 4)], [self.chars[best_dc_i], round(best_dc_v, 4)]],
                    })

                if len(self.num_or_dc_idx) > 0:
                    sub = row[self.num_or_dc_idx]
                    bl = int(np.argmax(sub))
                    cand_i = int(self.num_or_dc_idx[bl])
                    v = float(sub[bl])
                    if cand_i != prev_c and cand_i != next_c:
                        if v > max_blank_num:
                            max_blank_num = v
                        if not self.is_dotcomma[cand_i] and v >= self.blank_num_flag:
                            raw_spans.append({
                                "kind": "blank_num_drop",
                                "severity": "high" if v >= 0.25 else "medium",
                                "u0": t / max(T, 1),
                                "u1": (t + 1) / max(T, 1),
                                "text": "",
                                "message": f"possible dropped digit '{self.chars[cand_i]}' (alt p={v:.2f})",
                                "candidates": [["<blank>", round(float(row[0]), 4)], [self.chars[cand_i], round(v, 4)]],
                            })

                alt_any = float(part2[t])
                if alt_any > max_blank_any:
                    top2_i = int(np.argpartition(row, -2)[-2])
                    if top2_i != 0 and top2_i != prev_c and top2_i != next_c:
                        max_blank_any = alt_any

                prev = 0
                t += 1
                continue

            if c != prev:
                t2 = t
                while t2 + 1 < T and int(ids[t2 + 1]) == c:
                    t2 += 1
                tb = t + int(np.argmax(top1[t:t2 + 1]))
                q_first = float(top1[t])
                q_peak = float(top1[tb])
                m_peak = float(margins[tb])
                ch = self.chars[c]

                # Treat hyphen '-' / en-dash '–' / em-dash '—' as equivalent when computing margin so
                # '-' vs '–' ambiguity does not trigger high-risk numeric alerts (while '-' vs '<blank>'/'1' still flags).
                if ch in _DASH_CHARS and len(self.dash_idx) > 1:
                    dash_p = float(p[tb, self.dash_idx].sum())
                    other_p = float(p[tb, self.non_dash_mask].max()) if np.any(self.non_dash_mask) else 0.0
                    m_peak = max(m_peak, dash_p - other_p)

                # A '.' / ',' whose only rival would make the figure malformed is not in doubt
                dc_settle_thresh = max(self.dotcomma_margin_flag, 1.0 - self.risk_threshold)
                if aligned and self.is_dotcomma[c] and m_peak <= dc_settle_thresh:
                    settled = self._dotcomma_margin_given_syntax(p[tb], c, greedy_text, offs[n_emitted])
                    if settled is not None and settled > m_peak:
                        alt_i = self.comma_idx if c == self.dot_idx else self.dot_idx
                        q_first = min(1.0, q_first / max(1.0 - float(p[t, alt_i]), 1e-6))
                        m_peak = settled
                n_emitted += 1

                confs.append(q_first)
                emitted_margins.append(m_peak)

                if self.is_num[c]:
                    num_confs.append(q_peak)
                    num_margins.append(m_peak)
                if self.is_dotcomma[c]:
                    dc_margins.append(m_peak)

                # Localize uncertain numeric / dot-comma tokens directly
                is_dc = bool(self.is_dotcomma[c])
                is_nm = bool(self.is_num[c])
                if (is_dc and m_peak < self.dotcomma_margin_flag) or (is_nm and m_peak < self.num_margin_flag):
                    top3 = np.argsort(-p[tb])[:3]
                    cands = [[self.chars[int(j)] if j != 0 else "<blank>", round(float(p[tb, j]), 4)] for j in top3]
                    sev = "high" if m_peak < 0.35 else "medium"
                    alt_str = f" vs '{cands[1][0]}' ({cands[1][1]:.2f})" if len(cands) > 1 else ""
                    raw_spans.append({
                        "kind": "low_dotcomma_margin" if is_dc else "low_num_margin",
                        "severity": sev,
                        "u0": t / max(T, 1),
                        "u1": (t2 + 1) / max(T, 1),
                        "text": ch,
                        "message": f"uncertain '{ch}' (p={q_peak:.2f}{alt_str}, margin={m_peak:.2f})",
                        "candidates": cands,
                    })
                elif (not is_nm) and q_peak < 0.65:
                    top3 = np.argsort(-p[tb])[:3]
                    cands = [[self.chars[int(j)] if j != 0 else "<blank>", round(float(p[tb, j]), 4)] for j in top3]
                    raw_spans.append({
                        "kind": "low_char_conf",
                        "severity": "medium" if q_peak < 0.45 else "low",
                        "u0": t / max(T, 1),
                        "u1": (t2 + 1) / max(T, 1),
                        "text": ch,
                        "message": f"low confidence '{ch}' (p={q_peak:.2f})",
                        "candidates": cands,
                    })

                prev = c
                t = t2 + 1
                continue

            t += 1

        min_char = float(min(confs)) if confs else 0.0
        min_marg = float(min(emitted_margins)) if emitted_margins else 0.0
        min_num_c = float(min(num_confs)) if num_confs else 1.0
        min_num_m = float(min(num_margins)) if num_margins else 1.0
        min_dc_m = float(min(dc_margins)) if dc_margins else 1.0

        syntax_findings = check_numeric_syntax(text)
        has_num = has_digits(text)
        has_high_fmt = any(sev == "high" for _, sev, _ in syntax_findings)
        has_med_fmt = any(sev == "medium" for _, sev, _ in syntax_findings)

        # Calibrated Phase 0 verified composite risk score
        # Numeric lines use strict margins + blank dot/comma drop detection;
        # prose-only lines dampen blank-transition noise so clean Thai paragraphs don't false-alarm.
        if has_num:
            risk = max(
                1.0 - min_num_m,
                1.0 - min_dc_m,
                max_blank_num,
                1.5 * max_blank_dc,
                0.5 * (1.0 - min_char),
                0.85 if has_high_fmt else (0.70 if has_med_fmt else 0.0),
            )
            needs_rev = bool(risk >= self.risk_threshold or has_high_fmt)
        else:
            risk = max(
                0.75 * (1.0 - min_marg),
                1.0 - min_char,
                0.45 * max_blank_any,
            )
            prose_thresh = max(self.risk_threshold, 0.38)
            needs_rev = bool(risk >= prose_thresh)

        reasons: list[str] = []
        if has_num and min_dc_m < self.dotcomma_margin_flag:
            reasons.append(f"low_dotcomma_margin:{min_dc_m:.2f}")
        if has_num and min_num_m < self.num_margin_flag:
            reasons.append(f"low_num_margin:{min_num_m:.2f}")
        if has_num and max_blank_dc >= self.blank_dc_flag:
            reasons.append(f"blank_dotcomma_drop:{max_blank_dc:.2f}")
        if has_num and max_blank_num >= self.blank_num_flag:
            reasons.append(f"blank_num_drop:{max_blank_num:.2f}")
        suggested_fix = self._propose_safe_fix(p, text, syntax_findings) if syntax_findings else None
        for code, sev, tok in syntax_findings:
            reasons.append(f"{code}:{tok}")
            raw_spans.append({
                "kind": "format_anomaly",
                "severity": sev,
                "u0": 0.0,
                "u1": 1.0,
                "text": tok,
                "message": f"numeric syntax anomaly ({code}): '{tok}'" + (f" -> suggest '{suggested_fix}'" if suggested_fix else ""),
                "candidates": [[tok, round(min_num_c, 4)], [suggested_fix, 0.0]] if suggested_fix else [],
                "suggested_fix": suggested_fix,
            })
        if has_num and needs_rev and not reasons:
            if min_char < 0.70:
                reasons.append(f"low_text_conf:{min_char:.2f}")
            else:
                reasons.append(f"low_margin:{min(min_num_m, min_dc_m):.2f}")
        if not has_num and needs_rev:
            if min_char < 0.70:
                reasons.append(f"low_text_conf:{min_char:.2f}")
            elif min_marg < 0.65:
                reasons.append(f"low_text_margin:{min_marg:.2f}")
            else:
                reasons.append(f"blank_text_alt:{max_blank_any:.2f}")

        return {
            "risk_score": round(float(risk), 4),
            "needs_review": needs_rev,
            "has_numeric": has_num,
            "min_char_conf": round(min_char, 4),
            "min_margin": round(min_marg, 4),
            "min_num_conf": round(min_num_c, 4),
            "min_num_margin": round(min_num_m, 4),
            "min_dotcomma_margin": round(min_dc_m, 4),
            "max_blank_num_alt": round(max_blank_num, 4),
            "max_blank_dotcomma_alt": round(max_blank_dc, 4),
            "reasons": reasons,
            "suggested_fix": suggested_fix,
            "raw_spans": raw_spans,
        }


def materialize_line_audit(
    raw: dict,
    poly: list[list[float]] | np.ndarray,
    line_id: int,
    flipped_180: bool = False,
    risk_threshold: float = 0.25,
) -> LineAudit:
    """Convert raw CTC analyzer dict into LineAudit with page-pixel projected AuditSpans."""
    spans: list[AuditSpan] = []
    for sp in raw.get("raw_spans", []):
        bbox = project_x_span_to_quad(poly, sp["u0"], sp["u1"], flipped_180=flipped_180)
        spans.append(AuditSpan(
            kind=sp["kind"],
            severity=sp["severity"],
            bbox=bbox,
            text=sp.get("text", ""),
            message=sp.get("message", ""),
            candidates=sp.get("candidates", []),
            suggested_fix=sp.get("suggested_fix"),
            line_id=line_id,
        ))
    lm = raw.get("lm_rescored")
    if lm:
        # Not an error by itself: a record that this line's text is the language model's choice among the
        # recognizer's candidates, with the recognizer's own first reading as the alternative.
        spans.append(AuditSpan(
            kind="lm_rescored",
            severity="low",
            bbox=project_x_span_to_quad(poly, 0.0, 1.0, flipped_180=flipped_180),
            text=lm["to"],
            message=f"language model re-read '{lm['from']}' as '{lm['to']}'",
            candidates=[[lm["from"], float(lm.get("conf", 0.0))]],
            line_id=line_id,
        ))
    tax = raw.get("tax_letter")
    if tax:
        spans.append(AuditSpan(
            kind="tax_letter",
            severity="low" if tax["sure"] else "medium",
            bbox=project_x_span_to_quad(poly, 0.0, 1.0, flipped_180=flipped_180),
            text=tax["to"],
            message=(f"the character after the price is a tax letter: read '{tax['from']}' as '{tax['to']}'"
                     + ("" if tax["sure"] else ", but not for certain")),
            candidates=[[tax["from"], float(tax.get("conf", 0.0))]],
            line_id=line_id,
        ))
    again = raw.get("read_again")
    if again:
        spans.append(AuditSpan(
            kind="read_again",
            severity="low",
            bbox=project_x_span_to_quad(poly, 0.0, 1.0, flipped_180=flipped_180),
            text=again["to"],
            message=f"read again from a wider cut: '{again['from']}' became '{again['to']}'",
            candidates=[[again["from"], float(again.get("conf", 0.0))]],
            line_id=line_id,
        ))
    sec = raw.get("second_reader")
    if sec:
        spans.append(AuditSpan(
            kind="second_reader",
            severity="medium" if sec.get("numbers_differ") else "low",
            bbox=project_x_span_to_quad(poly, 0.0, 1.0, flipped_180=flipped_180),
            text=sec["to"],
            message=(f"this line is put together from two readings: '{sec['from']}' and, by the second recognizer, '{sec['second']}'" if sec.get("second")
                     else f"second recognizer's reading of this line was kept: read '{sec['from']}' as '{sec['to']}'"),
            candidates=[[sec["from"], float(sec.get("conf", 0.0))]] + ([[sec["second"], float(sec.get("second_conf", 0.0))]] if sec.get("second") else []),
            line_id=line_id,
        ))
    other = raw.get("second_reader_differs")
    if other:
        spans.append(AuditSpan(
            kind="second_reader_differs",
            severity="medium",
            bbox=project_x_span_to_quad(poly, 0.0, 1.0, flipped_180=flipped_180),
            text=raw.get("text", ""),
            message=f"the second recognizer reads another number here: '{other['text']}'",
            candidates=[[other["text"], float(other.get("conf", 0.0))]],
            line_id=line_id,
        ))
    needs_rev = bool(raw["needs_review"] or (raw["has_numeric"] and raw["risk_score"] >= risk_threshold) or ((not raw["has_numeric"]) and raw["risk_score"] >= max(risk_threshold, 0.38)))
    return LineAudit(
        risk_score=raw["risk_score"],
        needs_review=needs_rev,
        has_numeric=raw["has_numeric"],
        min_char_conf=raw["min_char_conf"],
        min_margin=raw["min_margin"],
        min_num_conf=raw["min_num_conf"],
        min_num_margin=raw["min_num_margin"],
        min_dotcomma_margin=raw["min_dotcomma_margin"],
        max_blank_num_alt=raw["max_blank_num_alt"],
        max_blank_dotcomma_alt=raw["max_blank_dotcomma_alt"],
        reasons=list(raw.get("reasons", [])),
        suggested_fix=raw.get("suggested_fix"),
        spans=spans,
    )


# ------------------------------------------------------------------ Layer 4A: Ink-Loss Detector
_INK_AUDIT_LABELS = {"text", "table", "paragraph_title", "doc_title", "abstract", "footnote"}


def detect_ink_loss(
    img_bgr: np.ndarray,
    blocks: list[dict],
    lines: list[dict],
    min_area: int = 36,
    min_h: int = 7,
    min_w: int = 6,
    work_max_side: int = 2000,
) -> list[AuditSpan]:
    """Detect substantial dark-ink clusters inside text/table blocks that no OCR line box covered.

    Removes long horizontal/vertical table gridlines first so borders are never flagged.
    Normalizes ultra-high-DPI pages (>= 300-600 DPI) to <= `work_max_side` so blur/grid/area
    thresholds are resolution-invariant and fast on CPU, then maps bboxes back to page pixels.
    """
    if img_bgr is None or img_bgr.size == 0 or not blocks:
        return []
    H0, W0 = img_bgr.shape[:2]
    scale = min(1.0, float(work_max_side) / max(H0, W0, 1))
    if scale < 0.999:
        W, H = max(1, int(round(W0 * scale))), max(1, int(round(H0 * scale)))
        work = cv2.resize(img_bgr, (W, H), interpolation=cv2.INTER_AREA)
    else:
        W, H = W0, H0
        work = img_bgr
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work

    # Local contrast dark ink mask: robust to shaded/uneven scans
    bg = cv2.blur(gray, (31, 31))
    ink = ((bg.astype(np.int16) - gray.astype(np.int16) > 32) & (gray < 190)).astype(np.uint8) * 255

    # Remove long horizontal and vertical lines (table borders / underlines)
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, W // 40), 1))
    vert_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, H // 40)))
    h_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, horiz_k)
    v_lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, vert_k)
    grid_mask = cv2.dilate(cv2.bitwise_or(h_lines, v_lines), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    ink = cv2.bitwise_and(ink, cv2.bitwise_not(grid_mask))

    # Mask out all covered OCR line boxes (slightly padded)
    covered = np.zeros((H, W), dtype=np.uint8)
    line_heights = []
    for l in lines:
        x0, y0, x1, y1 = [int(round(v * scale)) for v in l["bbox"]]
        line_heights.append(max(1, y1 - y0))
        cv2.rectangle(covered, (max(0, x0 - 4), max(0, y0 - 4)), (min(W - 1, x1 + 4), min(H - 1, y1 + 4)), 255, -1)
    uncovered = cv2.bitwise_and(ink, cv2.bitwise_not(covered))

    med_lh = statistics.median(line_heights) if line_heights else 24.0
    max_h = max(60.0, 3.5 * med_lh)
    issues: list[AuditSpan] = []

    inv = 1.0 / scale
    dil_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    for bid, b in enumerate(blocks):
        if b.get("label") not in _INK_AUDIT_LABELS:
            continue
        bx0, by0, bx1, by1 = [max(0, int(round(v * scale))) for v in b["bbox"]]
        bx1, by1 = min(W, bx1), min(H, by1)
        if bx1 - bx0 < 16 or by1 - by0 < 16:
            continue
        sub = uncovered[by0:by1, bx0:bx1]
        if int(sub.sum()) == 0:
            continue
        grouped = cv2.dilate(sub, dil_k)
        n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
        block_area = max(1, (bx1 - bx0) * (by1 - by0))
        for cid in range(1, n_cc):
            cx, cy, cw, ch, g_area = stats[cid]
            if cw < min_w or ch < min_h or ch > max_h or g_area > 0.15 * block_area:
                continue
            # Check actual raw dark-ink pixels inside this component (excludes tiny dust expanded by dilation)
            raw_ink_px = int((sub[cy:cy + ch, cx:cx + cw] > 0).sum())
            req_area = min_area if b.get("label") == "table" else max(min_area, 64)
            if raw_ink_px < req_area:
                continue
            # Skip extreme thin bars / stray ruling remnants
            aspect = cw / max(ch, 1)
            if (aspect > 18 and ch < 10) or (ch / max(cw, 1) > 12 and cw < 10):
                continue
            issues.append(AuditSpan(
                kind="ink_loss",
                severity="medium" if b.get("label") == "table" else "low",
                bbox=[
                    float(min(W0, (bx0 + cx) * inv)),
                    float(min(H0, (by0 + cy) * inv)),
                    float(min(W0, (bx0 + cx + cw) * inv)),
                    float(min(H0, (by0 + cy + ch) * inv)),
                ],
                text="",
                message=f"uncovered dark ink ({raw_ink_px} px) inside {b.get('label')} block — possible missed text/number",
                block_id=bid,
            ))
    return issues


# ------------------------------------------------------------------ Layer 4B: Accounting Table Arithmetic Auditor
def _span_of(value: str | None) -> int:
    """A rowspan/colspan as written by a table model or a VLM, which may quote it twice (rowspan="\\"2\\"")."""
    m = re.search(r"[0-9]+", value or "")
    return min(max(1, int(m.group())), 1000) if m else 1


class _HTMLTableGridParser(HTMLParser):
    """Parse <table> HTML with rowspan/colspan into a 2D grid of cell texts."""

    def __init__(self):
        super().__init__()
        self.rows: list[list[tuple[str, int, int, bool]]] = []
        self._cur_row: list[tuple[str, int, int, bool]] | None = None
        self._in_cell = False
        self._buf: list[str] = []
        self._rs = 1
        self._cs = 1
        self._is_th = False
        self._raised = False         # in <sup>: a footnote's number is no part of the figure beside it

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        self._raised |= t == "sup"
        if t == "tr":
            self._cur_row = []
        elif t in ("td", "th") and self._cur_row is not None:
            ad = dict(attrs)
            self._in_cell = True
            self._buf = []
            self._rs, self._cs = _span_of(ad.get("rowspan")), _span_of(ad.get("colspan"))
            self._is_th = t == "th"

    def handle_data(self, data):
        if self._in_cell and not self._raised:
            self._buf.append(data)

    def handle_endtag(self, tag):
        t = tag.lower()
        self._raised &= t not in ("sup", "td", "th")
        if t in ("td", "th") and self._in_cell and self._cur_row is not None:
            self._cur_row.append((html_mod.unescape("".join(self._buf)).strip(), self._rs, self._cs, self._is_th))
            self._in_cell = False
        elif t == "tr" and self._cur_row is not None:
            self.rows.append(self._cur_row)
            self._cur_row = None


def _parse_html_table_grids(table_html: str) -> tuple[list[list[str]], list[list[str]]]:
    """Expand an HTML <table> into (data_grid, header_grid) matrices.

    In `data_grid`, spanned cells populate only their origin `(dr==0, dc==0)` so numeric column sums never
    double-count colspan values. In `header_grid`, `<th>` cells and non-numeric top header rows (`r < 3`)
    propagate `colspan` text across all spanned columns so super-headers like `(ร้อยละ)` cover every child column.
    """
    p = _HTMLTableGridParser()
    p.feed(table_html or "")
    if not p.rows:
        return [], []
    grid: list[list[str | None]] = []
    hgrid: list[list[str | None]] = []
    for r_idx, row in enumerate(p.rows):
        while len(grid) <= r_idx:
            grid.append([])
            hgrid.append([])
        c_idx = 0
        for text, rs, cs, is_th in row:
            while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                c_idx += 1
            prop_header = bool(cs > 1 and (is_th or r_idx < 3) and parse_accounting_number(text) is None)
            for dr in range(rs):
                while len(grid) <= r_idx + dr:
                    grid.append([])
                    hgrid.append([])
                while len(grid[r_idx + dr]) < c_idx + cs:
                    grid[r_idx + dr].append(None)
                    hgrid[r_idx + dr].append(None)
                for dc in range(cs):
                    grid[r_idx + dr][c_idx + dc] = text if (dr == 0 and dc == 0) else ""
                    hgrid[r_idx + dr][c_idx + dc] = text if (dr == 0 and (dc == 0 or prop_header)) else ""
            c_idx += cs
    max_c = max((len(r) for r in grid), default=0)
    data_out = [[(c or "") for c in r] + [""] * (max_c - len(r)) for r in grid]
    head_out = [[(c or "") for c in r] + [""] * (max_c - len(r)) for r in hgrid]
    return data_out, head_out


def parse_html_table_grid(table_html: str) -> list[list[str]]:
    """Expand an HTML <table> into a dense (n_rows x n_cols) matrix of cell text strings."""
    return _parse_html_table_grids(table_html)[0]


def parse_accounting_number(cell_text: str) -> float | None:
    """Parse a clean standalone financial number (handles Thai digits, commas, parentheses for negatives).
    Returns None for non-numeric text, percentages, dates, or ambiguous multi-number cells.
    """
    t = _TAX_LETTER_RE.sub("", _FOOTNOTE_MARK_RE.sub("", _norm(cell_text).translate(_THAI_TO_ARABIC)))
    if not t or "%" in t or "/" in t:
        return None
    if t in ("-", "–", "—"):
        return 0.0
    m = _ACCOUNTING_NUM_RE.match(t)
    if not m:
        return None
    lp, sign, num_s, rp = m.groups()
    if bool(lp) != bool(rp):
        return None
    # Skip likely Buddhist/Gregorian years in isolated integer cells (e.g. 2566, 2026) when no comma/decimal
    if "," not in num_s and "." not in num_s and len(num_s) == 4:
        val_i = int(num_s)
        if 1900 <= val_i <= 2650:
            return None
    val = float(num_s.replace(",", ""))
    if lp or sign == "-":
        val = -val
    return val


def parse_percentage_number(cell_text: str) -> float | None:
    """Parse a percentage cell value (e.g. '52.48%', '52.48', '๑๐๐.๐๐%', '-') into a float in [0, 100.5]."""
    t = _FOOTNOTE_MARK_RE.sub("", _norm(cell_text).translate(_THAI_TO_ARABIC).replace("%", "").strip())
    if not t or "/" in t:
        return None
    if t in ("-", "–", "—"):
        return 0.0
    m = _ACCOUNTING_NUM_RE.match(t)
    if not m:
        return None
    lp, sign, num_s, rp = m.groups()
    if lp or rp or sign == "-":
        return None
    val = float(num_s.replace(",", ""))
    return val if 0.0 <= val <= 100.5 else None


def _row_labels(row: list[str], figures: list[float | None]) -> list[str]:
    """The cells that name a row. Beside a row that already has its name, a cell after the last figure is a note
    about it ('๒ ครั้ง รวมเป็นเงิน ๑๐๐ บาท'); it names the row only when it holds a total word and nothing else."""
    last = max((c for c, v in enumerate(figures) if v is not None), default=len(row))
    named = any(figures[c] is None and re.search(r"[^\W\d_]", row[c]) for c in range(min(last, len(row))))
    return [
        _norm(t).lower() for c, t in enumerate(row)
        if c < last or not named or _norm(t).lower().strip(" .:()") in _TOTAL_KEYWORDS
    ]


def _total_and_vat_rows(grid: list[list[str]], nums: list[list[float | None]]) -> tuple[list[int], list[int]]:
    """Rows that state a sum, and rows that state the VAT."""
    totals, vats = [], []
    for r in range(1, len(grid)):
        labels = _row_labels(grid[r], nums[r])
        text = " ".join(labels)
        vat = _VAT_WORD_RE.search(text)
        if vat is None:
            for c, t in enumerate(labels):
                rate = _VAT_RATE_RE.search(t)
                # A bare "7%" is the rate beside a VAT label, unless it stands in a column of shares
                if rate and (re.search(r"[^\W\d_]", t) or not any("%" in row[c] for q, row in enumerate(grid) if q != r)):
                    vat = rate
                    break
        word_at = min((text.find(k) for k in _TOTAL_KEYWORDS if k in text), default=-1)
        by_position = _SUM_BY_POSITION_RE.search(text) is not None
        if vat is not None and not by_position and 0 <= word_at < vat.start():
            # 'รวมภาษีมูลค่าเพิ่ม' is printed both for the VAT and for the sum that includes it: the amount tells
            if any(_is_vat_of(nums[r][c], nums[q][c]) for c in range(len(grid[r])) for q in range(1, r)):
                word_at = -1
            else:
                vat = None
        if vat is not None and not by_position:
            vats.append(r)
        elif (word_at >= 0 or by_position) and not any(k in text for k in _NON_ADDITIVE_ROW_KEYWORDS):
            totals.append(r)
    return totals, vats


def _qty_and_price_columns(header: list[str], nums: list[list[float | None]]) -> tuple[int | None, int | None]:
    """The columns of quantity and unit price. 'ราคาต่อหน่วย' names no quantity although it holds 'หน่วย', and one header
    cell over two columns ('จำนวน ราคาต่อหน่วย') names one after the other."""
    names = [_norm(t).lower() for t in header]
    prices = [min((t.find(k) for k in _PRICE_KEYWORDS if k in t), default=-1) for t in names]
    qtys = []
    for t in names:
        for k in _PRICE_KEYWORDS + ("จำนวนเงิน",):
            t = t.replace(k, " " * len(k))
        qtys.append(min((t.find(k) for k in _QTY_KEYWORDS if k in t), default=-1))
    prc_c = next((c for c, at in enumerate(prices) if at >= 0), None)
    qty_c = next((c for c, at in enumerate(qtys) if at >= 0), None)
    if prc_c is None or qty_c != prc_c:
        return qty_c, prc_c
    after = prc_c + 1
    if after >= len(names) or names[after] or not any(row[after] is not None for row in nums[1:]):
        return None, None       # both names, one column: nothing says which figure is which
    return (prc_c, after) if qtys[prc_c] < prices[prc_c] else (after, prc_c)


def _row_depths(grid: list[list[str]], ord_col: int | None) -> list[tuple[int, tuple[int, ...]]]:
    """How deep each row stands in an outline, by the mark its name begins with: (depth, its dotted number)."""
    out = []
    for r, row in enumerate(grid):
        name = next((_norm(t) for c, t in enumerate(row) if c != ord_col and re.search(r"[^\W\d_]", t)), "")
        text = f"{_norm(row[ord_col])} {name}" if ord_col is not None and _norm(row[ord_col]) else name
        text = text.translate(_THAI_TO_ARABIC)
        m = re.match(r"([0-9]{1,3}(?:\.[0-9]{1,3})*)\.?\s*[^\W\d_]", text)
        if m:
            parts = tuple(int(x) for x in m.group(1).split("."))
            out.append((len(parts), parts))
        elif re.match(r"\(?[0-9]+(?:\.[0-9]+)*\)", text):
            out.append((10, ()))
        elif re.match(r"[-–—•·*]\s*\S", text):
            out.append((20, ()))
        else:
            out.append((0, ()))
    return out


def _is_vat_of(vat: float | None, base: float | None) -> bool:
    """7% on top of `base`, or the 7% already inside it."""
    if vat is None or base is None or vat <= 0 or base <= 0:
        return False
    return any(abs(vat - x) <= max(0.05, 0.002 * x) for x in (round(base * 0.07, 2), round(base * 7 / 107, 2)))


def _headed_by(grid: list[list[str]], pattern: re.Pattern) -> int | None:
    """The first column with a header (in the top two rows) that matches `pattern`."""
    return next((c for c in range(len(grid[0])) if any(pattern.match(_norm(row[c]).lower()) for row in grid[:2])), None)


def _ordinal_column(
    grid: list[list[str]], nums: list[list[float | None]], total_rows: list[int],
) -> tuple[int | None, bool]:
    """(column of running numbers, whether they show that the table began on an earlier page)."""
    n_rows, n_cols = len(grid), len(grid[0])

    def _run(c: int) -> list[tuple[int, float]]:
        return [(r, nums[r][c]) for r in range(n_rows) if nums[r][c] is not None and r not in total_rows]

    col = _headed_by(grid, _ORDINAL_HEAD_RE)
    if col is None:
        # No such header: the first column with figures, when it counts 1 by 1 beside a column of names
        c = next((c for c in range(n_cols - 1) if len(_run(c)) >= 3), None)
        if c is not None:
            head, vals = _norm(grid[0][c]).lower(), [v for _, v in _run(c)]
            steps = [b - a for a, b in zip(vals, vals[1:])]
            names = sum(1 for r, _ in _run(c) if nums[r][c + 1] is None and re.search(r"[^\W\d_]", grid[r][c + 1]))
            if (
                all(s >= 1 for s in steps) and 2 * sum(1 for s in steps if s == 1) > len(steps) and 2 * names > len(vals)
                and not any(k in head for k in _QTY_KEYWORDS + _PRICE_KEYWORDS + _AMT_KEYWORDS)
            ):
                col = c
    if col is None:
        return None, False
    first = _run(col)[:2]
    # 72, 73, ...: more numbers are missing before the first one than there are rows above it
    late = len(first) == 2 and first[1][1] - first[0][1] == 1 and first[0][1] - 1 > first[0][0]
    return col, late


def extract_table_continuation_state(
    table_html: str,
    block_bbox: list[float],
    page_width: float,
) -> dict | None:
    """Summarize a bottom-of-page table so consecutive pages can carry headers & running sums cleanly."""
    grid, header_grid = _parse_html_table_grids(table_html)
    if len(grid) < 2 or not grid[0]:
        return None
    n_rows, n_cols = len(grid), len(grid[0])
    non_additive_cols = sorted(
        c for c in range(n_cols)
        if any(
            kw in " ".join(header_grid[hr][c] for hr in range(min(3, n_rows))).lower()
            for kw in _NON_ADDITIVE_COL_KEYWORDS
        )
    )
    nums = [[parse_accounting_number(grid[r][c]) for c in range(n_cols)] for r in range(n_rows)]
    total_rows, vat_rows = _total_and_vat_rows(grid, nums)
    # Running sums over data rows since last total row (only meaningful if table hasn't ended with a grand total)
    last_tot = max(total_rows) if total_rows else -1
    ended_with_grand = bool(last_tot == n_rows - 1 and _row_has_kw(grid[last_tot], _GRAND_TOTAL_KEYWORDS))
    if ended_with_grand:
        return None
    running: list[float | None] = []
    for c in range(n_cols):
        vals = [nums[r][c] for r in range(last_tot + 1, n_rows) if nums[r][c] is not None and r not in vat_rows]
        running.append(sum(vals) if vals else None)
    pw = max(1.0, float(page_width))
    return {
        "n_cols": n_cols,
        "norm_x0": round(float(block_bbox[0]) / pw, 4),
        "norm_x1": round(float(block_bbox[2]) / pw, 4),
        "non_additive_cols": non_additive_cols,
        "header_top": [header_grid[0][c] for c in range(n_cols)],
        "running_col_sums": running,
        "began_earlier": _ordinal_column(grid, nums, total_rows)[1],
        "has_carry_cue": any(_row_has_kw(r, _CARRY_KEYWORDS) for r in grid[-2:]),
    }


def _row_has_kw(row: list[str], keywords: tuple[str, ...]) -> bool:
    joined = " ".join(row).lower()
    return any(kw in joined for kw in keywords)


def audit_table_arithmetic(
    table_html: str,
    block_bbox: list[float],
    block_id: int | None = None,
    block_lines: list[dict] | None = None,
    rel_tol: float = 1e-4,
    abs_tol: float = 0.02,
    carry_in: dict | None = None,
) -> list[AuditSpan]:
    """Cross-check accounting arithmetic on an extracted HTML table:
      1. Vertical column sums against Total / Subtotal rows (+ multi-page continuation carry)
      2. Horizontal row sums & 2D (row, col) delta triangulation pinpointing the exact corrupted cell
      3. Percentage share verification (part / total * 100 == pct)
      4. Subtotal + 7% VAT == Grand Total checks
      5. Horizontal Qty * Unit Price == Amount checks (when header cues match)

    Whenever a mismatch is detected, pinpoints either the triangulated (r, c) cell or the lowest-margin
    OCR line in that column.
    """
    grid, header_grid = _parse_html_table_grids(table_html)
    if len(grid) < 3:
        return []
    n_rows, n_cols = len(grid), len(grid[0])
    nums = [[parse_accounting_number(grid[r][c]) for c in range(n_cols)] for r in range(n_rows)]
    issues: list[AuditSpan] = []

    def _suspect_bbox_for_col(col_idx: int) -> tuple[list[float], int | None]:
        """Find the highest-risk line inside this table block (preferring lines near column's horizontal band)."""
        if not block_lines:
            return block_bbox, None
        bx0, _, bx1, _ = block_bbox
        col_w = max(1.0, (bx1 - bx0) / max(n_cols, 1))
        cx0, cx1 = bx0 + col_idx * col_w - 0.3 * col_w, bx0 + (col_idx + 1) * col_w + 0.3 * col_w
        cands = []
        for idx, l in enumerate(block_lines):
            lx = 0.5 * (l["bbox"][0] + l["bbox"][2])
            if cx0 <= lx <= cx1 and l.get("_audit") is not None:
                cands.append((l["_audit"].risk_score, l["bbox"], l.get("_line_id")))
        if cands:
            cands.sort(key=lambda x: -x[0])
            return cands[0][1], cands[0][2]
        return block_bbox, None

    def _suspect_bbox_for_cell(row_idx: int, col_idx: int) -> tuple[list[float], int | None]:
        """Approximate bbox/line_id for exact cell (row_idx, col_idx) inside table block."""
        if not block_lines:
            return block_bbox, None
        bx0, by0, bx1, by1 = block_bbox
        col_w = max(1.0, (bx1 - bx0) / max(n_cols, 1))
        row_h = max(1.0, (by1 - by0) / max(n_rows, 1))
        tx = bx0 + (col_idx + 0.5) * col_w
        ty = by0 + (row_idx + 0.5) * row_h
        cell_txt = _norm(grid[row_idx][col_idx])
        best = None
        for l in block_lines:
            lx = 0.5 * (l["bbox"][0] + l["bbox"][2])
            ly = 0.5 * (l["bbox"][1] + l["bbox"][3])
            dist = ((lx - tx) / col_w) ** 2 + ((ly - ty) / row_h) ** 2
            exact_bonus = -10.0 if (cell_txt and _norm(l.get("text", "")) == cell_txt) else 0.0
            sc = exact_bonus + dist
            if best is None or sc < best[0]:
                best = (sc, l["bbox"], l.get("_line_id"))
        if best is not None and best[0] < 4.0:
            return best[1], best[2]
        return _suspect_bbox_for_col(col_idx)

    # Identify total / VAT rows and non-additive (percentage/average/rate) columns.
    # Exclude average rows (e.g. 'รวมเฉลี่ย', 'average') from additive sums, and propagate colspan headers.
    total_rows, vat_rows = _total_and_vat_rows(grid, nums)
    non_additive_cols = {
        c for c in range(n_cols)
        if any(
            kw in " ".join(header_grid[hr][c] for hr in range(min(3, n_rows))).lower()
            for kw in _NON_ADDITIVE_COL_KEYWORDS
        )
    }
    # A till receipt that the layout took for a table: unit prices, discounts, cash and change stand among its items.
    # Its columns (tax letters after the prices) must be shown to add up as well, unless the only total is a plain one.
    receipt_cols = {c for c in range(n_cols) if any(_TAX_LETTER_RE.search(_norm(grid[r][c])) for r in range(n_rows))}
    carry_active = bool(carry_in and carry_in.get("n_cols") == n_cols)
    if carry_active:
        non_additive_cols |= set(carry_in.get("non_additive_cols", ()))
    ord_col, began_earlier = _ordinal_column(grid, nums, total_rows)
    # Rows on earlier pages that nobody added up: a total that reaches back to them cannot be checked here
    open_top = began_earlier and not (carry_active and not carry_in.get("began_earlier"))
    unit_col = _headed_by(grid, _UNIT_HEAD_RE)
    units = [_norm(grid[r][unit_col]).lower() if unit_col is not None else "" for r in range(n_rows)]
    depths = _row_depths(grid, ord_col)
    minus_rows = {
        r for r in range(1, n_rows)
        if r not in total_rows and _row_has_kw(_row_labels(grid[r], nums[r]), _DEDUCTION_KEYWORDS)
    }

    # 1. Vertical column sum check on explicit Total rows.
    # A mismatch is only reported when the summation itself is established:
    #   - every figure in the summed range was read as a clean number. A cell that holds digits but does not
    #     parse ('1,2 34', '12.5 (est.)') makes the sum unknowable, so there is no verdict either way;
    #   - a column whose header says it is derived (ร้อยละ, เฉลี่ย, อัตรา ...) must first be shown to add up:
    #     some other total in that column has to equal the sum of two or more non-zero rows. A percentage of a
    #     total is a weighted average of its rows, so it never equals their sum by accident;
    #   - the range holds what the total covers: rows in its own unit, no heading beside the items it already
    #     sums up, as many rows as a 'รวม 5 รายการ' names, and no rows left behind on an earlier page.
    first_num_row = next((r for r in range(n_rows) if any(v is not None for v in nums[r])), n_rows)

    def _terms(rows, col: int) -> tuple[list[int], bool]:
        """Rows of `rows` holding a number in `col`, and whether every figure there could be read."""
        got, complete = [], True
        for r in rows:
            if nums[r][col] is not None:
                got.append(r)
            elif r >= first_num_row and has_digits(grid[r][col]):
                complete = False
        return got, complete

    def _tol(v: float) -> float:
        return max(abs_tol, rel_tol * abs(v))

    row_text = [" ".join(_row_labels(grid[r], nums[r])).translate(_THAI_TO_ARABIC) for r in range(n_rows)]
    grand_rows = {r for r in range(n_rows) if _row_has_kw(grid[r], _GRAND_TOTAL_KEYWORDS)}
    unit_of = list(units)                       # a row without a unit continues the row above it
    for r in range(1, n_rows):
        unit_of[r] = units[r] or unit_of[r - 1]
    item_units = {units[r] for r in range(n_rows) if r not in total_rows and r not in vat_rows}

    def _summands(tr: int, rows: list[int], c: int) -> list[int]:
        """`rows` without those in another unit and without those already summed up by a heading above them."""
        if units[tr] and units[tr] in item_units:
            rows = [r for r in rows if unit_of[r] == units[tr]]
        parent: dict[int, int] = {}
        under: dict[int, list[int]] = {}
        stack: list[int] = []
        for r in rows:
            while stack and depths[stack[-1]][0] >= depths[r][0]:
                stack.pop()
            if stack:
                parent[r] = stack[-1]
                under.setdefault(stack[-1], []).append(r)
            stack.append(r)
        summed_up = set()
        for p, parts in under.items():
            number, amount = depths[p][1], nums[p][c]
            if (number and any(depths[r][1][:len(number)] == number for r in parts)) or (
                abs(amount) > 1e-6 and abs(sum(nums[r][c] for r in parts) - amount) <= _tol(amount)
            ):
                summed_up.add(p)
        hidden: set[int] = set()
        for r in rows:                          # a parent always comes before its rows
            if r in parent and (parent[r] in summed_up or parent[r] in hidden):
                hidden.add(r)
        return [r for r in rows if r not in hidden]

    def _telling(v: float) -> bool:
        """Long enough not to equal some sum by accident, as small counts and round numbers do."""
        digits = len(str(round(abs(v) * 10000)).rstrip("0"))
        return digits >= 4 or digits == 3 and abs(v) >= 1000

    def _folded(rows: list[int], c: int) -> list[int]:
        """`rows` when one that equals the sum of two or more rows right under it is taken for their heading."""
        vals = [nums[r][c] for r in rows]
        grows = min(vals) >= 0
        out, i = [], 0
        while i < len(rows):
            out.append(rows[i])
            if _telling(vals[i]):
                run, used = 0.0, 0
                for j in range(i + 1, len(rows)):
                    run += vals[j]
                    used += abs(vals[j]) > 1e-6
                    if used >= 2 and abs(run - vals[i]) <= _tol(vals[i]):
                        i = j
                        break
                    if grows and run > vals[i] + _tol(vals[i]):
                        break
            i += 1
        return out

    def _numbered(rows: list[int]) -> list[int]:
        """Only the rows numbered at the first level ('1. แผนงาน'), when rows without a number stand between them."""
        first = min((len(depths[r][1]) for r in rows if depths[r][1]), default=0)
        return [r for r in rows if first and len(depths[r][1]) == first]

    known_sums: dict[tuple, list[tuple[float, list[int], bool, bool]]] = {}

    def _sum_hypotheses(tr: int, c: int, totals: list[int], value: float) -> list[tuple[float, list[int], bool]]:
        """Every way `value` in row `tr` could be a total of column `c`: (sum, term rows, whether it can contradict it)."""
        key = (tr, c, tuple(totals))
        if key not in known_sums:
            known_sums[key] = _all_sums(tr, c, totals)
        # Rows on an earlier page can only add to these: a printed total below the sum is wrong all the same
        return [(s, rows, solid and (not partial or s > value)) for s, rows, solid, partial in known_sums[key]]

    def _all_sums(tr: int, c: int, totals: list[int]) -> list[tuple[float, list[int], bool, bool]]:
        prev_totals = [pr for pr in totals if pr < tr]
        prev_cut = prev_totals[-1] if prev_totals else -1
        ranges = [
            ([r for r in range(prev_cut + 1, tr) if r not in vat_rows], not prev_totals),     # this section
            ([r for r in range(0, tr) if r not in totals and r not in vat_rows], True),       # every item above
            (prev_totals, True),                                                              # the subtotals
            ([pr for pr in prev_totals if pr not in grand_rows], True),
        ]
        if vat_rows or any(r in minus_rows or (nums[r][c] or 0) < 0 for r in range(prev_cut + 1, tr)):
            ranges.append((list(range(max(prev_cut, 0), tr)), not prev_totals))               # subtotal + VAT - discount
        counted = _COUNTED_TOTAL_RE.search(row_text[tr])
        out = []
        for rows, from_top in ranges:
            got, complete = _terms(rows, c)
            if not got:
                continue
            plain = sum(nums[r][c] for r in got)
            main = _summands(tr, got, c)
            signed = sum(-nums[r][c] if r in minus_rows and nums[r][c] > 0 else nums[r][c] for r in main)
            if main != got or abs(signed - plain) > 1e-9:
                out.append((plain, got, False, False))      # adds up this way too: fine. Does not: says nothing
            for part in (_folded(got, c), _numbered(got)):
                if part and part != got:
                    out.append((sum(nums[r][c] for r in part), part, False, False))
            if not main:
                continue
            if counted and int(counted.group(1)) != len(main):
                complete = False
            partial = open_top and from_top
            if partial and min(nums[r][c] for r in main) < 0:
                complete = False
            out.append((signed, main, complete and len(main) >= 2, partial))
        since, since_complete = _terms(ranges[0][0], c)
        if carry_active and not prev_totals and since and c < len(carry_in.get("running_col_sums", [])):
            carry_v = carry_in["running_col_sums"][c]
            if carry_v is not None:
                out.append((carry_v + sum(nums[r][c] for r in since), since, since_complete and not open_top, False))
        return out

    def _adds_up_late(tr: int, c: int, totals: list[int], v: float) -> list[int] | None:
        """The last few subtotals with what follows them: รวมหนี้สิน = รวมหนี้สินหมุนเวียน + รวมหนี้สินไม่หมุนเวียน,
        printed below the subtotals of the assets."""
        prev_totals = [pr for pr in totals if pr < tr]
        if len(prev_totals) < 2 or not _telling(v):
            return None
        got = _terms([r for r in range(prev_totals[-1] + 1, tr) if r not in vat_rows], c)[0]
        for pr in prev_totals[:0:-1][:6]:
            if nums[pr][c] is not None:
                got = [pr] + got
                if abs(sum(nums[r][c] for r in got) - v) <= _tol(v):
                    return got
        return None

    def _adds_up(tr: int, c: int, totals: list[int], value: float | None = None, min_terms: int = 1) -> list[int] | None:
        """The rows whose sum is the total in row `tr` (`value`: as if it stood in column `c`), or None."""
        v = nums[tr][c] if value is None else value
        for s, rows, _ in _sum_hypotheses(tr, c, totals, v):
            if abs(s - v) <= _tol(v) and sum(1 for r in rows if abs(nums[r][c]) > 1e-6) >= min_terms:
                return rows
        late = _adds_up_late(tr, c, totals, v)
        return late if late and sum(1 for r in late if abs(nums[r][c]) > 1e-6) >= min_terms else None

    # A table model can put a total beside the column it belongs to. If it is the sum of a column that has no
    # figure in that row, it is read there, and so are the VAT and the totals that follow it in the wrong place.
    def _belongs_to(tr: int, c: int, f: int) -> bool:
        """Whether the total printed in cell (tr, c) is the sum of column `f`."""
        rows = _adds_up(tr, f, total_rows, nums[tr][c], 2)
        # A small number is soon the sum of some column by accident: '2.00' is not the total of the counts 1 and 1
        return bool(rows) and (
            abs(nums[tr][c]) >= 100 or all(("." in grid[r][f]) == ("." in grid[tr][c]) for r in rows)
        )

    moved: dict[int, int] = {}
    for tr in sorted(set(total_rows) | set(vat_rows) | minus_rows):
        cells = [c for c in range(n_cols) if nums[tr][c] is not None and abs(nums[tr][c]) >= 1e-6]
        to: dict[int, int] = {}
        if tr in total_rows:
            free = [c for c in range(n_cols) if c != ord_col and not _norm(grid[tr][c])]
            cells = [c for c in cells if c == ord_col or _adds_up(tr, c, total_rows) is None]
            if not cells:
                moved = {}
            for c in cells:
                spot = next((f for f in free if f > max(to.values(), default=-1) and _belongs_to(tr, c, f)), None)
                if spot is not None:
                    to[c] = spot
            if not to and cells == [ord_col]:
                # The only figure stands among the running numbers and adds up nowhere: hold it against the nearest sum
                v = nums[tr][ord_col]
                near = [(abs(s - v), f) for f in free for s, _, solid in _sum_hypotheses(tr, f, total_rows, v) if solid]
                if near:
                    to[ord_col] = min(near)[1]
            if to:
                moved = dict(to)
        if not to:
            to = {c: f for c, f in moved.items() if c in cells and not _norm(grid[tr][f])}
        for c, f in to.items():
            nums[tr][f], nums[tr][c], grid[tr][f], grid[tr][c] = nums[tr][c], None, grid[tr][c], ""
        if to:
            known_sums.clear()

    # A name can hold a total word without being a total ('ค่าอาหารรวมเครื่องดื่ม'). Such a row is an item when a
    # later total adds up only with it, and it adds up to nothing itself.
    unproven = [
        t for t in total_rows[:-1]
        if not re.match(r"[^\w]*(?:" + "|".join(map(re.escape, _TOTAL_KEYWORDS)) + ")", row_text[t])
        and not any(nums[t][c] is not None and c != ord_col and _adds_up(t, c, total_rows, min_terms=2) for c in range(n_cols))
    ]
    for tr in total_rows[1:] if unproven else []:
        for c in range(n_cols):
            if nums[tr][c] is None or abs(nums[tr][c]) < 1e-6 or c == ord_col or _adds_up(tr, c, total_rows):
                continue
            above = [t for t in unproven if t < tr and t in total_rows and nums[t][c] is not None]
            for group in [[t] for t in above[-8:]] + ([above] if len(above) > 1 else []):
                rows = _adds_up(tr, c, [t for t in total_rows if t not in group], min_terms=2)
                if rows and set(group) <= set(rows):
                    total_rows = [t for t in total_rows if t not in group]
                    break

    # Some tables print each total above its rows. A total is checked that way round once two others in its column,
    # or another figure in its row, are shown to be the sum of what stands below them.
    def _below(tr: int, c: int) -> tuple[list[int], bool]:
        end = next((t for t in total_rows if t > tr), n_rows)
        return _terms([r for r in range(tr + 1, end) if r not in vat_rows], c)

    def _heads(tr: int, c: int, min_terms: int = 1) -> list[int] | None:
        """The rows below total `tr` that add up to it, or None."""
        got, _ = _below(tr, c)
        if not got:
            return None
        parts = [_summands(tr, got, c), _numbered(got), _folded(got, c)]
        if abs(nums[got[0]][c] - nums[tr][c]) <= _tol(nums[tr][c]):
            parts += [got[:1], got[1:]]         # a heading that repeats the total: 'รวมทั้งสิ้น', then 'ส่วนราชการ'
        for part in parts:
            if (
                abs(sum(nums[r][c] for r in part) - nums[tr][c]) <= _tol(nums[tr][c])
                and sum(1 for r in part if abs(nums[r][c]) > 1e-6) >= min_terms
            ):
                return part
        return None

    proven_cols: set[int] = set()
    headed: dict[tuple[int, int], list[int]] = {}
    for tr in total_rows:
        for c in range(n_cols):
            tot_val = nums[tr][c]
            if tot_val is None or abs(tot_val) < 1e-6:
                continue
            if any(
                solid and abs(s - tot_val) <= _tol(tot_val) and sum(1 for r in rows if abs(nums[r][c]) > 1e-6) >= 2
                for s, rows, solid in _sum_hypotheses(tr, c, total_rows, tot_val)
            ):
                proven_cols.add(c)
            elif _adds_up(tr, c, total_rows) is None:
                part = _heads(tr, c, 2)
                if part:
                    headed[tr, c] = part

    def _top_down(tr: int, c: int) -> list[tuple[float, list[int], bool]] | None:
        """For a total printed above its rows: the sums that can contradict it ([]: none can). None: it is not one."""
        got, complete = _below(tr, c)
        beside = [(q, part) for (t, q), part in headed.items() if t == tr and _telling(nums[t][q])]
        if beside:
            # The same rows make up the total in this column, if the other one has a figure wherever this one has
            same = [
                [r for r in part if nums[r][c] is not None]
                for q, part in beside if q != c and all(nums[r][q] is not None for r in got)
            ]
            return [(sum(nums[r][c] for r in rows), rows, complete and len(rows) >= 2) for rows in same]
        if c not in proven_cols and sum(1 for t, q in headed if q == c and t != tr) >= 2:
            rows = _summands(tr, got, c)
            return [(sum(nums[r][c] for r in rows), rows, complete and len(rows) >= 2)]
        return None

    # column -> (total row, total, best sum, diff, span) for the 2D triangulation below; `col_mismatch_terms`
    # keeps the rows that best sum was made of, per reported span.
    col_mismatches: dict[int, tuple[int, float, float, float, AuditSpan]] = {}
    col_mismatch_terms: list[tuple[int, int, float, list[int], AuditSpan]] = []
    for tr in total_rows:
        for c in range(n_cols):
            tot_val = nums[tr][c]
            if tot_val is None or abs(tot_val) < 1e-6 or c == ord_col:
                continue
            if _adds_up(tr, c, total_rows):
                continue
            hyps = _top_down(tr, c)
            if hyps is not None:
                if _heads(tr, c):
                    continue
            else:
                hyps = _sum_hypotheses(tr, c, total_rows, tot_val)
                # If this non-grand total's own section contains an unreadable digit cell, its sum is unknowable;
                # do not fall back to comparing a section subtotal against prior sections' subtotals (prev_totals).
                prev_cut = max((pr for pr in total_rows if pr < tr), default=-1)
                _, since_complete = _terms([r for r in range(prev_cut + 1, tr) if r not in vat_rows], c)
                if not since_complete and tr not in grand_rows:
                    continue
            # Only a sum whose every figure was read, over enough rows, can contradict the printed total
            usable = [(s, rows) for s, rows, solid in hyps if solid]
            if not usable:
                continue
            if (c in non_additive_cols or c in receipt_cols and len(total_rows) > 1) and c not in proven_cols:
                continue

            # Genuine column sum mismatch!
            best_sum, best_rows = min(usable, key=lambda h: abs(h[0] - tot_val))
            diff = best_sum - tot_val
            sbbox, slid = _suspect_bbox_for_col(c)
            sp = AuditSpan(
                kind="table_math_mismatch",
                severity="high",
                bbox=sbbox,
                text=grid[tr][c],
                message=f"col {c + 1} row {tr + 1} total '{grid[tr][c]}' != sum {best_sum:,.2f} (diff {diff:+,.2f})",
                candidates=[[grid[tr][c], 1.0], [f"{best_sum:,.2f}", 0.0]],
                line_id=slid,
                block_id=block_id,
            )
            issues.append(sp)
            col_mismatches.setdefault(c, (tr, tot_val, best_sum, diff, sp))
            col_mismatch_terms.append((c, tr, diff, best_rows, sp))

    pinned_cols: set[int] = set()

    # 1B. Horizontal Row-Sum Check + 2D (row, col) Cell Delta Triangulation
    tot_col_cands = [
        c for c in range(max(2, n_cols - 2), n_cols)
        if c not in non_additive_cols
        and any(kw in " ".join(header_grid[hr][c] for hr in range(min(3, n_rows))).lower() for kw in _TOTAL_KEYWORDS)
        and "คะแนน" not in " ".join(header_grid[hr][c] for hr in range(min(3, n_rows))).lower()
    ]
    if tot_col_cands:
        tot_c = tot_col_cands[-1]
        add_cols = [
            c for c in range(tot_c)
            if c not in non_additive_cols and sum(1 for r in range(1, n_rows) if nums[r][c] is not None) >= 2
        ]
        if len(add_cols) >= 2:
            row_checks: list[tuple[int, float, float, float, bool]] = []
            for r in range(1, n_rows):
                rtot = nums[r][tot_c]
                if rtot is None or abs(rtot) < 1e-6:
                    continue
                rvals = [nums[r][c] for c in add_cols if nums[r][c] is not None]
                if len(rvals) < 2:
                    continue
                rsum = sum(rvals)
                rtol = max(abs_tol, rel_tol * abs(rtot))
                row_checks.append((r, rtot, rsum, rsum - rtot, abs(rsum - rtot) <= rtol))
            n_chk = len(row_checks)
            n_ok = sum(1 for x in row_checks if x[4])
            # Only flag horizontal mismatches when >=60% of rows genuinely satisfy horizontal summation
            if n_chk >= 3 and (n_ok / n_chk) >= 0.60:
                for r, rtot, rsum, diff_h, is_ok in row_checks:
                    if is_ok:
                        continue
                    triangulated = False
                    for c in add_cols:
                        if c not in col_mismatches or nums[r][c] is None:
                            continue
                        tr_v, ctot_v, _csum_v, diff_v, _col_sp = col_mismatches[c]
                        if r >= tr_v:
                            continue
                        ttol = max(abs_tol, rel_tol * max(abs(rtot), abs(ctot_v)))
                        if abs(diff_h - diff_v) <= ttol:
                            exp_val = nums[r][c] - diff_h
                            cbbox, clid = _suspect_bbox_for_cell(r, c)
                            issues.append(AuditSpan(
                                kind="table_cell_math_triangulated",
                                severity="high",
                                bbox=cbbox,
                                text=grid[r][c],
                                message=(
                                    f"2D math triangulation pinpointed cell (row {r + 1}, col {c + 1}) "
                                    f"'{grid[r][c]}': both row & col off by {diff_h:+,.2f} -> suggest '{exp_val:,.2f}'"
                                ),
                                candidates=[[grid[r][c], 0.0], [f"{exp_val:,.2f}", 1.0]],
                                suggested_fix=f"{exp_val:,.2f}",
                                line_id=clid,
                                block_id=block_id,
                            ))
                            triangulated = True
                            pinned_cols.add(c)
                            break
                    if not triangulated:
                        rbbox, rlid = _suspect_bbox_for_cell(r, tot_c)
                        issues.append(AuditSpan(
                            kind="table_row_sum_mismatch",
                            severity="high",
                            bbox=rbbox,
                            text=grid[r][tot_c],
                            message=f"row {r + 1} horizontal total '{grid[r][tot_c]}' != sum {rsum:,.2f} (diff {diff_h:+,.2f})",
                            candidates=[[grid[r][tot_c], 1.0], [f"{rsum:,.2f}", 0.0]],
                            line_id=rlid,
                            block_id=block_id,
                        ))

    # 1B-2. Row-identity triangulation for derived columns (คงเหลือ = งบประมาณ - ค่าใช้จ่าย, net = a + b).
    # If the rows behind a mismatching total obey `col = a ± b` everywhere except one row, and that row is off
    # by exactly the column's own difference, the fault is that single cell: report it instead of the column.
    def _row_identity(c: int, rows: list[int], diff: float):
        best = None
        for a in range(n_cols):
            for b in range(n_cols):
                if a == c or b == c or a == b:
                    continue
                for sign in (-1.0, 1.0):
                    if sign > 0 and b < a:
                        continue  # a + b was tried as b + a
                    solid, bad = 0, []
                    for r in rows:
                        va, vb, vc = nums[r][a], nums[r][b], nums[r][c]
                        if va is None or vb is None:
                            bad = None  # a row that cannot be checked could be the faulty one
                            break
                        exp = va + sign * vb
                        if abs(exp - vc) <= _tol(vc):
                            solid += 1 if min(abs(va), abs(vb), abs(vc)) > 1e-6 else 0
                        else:
                            bad.append((r, exp))
                    if bad is None or len(bad) != 1 or solid < 2:
                        continue
                    r_bad, exp = bad[0]
                    if abs((nums[r_bad][c] - exp) - diff) > _tol(nums[r_bad][c]):
                        continue
                    rank = (solid, -(abs(a - c) + abs(b - c)))
                    if best is None or rank > best[0]:
                        best = (rank, a, b, sign, r_bad, exp)
        return best[1:] if best else None

    pinned_sections: set[tuple[int, int]] = set()
    for c, tr, diff, term_rows, col_sp in col_mismatch_terms:
        if c in pinned_cols or (c, tr) in pinned_sections or len(term_rows) < 3:
            continue
        found = _row_identity(c, term_rows, diff)
        if found is None:
            continue
        a, b, sign, r_bad, exp = found
        cbbox, clid = _suspect_bbox_for_cell(r_bad, c)
        # The recognizer's own evidence decides what the reviewer is told: a cell it read without doubt is far
        # more likely a slip in the source document than a misread, and its text must stay as printed.
        cell_line = next(
            (l for l in (block_lines or []) if l.get("_line_id") == clid and _norm(l.get("text", "")) == _norm(grid[r_bad][c])),
            None,
        )
        cell_audit = cell_line.get("_audit") if cell_line is not None else None
        confident = cell_audit is not None and not cell_audit.needs_review
        msg = (
            f"2D math triangulation pinpointed cell (row {r_bad + 1}, col {c + 1}) '{grid[r_bad][c]}': "
            f"column total (row {tr + 1}) and row identity (col {a + 1} {'-' if sign < 0 else '+'} col {b + 1} "
            f"= {exp:,.2f}) both off by {diff:+,.2f}"
        )
        if confident:
            msg += (
                f"; the cell was read with high confidence (risk {cell_audit.risk_score:.2f}), so the printed "
                f"figures themselves most likely disagree - text kept as printed"
            )
        else:
            msg += f" -> suggest '{exp:,.2f}'"
        issues[:] = [sp for sp in issues if sp is not col_sp]
        issues.append(AuditSpan(
            kind="table_cell_math_triangulated",
            severity="high",
            bbox=cbbox,
            text=grid[r_bad][c],
            message=msg,
            candidates=[] if confident else [[grid[r_bad][c], 0.0], [f"{exp:,.2f}", 1.0]],
            suggested_fix=None if confident else f"{exp:,.2f}",
            line_id=clid,
            block_id=block_id,
        ))
        pinned_sections.add((c, tr))

    # 1C. Percentage Share Cross-Check (pct[r] == val[r] / total_val * 100)
    pct_cols = [
        c for c in non_additive_cols
        if any(kw in " ".join(header_grid[hr][c] for hr in range(min(3, n_rows))).lower() for kw in _PCT_COL_KEYWORDS)
    ]
    for pc in pct_cols:
        vc = pc - 1
        if vc < 0 or vc in non_additive_cols:
            continue
        for tr in total_rows:
            v_tot = nums[tr][vc]
            p_tot = parse_percentage_number(grid[tr][pc])
            if v_tot is None or v_tot <= 0 or p_tot is None or not (99.0 <= p_tot <= 101.0):
                continue
            prev_totals = [pr for pr in total_rows if pr < tr]
            start_r = (prev_totals[-1] + 1) if prev_totals else 1
            p_checks: list[tuple[int, float, float, bool]] = []
            for r in range(start_r, tr):
                if r in total_rows or r in vat_rows:
                    continue
                vr = nums[r][vc]
                pr = parse_percentage_number(grid[r][pc])
                if vr is None or vr < 0 or pr is None:
                    continue
                exp_p = 100.0 * vr / v_tot
                ptol = max(0.25, 0.02 * exp_p)
                p_checks.append((r, pr, exp_p, abs(exp_p - pr) <= ptol))
            if len(p_checks) >= 3 and (sum(1 for x in p_checks if x[3]) / len(p_checks)) >= 0.60:
                for r, pr, exp_p, is_ok in p_checks:
                    if not is_ok:
                        pbbox, plid = _suspect_bbox_for_cell(r, pc)
                        issues.append(AuditSpan(
                            kind="table_pct_mismatch",
                            severity="high",
                            bbox=pbbox,
                            text=grid[r][pc],
                            message=(
                                f"row {r + 1} percentage '{grid[r][pc]}' != "
                                f"{nums[r][vc]:,.2f} / {v_tot:,.2f} * 100 ({exp_p:.2f}%)"
                            ),
                            candidates=[[grid[r][pc], 0.0], [f"{exp_p:.2f}", 1.0]],
                            suggested_fix=f"{exp_p:.2f}",
                            line_id=plid,
                            block_id=block_id,
                        ))

    # 2. VAT 7% cross-check: if a VAT row follows a Subtotal row, check vat ≈ 7% of subtotal
    for vr in vat_rows:
        for c in range(n_cols):
            vat_val = nums[vr][c]
            if vat_val is None or vat_val <= 0:
                continue
            sub_val = nums[vr - 1][c] if vr >= 1 else None
            if sub_val is not None and sub_val > 0:
                expected_vat = round(sub_val * 0.07, 2)
                # The base may stand higher up (a discount in between), be the sum of the rows above, or include the VAT
                bases = [sub_val] + [nums[t][c] for t in total_rows]
                bases += [s for s, _, _ in _sum_hypotheses(vr, c, total_rows, vat_val)]
                if not any(_is_vat_of(vat_val, b) for b in bases):
                    sbbox, slid = _suspect_bbox_for_col(c)
                    issues.append(AuditSpan(
                        kind="table_vat_mismatch",
                        severity="high",
                        bbox=sbbox,
                        text=grid[vr][c],
                        message=f"VAT 7% mismatch: {vat_val:,.2f} vs 7% of {sub_val:,.2f} ({expected_vat:,.2f})",
                        candidates=[[grid[vr][c], 1.0], [f"{expected_vat:,.2f}", 0.0]],
                        line_id=slid,
                        block_id=block_id,
                    ))

    # 3. Horizontal Qty * Unit Price == Amount check (if header clearly names all three)
    header_row = " | ".join(grid[0]).lower()
    if any(k in header_row for k in _QTY_KEYWORDS) and any(k in header_row for k in _PRICE_KEYWORDS):
        qty_c, prc_c = _qty_and_price_columns(grid[0], nums)
        amt_c = next((c for c in range(n_cols - 1, -1, -1) if c not in (qty_c, prc_c) and any(k in grid[0][c].lower() for k in _AMT_KEYWORDS)), None)
        if qty_c is not None and prc_c is not None and amt_c is not None:
            for r in range(1, n_rows):
                if r in total_rows or r in vat_rows:
                    continue
                q, pr, am = nums[r][qty_c], nums[r][prc_c], nums[r][amt_c]
                if q is None or pr is None or am is None or am == 0:
                    continue
                exp = q * pr
                if abs(exp - am) > max(abs_tol, rel_tol * abs(am)):
                    sbbox, slid = _suspect_bbox_for_col(amt_c)
                    issues.append(AuditSpan(
                        kind="table_row_math_mismatch",
                        severity="high",
                        bbox=sbbox,
                        text=grid[r][amt_c],
                        message=f"row {r + 1}: {q:g} x {pr:,.2f} = {exp:,.2f} != {am:,.2f}",
                        candidates=[[grid[r][amt_c], 1.0], [f"{exp:,.2f}", 0.0]],
                        line_id=slid,
                        block_id=block_id,
                    ))
    return issues


_THAI_MONTH_MAP = {
    "ม.ค.": 1, "มกราคม": 1, "ก.พ.": 2, "กุมภาพันธ์": 2, "มี.ค.": 3, "มีนาคม": 3,
    "เม.ย.": 4, "เมษายน": 4, "พ.ค.": 5, "พฤษภาคม": 5, "มิ.ย.": 6, "มิถุนายน": 6,
    "ก.ค.": 7, "กรกฎาคม": 7, "ส.ค.": 8, "สิงหาคม": 8, "ก.ย.": 9, "กันยายน": 9,
    "ต.ค.": 10, "ตุลาคม": 10, "พ.ย.": 11, "พฤศจิกายน": 11, "ธ.ค.": 12, "ธันวาคม": 12,
}
_ENG_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_THAI_BE_DATE_RE = re.compile(
    r"([0-9๐-๙]{1,2})\s*(ม\.ค\.|ก\.พ\.|มี\.ค\.|เม\.ย\.|พ\.ค\.|มิ\.ย\.|ก\.ค\.|ส\.ค\.|ก\.ย\.|ต\.ค\.|พ\.ย\.|ธ\.ค\.|"
    r"มกราคม|กุมภาพันธ์|มีนาคม|เมษายน|พฤษภาคม|มิถุนายน|กรกฎาคม|สิงหาคม|กันยายน|ตุลาคม|พฤศจิกายน|ธันวาคม)\s*([0-9๐-๙]{4})"
)
_ENG_CE_DATE_RE = re.compile(r"\b(\d{1,2})\s+([A-Za-z]{2,5})\.?\s+(\d{2,4})\b")


def audit_thai_id_and_dates(lines: list[dict]) -> list[AuditSpan]:
    """Cross-check Thai Buddhist-Era (BE) vs English Common-Era (CE) date pairs on bilingual cards/docs.

    Catches glare-truncated or misread CE years (e.g. '31 มี.ค. 2566' paired with '31 NMar. 203' where
    expected CE year is 2566 - 543 = 2023) without ever mutating recognized text.
    """
    be_dates: list[tuple[int, int, int, int, str]] = []
    ce_dates: list[tuple[int, int, int | None, int, str, str]] = []
    for i, l in enumerate(lines):
        t = _norm(l.get("text", ""))
        for m in _THAI_BE_DATE_RE.finditer(t):
            d = int(m.group(1).translate(_THAI_TO_ARABIC))
            mo = _THAI_MONTH_MAP.get(m.group(2))
            yr = int(m.group(3).translate(_THAI_TO_ARABIC))
            if 1 <= d <= 31 and mo and 2450 <= yr <= 2650:
                be_dates.append((i, d, mo, yr, m.group(0)))
        for m in _ENG_CE_DATE_RE.finditer(t):
            d = int(m.group(1))
            mtok = m.group(2).lower()
            mo = _ENG_MONTH_MAP.get(mtok[:3])
            if mo is None:
                for k, v in _ENG_MONTH_MAP.items():
                    if k in mtok:
                        mo = v
                        break
            yr = int(m.group(3))
            if 1 <= d <= 31 and mo is not None:
                ce_dates.append((i, d, mo, yr, m.group(2), m.group(0)))

    if not be_dates or not ce_dates:
        return []

    issues: list[AuditSpan] = []
    for li_ce, d_ce, mo_ce, yr_ce, _mtok, raw_ce in ce_dates:
        cands = [b for b in be_dates if b[1] == d_ce and b[2] == mo_ce]
        if not cands:
            continue
        cb = lines[li_ce]["bbox"]
        ccx, ccy = 0.5 * (cb[0] + cb[2]), 0.5 * (cb[1] + cb[3])
        best_be = min(
            cands,
            key=lambda b: (
                (0.5 * (lines[b[0]]["bbox"][0] + lines[b[0]]["bbox"][2]) - ccx) ** 2
                + (0.5 * (lines[b[0]]["bbox"][1] + lines[b[0]]["bbox"][3]) - ccy) ** 2
            ),
        )
        expected_ce = best_be[3] - 543
        if yr_ce != expected_ce and (yr_ce != expected_ce % 100):
            issues.append(AuditSpan(
                kind="date_be_ce_mismatch",
                severity="high",
                bbox=list(lines[li_ce]["bbox"]),
                text=lines[li_ce]["text"],
                message=(
                    f"BE/CE date mismatch: '{raw_ce}' disagrees with Thai date '{best_be[4]}' "
                    f"(expected CE year {expected_ce}, read '{yr_ce}')"
                ),
                candidates=[[lines[li_ce]["text"], round(float(lines[li_ce].get("char_confidence", 0.0)), 4)]],
                line_id=li_ce,
            ))
    return issues


# ------------------------------------------------------------------ Layer 5: Dual-Engine Verifier (OpenThai2.2 Apache-2.0)
class OpenThai22Verifier:
    """Optional Apache-2.0 secondary line recognizer (`iapp/OpenThai2.2-OCR-Text-20261127`, ~8 MB ONNX)
    used strictly for Dual-Engine Disagreement Flagging — never overwrites primary grounded readings."""

    REPO = "iapp/OpenThai2.2-OCR-Text-20261127"

    def __init__(self, local_dir: str | None = None, threads: int = 0):
        from huggingface_hub import snapshot_download
        from .models import cpu_threads

        cache_dir = local_dir or os.getenv("AKSONOCR_OPENTHAI_DIR")
        if cache_dir and Path(cache_dir).exists() and (Path(cache_dir) / "rec.onnx").exists():
            path = str(Path(cache_dir))
        else:
            kw = {"ignore_patterns": ["dewarp/*", "*.png", "*.jpg", "*.gif"]}
            if cache_dir:
                kw["local_dir"] = cache_dir
            path = snapshot_download(self.REPO, **kw)
        if path not in sys.path:
            sys.path.insert(0, path)
        import importlib
        mod = importlib.import_module("runtime.line_engine")
        self.engine = mod.LineOCR(path, threads=threads or min(cpu_threads(), 8))

    def verify_lines(
        self,
        crops: list[np.ndarray],
        lines: list[dict],
        audits: list[LineAudit],
        risk_gate: float = 0.0,
        disagree_boost: float = 0.35,
        risk_threshold: float = 0.25,
    ) -> None:
        """Run secondary recognizer on numeric or high-risk lines and update LineAudit in-place."""
        target_idx = [
            i for i, a in enumerate(audits)
            if i < len(crops) and (
                (a.has_numeric and (risk_gate <= 0.0 or a.risk_score >= risk_gate))
                or (not lines[i]["text"])
                or (a.risk_score >= max(risk_gate, 0.35))
            )
        ]
        if not target_idx:
            return
        sub_crops = [crops[i] for i in target_idx]
        preds: list[tuple[str, float]] = []
        for s in range(0, len(sub_crops), 128):
            res = self.engine.recognize(sub_crops[s:s + 128])
            for item in res:
                if isinstance(item, tuple):
                    preds.append((str(item[0]), float(item[1]) if len(item) > 1 else 1.0))
                else:
                    preds.append((str(item), 1.0))

        for idx, (ot_text, ot_conf) in zip(target_idx, preds):
            a = audits[idx]
            ak_text = lines[idx]["text"]
            a.verifier_text = ot_text
            ak_ns = strict_num_stream(ak_text)
            ot_ns = strict_num_stream(ot_text)
            either_has_num = a.has_numeric or has_digits(ot_text)
            agrees = ak_ns == ot_ns
            # Syntax-asymmetry guard: OpenThai2.2 frequently misreads clean decimals like '86.06' as '86,06'
            # or '248,000.00' as '248,000,00' (invalid syntax). Do not false-flag when Akson is confident,
            # syntactically valid, and differs ONLY by OT's invalid comma-for-dot swap.
            if (not agrees) and a.has_numeric and a.risk_score < 0.08:
                ak_bad = any(sev == "high" for _, sev, _ in check_numeric_syntax(ak_text))
                ot_bad = any(sev == "high" for _, sev, _ in check_numeric_syntax(ot_text))
                if (not ak_bad) and ot_bad and ak_ns.replace(".", ",") == ot_ns.replace(".", ","):
                    agrees = True
            a.verifier_agrees_num = agrees if either_has_num else None
            if either_has_num and not agrees:
                a.risk_score = round(a.risk_score + disagree_boost, 4)
                a.needs_review = a.needs_review or (a.risk_score >= risk_threshold)
                a.reasons.append(f"dual_disagree:{ak_ns}!={ot_ns}")
                # If Akson has a syntax anomaly and OpenThai2.2 is syntactically valid & confident, propose advisory fix
                sfix = a.suggested_fix
                if sfix is None and ot_conf >= 0.80 and has_digits(ot_text):
                    ak_has_err = any(sev == "high" for _, sev, _ in check_numeric_syntax(ak_text)) or bool(
                        re.search(r"[0-9๐-๙]\.$", ak_text.rstrip())
                    )
                    ot_clean = not check_numeric_syntax(ot_text)
                    if ak_has_err and ot_clean:
                        sfix = ot_text
                        a.suggested_fix = sfix
                a.spans.append(AuditSpan(
                    kind="dual_disagree",
                    severity="high",
                    bbox=list(lines[idx]["bbox"]),
                    text=ak_text,
                    message=f"dual-engine numeric disagreement: Akson='{ak_ns}' vs OpenThai2.2='{ot_ns}'" + (f" -> suggest '{sfix}'" if sfix else ""),
                    candidates=[
                        [ak_text, round(float(lines[idx]["char_confidence"]), 4)],
                        [ot_text, round(float(ot_conf), 4)],
                    ],
                    suggested_fix=sfix,
                    line_id=idx,
                ))
