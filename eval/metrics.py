"""Metrics for Verifiable Zero-Halu Thai OCR:
- Overall CER / exact match (Thai NFC + sara-am normalized)
- Numeric + decimal (.) + comma (,) fidelity (Num-Stream EM, Num-Token F1/EM, granular confusion taxonomy)
- Hallucination / repetition-loop detection
- Selective prediction / Error-Catch metrics (AURC, AUROC, AUPRC, Recall@ReviewBudget, ReviewRate@Recall, ECE)
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from typing import Iterable, Sequence

try:
    import edlib
except ImportError:  # pragma: no cover - pure-Python fallback when edlib is not installed
    edlib = None
import numpy as np

ARABIC_DIGITS = set("0123456789")
THAI_DIGITS = set("๐๑๒๓๔๕๖๗๘๙")
ALL_DIGITS = ARABIC_DIGITS | THAI_DIGITS
NUM_PUNCT = set(".,-%/฿$()")
NUM_STREAM_CHARS = ALL_DIGITS | set(".,-%/฿")
DOT_COMMA = set(".,")
DASH_CHARS = set("-–—−")

# Matches structured financial/numeric tokens: e.g. 1,234,567.89, -12.50%, (1,000.00), ๒๕๖๙, 12/08/2569
_NUM_TOKEN_RE = re.compile(
    r"(?<!\w)(?:[฿$\-(])?[0-9๐-๙]+(?:[.,/:-][0-9๐-๙]+)*(?:[)%])?(?!\w)"
)
_DIGIT_SPAN_RE = re.compile(r"[0-9๐-๙][0-9๐-๙.,]*[0-9๐-๙]|[0-9๐-๙]")
_REPEATED_NGRAM_RE = re.compile(r"(.{4,20})\1{3,}")

# Numeric format anomaly detectors (deterministic, zero-ML)
_BAD_COMMA_GROUP_RE = re.compile(
    r"(?<![0-9๐-๙])(?:"
    r"[0-9๐-๙]{4,},[0-9๐-๙]"             # e.g. 1234,567 (4+ digits before first comma)
    r"|[0-9๐-๙]+,[0-9๐-๙]{1,2}(?![0-9๐-๙])"  # e.g. 1,23 or 1,2 (fewer than 3 digits after comma)
    r"|[0-9๐-๙]+,[0-9๐-๙]{4,}"           # e.g. 1,2345 (more than 3 digits after comma)
    r"|[0-9๐-๙]+,[0-9๐-๙]{1,2}\."        # e.g. 1,23.00 (bad comma group before decimal)
    r"|[0-9๐-๙]+\.[0-9๐-๙]*,"            # e.g. 1.234,56 (comma after decimal in Thai doc)
    r"|[0-9๐-๙]+\.[0-9๐-๙]*\."           # e.g. 12.34.56 (wait: skip dates/versions handled separately)
    r")"
)
_DOUBLE_DOT_COMMA_RE = re.compile(r"[.,]{2,}")
# Strict date (DD.MM.YYYY / DD.MM.YY) or short section numbering (1.2.3 where every part <= 2 digits)
_DATE_OR_SECTION_RE = re.compile(
    r"^(?:\d{1,2}\.\d{1,2}\.(?:\d{2}|\d{4})|\d{1,2}(?:\.\d{1,2}){2,4})$"
)
_THAI_DATE_OR_SECTION_RE = re.compile(
    r"^(?:[๐-๙]{1,2}\.[๐-๙]{1,2}\.(?:[๐-๙]{2}|[๐-๙]{4})|[๐-๙]{1,2}(?:\.[๐-๙]{1,2}){2,4})$"
)


def norm_text(s: str) -> str:
    """Standard Thai OCR text normalization (matches bench/lines_score.py)."""
    s = unicodedata.normalize("NFC", s or "").replace("\u0e4d\u0e32", "\u0e33")
    return re.sub(r"\s+", " ", s).strip()


def norm_nospace(s: str) -> str:
    return norm_text(s).replace(" ", "")


def extract_num_stream(s: str) -> str:
    """Keep digits and numeric punctuation (.,-%/฿) in order, normalizing common dash variants separately."""
    s = norm_text(s)
    return "".join(ch for ch in s if ch in NUM_STREAM_CHARS)


def extract_strict_num_stream(s: str) -> str:
    """Strict stream of ONLY digits (Arabic + Thai) plus '.' and ',' — the core accounting fidelity target."""
    s = norm_text(s)
    return "".join(ch for ch in s if ch in ALL_DIGITS or ch in DOT_COMMA)


def extract_num_tokens(s: str) -> list[str]:
    """Extract numeric/amount spans like 1,250.00, 0.50, 2569."""
    return _DIGIT_SPAN_RE.findall(norm_text(s))


def has_numeric_format_anomaly(text: str) -> tuple[bool, list[str]]:
    """Deterministic sanity checks for financial/accounting numeric syntax errors.

    Returns (is_anomalous, reasons). Conservative by design so valid dates/section numbers
    (e.g. 1.2.3 or 08.12.2569) are not falsely flagged.
    """
    reasons: list[str] = []
    t = norm_text(text)
    if not any(ch in ALL_DIGITS for ch in t):
        return False, reasons

    for tok in _DIGIT_SPAN_RE.findall(t):
        has_ar = any(c in ARABIC_DIGITS for c in tok)
        has_th = any(c in THAI_DIGITS for c in tok)
        if has_ar and has_th:
            reasons.append(f"mixed_thai_arabic_digits:{tok}")
        if _DOUBLE_DOT_COMMA_RE.search(tok):
            reasons.append(f"double_punct:{tok}")
            continue
        if "," in tok:
            if "." in tok:
                parts = tok.split(".")
                if len(parts) > 2:
                    reasons.append(f"mixed_multi_dot_comma:{tok}")
                    continue
                int_part, frac_part = parts
                if "," in frac_part:
                    reasons.append(f"comma_in_decimal:{tok}")
                    continue
            else:
                int_part = tok
            groups = int_part.split(",")
            if len(groups[0]) == 0 or len(groups[0]) > 3:
                reasons.append(f"bad_leading_comma_group:{tok}")
            elif any(len(g) != 3 for g in groups[1:]):
                reasons.append(f"bad_comma_group:{tok}")
        elif tok.count(".") >= 2 and not (_DATE_OR_SECTION_RE.match(tok) or _THAI_DATE_OR_SECTION_RE.match(tok)):
            reasons.append(f"multi_dot_amount:{tok}")
        elif tok.count(".") == 1:
            int_part, frac_part = tok.split(".")
            if len(int_part) <= 3 and len(frac_part) == 3 and int_part not in ("0", "๐"):
                reasons.append(f"possible_comma_as_dot:{tok}")
    return bool(reasons), reasons


def _sub_cost(rc: str, hc: str) -> float:
    """Tie-breaking substitution cost (within 0.05 of 1.0 so total edit count stays minimal)."""
    if rc == hc:
        return 0.0
    # Prefer digit<->digit and dot<->comma substitutions over digit<->punct when edit distance ties
    if (rc in ALL_DIGITS and hc in ALL_DIGITS) or (rc in DOT_COMMA and hc in DOT_COMMA):
        return 1.0
    if (rc in ALL_DIGITS) != (hc in ALL_DIGITS):
        return 1.05
    return 1.02


def _refine_island(r_sub: str, h_sub: str) -> list[tuple[str, str, str]]:
    """Weighted minimal-edit alignment on a small mismatch/indel island for accurate digit/punct attribution."""
    m, n = len(r_sub), len(h_sub)
    if m == 0:
        return [("I", "", c) for c in h_sub]
    if n == 0:
        return [("D", c, "") for c in r_sub]
    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    bt = [[""] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = float(i)
        bt[i][0] = "D"
    for j in range(1, n + 1):
        dp[0][j] = float(j)
        bt[0][j] = "I"
    for i in range(1, m + 1):
        rc = r_sub[i - 1]
        for j in range(1, n + 1):
            hc = h_sub[j - 1]
            c_sub = dp[i - 1][j - 1] + _sub_cost(rc, hc)
            c_del = dp[i - 1][j] + 1.0
            c_ins = dp[i][j - 1] + 1.0
            if c_sub <= c_del and c_sub <= c_ins:
                dp[i][j] = c_sub
                bt[i][j] = "=" if rc == hc else "X"
            elif c_del <= c_ins:
                dp[i][j] = c_del
                bt[i][j] = "D"
            else:
                dp[i][j] = c_ins
                bt[i][j] = "I"
    ops: list[tuple[str, str, str]] = []
    i, j = m, n
    while i > 0 or j > 0:
        op = bt[i][j]
        if op in ("=", "X"):
            ops.append((op, r_sub[i - 1], h_sub[j - 1]))
            i -= 1
            j -= 1
        elif op == "D":
            ops.append(("D", r_sub[i - 1], ""))
            i -= 1
        else:
            ops.append(("I", "", h_sub[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def _align_ops(ref: str, hyp: str) -> list[tuple[str, str, str]]:
    """Return list of (op, ref_char, hyp_char) using edlib global NW alignment + semantic tie-breaking.
    op in {'=', 'X', 'I', 'D'} where:
      'I' = character in hyp not in ref (insertion / hallucination)
      'D' = character in ref missing from hyp (deletion / drop)
      'X' = substitution ref_char -> hyp_char
    """
    if ref == hyp:
        return [("=", c, c) for c in ref]
    if not ref:
        return [("I", "", c) for c in hyp]
    if not hyp:
        return [("D", c, "") for c in ref]
    if edlib is not None:
        res = edlib.align(hyp, ref, mode="NW", task="path")
        cigar = res["cigar"]
        raw_ops: list[tuple[str, str, str]] = []
        i_ref = i_hyp = 0
        for count_s, op in re.findall(r"(\d+)([=XID])", cigar):
            n = int(count_s)
            if op in ("=", "X"):
                for _ in range(n):
                    raw_ops.append((op, ref[i_ref], hyp[i_hyp]))
                    i_ref += 1
                    i_hyp += 1
            elif op == "I":
                for _ in range(n):
                    raw_ops.append(("I", "", hyp[i_hyp]))
                    i_hyp += 1
            elif op == "D":
                for _ in range(n):
                    raw_ops.append(("D", ref[i_ref], ""))
                    i_ref += 1
    else:
        raw_ops = _py_nw_align(ref, hyp)

    # Refine small contiguous error islands so digit<->digit beats digit<->punct on equal-cost ties
    out: list[tuple[str, str, str]] = []
    idx = 0
    while idx < len(raw_ops):
        if raw_ops[idx][0] == "=":
            out.append(raw_ops[idx])
            idx += 1
            continue
        end = idx
        while end < len(raw_ops) and raw_ops[end][0] != "=":
            end += 1
        island = raw_ops[idx:end]
        if 1 < len(island) <= 24:
            r_sub = "".join(rc for _, rc, _ in island if rc)
            h_sub = "".join(hc for _, _, hc in island if hc)
            out.extend(_refine_island(r_sub, h_sub))
        else:
            out.extend(island)
        idx = end
    return out


def _py_nw_align(ref: str, hyp: str) -> list[tuple[str, str, str]]:
    """Pure-Python global Levenshtein alignment fallback when `edlib` is not installed."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        rc = ref[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == hyp[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)
    ops: list[tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if ref[i - 1] == hyp[j - 1] else 1):
            ops.append(("=" if ref[i - 1] == hyp[j - 1] else "X", ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("D", ref[i - 1], ""))
            i -= 1
        else:
            ops.append(("I", "", hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def edit_distance(ref: str, hyp: str) -> int:
    if ref == hyp:
        return 0
    if edlib is not None:
        return int(edlib.align(hyp, ref, mode="NW")["editDistance"])
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, hc in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if rc == hc else 1))
        prev = cur
    return prev[-1]


def classify_numeric_errors(ref: str, hyp: str) -> dict:
    """Detailed confusion breakdown for digits, '.', ',', dashes on one (ref, hyp) pair."""
    r = norm_nospace(ref)
    h = norm_nospace(hyp)
    ops = _align_ops(r, h)
    counts: Counter[str] = Counter()
    digit_pairs: Counter[str] = Counter()
    all_pairs: Counter[str] = Counter()

    for op, rc, hc in ops:
        if op == "=":
            continue
        all_pairs[f"{rc or '∅'}->{hc or '∅'}"] += 1
        if op == "X":
            if rc == "." and hc == ",":
                counts["dot_to_comma"] += 1
            elif rc == "," and hc == ".":
                counts["comma_to_dot"] += 1
            elif rc in ALL_DIGITS and hc in ALL_DIGITS:
                if (rc in ARABIC_DIGITS) != (hc in ARABIC_DIGITS):
                    counts["thai_arabic_digit_swap"] += 1
                else:
                    counts["digit_sub"] += 1
                digit_pairs[f"{rc}->{hc}"] += 1
            elif rc in ALL_DIGITS or hc in ALL_DIGITS:
                counts["digit_nondigit_sub"] += 1
                digit_pairs[f"{rc}->{hc}"] += 1
            elif rc in DOT_COMMA or hc in DOT_COMMA:
                counts["dotcomma_other_sub"] += 1
            elif rc in DASH_CHARS and hc in DASH_CHARS:
                counts["dash_variant"] += 1
        elif op == "D":
            if rc == ".":
                counts["drop_dot"] += 1
            elif rc == ",":
                counts["drop_comma"] += 1
            elif rc in ALL_DIGITS:
                counts["digit_drop"] += 1
                digit_pairs[f"{rc}->∅"] += 1
        elif op == "I":
            if hc == ".":
                counts["ins_dot"] += 1
            elif hc == ",":
                counts["ins_comma"] += 1
            elif hc in ALL_DIGITS:
                counts["digit_ins"] += 1
                digit_pairs[f"∅->{hc}"] += 1

    r_strict = extract_strict_num_stream(ref)
    h_strict = extract_strict_num_stream(hyp)
    r_tokens = extract_num_tokens(ref)
    h_tokens = extract_num_tokens(hyp)

    # Hallucination check: loop or length explosion or phantom digits when ref has none
    has_loop = bool(_REPEATED_NGRAM_RE.search(h)) and not bool(_REPEATED_NGRAM_RE.search(r))
    len_explosion = len(h) > max(2 * len(r) + 8, 25)
    phantom_digits = (len(r_strict) == 0 and len(h_strict) >= 2) or (
        counts["digit_ins"] >= 2 and counts["digit_ins"] > len(r_strict) * 0.5
    )

    return {
        "ed": sum(1 for op, _, _ in ops if op != "="),
        "ref_len": len(r),
        "exact_nospace": r == h,
        "has_ref_digits": any(c in ALL_DIGITS for c in r),
        "strict_num_exact": r_strict == h_strict,
        "strict_num_ed": edit_distance(r_strict, h_strict),
        "strict_num_len": len(r_strict),
        "num_tokens_ref": r_tokens,
        "num_tokens_hyp": h_tokens,
        "counts": counts,
        "digit_pairs": digit_pairs,
        "all_pairs": all_pairs,
        "hallucinated": has_loop or len_explosion or phantom_digits,
        "has_loop": has_loop,
    }


def evaluate_predictions(refs: Sequence[str], hyps: Sequence[str]) -> dict:
    """Aggregate OCR + numeric/punctuation + hallucination metrics over a dataset."""
    assert len(refs) == len(hyps)
    n = len(refs)
    if n == 0:
        return {}

    total_ed = total_ref_len = 0
    exact = exact_ns = 0
    num_lines = num_strict_exact = num_strict_ed = num_strict_len = 0
    num_tok_tp = num_tok_ref = num_tok_hyp = 0
    hallucinated = loops = 0

    agg_counts: Counter[str] = Counter()
    agg_digit_pairs: Counter[str] = Counter()
    agg_all_pairs: Counter[str] = Counter()
    per_line_any_err: list[bool] = []
    per_line_num_err: list[bool] = []
    per_line_has_num: list[bool] = []

    for ref, hyp in zip(refs, hyps):
        rn, hn = norm_text(ref), norm_text(hyp)
        if rn == hn:
            exact += 1
        d = classify_numeric_errors(ref, hyp)
        total_ed += d["ed"]
        total_ref_len += d["ref_len"]
        if d["exact_nospace"]:
            exact_ns += 1
        agg_counts += d["counts"]
        agg_digit_pairs += d["digit_pairs"]
        agg_all_pairs += d["all_pairs"]

        if d["hallucinated"]:
            hallucinated += 1
        if d["has_loop"]:
            loops += 1

        has_num = d["has_ref_digits"] or bool(extract_strict_num_stream(hyp))
        num_err = not d["strict_num_exact"]
        per_line_any_err.append(not d["exact_nospace"])
        per_line_num_err.append(num_err)
        per_line_has_num.append(has_num)

        if has_num:
            num_lines += 1
            if d["strict_num_exact"]:
                num_strict_exact += 1
            num_strict_ed += d["strict_num_ed"]
            num_strict_len += d["strict_num_len"]
            rc = Counter(d["num_tokens_ref"])
            hc = Counter(d["num_tokens_hyp"])
            num_tok_tp += sum((rc & hc).values())
            num_tok_ref += sum(rc.values())
            num_tok_hyp += sum(hc.values())

    prec = num_tok_tp / max(num_tok_hyp, 1)
    rec = num_tok_tp / max(num_tok_ref, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    return {
        "n_lines": n,
        "cer_pct": round(100.0 * total_ed / max(total_ref_len, 1), 4),
        "exact_pct": round(100.0 * exact / n, 2),
        "exact_nospace_pct": round(100.0 * exact_ns / n, 2),
        "n_num_lines": num_lines,
        "num_stream_em_pct": round(100.0 * num_strict_exact / max(num_lines, 1), 2),
        "num_stream_cer_pct": round(100.0 * num_strict_ed / max(num_strict_len, 1), 4),
        "num_token_f1_pct": round(100.0 * f1, 2),
        "num_token_precision_pct": round(100.0 * prec, 2),
        "num_token_recall_pct": round(100.0 * rec, 2),
        "hallucination_rate_pct": round(100.0 * hallucinated / n, 3),
        "loop_count": loops,
        "numeric_error_breakdown": dict(agg_counts.most_common()),
        "top_digit_confusions": dict(agg_digit_pairs.most_common(15)),
        "top_all_confusions": dict(agg_all_pairs.most_common(15)),
        "_per_line_any_err": np.array(per_line_any_err, dtype=bool),
        "_per_line_num_err": np.array(per_line_num_err, dtype=bool),
        "_per_line_has_num": np.array(per_line_has_num, dtype=bool),
    }


def selective_prediction_metrics(
    risk_scores: Sequence[float],
    is_error: Sequence[bool],
    budgets: Iterable[float] = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20),
    target_recalls: Iterable[float] = (0.80, 0.90, 0.95, 0.99),
) -> dict:
    """Evaluate how well `risk_scores` (higher = more likely wrong) catches actual errors.

    Metrics:
    - auroc: ranking quality of risk score (1.0 = perfect separation)
    - auprc: precision-recall AUC for error detection
    - aurc_pct: Area Under Risk-Coverage curve (lower = better; 0.0 = oracle if errors -> 0)
    - recall_at_budget: fraction of all errors caught when reviewing top B% riskiest items
    - residual_err_at_budget: error rate remaining on the auto-accepted (100 - B)% items
    - review_rate_for_recall: minimum % of items to review to catch >= R% of all errors
    """
    scores = np.asarray(risk_scores, dtype=np.float64)
    errs = np.asarray(is_error, dtype=bool)
    n = len(scores)
    n_err = int(errs.sum())
    if n == 0:
        return {}
    if n_err == 0:
        return {"n": n, "n_errors": 0, "base_error_rate_pct": 0.0}

    # Sort highest risk FIRST (descending risk) -> flagged first
    # Deterministic tie-breaking by index so results are reproducible
    order_desc = np.argsort(-scores, kind="mergesort")
    errs_desc = errs[order_desc]
    cum_caught = np.cumsum(errs_desc)

    # Sort lowest risk FIRST (ascending risk) -> auto-accepted first (for Risk-Coverage curve)
    errs_asc = errs[order_desc[::-1]]
    cum_acc_err = np.cumsum(errs_asc)
    coverages = np.arange(1, n + 1, dtype=np.float64) / n
    risks = cum_acc_err / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(risks))  # integral of risk(c) dc over c in (0, 1]
    # Oracle AURC (lower bound given base error rate)
    oracle_errs = np.concatenate([np.zeros(n - n_err), np.ones(n_err)])
    oracle_aurc = float(np.mean(np.cumsum(oracle_errs) / np.arange(1, n + 1)))

    # Exact AUROC (handling ties with average ranks via Mann-Whitney U)
    n_pos, n_neg = n_err, n - n_err
    if n_neg > 0:
        # Rank scores ascending; ties get average rank
        idx_s = np.argsort(scores, kind="mergesort")
        s_sorted = scores[idx_s]
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and s_sorted[j] == s_sorted[i]:
                j += 1
            ranks[idx_s[i:j]] = 0.5 * (i + j - 1) + 1.0
            i = j
        sum_pos_ranks = float(ranks[errs].sum())
        auroc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    else:
        auroc = 1.0

    # AUPRC (step-wise average precision)
    prec_at_k = cum_caught / np.arange(1, n + 1, dtype=np.float64)
    auprc = float(prec_at_k[errs_desc].mean())

    recall_at_budget = {}
    residual_err_at_budget = {}
    for b in budgets:
        k = max(1, min(n, int(round(b * n))))
        caught = int(cum_caught[k - 1])
        key = f"{int(round(b * 100))}%"
        recall_at_budget[key] = round(100.0 * caught / n_err, 2)
        rem_n = n - k
        rem_err = n_err - caught
        residual_err_at_budget[key] = round(100.0 * rem_err / max(rem_n, 1), 3) if rem_n > 0 else 0.0

    review_for_recall = {}
    for r in target_recalls:
        need = int(math.ceil(r * n_err))
        pos = int(np.searchsorted(cum_caught, need, side="left"))
        key = f"{int(round(r * 100))}%"
        review_for_recall[key] = round(100.0 * min(pos + 1, n) / n, 2)

    return {
        "n": n,
        "n_errors": n_err,
        "base_error_rate_pct": round(100.0 * n_err / n, 3),
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "aurc_pct": round(100.0 * aurc, 4),
        "excess_aurc_pct": round(100.0 * (aurc - oracle_aurc), 4),
        "recall_at_review_budget": recall_at_budget,
        "residual_error_at_review_budget": residual_err_at_budget,
        "review_rate_for_recall": review_for_recall,
    }


def expected_calibration_error(confidences: Sequence[float], is_correct: Sequence[bool], n_bins: int = 15) -> float:
    """ECE (lower is better): measures if confidence == empirical accuracy."""
    c = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(is_correct, dtype=np.float64)
    if len(c) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (c >= lo) & (c <= hi if i == n_bins - 1 else c < hi)
        if not mask.any():
            continue
        ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(c[mask].mean()))
    return round(100.0 * ece, 3)
