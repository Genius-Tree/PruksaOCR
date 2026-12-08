"""Unit tests for Phase 4A quick wins: audit calibration, colspan/avg table math, rescue cleanup,
small-crop aspect padding, border-speckle guard, lazy table init, and Apple Silicon threading."""
from __future__ import annotations

import platform
import sys

import numpy as np

from aksonocr_lite.audit import (
    CTCAnalyzer,
    audit_table_arithmetic,
    line_has_mixed_thai_arabic,
)
from aksonocr_lite.models import cpu_threads
from aksonocr_lite.num_h64 import AksonNumH64Verifier
from aksonocr_lite.pipeline import filter_bad_lines, pad_small_crops
from aksonocr_lite.schema import AuditSpan, LineAudit
from aksonocr_lite.table import HybridTableStructure


def test_table_math_colspan_percentage_header_and_average_row():
    # Mirrors Doc D: <th colspan="5">... (ร้อยละ)</th> + row "รวมเฉลี่ย" (must NOT fire false math mismatch)
    html_pct = (
        "<table>"
        "<tr><th rowspan=\"2\">ประเด็น</th><th colspan=\"5\">ระดับความรู้ความเข้าใจ (ร้อยละ)</th></tr>"
        "<tr><th>มากที่สุด</th><th>มาก</th><th>ปานกลาง</th><th>น้อย</th><th>น้อยที่สุด</th></tr>"
        "<tr><td>ข้อ 1</td><td>50.00</td><td>30.00</td><td>15.00</td><td>3.00</td><td>2.00</td></tr>"
        "<tr><td>ข้อ 2</td><td>55.00</td><td>25.86</td><td>18.34</td><td>1.50</td><td>0.00</td></tr>"
        "<tr><td>รวมเฉลี่ย</td><td>52.50</td><td>27.93</td><td>16.67</td><td>2.25</td><td>0.68</td></tr>"
        "</table>"
    )
    assert audit_table_arithmetic(html_pct, [0, 0, 600, 300]) == []

    # Genuine additive total row mismatch MUST still be caught!
    html_bad = (
        "<table>"
        "<tr><th>รายการ</th><th>งบประมาณ (บาท)</th></tr>"
        "<tr><td>ก.</td><td>200,000</td></tr>"
        "<tr><td>ข.</td><td>302,637</td></tr>"
        "<tr><td>รวมทั้งสิ้น</td><td>551,566</td></tr>"
        "</table>"
    )
    issues = audit_table_arithmetic(html_bad, [0, 0, 400, 200])
    assert len(issues) == 1
    assert issues[0].kind == "table_math_mismatch"
    assert "-48,929.00" in issues[0].message


def test_ctc_dash_equivalence_and_non_empty_reasons():
    chars = ["", "1", "2", "-", "–", "ก", " "]
    an = CTCAnalyzer(chars, risk_threshold=0.25)

    # Case 1: '1 - 2' where '-' (0.55) splits probability with en-dash '–' (0.44) -> NOT flagged!
    p = np.zeros((5, len(chars)), dtype=np.float32)
    p[0, 1] = 0.99; p[0, 0] = 0.01  # '1'
    p[1, 6] = 0.99; p[1, 0] = 0.01  # ' '
    p[2, 3] = 0.55; p[2, 4] = 0.44; p[2, 0] = 0.01  # '-' vs '–'
    p[3, 6] = 0.99; p[3, 0] = 0.01  # ' '
    p[4, 2] = 0.99; p[4, 0] = 0.01  # '2'
    out = an.analyze(p, "1 - 2")
    assert out["min_num_margin"] >= 0.95
    assert out["needs_review"] is False

    # Case 2: '-12' where '-' (0.55) splits with '<blank>' (0.44) -> STILL flagged!
    p2 = np.zeros((3, len(chars)), dtype=np.float32)
    p2[0, 3] = 0.55; p2[0, 0] = 0.44; p2[0, 1] = 0.01
    p2[1, 1] = 0.99; p2[1, 0] = 0.01
    p2[2, 2] = 0.99; p2[2, 0] = 0.01
    out2 = an.analyze(p2, "-12")
    assert out2["min_num_margin"] <= 0.15
    assert out2["needs_review"] is True

    # Case 3: Numeric line with a very low-conf Thai char pushing risk >= 0.25 must ALWAYS record a reason
    p3 = np.zeros((3, len(chars)), dtype=np.float32)
    p3[0, 5] = 0.40; p3[0, 0] = 0.35; p3[0, 6] = 0.25  # low-conf 'ก'
    p3[1, 1] = 0.99; p3[1, 0] = 0.01
    p3[2, 2] = 0.99; p3[2, 0] = 0.01
    out3 = an.analyze(p3, "ก12")
    assert out3["needs_review"] is True
    assert len(out3["reasons"]) >= 1


def test_mixed_script_and_verifier_damping_rescue_and_ood_guard():
    assert line_has_mixed_thai_arabic("123 ๔๕") is True
    assert line_has_mixed_thai_arabic("123.45") is False
    assert line_has_mixed_thai_arabic("๑๒๓.๔๕") is False

    class _StubEngine:
        def __init__(self, outputs):
            self._outputs = outputs

        def recognize_detailed(self, crops, collect_audit=True):
            return self._outputs[:len(crops)]

    def _mk_verifier(outputs):
        v = object.__new__(AksonNumH64Verifier)
        v.engine = _StubEngine(outputs)
        return v

    dummy_crop = np.full((24, 60, 3), 255, dtype=np.uint8)

    # 1) Dual-agreement risk damping: H48 uncertain on dot (risk=0.40), H64 confirms '63.41' at 0.99/0.99
    lines = [{"text": "63.41", "confidence": 0.90, "char_confidence": 0.95, "bbox": [0, 0, 50, 20], "_line_id": 0}]
    audits = [LineAudit(
        risk_score=0.40, needs_review=True, has_numeric=True,
        min_char_conf=0.70, min_margin=0.60, min_num_conf=0.95,
        min_num_margin=0.95, min_dotcomma_margin=0.60,
        max_blank_num_alt=0.0, max_blank_dotcomma_alt=0.0,
        reasons=["low_dotcomma_margin:0.60"],
        spans=[AuditSpan(kind="low_dotcomma_margin", severity="medium", bbox=[10, 0, 20, 20], text=".")],
    )]
    v = _mk_verifier([{
        "text": "63.41", "confidence": 0.98, "char_confidence": 0.99,
        "audit": {"risk_score": 0.01, "min_num_margin": 0.99, "min_dotcomma_margin": 0.99},
    }])
    dis = v.verify_lines([dummy_crop], lines, audits, risk_threshold=0.25, numeric_rescue=False)
    assert dis == 0
    assert audits[0].verifier_agrees_num is True
    assert audits[0].needs_review is False
    assert audits[0].risk_score < 0.25

    # 2) Blank-frame dropped-decimal rescue ('714' -> '7.14') + post-rescue state cleanup
    lines_r = [{"text": "714", "confidence": 0.95, "char_confidence": 0.98, "bbox": [0, 0, 40, 20], "_line_id": 1}]
    audits_r = [LineAudit(
        risk_score=0.585, needs_review=True, has_numeric=True,
        min_char_conf=0.98, min_margin=0.98, min_num_conf=0.98,
        min_num_margin=0.98, min_dotcomma_margin=1.0,
        max_blank_num_alt=0.39, max_blank_dotcomma_alt=0.39,
        reasons=["blank_dotcomma_drop:0.39"],
        spans=[AuditSpan(kind="blank_dotcomma_drop", severity="high", bbox=[12, 0, 16, 20], text="")],
    )]
    v_r = _mk_verifier([{
        "text": "7.14", "confidence": 0.99, "char_confidence": 0.995,
        "audit": {"risk_score": 0.01, "min_num_margin": 0.99, "min_dotcomma_margin": 0.99},
    }])
    # Strict mode: keeps '714', sets suggested_fix='7.14'
    import copy
    l_strict, a_strict = copy.deepcopy(lines_r), copy.deepcopy(audits_r)
    dis_s = v_r.verify_lines([dummy_crop], l_strict, a_strict, risk_threshold=0.25, numeric_rescue=False)
    assert dis_s == 1
    assert l_strict[0]["text"] == "714"
    assert a_strict[0].suggested_fix == "7.14"

    # Opt-in rescue mode: rescues '7.14', clears needs_review, prunes stale H48 span, logs numeric_rescued
    dis_r = v_r.verify_lines([dummy_crop], lines_r, audits_r, risk_threshold=0.25, numeric_rescue=True)
    assert dis_r == 0
    assert lines_r[0]["text"] == "7.14"
    assert audits_r[0].needs_review is False
    assert [sp.kind for sp in audits_r[0].spans] == ["numeric_rescued"]

    # 3) Cross-token stray Thai digit OOD guard (e.g. colored ID label 'Date of Issue' vs H64 'Date of ๙ssue')
    lines_ood = [{"text": "Date of Issue", "confidence": 0.60, "char_confidence": 0.80, "bbox": [0, 0, 100, 20], "_line_id": 2}]
    audits_ood = [LineAudit(
        risk_score=0.40, needs_review=True, has_numeric=False,
        min_char_conf=0.60, min_margin=0.60, min_num_conf=1.0,
        min_num_margin=1.0, min_dotcomma_margin=1.0,
        max_blank_num_alt=0.0, max_blank_dotcomma_alt=0.0,
    )]
    v_ood = _mk_verifier([{
        "text": "Date of ๙ssue", "confidence": 0.70, "char_confidence": 0.78,
        "audit": {"risk_score": 0.30, "min_num_margin": 0.70, "min_dotcomma_margin": 1.0},
    }])
    assert v_ood.verify_lines([dummy_crop], lines_ood, audits_ood, risk_threshold=0.25) == 0
    assert audits_ood[0].verifier_agrees_num is None


def test_pad_small_crops_and_border_speckle_filter():
    # Normal lines (h=24) + tiny isolated dash (8x6) + wide short chart label (65x10)
    bboxes = [
        [100, 100, 300, 124],
        [100, 140, 280, 164],
        [100, 180, 260, 204],
        [400, 145, 408, 151],  # tiny centered dash (bw=8 < 0.85*24, bh=6 < 0.65*24) -> padded to h=24!
        [100, 300, 165, 310],  # wide chart label (bw=65 >= 0.85*24) -> untouched!
    ]
    crops = [np.full((int(b[3] - b[1]), int(b[2] - b[0]), 3), 245, dtype=np.uint8) for b in bboxes]
    padded = pad_small_crops(crops, bboxes)
    assert padded[0].shape == crops[0].shape
    assert padded[3].shape[0] == 24 and padded[3].shape[1] > crops[3].shape[1]
    assert padded[4].shape == crops[4].shape

    # Border speckle guard drops low-conf tiny edge noise but keeps crisp corner page number
    lines = [
        {"text": "บรรทัดปกติ 1", "bbox": [100, 100, 400, 124], "char_confidence": 0.99},
        {"text": "บรรทัดปกติ 2", "bbox": [100, 140, 400, 164], "char_confidence": 0.99},
        {"text": "บรรทัดปกติ 3", "bbox": [100, 180, 400, 204], "char_confidence": 0.99},
        {"text": "9", "bbox": [4, 500, 14, 510], "char_confidence": 0.32},      # margin speckle -> DROP
        {"text": "48", "bbox": [1575, 10, 1595, 22], "char_confidence": 0.96},  # crisp page num -> KEEP
    ]
    kept = filter_bad_lines(lines, page_wh=(1600, 2200))
    assert [l["text"] for l in kept] == ["บรรทัดปกติ 1", "บรรทัดปกติ 2", "บรรทัดปกติ 3", "48"]


def test_lazy_table_init_and_apple_pcore_threads():
    hts = HybridTableStructure(mode="slanext", device="cpu", use_wired_grid=True, use_cell_det=True)
    # Must open ZERO neural sessions on construction
    assert hts._cls is None
    assert hts._slanext_w is None
    assert hts._slanext_wl is None
    assert hts._cell_det_w is None
    assert hts._cell_det_wl is None

    if sys.platform == "darwin" and platform.machine() == "arm64":
        assert 1 <= cpu_threads() <= 8
