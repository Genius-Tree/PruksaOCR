"""Unit tests for Phase 1 Verifiable Zero-Halu Audit Engine, XY-Cut reading order, and schema serialization."""
from __future__ import annotations

import cv2
import numpy as np

from aksonocr_lite.audit import (
    CTCAnalyzer,
    audit_table_arithmetic,
    check_numeric_syntax,
    detect_ink_loss,
    materialize_line_audit,
    parse_accounting_number,
    project_x_span_to_quad,
)
from aksonocr_lite.pipeline import xy_cut_order
from aksonocr_lite.schema import Block, Line, Page


def _post(chars: list[str], frames: list[dict[str, float]]) -> np.ndarray:
    p = np.zeros((len(frames), len(chars)), np.float32)
    for t, f in enumerate(frames):
        for c, v in f.items():
            p[t, chars.index(c)] = v
    return p


def test_ctc_analyzer_clean_numeric_passes():
    chars = ["", "1", ",", "2", "5", "0", ".", "8"]
    az = CTCAnalyzer(chars, risk_threshold=0.25)
    p = _post(chars, [
        {"1": 0.99}, {"": 0.99}, {",": 0.98}, {"": 0.99},
        {"2": 0.99}, {"": 0.99}, {"5": 0.99}, {"": 0.99},
        {"0": 0.99}, {"": 0.99}, {".": 0.98}, {"": 0.99},
        {"0": 0.99}, {"": 0.99}, {"0": 0.99},
    ])
    raw = az.analyze(p, "1,250.00")
    assert raw["has_numeric"] is True
    assert raw["needs_review"] is False
    assert raw["risk_score"] < 0.10
    assert raw["raw_spans"] == []


def test_ctc_analyzer_catches_uncertain_dot_comma_and_projects_bbox():
    chars = ["", "1", ",", "2", "5", "0", "."]
    az = CTCAnalyzer(chars, risk_threshold=0.25)
    # Frame 6 is '.' (0.56) vs ',' (0.42) -> margin 0.14!
    p = _post(chars, [
        {"1": 0.99}, {"": 0.99}, {",": 0.98}, {"": 0.99},
        {"2": 0.99}, {"": 0.99}, {".": 0.56, ",": 0.42}, {"": 0.99},
        {"5": 0.99}, {"": 0.99}, {"0": 0.99},
    ])
    raw = az.analyze(p, "1,2.50")
    assert raw["needs_review"] is True
    assert any(s["kind"] == "low_dotcomma_margin" for s in raw["raw_spans"])

    quad = [[100.0, 200.0], [320.0, 200.0], [320.0, 240.0], [100.0, 240.0]]
    la = materialize_line_audit(raw, quad, line_id=3, flipped_180=False)
    dc_span = next(s for s in la.spans if s.kind == "low_dotcomma_margin")
    # Frame 6 of 11 -> u in [6/11, 7/11] -> x in [220, 240]
    assert 215.0 <= dc_span.bbox[0] <= 225.0
    assert 235.0 <= dc_span.bbox[2] <= 245.0
    assert dc_span.candidates[0][0] == "." and dc_span.candidates[1][0] == ","

    # Verify flipped_180 mirrors the x-span to the opposite side of the quad
    b_flip = project_x_span_to_quad(quad, 0.0, 0.1, flipped_180=True)
    assert 295.0 <= b_flip[0] <= 302.0 and 318.0 <= b_flip[2] <= 321.0


def test_ctc_analyzer_catches_silent_blank_dot_drop():
    chars = ["", "5", "7", "1", ",", "9", "8", "2", "6", "."]
    az = CTCAnalyzer(chars, risk_threshold=0.25)
    # Blank frame at index 6 holds '.' runner-up at p=0.14 while greedy outputs '571,98256'
    p = _post(chars, [
        {"5": 0.99}, {"7": 0.99}, {"1": 0.99}, {",": 0.99},
        {"9": 0.99}, {"8": 0.99}, {"": 0.85, ".": 0.14}, {"2": 0.99}, {"5": 0.99}, {"6": 0.99},
    ])
    raw = az.analyze(p, "571,98256")
    assert raw["needs_review"] is True
    assert raw["max_blank_dotcomma_alt"] >= 0.13
    kinds = {s["kind"] for s in raw["raw_spans"]}
    assert "blank_dotcomma_drop" in kinds
    assert "format_anomaly" in kinds


def test_ctc_analyzer_flags_empty_recognition_as_high_risk():
    chars = ["", "1", "2"]
    az = CTCAnalyzer(chars, risk_threshold=0.25)
    p = _post(chars, [{"": 0.99}, {"": 0.99}, {"": 0.99}])
    raw = az.analyze(p, "")
    assert raw["risk_score"] == 1.0
    assert raw["needs_review"] is True
    assert raw["raw_spans"][0]["kind"] == "empty_recognition"
    assert raw["raw_spans"][0]["severity"] == "high"


def test_numeric_syntax_rules():
    assert check_numeric_syntax("1,250.00") == []
    assert check_numeric_syntax("08.12.2569") == []
    assert check_numeric_syntax("1.2.3") == []
    assert check_numeric_syntax("๐๘.๑๒.๒๕๖๙") == []

    assert any(c == "multi_dot_amount" for c, _, _ in check_numeric_syntax("687.105.61"))
    assert any(c == "mixed_multi_dot_comma" for c, _, _ in check_numeric_syntax("47,400.453.83"))
    assert any(c == "bad_comma_group" for c, _, _ in check_numeric_syntax("571,98256"))
    assert any(c == "mixed_thai_arabic_digits" for c, _, _ in check_numeric_syntax("๒๕๖9"))
    assert any(c == "possible_comma_as_dot" for c, _, _ in check_numeric_syntax("78.238 บาท"))


def test_ink_loss_detector_catches_unboxed_text_and_ignores_table_grid():
    # White canvas 400x300 with table border lines, one covered text block, and one missed digit block
    img = np.full((300, 400, 3), 255, dtype=np.uint8)
    # Draw table gridlines (must NOT trigger ink_loss)
    cv2.rectangle(img, (20, 20), (380, 260), (20, 20, 20), 2)
    cv2.line(img, (20, 140), (380, 140), (20, 20, 20), 2)
    cv2.line(img, (200, 20), (200, 260), (20, 20, 20), 2)
    # Draw covered text in cell (0, 0)
    cv2.putText(img, "1,250.00", (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)
    # Draw UNCOVERED missed number in cell (1, 1)
    cv2.putText(img, "500.00", (230, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (10, 10, 10), 2)

    blocks = [{"label": "table", "bbox": [20.0, 20.0, 380.0, 260.0]}]
    lines = [{"bbox": [35.0, 62.0, 175.0, 98.0], "text": "1,250.00"}]
    issues = detect_ink_loss(img, blocks, lines)
    assert len(issues) >= 1
    # Uncovered box must fall near (230..340, 180..220), NOT on the covered text or gridlines
    assert any(210 <= sp.bbox[0] <= 260 and 175 <= sp.bbox[1] <= 215 for sp in issues)
    assert all(not (sp.bbox[0] < 180 and sp.bbox[1] < 110) for sp in issues)


def test_accounting_table_arithmetic_valid_and_corrupted():
    assert parse_accounting_number("(1,250.50)") == -1250.50
    assert parse_accounting_number("๑,๒๕๐.๐๐") == 1250.00
    assert parse_accounting_number("2569") is None  # skip 4-digit year

    valid_html = """
    <table>
      <tr><th>รายการ</th><th>จำนวน</th><th>ราคาต่อหน่วย</th><th>จำนวนเงิน</th></tr>
      <tr><td>สินค้า ก</td><td>2</td><td>500.00</td><td>1,000.00</td></tr>
      <tr><td>สินค้า ข</td><td>3</td><td>200.00</td><td>600.00</td></tr>
      <tr><td>ส่วนลด</td><td>1</td><td>(100.00)</td><td>(100.00)</td></tr>
      <tr><td>รวมเป็นเงิน</td><td></td><td></td><td>1,500.00</td></tr>
      <tr><td>ภาษีมูลค่าเพิ่ม 7%</td><td></td><td></td><td>105.00</td></tr>
      <tr><td>รวมทั้งสิ้น</td><td></td><td></td><td>1,605.00</td></tr>
    </table>
    """
    assert audit_table_arithmetic(valid_html, [0.0, 0.0, 500.0, 300.0]) == []

    # Corrupt row 2 amount (600.00 -> 680.00) and VAT (105.00 -> 150.00)
    bad_html = valid_html.replace("600.00", "680.00").replace("105.00", "150.00")
    issues = audit_table_arithmetic(bad_html, [0.0, 0.0, 500.0, 300.0])
    kinds = {sp.kind for sp in issues}
    assert "table_row_math_mismatch" in kinds
    assert "table_math_mismatch" in kinds
    assert "table_vat_mismatch" in kinds

    # Non-additive 'ร้อยละ' (ratio) column with total != 100 must NOT false-flag,
    # whereas additive 'เป้าหมาย' column mismatch MUST still flag!
    ratio_html = """
    <table>
      <tr><th>จังหวัด</th><th>เป้าหมาย</th><th>ผล</th><th>ร้อยละ</th></tr>
      <tr><td>ก</td><td>100</td><td>90</td><td>90.00</td></tr>
      <tr><td>ข</td><td>200</td><td>160</td><td>80.00</td></tr>
      <tr><td>รวม</td><td>300</td><td>250</td><td>83.33</td></tr>
    </table>
    """
    assert audit_table_arithmetic(ratio_html, [0.0, 0.0, 400.0, 200.0]) == []
    ratio_bad = ratio_html.replace("<td>300</td>", "<td>350</td>")
    ratio_issues = audit_table_arithmetic(ratio_bad, [0.0, 0.0, 400.0, 200.0])
    assert len(ratio_issues) == 1 and "col 2" in ratio_issues[0].message


def test_xy_cut_multi_column_reading_order():
    def blk(name, x0, y0, x1, y1):
        return {"name": name, "label": "text", "score": 1.0, "bbox": [x0, y0, x1, y1]}

    blocks = [
        blk("title", 50, 20, 950, 80),
        blk("r1", 520, 120, 950, 200),
        blk("l1", 50, 120, 480, 200),
        blk("r2", 520, 220, 950, 300),
        blk("l2", 50, 220, 480, 300),
        blk("l3", 50, 320, 480, 400),
        blk("r3", 520, 320, 950, 400),
        blk("footer", 50, 440, 950, 490),
    ]
    ordered = [b["name"] for b in xy_cut_order(blocks)]
    assert ordered == ["title", "l1", "l2", "l3", "r1", "r2", "r3", "footer"]

    # Mixed page: Title -> 2-col intro -> Full-width table -> 2-col conclusion
    mixed = [
        blk("title", 50, 20, 950, 70),
        blk("r_top", 520, 100, 950, 170),
        blk("l_top1", 50, 100, 480, 140),
        blk("l_top2", 50, 150, 480, 190),
        blk("table", 50, 220, 950, 350),
        blk("r_bot", 520, 380, 950, 450),
        blk("l_bot", 50, 380, 480, 450),
    ]
    assert [b["name"] for b in xy_cut_order(mixed)] == ["title", "l_top1", "l_top2", "r_top", "table", "l_bot", "r_bot"]


def test_schema_backward_compatible_to_dict():
    p = Page(
        index=0, width=100, height=100, rotation=0, dewarped=False, markdown="ok",
        lines=[Line(text="ok", confidence=0.99, char_confidence=0.99, bbox=[0, 0, 10, 10], poly=[[0, 0], [10, 0], [10, 10], [0, 10]])],
        blocks=[Block(id=0, label="text", bbox=[0, 0, 10, 10], score=0.9, order=0.0, text="ok", line_ids=[0])],
        timings={},
    )
    d = p.to_dict()
    assert "audit_issues" not in d and "audit_summary" not in d
    assert "audit" not in d["lines"][0]
