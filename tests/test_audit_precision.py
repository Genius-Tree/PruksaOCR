"""Audit precision: a flag a reviewer opens must be worth opening.

Every case here is a false alarm (or a vague one) seen on real Thai budget tables, rebuilt with
made-up figures: sectioned tables with derived columns (ร้อยละ, คงเหลือ), footnoted cells and
subtotals that happen to sit near 100.
"""
from types import SimpleNamespace

import numpy as np

from aksonocr_lite.audit import CTCAnalyzer, audit_table_arithmetic, parse_accounting_number, parse_percentage_number

BBOX = [0.0, 0.0, 900.0, 400.0]


def _row(label, *cells):
    return "<tr><td>" + label + "</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"


def budget_table(remaining_b="-500.00", equipment_left="-950.00*", construction_left="3,600.00"):
    """Two sections, each with its own รวม, then รวม (1+2). คงเหลือ = งบประมาณ - ค่าใช้จ่าย on every row."""
    return (
        "<table>"
        '<tr><th rowspan="2">รายการ</th><th colspan="4">ปี 2553</th></tr>'
        "<tr><th>งบประมาณ</th><th>ค่าใช้จ่าย</th><th>ร้อยละ</th><th>คงเหลือ</th></tr>"
        '<tr><td colspan="5">1. เงินจ่ายขาด</td></tr>'
        + _row("- ค่าวัสดุ", "10,000.00", "9,000.00", "90.00", "1,000.00")
        + _row("- ค่าจ้าง", "20,000.00", "20,500.00", "102.50", remaining_b)
        + _row("- ค่าใช้สอย", "30,000.00", "12,000.00", "40.00", "18,000.00")
        + _row("รวม", "60,000.00", "41,500.00", "69.17", "18,500.00")
        + '<tr><td colspan="5">2. เงินหมุนเวียน</td></tr>'
        + _row("- ค่าสิ่งก่อสร้าง", "4,500.00", "900.00", "20.00", construction_left)
        + _row("- ค่าครุภัณฑ์", "10,500.00", "11,450.00", "109.05", equipment_left)
        # 12,350 / 15,000 = 82.33, but print a subtotal near 100 the way a nearly-spent section would
        + _row("รวม", "15,000.00", "12,350.00", "99.57", "2,650.00")
        + _row("รวม (1+2)", "75,000.00", "53,850.00", "71.80", "21,150.00")
        + "</table>"
    )


def test_footnote_marker_does_not_hide_a_number():
    assert parse_accounting_number("-950.00*") == -950.00
    assert parse_accounting_number("† 1,200") == 1200.0
    assert parse_accounting_number("๑,๒๕๐.๐๐**") == 1250.0
    assert parse_percentage_number("12.50*") == 12.50
    assert parse_accounting_number("*") is None
    assert parse_accounting_number("2*3") is None  # an expression, not a footnote


def test_consistent_sectioned_budget_table_raises_nothing():
    # Before: the footnoted '-950.00*' dropped out of its section, so the section total was compared with every
    # row above it; and the ร้อยละ subtotal 99.57 was taken for a column that must add up to 100.
    assert audit_table_arithmetic(budget_table(), BBOX) == []


def test_derived_percentage_column_is_not_summed_without_proof():
    html = (
        "<table>"
        "<tr><th>รายการ</th><th>งบประมาณ</th><th>ร้อยละ</th></tr>"
        + _row("ก", "3,450,425.00", "99.87")
        + _row("ข", "41,700.00", "74.82")
        + _row("รวม", "3,492,125.00", "99.57")
        + "</table>"
    )
    assert audit_table_arithmetic(html, [0.0, 0.0, 400.0, 200.0]) == []

    # Every item fully spent: 100 + 100 is not a broken total of 100
    spent = html.replace("99.87", "100.00").replace("74.82", "100.00").replace("99.57", "100.00")
    assert audit_table_arithmetic(spent, [0.0, 0.0, 400.0, 200.0]) == []


def test_percentage_column_shown_to_add_up_is_still_checked():
    def shares(second_total):
        return (
            "<table>"
            "<tr><th>กลุ่ม</th><th>ร้อยละ</th></tr>"
            + _row("ก", "60.00") + _row("ข", "40.00") + _row("รวม", "100.00")
            + _row("ค", "35.00") + _row("ง", "65.00") + _row("รวม", second_total)
            + "</table>"
        )
    assert audit_table_arithmetic(shares("100.00"), [0.0, 0.0, 300.0, 300.0]) == []
    issues = audit_table_arithmetic(shares("108.00"), [0.0, 0.0, 300.0, 300.0])
    assert [sp.kind for sp in issues] == ["table_math_mismatch"]
    assert "col 2 row 7" in issues[0].message


def test_unreadable_figure_means_no_verdict():
    # The audit cannot know what '3,6 00.00 (ประมาณ)' is worth, so it cannot say the total is wrong.
    # (Layers 1-3 are the ones that report a figure they could not read.)
    assert audit_table_arithmetic(budget_table(construction_left="3,6 00.00 (ประมาณ)"), BBOX) == []


def test_single_item_section_matches_its_own_total():
    html = (
        "<table>"
        "<tr><th>รายการ</th><th>จำนวนเงิน</th></tr>"
        + _row("ก", "1,000.00") + _row("ข", "2,000.00") + _row("รวม", "3,000.00")
        + _row("ค", "10,500.00") + _row("รวม", "10,500.00")
        + _row("รวมทั้งสิ้น", "13,500.00")
        + "</table>"
    )
    assert audit_table_arithmetic(html, [0.0, 0.0, 300.0, 300.0]) == []


def test_one_wrong_cell_is_pinpointed_through_its_row_identity():
    # ค่าจ้าง: 20,000.00 - 20,500.00 = -500.00, printed/read as -5,500.00 (off by -5,000.00 in row and column)
    issues = audit_table_arithmetic(budget_table(remaining_b="-5,500.00"), BBOX)
    assert [sp.kind for sp in issues] == ["table_cell_math_triangulated"]
    sp = issues[0]
    assert sp.text == "-5,500.00"
    assert "row 5, col 5" in sp.message and "col 2 - col 3" in sp.message and "-5,000.00" in sp.message
    # Nothing is known about the recognizer here, so the arithmetic value is offered (advisory only)
    assert sp.suggested_fix == "-500.00"


def test_confidently_read_cell_is_reported_as_a_source_slip_and_never_rewritten():
    def line(text, y, needs_review=False, risk=0.02):
        return {
            "text": text, "bbox": [760.0, y, 880.0, y + 20.0], "_line_id": int(y),
            "_audit": SimpleNamespace(needs_review=needs_review, risk_score=risk),
        }
    html = budget_table(remaining_b="-5,500.00")

    sure = audit_table_arithmetic(html, BBOX, block_lines=[line("1,000.00", 100.0), line("-5,500.00", 140.0)])
    assert [sp.kind for sp in sure] == ["table_cell_math_triangulated"]
    assert sure[0].suggested_fix is None
    assert sure[0].candidates == []
    assert "kept as printed" in sure[0].message
    assert sure[0].line_id == 140 and sure[0].bbox == [760.0, 140.0, 880.0, 160.0]

    # The same cell read with doubt is a likely misread: the reviewer gets the arithmetic value to compare
    unsure = audit_table_arithmetic(
        html, BBOX, block_lines=[line("1,000.00", 100.0), line("-5,500.00", 140.0, needs_review=True, risk=0.61)]
    )
    assert unsure[0].suggested_fix == "-500.00" and "suggest" in unsure[0].message


def test_mismatch_without_a_row_identity_still_names_the_column():
    html = (
        "<table>"
        "<tr><th>รายการ</th><th>งบประมาณ (บาท)</th></tr>"
        + _row("ก.", "200,000") + _row("ข.", "302,637") + _row("รวมทั้งสิ้น", "551,566")
        + "</table>"
    )
    issues = audit_table_arithmetic(html, [0.0, 0.0, 400.0, 200.0])
    assert [sp.kind for sp in issues] == ["table_math_mismatch"]


# ---------------------------------------------------------------- '.' / ',' doubt that number syntax settles
_CHARS = ["", *"0123456789", ".", ",", "-"]


def _posterior(steps):
    """One frame per emitted character with a blank frame in between; each step is {char: prob}."""
    p = np.zeros((2 * len(steps) - 1, len(_CHARS)), np.float32)
    p[1::2, 0] = 0.99
    for i, step in enumerate(steps):
        for ch, v in step.items():
            p[2 * i, _CHARS.index(ch)] = v
    return p


def _analyze(text, doubt_at, doubt):
    steps = [{ch: 0.99} for ch in text]
    steps[doubt_at] = doubt
    return CTCAnalyzer(_CHARS, risk_threshold=0.25).analyze(_posterior(steps), text)


def test_dot_whose_only_rival_would_break_the_number_is_not_flagged():
    # '160,861.42': the '.' at p=0.64 against ',' at p=0.36, exactly as on a 150-dpi budget scan.
    # '160,861,42' is not a number, so there is nothing for a reviewer to decide.
    raw = _analyze("160,861.42", 7, {".": 0.64, ",": 0.36})
    assert raw["needs_review"] is False
    assert raw["raw_spans"] == [] and raw["reasons"] == []
    assert raw["min_dotcomma_margin"] > 0.95

    # Same for the thousands separator: '160.861.42' is not a number either
    raw = _analyze("160,861.42", 3, {",": 0.70, ".": 0.30})
    assert raw["needs_review"] is False and raw["raw_spans"] == []


def test_dot_or_comma_stays_flagged_when_both_readings_are_numbers():
    # 1,234 against 1.234: syntax cannot tell, a person has to look
    raw = _analyze("1,234", 1, {",": 0.64, ".": 0.36})
    assert raw["needs_review"] is True
    assert any(s["kind"] == "low_dotcomma_margin" for s in raw["raw_spans"])

    # 12,345,678 against 12,345.678
    raw = _analyze("12,345,678", 6, {",": 0.64, ".": 0.36})
    assert any(s["kind"] == "low_dotcomma_margin" for s in raw["raw_spans"])


def test_dot_stays_flagged_when_its_rival_is_not_the_other_mark():
    # '.' against blank is a possibly-imagined decimal point (1250 read as 12.50), not a '.'/',' mix-up
    raw = _analyze("12.50", 2, {".": 0.60, "": 0.38})
    assert raw["needs_review"] is True
    assert any(s["kind"] == "low_dotcomma_margin" for s in raw["raw_spans"])

    # ... and a third candidate that syntax does not exclude keeps its share of the doubt
    raw = _analyze("160,861.42", 7, {".": 0.45, ",": 0.30, "1": 0.25})
    assert raw["needs_review"] is True


def test_dot_in_an_already_malformed_number_stays_flagged():
    # '1,2.50' is broken as read; swapping the mark cannot be called impossible
    raw = _analyze("1,2.50", 3, {".": 0.56, ",": 0.42})
    assert raw["needs_review"] is True
    assert any(s["kind"] == "low_dotcomma_margin" for s in raw["raw_spans"])


def test_third_section_unreadable_figure_does_not_flag_against_prev_totals():
    html = (
        "<table>"
        "<tr><th>รายการ</th><th>งบประมาณ</th></tr>"
        + _row("ก1", "100.00") + _row("ก2", "200.00") + _row("รวม", "300.00")
        + _row("ข1", "400.00") + _row("ข2", "500.00") + _row("รวม", "900.00")
        + _row("ค1", "100.00") + _row("ค2", "2 50.00 (ประมาณ)") + _row("รวม", "350.00")
        + "</table>"
    )
    assert audit_table_arithmetic(html, [0.0, 0.0, 400.0, 400.0]) == []


def test_two_sections_in_same_column_both_triangulate():
    html = (
        "<table>"
        "<tr><th>รายการ</th><th>งบประมาณ</th><th>ค่าใช้จ่าย</th><th>คงเหลือ</th></tr>"
        + _row("ก1", "100.00", "40.00", "60.00")
        + _row("ก2", "200.00", "50.00", "150.00")
        + _row("ก3", "300.00", "100.00", "290.00")   # should be 200.00 (+90)
        + _row("รวม", "600.00", "190.00", "410.00")
        + _row("ข1", "100.00", "20.00", "80.00")
        + _row("ข2", "200.00", "30.00", "170.00")
        + _row("ข3", "300.00", "50.00", "210.00")    # should be 250.00 (-40)
        + _row("รวม", "600.00", "100.00", "500.00")
        + "</table>"
    )
    issues = audit_table_arithmetic(html, [0.0, 0.0, 600.0, 400.0])
    assert [sp.kind for sp in issues] == ["table_cell_math_triangulated", "table_cell_math_triangulated"]
    assert {sp.suggested_fix for sp in issues} == {"200.00", "250.00"}


def test_dotcomma_syntax_settles_at_exact_boundary_and_strict_threshold():
    # Exact boundary m_peak == 0.75 (0.875 - 0.125) and custom strict risk_threshold=0.15
    steps = [{ch: 0.99} for ch in "160,861.42"]
    steps[7] = {".": 0.875, ",": 0.125}
    raw_eq = CTCAnalyzer(_CHARS, risk_threshold=0.25).analyze(_posterior(steps), "160,861.42")
    assert raw_eq["needs_review"] is False and raw_eq["raw_spans"] == []

    steps[7] = {".": 0.90, ",": 0.10}
    raw_strict = CTCAnalyzer(_CHARS, risk_threshold=0.15).analyze(_posterior(steps), "160,861.42")
    assert raw_strict["needs_review"] is False and raw_strict["raw_spans"] == []
