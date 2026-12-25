"""Unit tests for audit-to-output inline highlight mapping (`aksonocr_lite.highlight`)."""
from __future__ import annotations

from aksonocr_lite import schema
from aksonocr_lite.highlight import (
    build_flag_index,
    render_blocks_html,
    render_receipt_rows_html,
    render_vlm_receipt_html,
)
from aksonocr_lite.pipeline import _sort_lines_rows_only


def _ln(
    text: str,
    bbox: list[float],
    *,
    needs_review: bool = False,
    risk: float = 0.05,
    severity: str = "medium",
    kind: str = "low_num_margin",
    msg: str = "",
    cands: list | None = None,
    fix: str | None = None,
) -> schema.Line:
    x0, y0, x1, y1 = bbox
    spans = []
    if needs_review:
        spans.append(schema.AuditSpan(
            kind=kind,
            severity=severity,
            bbox=bbox,
            text=text,
            message=msg or f"Flagged {text}",
            candidates=cands or [],
            suggested_fix=fix,
        ))
    aud = schema.LineAudit(
        risk_score=risk if needs_review else 0.02,
        needs_review=needs_review,
        has_numeric=any(c.isdigit() for c in text),
        min_char_conf=0.70 if needs_review else 0.99,
        min_margin=0.40 if needs_review else 0.99,
        min_num_conf=0.70 if needs_review else 0.99,
        min_num_margin=0.40 if needs_review else 0.99,
        min_dotcomma_margin=1.0,
        max_blank_num_alt=0.0,
        max_blank_dotcomma_alt=0.0,
        reasons=[kind] if needs_review else [],
        suggested_fix=fix,
        spans=spans,
    )
    return schema.Line(
        text=text,
        confidence=0.95,
        char_confidence=0.96,
        bbox=bbox,
        poly=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        audit=aud,
    )


def _page(lines, blocks=None, markdown="", audit_issues=None) -> schema.Page:
    return schema.Page(
        index=0,
        width=800,
        height=1000,
        rotation=0,
        dewarped=False,
        markdown=markdown,
        lines=lines,
        blocks=blocks or [],
        timings={},
        audit_issues=audit_issues or [],
    )


def test_flag_index_reading_order_and_line_less_spans():
    lines = [
        _ln("Bottom risky", [60, 400, 300, 430], needs_review=True, risk=0.80, severity="high", kind="glare_occlusion"),
        _ln("Clean line", [60, 200, 300, 230], needs_review=False),
        _ln("Top amber", [60, 80, 300, 110], needs_review=True, risk=0.40, severity="medium", kind="low_num_margin"),
    ]
    orphan = schema.AuditSpan(
        kind="table_math_mismatch",
        severity="high",
        bbox=[60, 260, 600, 300],
        text="100.00",
        message="Row total mismatch",
        line_id=None,
        block_id=0,
    )
    pg = _page(lines, audit_issues=[orphan])
    idx = build_flag_index(pg)

    assert [e.num for e in idx.entries] == [1, 2, 3]
    # Sorted visually top -> bottom: y=80 (#1), y=260 (#2), y=400 (#3)
    assert idx.entries[0].text == "Top amber" and idx.entries[0].severity == "medium"
    assert idx.entries[1].line_id is None and idx.entries[1].severity == "high"
    assert idx.entries[2].text == "Bottom risky" and idx.entries[2].severity == "high"
    assert idx.by_line_id[2].num == 1
    assert idx.by_line_id[0].num == 3


def test_receipt_rows_highlights_only_flagged_price_cell_and_keeps_raw_clean():
    lines = [
        _ln("1", [40, 100, 65, 130]),
        _ln("ชเวปส์ซีโร่", [90, 100, 300, 130]),
        _ln("17.00", [420, 100, 500, 130]),
        _ln("1", [40, 145, 65, 175]),
        _ln("กล้วยหอมทอง", [90, 145, 300, 175]),
        _ln(
            "9.00N",
            [420, 145, 500, 175],
            needs_review=True,
            risk=0.48,
            severity="medium",
            cands=[["9.00N", 0.61], ["9.00n", 0.29]],
            fix="9.00N",
        ),
    ]
    pg = _page(lines)
    idx = build_flag_index(pg)
    out_html, raw_md = render_receipt_rows_html(pg, idx, sort_rows_fn=_sort_lines_rows_only)

    # Raw markdown stays 100% pure without HTML tags or #1 icons
    assert raw_md == "|  |  |  |\n| ---: | --- | ---: |\n| 1 | ชเวปส์ซีโร่ | 17.00 |\n| 1 | กล้วยหอมทอง | 9.00N |"
    # Highlighted HTML marks ONLY the 9.00N cell with #1 ▲ and popover card
    assert out_html.count("pk-hl-tag") == 1
    assert "pk-td-med" in out_html
    assert "#1 ▲" in out_html
    assert 'popover="auto"' in out_html
    assert "9.00n" in out_html
    # Clean cells must NOT be wrapped in highlight spans
    assert ">ชเวปส์ซีโร่<" in out_html
    assert ">กล้วยหอมทอง<" in out_html


def test_blocks_html_highlights_table_cell_and_sanitizes_xss():
    lines = [
        _ln("ใบแจ้งหนี้ <script>alert(1)</script>", [40, 40, 400, 75]),
        _ln("ค่าบริการ", [40, 200, 220, 230]),
        _ln("12,500.00", [450, 200, 600, 230], needs_review=True, risk=0.78, severity="high", kind="blank_dotcomma_drop", msg="จุดทศนิยมไม่ชัด"),
    ]
    tbl_html = (
        "<table><tr><th>รายการ</th><th>จำนวนเงิน</th></tr>"
        "<tr><td>ค่าบริการ<img src=x onerror=alert(1)></td><td>12,500.00</td></tr></table>"
    )
    blocks = [
        schema.Block(id=0, label="doc_title", bbox=[40, 40, 400, 75], score=0.99, order=0, text=lines[0].text, line_ids=[0]),
        schema.Block(id=1, label="table", bbox=[40, 180, 700, 260], score=0.99, order=1, text="table", html=tbl_html, line_ids=[1, 2]),
    ]
    math_span = schema.AuditSpan(
        kind="table_math_mismatch",
        severity="high",
        bbox=[40, 240, 700, 260],
        text="",
        message="ผลรวมคอลัมน์ไม่ตรง (ต่าง 100.00)",
        line_id=None,
        block_id=1,
    )
    pg = _page(lines, blocks=blocks, audit_issues=[math_span])
    idx = build_flag_index(pg)
    out_html = render_blocks_html(pg, idx)

    # XSS stripped / escaped
    assert "<script>" not in out_html
    assert "onerror=" not in out_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out_html
    # Flagged cell highlighted + unmatched table math footer surfaced
    assert "pk-td-high" in out_html
    assert "12,500.00" in out_html
    assert "#1 ◆" in out_html
    assert "ผลรวมคอลัมน์ไม่ตรง" in out_html
    assert "#2 ◆" in out_html


def test_vlm_receipt_html_highlights_flagged_price_and_preserves_clean_rows():
    md = "CP ALL,7-Eleven\n1 ชเวปส์ซีโร่ 17.00\n1 กล้วยหอมทอง 9.00N\nยอดสุทธิ 26.00"
    lines = [
        _ln("CP ALL,7-Eleven", [40, 20, 400, 50]),
        _ln("1 ชเวปส์ซีโร่ 17.00", [40, 70, 500, 100]),
        _ln("1 กล้วยหอมทอง 9.00N", [40, 110, 500, 140], needs_review=True, risk=0.45, severity="medium", kind="low_num_margin"),
        _ln("ยอดสุทธิ 26.00", [40, 160, 500, 190]),
    ]
    pg = _page(lines, markdown=md)
    idx = build_flag_index(pg)
    out_html, raw_md = render_vlm_receipt_html(pg, idx)

    assert "| 1 | กล้วยหอมทอง | 9.00N |" in raw_md
    assert "pk-hl-bar" in out_html
    assert "#1 ▲" in out_html
    assert '<span class="pk-hl-txt"' in out_html
    assert "9.00N</span>" in out_html
    assert "<mark" not in out_html
    assert 'popovertarget="pk-tip-1-1"' in out_html
    assert 'id="pk-tip-1-1" popover="auto"' in out_html


def test_medium_span_with_high_numeric_risk_stays_consistent_medium():
    ln = _ln("ราคาตอหน่วย", [400, 180, 560, 210], needs_review=True, risk=0.74, severity="medium", kind="low_char_conf")
    idx = build_flag_index(_page([ln]))
    assert len(idx.entries) == 1
    assert idx.entries[0].severity == "medium"


def test_build_flag_index_excludes_muted_empty_figure_lines():
    l_real = _ln("100.00", [40, 40, 140, 70], needs_review=True, risk=0.5, severity="medium")
    l_muted = _ln("noise", [40, 200, 120, 230], needs_review=True, risk=0.8, severity="high")
    blocks = [
        schema.Block(id=0, label="text", bbox=[40, 40, 140, 70], score=0.99, order=0, text="100.00", line_ids=[0]),
        schema.Block(id=1, label="image", bbox=[30, 190, 200, 300], score=0.95, order=1, text="", line_ids=[1]),
    ]
    idx = build_flag_index(_page([l_real, l_muted], blocks=blocks))
    assert len(idx.entries) == 1
    assert idx.entries[0].line_id == 0


def test_receipt_views_surface_line_less_spans_and_prevent_short_hijack():
    orphan = schema.AuditSpan(
        kind="qr_crc_invalid", severity="high", bbox=[500, 600, 700, 800],
        text="", message="QR CRC-16 ไม่ถูกต้อง", line_id=None, block_id=None,
    )
    lines = [
        _ln("TAX#0107542000011", [40, 20, 400, 50]),
        _ln("1 ชเวปส์ซีโร่ 17.00", [40, 70, 500, 100]),
        _ln("1 กล้วยหอมทอง 9.00", [40, 110, 500, 140]),
        _ln("010", [40, 160, 100, 190], needs_review=True, risk=0.45, severity="medium"),
    ]
    pg = _page(lines, markdown="\n".join(l.text for l in lines), audit_issues=[orphan])
    idx = build_flag_index(pg)

    cpu_html, _ = render_receipt_rows_html(pg, idx, sort_rows_fn=_sort_lines_rows_only)
    assert "QR CRC-16 ไม่ถูกต้อง" in cpu_html

    vlm_html, _ = render_vlm_receipt_html(pg, idx)
    assert "QR CRC-16 ไม่ถูกต้อง" in vlm_html
    # Short flagged line '010' must match its own exact line, NEVER hijack 'TAX#0107542000011'
    assert '<div class="pk-line">TAX#0107542000011</div>' in vlm_html


def _line(text: str) -> schema.Line:
    return schema.Line(text, 0.99, [10, 10, 200, 30], [[10, 10], [200, 10], [200, 30], [10, 30]], 0.99)


def test_a_table_element_keeps_its_caption_its_notes_and_a_cell_that_is_not_closed():
    html = "ตาราง 1\n<table><caption>ราคา</caption><tr><td>น้ำ</td><td>17.00</tr><tr><td>นม</td><td>9.00</td></tr></table>\nหมายเหตุ <script>x()</script>"
    page = _page([], [schema.Block(0, "table", [0, 0, 1, 1], 1, 0, "", html, [])])
    out = render_blocks_html(page, build_flag_index(page))
    places = [out.index(t) for t in ("ตาราง 1", "ราคา", "<table>", "17.00", "9.00", "</table>", "หมายเหตุ")]
    assert places == sorted(places)
    assert "script" not in out and "x()" not in out


def test_a_number_sign_that_was_printed_stays():
    page = _page([_line("# 5 ถนนสุขุมวิท")], [schema.Block(0, "text", [0, 0, 1, 1], 1, 0, "# 5 ถนนสุขุมวิท", None, [0])], "\\# 5 ถนนสุขุมวิท")
    assert "># 5 ถนนสุขุมวิท<" in render_blocks_html(page, build_flag_index(page))
    page = _page([_line("# หัวข้อ")], [schema.Block(0, "text", [0, 0, 1, 1], 1, 0, "# หัวข้อ", None, [0])], "# หัวข้อ")
    assert ">หัวข้อ<" in render_blocks_html(page, build_flag_index(page))


def test_a_page_without_text_still_shows_its_flags():
    page = _page([], [], "", [schema.AuditSpan("empty_recognition", "high", [10, 10, 90, 30], "", "box read as empty")])
    flags = build_flag_index(page)
    for out in (render_blocks_html(page, flags), render_vlm_receipt_html(page, flags)[0],
                render_receipt_rows_html(page, flags, sort_rows_fn=_sort_lines_rows_only)[0]):
        assert "ไม่พบข้อความ" in out and "#1" in out


def test_the_markdown_of_a_vision_model_keeps_its_blank_lines():
    page = _page([], [], "SHOP\n\nTotal 29.00\n\n---\n\nThank you")
    assert render_vlm_receipt_html(page, build_flag_index(page))[1] == "SHOP\n\nTotal 29.00\n\n---\n\nThank you"


def test_a_raised_number_in_a_table_is_not_glued_to_its_cell():
    table = "<table><tr><th>ทรัพย์สิน<sup>๒</sup></th><td>10<sup>3</sup></td><td>1,200<sup>๑</td></tr></table>"
    flagged = _ln("ทรัพย์สิน[๒]", [10, 10, 90, 30], needs_review=True)
    page = _page([flagged], [schema.Block(0, "table", [0, 0, 300, 100], 1, 0, "", table, [0])])
    html = render_blocks_html(page, build_flag_index(page))
    assert 'class="pk-td-med"' in html and ">ทรัพย์สิน[๒]</span>" in html and "10³</td>" in html and "1,200๑</td>" in html
