"""Unit tests for Apache-2.0 VLM backend (`aksonocr_lite.vlm`) + Zero-Halu Audit integration."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from aksonocr_lite import schema
from aksonocr_lite.vlm import (
    VLMConfig,
    VLMConverter,
    bbox_1000_to_pixels,
    elements_to_markdown,
    parse_vlm_elements,
    prepare_vlm_image,
)


def test_parse_vlm_elements_handles_fence_think_and_truncation():
    raw = (
        "<think>analyzing page</think>\n"
        "```json\n"
        '[{"bbox": [100, 50, 900, 120], "category": "title", "text": "ใบเสร็จรับเงิน"},\n'
        ' {"bbox": [100, 150, 900, 400], "category": "table", "text": "<table><tr><td>1</td><td>17.00</td></tr></table>"}]\n'
        "```"
    )
    elems = parse_vlm_elements(raw)
    assert len(elems) == 2
    assert elems[0]["category"] == "title" and elems[0]["text"] == "ใบเสร็จรับเงิน"
    assert elems[1]["category"] == "table" and "<table" in elems[1]["text"]

    # Truncated JSON at token limit gracefully drops incomplete trailing object
    trunc = (
        "```json\n"
        '[{"bbox": [10, 10, 500, 80], "category": "text", "text": "OK"},\n'
        ' {"bbox": [10, 90, 500, 150], "category": "text", "text": "cut off'
    )
    elems_t = parse_vlm_elements(trunc)
    assert len(elems_t) == 1 and elems_t[0]["text"] == "OK"


def test_bbox_1000_to_pixels_and_prepare_vlm_image():
    assert bbox_1000_to_pixels([100, 250, 900, 750], 1000, 800) == [100.0, 200.0, 900.0, 600.0]

    small = np.full((600, 800, 3), 240, dtype=np.uint8)
    up = prepare_vlm_image(small, min_long_side=1600, max_long_side=2400)
    assert max(up.shape[:2]) == 1600

    huge = np.full((3000, 4000, 3), 240, dtype=np.uint8)
    down = prepare_vlm_image(huge, min_long_side=1600, max_long_side=2400)
    assert max(down.shape[:2]) == 2400


def test_elements_to_markdown_keeps_headers_by_default():
    elems = [
        {"bbox": [0, 0, 1000, 80], "category": "header", "text": "CP ALL 7-Eleven"},
        {"bbox": [0, 100, 1000, 200], "category": "title", "text": "ใบเสร็จรับเงิน"},
        {"bbox": [0, 900, 1000, 980], "category": "footer", "text": "0-2826-7744"},
    ]
    md_all = elements_to_markdown(elems, keep_header_footer=True)
    assert "CP ALL 7-Eleven" in md_all and "## ใบเสร็จรับเงิน" in md_all and "0-2826-7744" in md_all
    md_body = elements_to_markdown(elems, keep_header_footer=False)
    assert "CP ALL" not in md_body and "0-2826-7744" not in md_body and "## ใบเสร็จรับเงิน" in md_body


def test_vlm_converter_runs_zero_halu_table_math_and_cpu_cross_check():
    """Mock VLM HTTP call to verify 2D table math, Mod-11 ID audit, and CPU numeric cross-check run cleanly."""
    img = np.full((800, 1000, 3), 250, dtype=np.uint8)
    fake_vlm_json = (
        "```json\n"
        "[\n"
        '  {"bbox": [50, 40, 950, 120], "category": "text", "text": "เลขประจำตัวประชาชน 1 2345 67890 12 9"},\n'
        '  {"bbox": [50, 150, 950, 500], "category": "table", "text": '
        '"<table><tr><th>รายการ</th><th>จำนวนเงิน</th></tr>'
        '<tr><td>ก</td><td>100.00</td></tr>'
        '<tr><td>ข</td><td>200.00</td></tr>'
        '<tr><td>รวม</td><td>350.00</td></tr></table>"}\n'
        "]\n"
        "```"
    )

    conv = VLMConverter(VLMConfig(rotate=False, audit=True, audit_glare=False, audit_slip_qr=False))
    conv._call_vlm = lambda _img, prompt="": fake_vlm_json  # type: ignore[method-assign]

    # Simulate a pure-vision CPU OCR reference page that read a different ID number
    cpu_ref = schema.Page(
        index=0, width=1000, height=800, rotation=0, dewarped=False, markdown="",
        blocks=[], timings={},
        lines=[schema.Line(text="1 2345 67890 12 1", confidence=0.99, char_confidence=0.99,
                           bbox=[50.0, 40.0, 950.0, 120.0], poly=[[50, 40], [950, 40], [950, 120], [50, 120]])],
    )
    page = conv.convert_image(img, cpu_ref_page=cpu_ref)
    kinds = {sp.kind for sp in page.audit_issues}
    assert "invalid_thai_id_checksum" in kinds
    assert "table_math_mismatch" in kinds
    assert "vlm_cpu_numeric_mismatch" in kinds
    assert page.audit_summary["high_severity_issues"] >= 2


def test_vlm_cpu_cross_check_ignores_low_conf_glare_cpu_and_substring_merges():
    """Escalated Hybrid VLM should NOT raise false mismatch alarms against admitted low-conf CPU glare lines
    or when VLM combines two adjacent dates onto a single line."""
    img = np.full((800, 1000, 3), 250, dtype=np.uint8)
    fake_vlm_json = (
        "```json\n"
        "[\n"
        '  {"bbox": [50, 40, 950, 120], "category": "text", "text": "29 มี.ค. 2575 วันบัตรหมดอายุ 29 Mar. 2032"},\n'
        '  {"bbox": [50, 160, 950, 240], "category": "text", "text": "31 Mar. 2023"}\n'
        "]\n"
        "```"
    )
    conv = VLMConverter(VLMConfig(rotate=False, audit=True, audit_glare=False, audit_slip_qr=False))
    conv._call_vlm = lambda _img, prompt="": fake_vlm_json  # type: ignore[method-assign]

    cpu_ref = schema.Page(
        index=0, width=1000, height=800, rotation=0, dewarped=False, markdown="",
        blocks=[], timings={},
        lines=[
            # Substring of VLM's combined line (NOT a contradiction)
            schema.Line(text="29 มี.ค. 2575", confidence=0.98, char_confidence=0.98,
                        bbox=[50.0, 40.0, 450.0, 120.0], poly=[[50, 40], [450, 40], [450, 120], [50, 120]]),
            # Low-confidence glare-corrupted CPU line (CPU already doubted this line)
            schema.Line(text="31 Mar. 2088", confidence=0.30, char_confidence=0.68,
                        bbox=[50.0, 160.0, 450.0, 240.0], poly=[[50, 160], [450, 160], [450, 240], [50, 240]]),
        ],
    )
    page = conv.convert_image(img, cpu_ref_page=cpu_ref)
    kinds = {sp.kind for sp in page.audit_issues}
    assert "vlm_cpu_numeric_mismatch" not in kinds


def test_vlm_cpu_cross_check_catches_digit_insertion_and_excludes_page_glare_lines():
    """Must still catch 1,000.00 vs 11,000.00 (zero-halu!), while excluding CPU glare lines in page.audit_issues."""
    img = np.full((800, 1000, 3), 250, dtype=np.uint8)
    fake_vlm_json = (
        "```json\n"
        "[\n"
        '  {"bbox": [50, 40, 450, 120], "category": "text", "text": "ยอดรวม 11,000.00"},\n'
        '  {"bbox": [50, 200, 450, 280], "category": "text", "text": "31 Mar. 2023"}\n'
        "]\n"
        "```"
    )
    conv = VLMConverter(VLMConfig(rotate=False, audit=True, audit_glare=False, audit_slip_qr=False))
    conv._call_vlm = lambda _img, prompt="": fake_vlm_json  # type: ignore[method-assign]

    cpu_ref = schema.Page(
        index=0, width=1000, height=800, rotation=0, dewarped=False, markdown="",
        blocks=[], timings={},
        lines=[
            # Confident CPU reads 1,000.00 -> VLM wrote 11,000.00 -> MUST flag!
            schema.Line(text="ยอดรวม 1,000.00", confidence=0.98, char_confidence=0.98,
                        bbox=[50.0, 40.0, 450.0, 120.0], poly=[[50, 40], [450, 40], [450, 120], [50, 120]]),
            # Glare-flagged ONLY in cpu_ref.audit_issues (line_id=1) -> must NOT raise false mismatch!
            schema.Line(text="31 Mar. 2088", confidence=0.90, char_confidence=0.90,
                        bbox=[50.0, 200.0, 450.0, 280.0], poly=[[50, 200], [450, 200], [450, 280], [50, 280]]),
        ],
        audit_issues=[
            schema.AuditSpan(kind="glare_occlusion", severity="high", bbox=[50.0, 200.0, 450.0, 280.0], line_id=1),
        ],
    )
    page = conv.convert_image(img, cpu_ref_page=cpu_ref)
    mismatches = [sp for sp in page.audit_issues if sp.kind == "vlm_cpu_numeric_mismatch"]
    assert len(mismatches) == 1
    assert "11,000.00" in mismatches[0].text


def test_vlm_call_error_never_leaks_private_lan_url():
    conv = VLMConverter(VLMConfig(base_url="http://192.168.1.14:8089/v1", timeout=0.1))
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    try:
        conv._call_vlm(img)
    except RuntimeError as exc:
        assert "192.168.1.14" not in str(exc)
        assert "8089" not in str(exc)
    else:
        raise AssertionError("Expected RuntimeError when VLM server unreachable")


def _cpu_line(text: str, bbox: list[float], char_conf: float = 0.99) -> schema.Line:
    x1, y1, x2, y2 = bbox
    return schema.Line(text=text, confidence=char_conf, char_confidence=char_conf, bbox=list(bbox),
                       poly=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]])


def _cpu_page(lines: list[schema.Line], audit_issues: list[schema.AuditSpan] | None = None) -> schema.Page:
    return schema.Page(index=0, width=1000, height=800, rotation=0, dewarped=False, markdown="", blocks=[],
                       timings={}, lines=lines, audit_issues=audit_issues or [])


def _vlm_page(fake_json: str, cpu_ref: schema.Page) -> schema.Page:
    conv = VLMConverter(VLMConfig(rotate=False, audit=True, audit_glare=False, audit_slip_qr=False))
    conv._call_vlm = lambda _img, prompt="": fake_json  # type: ignore[method-assign]
    return conv.convert_image(np.full((800, 1000, 3), 250, dtype=np.uint8), cpu_ref_page=cpu_ref)


def test_vlm_cpu_cross_check_flags_numbers_the_vlm_dropped():
    """A VLM that leaves out an amount column must not come back with a clean audit: every number the CPU
    read with confidence and the VLM output lacks is reported where the CPU saw it."""
    fake_vlm_json = (
        '[{"bbox": [100, 860, 280, 910], "category": "text", "text": "รวมทั้งสิ้น Total"},'
        ' {"bbox": [130, 960, 490, 990], "category": "text", "text": "เลขที่ : A12-3456789012"}]'
    )
    cpu_ref = _cpu_page([
        _cpu_line("410.00", [760.0, 510.0, 810.0, 535.0]),
        _cpu_line("590.00", [870.0, 510.0, 920.0, 535.0]),
        _cpu_line("เลขที่ : A12-3456789012", [130.0, 765.0, 490.0, 795.0]),
    ])
    page = _vlm_page(fake_vlm_json, cpu_ref)
    omitted = [sp for sp in page.audit_issues if sp.kind == "vlm_omitted_numeric"]
    assert sorted(sp.text for sp in omitted) == ["410.00", "590.00"]
    assert all(sp.severity == "high" and sp.line_id is None for sp in omitted)
    assert sorted(sp.bbox for sp in omitted) == [[760.0, 510.0, 810.0, 535.0], [870.0, 510.0, 920.0, 535.0]]
    assert page.audit_summary["high_severity_issues"] == 2
    assert page.audit_summary["issues_by_kind"]["vlm_omitted_numeric"] == 2


def test_vlm_omitted_numeric_ignores_how_a_number_is_written():
    """Thousands separators, Thai digits, grouping by spaces or hyphens and cells merged onto one line are
    the same numbers; none of them is an omission."""
    fake_vlm_json = (
        '[{"bbox": [50, 50, 950, 100], "category": "text", "text": "ยอด 1234.50 บาท ปี 2567"},'
        ' {"bbox": [50, 150, 950, 200], "category": "text", "text": "เลขประจำตัว 1-2345-67890-12-1"},'
        ' {"bbox": [50, 250, 950, 300], "category": "text", "text": "410.00 590.00"},'
        ' {"bbox": [50, 350, 950, 600], "category": "table", "text": '
        '"<table><tr><td>ก</td><td>1,500.00</td></tr><tr><td>ข</td><td>2,500.00</td></tr></table>"}]'
    )
    cpu_ref = _cpu_page([
        _cpu_line("ยอด 1,234.50 บาท ปี ๒๕๖๗", [50.0, 40.0, 950.0, 80.0]),
        _cpu_line("เลขประจำตัว 1 2345 67890 12 1", [50.0, 120.0, 950.0, 160.0]),
        _cpu_line("410.00", [60.0, 200.0, 200.0, 240.0]),
        _cpu_line("590.00", [700.0, 200.0, 900.0, 240.0]),
        _cpu_line("1,500.00 2,500.00", [500.0, 300.0, 900.0, 340.0]),
    ])
    page = _vlm_page(fake_vlm_json, cpu_ref)
    assert [sp.text for sp in page.audit_issues if sp.kind == "vlm_omitted_numeric"] == []


def test_vlm_footnote_mark_beside_a_number_is_no_omission():
    """The CPU page writes the mark of a footnote as `[๑]` or `¹`, a VLM as `<sup>`: the figure beside it is the same."""
    fake_vlm_json = (
        '[{"bbox": [50, 50, 950, 100], "category": "text", "text": "งบประมาณ ๒,๕๖๗<sup>๑</sup> บาท"},'
        ' {"bbox": [50, 350, 950, 600], "category": "table", "text": '
        '"<table><tr><td>ก</td><td>1,500.00<sup>1</sup></td></tr></table>"}]'
    )
    cpu_ref = _cpu_page([
        _cpu_line("งบประมาณ ๒,๕๖๗[๑] บาท", [50.0, 40.0, 950.0, 80.0]),
        _cpu_line("1,500.00¹", [500.0, 300.0, 900.0, 340.0]),
    ])
    page = _vlm_page(fake_vlm_json, cpu_ref)
    assert [(sp.kind, sp.text) for sp in page.audit_issues if sp.kind in ("vlm_omitted_numeric", "vlm_numeric_elsewhere")] == []


def test_vlm_omitted_numeric_only_trusts_confident_cpu_numbers():
    """A CPU line the CPU itself doubted, and numbers of fewer than four digits, are no evidence of an omission."""
    fake_vlm_json = '[{"bbox": [50, 50, 950, 100], "category": "text", "text": "หน้าแรก"}]'
    cpu_ref = _cpu_page(
        [
            _cpu_line("8,640.00", [50.0, 300.0, 300.0, 340.0], char_conf=0.60),      # low character confidence
            _cpu_line("7,120.00", [50.0, 400.0, 300.0, 440.0]),                      # flagged high by the CPU audit
            _cpu_line("- 24 -", [450.0, 700.0, 550.0, 740.0]),                       # a page number
        ],
        audit_issues=[schema.AuditSpan(kind="low_num_margin", severity="high", bbox=[50.0, 400.0, 300.0, 440.0],
                                       text="7", line_id=1)],
    )
    page = _vlm_page(fake_vlm_json, cpu_ref)
    assert [sp.text for sp in page.audit_issues if sp.kind == "vlm_omitted_numeric"] == []


def test_vlm_number_kept_in_a_sentence_but_dropped_from_its_cell_is_reported_as_elsewhere():
    """The total survives in a sentence at the foot of the page while its table cell is gone: the number is not
    lost, so it is not `vlm_omitted_numeric`, but the reader is told where the CPU saw it."""
    fake_vlm_json = '[{"bbox": [130, 960, 490, 990], "category": "text", "text": "ชำระแล้ว 1,000.00 บาท"}]'
    cpu_ref = _cpu_page([
        _cpu_line("1,000.00", [800.0, 500.0, 860.0, 525.0]),
        _cpu_line("ชำระแล้ว 1,000.00 บาท", [130.0, 765.0, 490.0, 795.0]),
    ])
    page = _vlm_page(fake_vlm_json, cpu_ref)
    found = [(sp.kind, sp.severity, sp.text, sp.bbox) for sp in page.audit_issues if sp.kind.startswith("vlm_")]
    assert found == [("vlm_numeric_elsewhere", "medium", "1,000.00", [800.0, 500.0, 860.0, 525.0])]
    assert page.audit_summary["high_severity_issues"] == 0


def test_vlm_number_inside_a_figure_region_is_low_severity():
    """The VLM leaves figure text out by design; a number the CPU read inside one is noted, not raised as high."""
    fake_vlm_json = (
        '[{"bbox": [100, 100, 900, 600], "category": "figure", "text": ""},'
        ' {"bbox": [100, 700, 900, 760], "category": "text", "text": "ภาพที่ ๔๑ ยอดจำหน่าย"}]'
    )
    cpu_ref = _cpu_page([_cpu_line("12,500", [300.0, 200.0, 400.0, 230.0])])   # an axis label inside the chart
    page = _vlm_page(fake_vlm_json, cpu_ref)
    found = [(sp.kind, sp.severity, sp.text) for sp in page.audit_issues if sp.kind.startswith("vlm_")]
    assert found == [("vlm_omitted_numeric", "low", "12,500")]


def test_vlm_digit_read_differently_is_caught_by_the_reverse_check():
    """A wrong digit inside a long paragraph: the CPU's number is nowhere in the VLM output."""
    fake_vlm_json = ('[{"bbox": [50, 100, 950, 200], "category": "text", '
                     '"text": "กลุ่มแรกร้อยละ ๖๔.๒๐ เห็นด้วย\\nกลุ่มที่สองร้อยละ ๓๕.๘๐ ไม่เห็นด้วย"}]')
    cpu_ref = _cpu_page([
        _cpu_line("กลุ่มแรกร้อยละ ๖๔.๒๐ เห็นด้วย", [50.0, 80.0, 950.0, 118.0]),
        _cpu_line("กลุ่มที่สองร้อยละ ๔๕.๘๐ ไม่เห็นด้วย", [50.0, 122.0, 950.0, 160.0]),
    ])
    page = _vlm_page(fake_vlm_json, cpu_ref)
    omitted = [(sp.severity, sp.text) for sp in page.audit_issues if sp.kind == "vlm_omitted_numeric"]
    assert omitted == [("high", "๔๕.๘๐")]


def test_vlm_reads_the_levelled_picture_of_the_cpu_pass():
    """Numbers can only be compared line by line when both engines read the same picture of a slanted photo."""
    from aksonocr_lite.orient import level, rotate
    img = np.full((800, 1000, 3), 250, dtype=np.uint8)
    frame = level(rotate(img, 90), 7.0)
    h, w = frame.shape[:2]
    seen = []
    conv = VLMConverter(VLMConfig(rotate=True, audit=True, audit_glare=False, audit_slip_qr=False))
    conv._get_page_ori = lambda: pytest.fail("the CPU pass has already found which way is up")  # type: ignore[method-assign]
    conv._call_vlm = lambda im, prompt="": seen.append(im.shape[:2]) or (  # type: ignore[method-assign]
        '[{"bbox": [100, 100, 900, 200], "category": "text", "text": "ยอดรวม 19,974.54"}]')
    box = [0.1 * w, 0.1 * h, 0.9 * w, 0.2 * h]
    line = schema.Line(text="ยอดรวม 19,474.54", confidence=0.98, char_confidence=0.98, bbox=box,
                       poly=[[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]])
    cpu = schema.Page(index=0, width=w, height=h, rotation=90, deskew=7.0, dewarped=False, markdown="", blocks=[],
                      timings={}, lines=[line])
    page = conv.convert_image(img, cpu_ref_page=cpu)
    assert seen == [(h, w)] and (page.rotation, page.deskew, page.width, page.height) == (90, 7.0, w, h)
    assert "vlm_cpu_numeric_mismatch" in {sp.kind for sp in page.audit_issues}
    assert page.audit_summary["numbers_checked_against_cpu"] is True

    cpu.width += 40                                                 # boxes of some other picture
    conv._get_page_ori = lambda: None  # type: ignore[method-assign]
    page = conv.convert_image(img, cpu_ref_page=cpu)
    assert (page.width, page.height) == (1000, 800) and page.audit_summary["numbers_checked_against_cpu"] is False


def test_vlm_reads_the_flat_picture_of_a_photo():
    """The CPU pass flattens a photographed page. Its boxes then belong to the flat picture, even where that has the size
    of the photo, so the VLM has to be given it."""
    img, flat = np.full((800, 1000, 3), 250, dtype=np.uint8), np.full((800, 1000, 3), 200, dtype=np.uint8)
    seen = []
    conv = VLMConverter(VLMConfig(rotate=False, audit=True, audit_glare=False, audit_slip_qr=False))
    conv._call_vlm = lambda im, prompt="": seen.append(int(im[0, 0, 0])) or (  # type: ignore[method-assign]
        '[{"bbox": [100, 100, 900, 200], "category": "text", "text": "ยอดรวม 19,974.54"}]')
    line = schema.Line(text="ยอดรวม 19,474.54", confidence=0.98, char_confidence=0.98, bbox=[100, 80, 900, 160],
                       poly=[[100, 80], [900, 80], [900, 160], [100, 160]])
    cpu = schema.Page(index=0, width=1000, height=800, rotation=0, dewarped=True, flattened=True, markdown="", blocks=[],
                      timings={}, lines=[line])
    page = conv.convert_image(img, cpu_ref_page=cpu, cpu_ref_image=flat)
    assert page.flattened and page.dewarped and page.audit_summary["numbers_checked_against_cpu"] is True
    assert "vlm_cpu_numeric_mismatch" in {sp.kind for sp in page.audit_issues}
    page = conv.convert_image(img, cpu_ref_page=cpu)
    assert not page.flattened and page.audit_summary["numbers_checked_against_cpu"] is False
    assert seen == [200, 250]
