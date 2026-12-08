"""Unit tests for Apache-2.0 VLM backend (`aksonocr_lite.vlm`) + Zero-Halu Audit integration."""
from __future__ import annotations

import cv2
import numpy as np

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
