"""Unit tests for automatic document-type & layout routing (`aksonocr_lite.router`)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from aksonocr_lite import schema
from aksonocr_lite.router import (
    PreRouteResult,
    classify_document_post,
    decide_layout_order_from_blocks,
    has_wired_table_grid,
    is_multicolumn_blocks,
    route_document_pre,
)

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "space" / "samples"


def _make_wired_table_image(w: int = 800, h: int = 1000) -> np.ndarray:
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    xs = [60, 220, 440, 620, 740]
    ys = [180, 260, 340, 420, 500, 580, 660]
    for y in ys:
        cv2.line(img, (xs[0], y), (xs[-1], y), (20, 20, 20), 2)
    for x in xs:
        cv2.line(img, (x, ys[0]), (x, ys[-1]), (20, 20, 20), 2)
    return img


def _make_card_on_desk_image(w: int = 800, h: int = 600) -> np.ndarray:
    """Synthetic CR80-ratio bright card centered on a dark desk."""
    img = np.full((h, w, 3), 45, dtype=np.uint8)
    cw, ch = 476, 300  # 1.587:1 CR80 ratio
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    cv2.rectangle(img, (x0, y0), (x0 + cw, y0 + ch), (235, 240, 245), -1)
    cv2.rectangle(img, (x0 + 30, y0 + 60), (x0 + 140, y0 + 140), (180, 150, 90), -1)
    return img


def _make_handheld_receipt_image(w: int = 1000, h: int = 750) -> np.ndarray:
    """Bright receipt touching top/bottom edges with dark left/right surround (cannot 4-pt crop)."""
    img = np.full((h, w, 3), 65, dtype=np.uint8)
    cv2.rectangle(img, (210, 0), (790, h), (228, 226, 222), -1)
    for y in range(60, h - 40, 45):
        cv2.line(img, (250, y), (600, y), (40, 40, 40), 3)
        cv2.line(img, (680, y), (750, y), (40, 40, 40), 3)
    return img


def _make_page(
    *,
    width: int = 800,
    height: int = 1000,
    markdown: str = "",
    lines: list[schema.Line] | None = None,
    blocks: list[schema.Block] | None = None,
    dewarped: bool = False,
) -> schema.Page:
    return schema.Page(
        index=0,
        width=width,
        height=height,
        rotation=0,
        dewarped=dewarped,
        markdown=markdown,
        lines=lines or [],
        blocks=blocks or [],
        timings={},
    )


def _ln(text: str, bbox: list[float]) -> schema.Line:
    x0, y0, x1, y1 = bbox
    return schema.Line(
        text=text,
        confidence=0.95,
        char_confidence=0.98,
        bbox=bbox,
        poly=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
    )


def test_pre_route_wired_table_grid():
    img = _make_wired_table_image()
    has_grid, n_h, n_v, n_inter = has_wired_table_grid(img)
    assert has_grid is True
    assert n_h >= 3 and n_v >= 2 and n_inter >= 6

    route = route_document_pre(img, check_qr=False)
    assert route.preset_key == "table"
    assert route.reading_order == "rows"
    assert route.tables is True
    assert route.cell_recovery is True
    assert route.mobile_preprocess is False


def test_pre_route_cr80_card_on_dark_desk():
    img = _make_card_on_desk_image()
    route = route_document_pre(img, check_qr=False)
    assert route.preset_key == "mobile_card"
    assert route.mobile_preprocess is True
    assert route.tables is False
    assert route.reading_order == "rows"
    assert route.pre_doc_hint == "id_card"
    assert route.rectified_ar is not None and 1.45 <= route.rectified_ar <= 1.72


def test_pre_route_handheld_receipt_surround():
    img = _make_handheld_receipt_image()
    route = route_document_pre(img, check_qr=False)
    assert route.preset_key == "slip_receipt"
    assert route.reading_order == "rows"
    assert route.tables is False
    assert route.mobile_preprocess is False
    assert route.pre_doc_hint == "receipt_photo"


def test_pre_route_narrow_mobile_screenshot():
    img = np.full((1024, 460, 3), 24, dtype=np.uint8)
    route = route_document_pre(img, check_qr=False)
    assert route.preset_key == "slip_receipt"
    assert route.reading_order == "rows"
    assert route.tables is False


def test_pre_route_clean_white_page_defers_to_auto_layout():
    img = np.full((1000, 800, 3), 255, dtype=np.uint8)
    route = route_document_pre(img, check_qr=False)
    assert route.preset_key == "auto_layout"
    assert route.reading_order == "auto"
    assert route.tables is True
    assert route.mobile_preprocess is False


@pytest.mark.skipif(not (SAMPLES_DIR / "slip_qr.png").is_file(), reason="sample slip_qr.png missing")
def test_pre_route_sample_slip_qr_detects_bot_mini_qr():
    img = cv2.imread(str(SAMPLES_DIR / "slip_qr.png"))
    route = route_document_pre(img, check_qr=True)
    assert route.preset_key == "slip_receipt"
    assert route.pre_doc_hint == "bank_slip"
    assert route.reading_order == "rows"
    assert route.tables is False
    assert any("BOT Mini-QR" in s for s in route.signals)


def test_decide_layout_order_invoice_vs_multicolumn():
    # Invoice: small left/right header + large 37% table -> rows + cell_recovery
    inv_blocks = [
        {"label": "text", "bbox": [40, 40, 380, 110]},
        {"label": "text", "bbox": [620, 40, 980, 110]},
        {"label": "table", "bbox": [40, 200, 1000, 585]},
    ]
    assert is_multicolumn_blocks(inv_blocks, 1040, 1020) is False
    assert decide_layout_order_from_blocks(inv_blocks, 1040, 1020) == ("rows", True)

    # Multi-column article: tall left & right text blocks, no table -> layout D2RO
    mc_blocks = [
        {"label": "doc_title", "bbox": [80, 40, 1020, 110]},
        {"label": "text", "bbox": [60, 160, 510, 780]},
        {"label": "text", "bbox": [580, 160, 1040, 780]},
    ]
    assert is_multicolumn_blocks(mc_blocks, 1100, 960) is True
    assert decide_layout_order_from_blocks(mc_blocks, 1100, 960) == ("layout", False)

    # Multi-column paper with small 15% embedded table -> keep layout D2RO
    mc_small_tbl = mc_blocks + [{"label": "table", "bbox": [580, 790, 1040, 940]}]
    assert decide_layout_order_from_blocks(mc_small_tbl, 1100, 960) == ("layout", False)


def test_classify_post_thai_id_card():
    page = _make_page(
        dewarped=True,
        lines=[
            _ln("บัตรประจำตัวประชาชน Thai National ID Card", [50, 20, 700, 60]),
            _ln("เลขประจำตัวประชาชน 1 1007 00000 00 1", [50, 80, 650, 120]),
            _ln("วันออกบัตร 31 มี.ค. 2566", [50, 420, 300, 460]),
        ],
    )
    pre = PreRouteResult("mobile_card", "rows", False, True, False, "id_card", rectified_ar=1.59)
    cls = classify_document_post(page, pre_route=pre)
    assert cls.doc_type == "thai_id_card"
    assert cls.confidence == "high"
    assert cls.use_receipt_formatter is True


def test_classify_post_bank_slip_bot_qr_and_text_only():
    page = _make_page(
        lines=[
            _ln("โอนเงินสำเร็จ", [100, 50, 400, 90]),
            _ln("รหัสอ้างอิง 202604120001234567", [100, 200, 500, 240]),
            _ln("ค่าธรรมเนียม 0.00 บาท", [100, 300, 450, 340]),
        ]
    )
    qr = [{"parsed": {"standard": "bot_slip_verify", "bank_name": "Kasikornbank", "crc_valid": True}}]
    cls_qr = classify_document_post(page, decoded_qrs=qr)
    assert cls_qr.doc_type == "bank_slip"
    assert cls_qr.confidence == "high"
    assert cls_qr.use_receipt_formatter is True

    cls_txt = classify_document_post(page, decoded_qrs=[])
    assert cls_txt.doc_type == "bank_slip"
    assert cls_txt.use_receipt_formatter is True


def test_classify_post_borderless_pos_receipt_vlm_and_cpu():
    vlm_md = (
        "CP ALL,7-Eleven แจ้งวัฒนะ-ปากเกร็ด 1(05335)\n"
        "TAX#0107542000011 (VAT Included)\n"
        "ใบเสร็จรับเงิน/ใบกำกับภาษีอย่างย่อ\n"
        "1 ชเวปส์ซีโร่ ไชน์มัสแต 17.00\n"
        "1 กล้วยหอมทอง 9.00N\n"
        "1 กล้วยหอมทองแพ็คคู่ 14.00N\n"
        "ยอดสุทธิ 3 ชิ้น 40.00\n"
    )
    cls_vlm = classify_document_post(_make_page(markdown=vlm_md))
    assert cls_vlm.doc_type == "receipt"
    assert cls_vlm.confidence == "high"
    assert cls_vlm.use_receipt_formatter is True

    cpu_page = _make_page(
        lines=[
            _ln("ใบเสร็จรับเงิน", [120, 40, 360, 75]),
            _ln("1", [50, 120, 75, 150]),
            _ln("ชเวปส์ซีโร่", [100, 120, 310, 150]),
            _ln("17.00", [420, 120, 500, 150]),
            _ln("1", [50, 165, 75, 195]),
            _ln("กล้วยหอมทอง", [100, 165, 300, 195]),
            _ln("9.00N", [420, 165, 500, 195]),
        ]
    )
    cls_cpu = classify_document_post(cpu_page)
    assert cls_cpu.doc_type == "receipt"
    assert cls_cpu.use_receipt_formatter is True


def test_classify_post_formal_tax_invoice_table_never_uses_receipt_formatter():
    # Full A4 tax invoice / receipt with HTML <table> must stay invoice_table
    page = _make_page(
        markdown="ใบเสร็จรับเงิน / ใบกำกับภาษี\n<table><tr><th>รายการ</th><th>จำนวนเงิน</th></tr><tr><td>ค่าบริการ</td><td>10,000.00</td></tr></table>",
        blocks=[schema.Block(id=0, label="table", bbox=[40, 200, 760, 620], score=0.98, order=1.0)],
    )
    cls = classify_document_post(page)
    assert cls.doc_type == "invoice_table"
    assert cls.use_receipt_formatter is False


def test_classify_post_multicolumn_and_general_and_mobile_card():
    mc_page = _make_page(
        width=1100,
        height=960,
        blocks=[
            schema.Block(id=0, label="text", bbox=[60, 150, 510, 760], score=0.95, order=1.0),
            schema.Block(id=1, label="text", bbox=[580, 150, 1040, 760], score=0.95, order=2.0),
        ],
    )
    assert classify_document_post(mc_page).doc_type == "multicolumn_doc"

    card_page = _make_page(dewarped=True, lines=[_ln("Acme Corp Business Card", [40, 40, 400, 80])])
    assert classify_document_post(card_page).doc_type == "mobile_card"

    gen_page = _make_page(lines=[_ln("บันทึกข้อความ ส่วนราชการ", [60, 60, 500, 100])])
    assert classify_document_post(gen_page).doc_type == "general_doc"
