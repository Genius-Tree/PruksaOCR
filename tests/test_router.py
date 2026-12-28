"""Unit tests for automatic document-type & layout routing (`aksonocr_lite.router`)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from aksonocr_lite import schema
from aksonocr_lite.router import (
    HybridPolicy,
    PreRouteResult,
    classify_document_post,
    decide_layout_order_from_blocks,
    has_wired_table_grid,
    is_multicolumn_blocks,
    route_document_pre,
    should_escalate_to_vlm,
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
    assert (route.reading_order, route.tables) == ("auto", "sure")      # a photographed book or invoice looks the same from here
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


_LAW = [
    "ข้อ ๑๐๕ ให้องค์กรปกครองส่วนท้องถิ่นจัดทำบัญชีโดยระบบบัญชีคอมพิวเตอร์",
    "(๑) ระบบงบประมาณ ประกอบด้วยการจัดทำข้อบัญญัติงบประมาณรายจ่าย",
    "(๒) ระบบรายรับ ประกอบด้วยการรับเงินทุกประเภท รวมทั้งการออกใบเสร็จรับเงิน",
    "(๓) ระบบรายจ่าย ประกอบด้วยการก่อหนี้ผูกพันและการเบิกจ่ายเงิน รวมทั้งการ",
    "จัดทำฎีการายงานและทะเบียนต่าง ๆ ที่เกี่ยวข้อง",
    "(๔) ระบบบัญชี ประกอบด้วยการจัดทำบัญชีและทะเบียนต่าง ๆ รวมทั้งการจัดทำ",
]


def _law_page(*more):
    return _make_page(lines=[_ln(t, [60, 60 + 40 * i, 700, 90 + 40 * i]) for i, t in enumerate([*_LAW, *more])])


@pytest.mark.parametrize("more", [
    (),                                                                                     # names a receipt
    ("และให้หักค่าธรรมเนียมการโอนเงินผ่านระบบพร้อมเพย์จากผู้รับเงินตามอัตราที่กำหนด",),               # a transfer
    ("ให้แนบสำเนาบัตรประจำตัวประชาชนของผู้มีสิทธิรับเงินพร้อมลงลายมือชื่อรับรองสำเนาถูกต้อง",),        # an ID card
    ("ผู้ขายได้ยื่นใบเสนอราคาและใบแจ้งหนี้พร้อมภาษีมูลค่าเพิ่มตามที่ตกลงกันไว้ในสัญญาแล้ว",),              # an invoice
])
def test_a_page_of_running_text_is_not_the_paper_it_talks_about(more):
    cls = classify_document_post(_law_page(*more))
    assert (cls.doc_type, cls.use_receipt_formatter) == ("general_doc", False)


def test_a_photo_of_running_text_is_no_receipt_by_its_dark_surround():
    pre = PreRouteResult("slip_receipt", "auto", "sure", False, False, "receipt_photo")
    assert classify_document_post(_law_page(), pre_route=pre).doc_type == "general_doc"
    meal = [_ln("ร้านอาหาร", [60, 60, 300, 90]), _ln("ข้าวผัด", [60, 100, 300, 130]), _ln("60", [400, 100, 440, 130]), _ln("น้ำเปล่า 10 บาท", [60, 140, 440, 170])]
    assert classify_document_post(_make_page(lines=meal), pre_route=pre).doc_type == "receipt"


def test_a_receipt_with_a_few_long_lines_stays_one_and_a_slip_code_beats_running_text():
    items = [f"รายการที่ {i} 25.00" for i in range(30)]
    receipt = _make_page(lines=[_ln(t, [60, 20 * i, 700, 18 + 20 * i]) for i, t in enumerate([*_LAW, "ใบเสร็จรับเงิน", *items])])
    assert classify_document_post(receipt).doc_type == "receipt"
    qr = [{"parsed": {"standard": "bot_slip_verify", "bank_name": "Kasikornbank", "crc_valid": True}}]
    assert classify_document_post(_law_page(), decoded_qrs=qr).doc_type == "bank_slip"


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
    card_page.flattened = True                                      # any photographed page, not a card cut out of its photo
    assert classify_document_post(card_page).doc_type == "general_doc"
    card_page.rectified = True                                      # a card, and flattened as well
    assert classify_document_post(card_page).doc_type == "mobile_card"

    gen_page = _make_page(lines=[_ln("บันทึกข้อความ ส่วนราชการ", [60, 60, 500, 100])])
    assert classify_document_post(gen_page).doc_type == "general_doc"


def test_hybrid_escalation_keeps_clean_pages_on_cpu():
    # Clean invoice / slip / single-warning page with high median confidence stays on CPU
    lines = [_ln(f"บรรทัด {i}", [40, 40 + i * 30, 500, 65 + i * 30]) for i in range(10)]
    pg = _make_page(lines=lines)
    pg.audit_summary = {
        "total_lines": 10,
        "flagged_lines": 1,
        "review_rate_pct": 10.0,
        "high_severity_issues": 1,
        "issues_by_kind": {"low_num_margin": 1},
    }
    dec = should_escalate_to_vlm(pg)
    assert dec.escalate is False
    assert dec.reasons == []


def test_hybrid_escalation_triggers_on_critical_glare_rate_conf_and_empty():
    lines = [_ln(f"บรรทัด {i}", [40, 40 + i * 30, 500, 65 + i * 30]) for i in range(10)]

    # 1. Critical contradiction (Mod-11 / table math / QR mismatch)
    pg_crit = _make_page(lines=lines)
    pg_crit.audit_summary = {
        "total_lines": 10, "flagged_lines": 1, "review_rate_pct": 10.0,
        "high_severity_issues": 1, "issues_by_kind": {"invalid_thai_id_checksum": 1},
    }
    assert should_escalate_to_vlm(pg_crit).escalate is True

    # 2. Specular glare occlusion (>=2 hits)
    pg_glare = _make_page(lines=lines)
    pg_glare.audit_summary = {
        "total_lines": 10, "flagged_lines": 2, "review_rate_pct": 20.0,
        "high_severity_issues": 1, "issues_by_kind": {"glare_occlusion": 2},
    }
    assert should_escalate_to_vlm(pg_glare).escalate is True

    # 3. Multiple high-severity issues (>=2)
    pg_high = _make_page(lines=lines)
    pg_high.audit_summary = {
        "total_lines": 10, "flagged_lines": 2, "review_rate_pct": 20.0,
        "high_severity_issues": 2, "issues_by_kind": {"low_num_margin": 2},
    }
    assert should_escalate_to_vlm(pg_high).escalate is True

    # 4. High review rate (>=30% & >=4 lines)
    pg_rate = _make_page(lines=lines)
    pg_rate.audit_summary = {
        "total_lines": 10, "flagged_lines": 4, "review_rate_pct": 40.0,
        "high_severity_issues": 0, "issues_by_kind": {"low_char_conf": 4},
    }
    assert should_escalate_to_vlm(pg_rate).escalate is True

    # 5. Low median character confidence (<0.94)
    blur_lines = [
        schema.Line(
            text=f"เบลอ {i}", confidence=0.6, char_confidence=0.89,
            bbox=[40, 40 + i * 30, 500, 65 + i * 30],
            poly=[[40, 40], [500, 40], [500, 65], [40, 65]],
        )
        for i in range(6)
    ]
    pg_blur = _make_page(lines=blur_lines)
    pg_blur.audit_summary = {"total_lines": 6, "flagged_lines": 1, "review_rate_pct": 16.7, "high_severity_issues": 0}
    assert should_escalate_to_vlm(pg_blur).escalate is True

    # 6. Near-empty CPU extraction on substantial page
    pg_empty = _make_page(width=800, height=1000, lines=[_ln("x", [40, 40, 80, 70])])
    assert should_escalate_to_vlm(pg_empty, HybridPolicy()).escalate is True

    # 7. Newly covered critical kinds (QR CRC invalid, VAT mismatch, invalid PromptPay ID)
    for k in ("qr_crc_invalid", "table_vat_mismatch", "invalid_promptpay_id"):
        pg_k = _make_page(lines=lines)
        pg_k.audit_summary = {"total_lines": 10, "flagged_lines": 1, "review_rate_pct": 10.0, "high_severity_issues": 1, "issues_by_kind": {k: 1}}
        assert should_escalate_to_vlm(pg_k).escalate is True


def test_classify_post_promptpay_payment_standard_name():
    page = _make_page(lines=[_ln("ชำระเงินสำเร็จ", [100, 50, 400, 90]), _ln("จำนวนเงิน 500.00 บาท", [100, 120, 420, 160])])
    pp_qr = [{"parsed": {"standard": "promptpay_payment", "crc_valid": True, "amount": 500.0}}]
    cls = classify_document_post(page, decoded_qrs=pp_qr)
    assert cls.doc_type == "bank_slip"
    assert "PromptPay QR" in cls.signals
