"""Unit tests for Phase 4B: Thai Bank-Slip & PromptPay EMVCo QR Cryptographic Cross-Verifier,
Mobile 4-pt Rectification / CIE L*a*b* Flattening / Glare Occlusion, 2D Table Math Triangulation,
Percentage Share Verification, Multi-Page Continuation, Chart-vs-Table Guard & Thai Cell Wrap Join."""
from __future__ import annotations

import cv2
import numpy as np

from aksonocr_lite.audit import (
    audit_table_arithmetic,
    extract_table_continuation_state,
    parse_percentage_number,
)
from aksonocr_lite.mobile import (
    detect_glare_occlusion,
    flatten_illumination_lab,
    rectify_card_or_doc,
)
from aksonocr_lite.num_h64 import AksonNumH64Verifier
from aksonocr_lite.schema import LineAudit
from aksonocr_lite.slip_audit import (
    audit_slip_and_qr,
    crc16_ccitt_false,
    parse_thai_qr_payload,
    verify_emvco_crc,
)
from aksonocr_lite.table import grid_to_html, is_likely_chart_crop


def _tlv(tag: str, val: str) -> str:
    return f"{tag}{len(val):02d}{val}"


def _make_qr_img(payload: str, size: int = 240, pad: int = 32) -> np.ndarray:
    enc = cv2.QRCodeEncoder.create()
    mat = enc.encode(payload)
    qr = cv2.resize(mat, (size, size), interpolation=cv2.INTER_NEAREST)
    qr_bgr = cv2.cvtColor(qr, cv2.COLOR_GRAY2BGR)
    return cv2.copyMakeBorder(qr_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))


def test_bot_slip_mini_qr_crc16_and_cross_verification():
    # Official BOT Slip-Verify Mini-QR: Tag 00 -> (00="000001", 01="004" KBank, 02=transRef), Tag 51="TH", Tag 91=CRC16
    ref_true = "20261208KBANK00987654"
    sub00 = _tlv("00", "000001") + _tlv("01", "004") + _tlv("02", ref_true)
    body = _tlv("00", sub00) + _tlv("51", "TH") + "9104"
    payload = body + crc16_ccitt_false(body.encode("ascii"))

    assert verify_emvco_crc(payload, crc_tag="91") is True
    parsed = parse_thai_qr_payload(payload)
    assert parsed is not None
    assert parsed["standard"] == "bot_slip_verify"
    assert parsed["crc_valid"] is True
    assert parsed["bank_code"] == "004"
    assert parsed["trans_ref"] == ref_true
    assert parsed["embedded_date"] == (2026, 12, 8)

    # Render real QR onto a synthetic slip canvas
    canvas = np.full((640, 480, 3), (242, 248, 240), dtype=np.uint8)
    qr_img = _make_qr_img(payload, size=180, pad=20)
    canvas[380:600, 240:460] = qr_img

    # 1. Clean matching slip -> ZERO mismatches, 1 CRC-verified QR
    clean_lines = [
        {"text": "ธนาคารกสิกรไทย โอนเงินสำเร็จ", "bbox": [20, 30, 380, 65], "char_confidence": 0.99, "_line_id": 0},
        {"text": "8 ธ.ค. 2569 12:15", "bbox": [20, 80, 260, 110], "char_confidence": 0.99, "_line_id": 1},
        {"text": f"รหัสอ้างอิง {ref_true}", "bbox": [20, 220, 420, 250], "char_confidence": 0.98, "_line_id": 2},
    ]
    issues_ok, qrs_ok = audit_slip_and_qr(canvas, clean_lines)
    assert len(qrs_ok) == 1 and qrs_ok[0]["parsed"]["crc_valid"] is True
    assert issues_ok == []

    # 2. Tampered / OCR-confused slip (0->O in ref, wrong bank SCB header, wrong date 9 ธ.ค. 2569)
    bad_lines = [
        {"text": "SCB ไทยพาณิชย์ โอนเงินสำเร็จ", "bbox": [20, 30, 380, 65], "char_confidence": 0.99, "_line_id": 0},
        {"text": "9 ธ.ค. 2569 12:15", "bbox": [20, 80, 260, 110], "char_confidence": 0.99, "_line_id": 1},
        {"text": "รหัสอ้างอิง 20261208KBANKOO987654", "bbox": [20, 220, 420, 250], "char_confidence": 0.85, "_line_id": 2},
    ]
    issues_bad, _ = audit_slip_and_qr(canvas, bad_lines)
    kinds = {sp.kind: sp for sp in issues_bad}
    assert "slip_qr_ref_mismatch" in kinds
    assert kinds["slip_qr_ref_mismatch"].suggested_fix == ref_true
    assert "slip_qr_bank_mismatch" in kinds
    assert "slip_qr_date_mismatch" in kinds

    # 3. Corrupted CRC16 check
    bad_crc = payload[:-1] + ("0" if payload[-1] != "0" else "1")
    assert parse_thai_qr_payload(bad_crc)["crc_valid"] is False


def test_promptpay_payment_qr_amount_taxid_and_slip_arithmetic():
    # PromptPay Credit Transfer QR with valid Mod-11 Tax ID (1234567890121) and Tag 54 Amount = 1250.50 THB
    sub29 = _tlv("00", "A000000677010111") + _tlv("02", "1234567890121")
    body = _tlv("00", "01") + _tlv("01", "12") + _tlv("29", sub29) + _tlv("53", "764") + _tlv("54", "1250.50") + _tlv("58", "TH") + "6304"
    payload = body + crc16_ccitt_false(body.encode("ascii"))

    parsed = parse_thai_qr_payload(payload)
    assert parsed["standard"] == "promptpay_payment"
    assert parsed["crc_valid"] is True
    assert parsed["amount"] == 1250.50
    assert parsed["tax_id"] == "1234567890121"

    canvas = np.full((600, 480, 3), 255, dtype=np.uint8)
    qr_img = _make_qr_img(payload, size=200, pad=20)
    canvas[320:560, 120:360] = qr_img

    # Matching invoice -> zero issues
    ok_lines = [
        {"text": "เลขประจำตัวผู้เสียภาษี 1234567890121", "bbox": [20, 40, 400, 70], "char_confidence": 0.99, "_line_id": 0},
        {"text": "ยอดชำระ 1,250.50 บาท", "bbox": [20, 100, 340, 130], "char_confidence": 0.99, "_line_id": 1},
    ]
    iss_ok, qrs = audit_slip_and_qr(canvas, ok_lines)
    assert len(qrs) == 1 and iss_ok == []

    # Misread amount (1,259.50) + misread 1-digit Tax ID (1234567890129)
    bad_lines = [
        {"text": "เลขประจำตัวผู้เสียภาษี 1234567890129", "bbox": [20, 40, 400, 70], "char_confidence": 0.90, "_line_id": 0},
        {"text": "ยอดชำระ 1,259.50 บาท", "bbox": [20, 100, 340, 130], "char_confidence": 0.92, "_line_id": 1},
    ]
    iss_bad, _ = audit_slip_and_qr(canvas, bad_lines)
    by_k = {sp.kind: sp for sp in iss_bad}
    assert "qr_amount_mismatch" in by_k and by_k["qr_amount_mismatch"].suggested_fix == "1,250.50"
    assert "qr_id_mismatch" in by_k and by_k["qr_id_mismatch"].suggested_fix == "1234567890121"

    # Deterministic amount + fee != total check (without any QR)
    slip_lines = [
        {"text": "โอนเงินสำเร็จ", "bbox": [20, 20, 220, 50], "char_confidence": 0.99, "_line_id": 0},
        {"text": "จำนวนเงิน 1,000.00 บาท", "bbox": [20, 80, 320, 110], "char_confidence": 0.99, "_line_id": 1},
        {"text": "ค่าธรรมเนียม 15.00 บาท", "bbox": [20, 120, 320, 150], "char_confidence": 0.99, "_line_id": 2},
        {"text": "ยอดรวม 1,025.00 บาท", "bbox": [20, 160, 320, 190], "char_confidence": 0.99, "_line_id": 3},
    ]
    iss_arith, _ = audit_slip_and_qr(None, slip_lines)
    assert any(sp.kind == "slip_amount_fee_mismatch" and sp.suggested_fix == "1,015.00" for sp in iss_arith)


def test_mobile_rectification_lab_flattening_and_glare_occlusion():
    # 1. Tilted cyan Thai-ID-shaped card on a dark gray table -> rectify_card_or_doc must succeed
    scene = np.full((900, 1200, 3), (45, 45, 50), dtype=np.uint8)
    card_pts = np.array([[180, 190], [990, 140], [1030, 670], [140, 720]], dtype=np.int32)
    cv2.fillConvexPoly(scene, card_pts, (235, 220, 195))  # light cyan-blue card plastic
    rect, did_rect = rectify_card_or_doc(scene, min_short_side=640)
    assert did_rect is True
    assert min(rect.shape[:2]) >= 640
    ar = rect.shape[1] / rect.shape[0]
    assert 1.40 <= ar <= 1.75

    # Clean flat white A4 scan must NEVER be warped
    flat_scan = np.full((1200, 850, 3), 252, dtype=np.uint8)
    cv2.putText(flat_scan, "123,456.78", (100, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 2)
    _, did_flat_rect = rectify_card_or_doc(flat_scan)
    assert did_flat_rect is False

    # Card on dark desk with bright corner glare leaking into bottom-left image corner (0, H-1)
    # must NOT warp using the glare-spiked Otsu trapezoid; must stay straight with valid card proportions.
    glare_scene = np.full((1024, 768, 3), (45, 45, 50), dtype=np.uint8)
    cv2.rectangle(glare_scene, (20, 40), (585, 920), (235, 225, 210), -1)
    # Bright glare leaking from card bottom-left all the way into image corner (0, 1023)
    cv2.fillConvexPoly(
        glare_scene,
        np.array([[0, 860], [90, 880], [60, 1023], [0, 1023]], dtype=np.int32),
        (225, 225, 225),
    )
    rect_g, did_g = rectify_card_or_doc(glare_scene, min_short_side=640)
    if did_g:
        # Must NOT contain dark desk corner triangle inside top-right / bottom-right of rectified card
        br_patch = rect_g[-40:, -40:]
        assert float(np.median(br_patch)) > 150.0

    # 2. Chroma-safe CIE L*a*b* illumination flattening: removes strong shadow while keeping blue ink chroma
    card = np.full((500, 800, 3), (230, 210, 180), dtype=np.uint8)  # cyan background
    cv2.putText(card, "29 Mar. 2032", (120, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (180, 65, 25), 4)  # royal blue ink
    grad = np.linspace(0.42, 1.0, 800, dtype=np.float32)[None, :, None]
    shadowed = np.clip(card.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    fixed, did_flat = flatten_illumination_lab(shadowed)
    assert did_flat is True
    # Luminance span left-vs-right must shrink dramatically
    l_before = cv2.cvtColor(shadowed, cv2.COLOR_BGR2LAB)[:, :, 0]
    l_after = cv2.cvtColor(fixed, cv2.COLOR_BGR2LAB)[:, :, 0]
    assert (np.median(l_after[:, -80:]) - np.median(l_after[:, :80])) < 0.4 * (np.median(l_before[:, -80:]) - np.median(l_before[:, :80]))
    # Flat clean scan untouched
    _, did_clean = flatten_illumination_lab(flat_scan)
    assert did_clean is False

    # 3. Specular glare detection: catches bright white glare on cyan card, ZERO false positives on white paper!
    glared = card.copy()
    cv2.circle(glared, (420, 250), 42, (254, 254, 254), -1)  # intense white specular glare over '2032'
    lines_card = [
        {"text": "31 NMar. 203", "bbox": [115.0, 215.0, 410.0, 275.0], "_line_id": 0},
        {"text": "29 Mar. 2032", "bbox": [115.0, 40.0, 350.0, 80.0], "_line_id": 1},
    ]
    g_issues = detect_glare_occlusion(glared, lines_card)
    assert len(g_issues) == 1
    assert g_issues[0].kind == "glare_occlusion" and g_issues[0].severity == "high"
    assert lines_card[0].get("_glare_occluded") is True
    assert lines_card[1].get("_glare_occluded") is None

    # Glare-occluded line must NEVER be auto-mutated by --numeric-rescue!
    class _StubEngine:
        def recognize_detailed(self, crops, collect_audit=True):
            return [{"text": "31 Mar. 2023", "confidence": 0.99, "char_confidence": 0.99,
                     "audit": {"risk_score": 0.01, "min_num_margin": 0.99, "min_dotcomma_margin": 0.99}}]

    ver = object.__new__(AksonNumH64Verifier)
    ver.engine = _StubEngine()
    aud0 = LineAudit(
        risk_score=0.85, needs_review=True, has_numeric=True,
        min_char_conf=0.50, min_margin=0.20, min_num_conf=0.50, min_num_margin=0.20,
        min_dotcomma_margin=0.90, max_blank_num_alt=0.0, max_blank_dotcomma_alt=0.0,
    )
    lines_card[0]["confidence"] = 0.60
    lines_card[0]["char_confidence"] = 0.70
    ver.verify_lines([np.full((24, 80, 3), 255, dtype=np.uint8)], [lines_card[0]], [aud0], numeric_rescue=True)
    assert lines_card[0]["text"] == "31 NMar. 203"  # NOT silently overwritten!

    # Zero false positives on white scanned paper
    assert detect_glare_occlusion(flat_scan, [{"text": "123,456.78", "bbox": [95.0, 150.0, 380.0, 210.0], "_line_id": 0}]) == []


def test_2d_table_math_triangulation_percentage_and_multipage_carry():
    assert parse_percentage_number("52.48%") == 52.48
    assert parse_percentage_number("๑๐๐.๐๐%") == 100.0
    assert parse_percentage_number("-") == 0.0

    # 1. 2D Table Math Triangulation: Row 2, Col 2 is '150.00' instead of true '50.00' (+100.00 error in BOTH row & col!)
    html_2d = (
        "<table>"
        "<tr><th>รายการ</th><th>Q1</th><th>Q2</th><th>รวม</th></tr>"
        "<tr><td>สินค้า A</td><td>100.00</td><td>200.00</td><td>300.00</td></tr>"
        "<tr><td>สินค้า B</td><td>150.00</td><td>150.00</td><td>200.00</td></tr>"  # Q2 should be 50.00!
        "<tr><td>สินค้า C</td><td>40.00</td><td>60.00</td><td>100.00</td></tr>"
        "<tr><td>สินค้า D</td><td>20.00</td><td>30.00</td><td>50.00</td></tr>"
        "<tr><td>รวมทั้งสิ้น</td><td>310.00</td><td>340.00</td><td>650.00</td></tr>"
        "</table>"
    )
    issues_2d = audit_table_arithmetic(html_2d, [0, 0, 500, 300])
    tri = [sp for sp in issues_2d if sp.kind == "table_cell_math_triangulated"]
    assert len(tri) == 1
    assert "row 3, col 3" in tri[0].message
    assert tri[0].suggested_fix == "50.00"

    # 2. Percentage share check: row 2 has count=20 / total=200 (10.00%) misread as '18.00'
    html_pct = (
        "<table>"
        "<tr><th>กลุ่ม</th><th>จำนวน</th><th>ร้อยละ</th></tr>"
        "<tr><td>ก</td><td>100</td><td>50.00</td></tr>"
        "<tr><td>ข</td><td>20</td><td>18.00</td></tr>"  # should be 10.00!
        "<tr><td>ค</td><td>40</td><td>20.00</td></tr>"
        "<tr><td>ง</td><td>40</td><td>20.00</td></tr>"
        "<tr><td>รวมทั้งสิ้น</td><td>200</td><td>100.00</td></tr>"
        "</table>"
    )
    issues_pct = audit_table_arithmetic(html_pct, [0, 0, 400, 300])
    pm = [sp for sp in issues_pct if sp.kind == "table_pct_mismatch"]
    assert len(pm) == 1 and pm[0].suggested_fix == "10.00"

    # 3. Multi-page table continuation carry
    page1_html = (
        "<table>"
        "<tr><th>รายการ</th><th>งบประมาณ</th></tr>"
        "<tr><td>ข้อ 1</td><td>100.00</td></tr>"
        "<tr><td>ข้อ 2</td><td>200.00</td></tr>"
        "</table>"
    )
    carry = extract_table_continuation_state(page1_html, [50.0, 500.0, 550.0, 950.0], page_width=600.0)
    assert carry is not None and carry["running_col_sums"][1] == 300.0

    page2_ok = (
        "<table>"
        "<tr><td>ข้อ 3</td><td>150.00</td></tr>"
        "<tr><td>ข้อ 4</td><td>50.00</td></tr>"
        "<tr><td>รวมทั้งสิ้น</td><td>500.00</td></tr>"
        "</table>"
    )
    assert audit_table_arithmetic(page2_ok, [52.0, 40.0, 548.0, 300.0], carry_in=carry) == []

    page2_bad = page2_ok.replace("500.00", "550.00")
    assert any(sp.kind == "table_math_mismatch" for sp in audit_table_arithmetic(page2_bad, [52.0, 40.0, 548.0, 300.0], carry_in=carry))


def test_chart_vs_table_guard_and_thai_cell_wrap_join():
    # Bar chart with 5 thick solid colored bars -> demoted to chart!
    chart_img = np.full((400, 600, 3), 255, dtype=np.uint8)
    for k, h_bar in enumerate([160, 240, 200, 290, 220]):
        x0 = 60 + k * 100
        cv2.rectangle(chart_img, (x0, 360 - h_bar), (x0 + 62, 360), (200, 110, 40), -1)
    assert is_likely_chart_crop(chart_img, [0, 0, 600, 400]) is True

    # Normal text table with thin gridlines -> NOT a chart!
    tbl_img = np.full((400, 600, 3), 255, dtype=np.uint8)
    for y in [20, 100, 200, 300, 380]:
        cv2.line(tbl_img, (20, y), (580, y), (20, 20, 20), 2)
    for x in [20, 250, 420, 580]:
        cv2.line(tbl_img, (x, 20), (x, 380), (20, 20, 20), 2)
    cv2.putText(tbl_img, "Budget 125,000.00", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    assert is_likely_chart_crop(tbl_img, [0, 0, 600, 400]) is False

    # Smart Thai line-wrap join in grid_to_html
    cells = [
        {"bbox": [0, 0, 200, 80], "row": 0, "col": 0, "rowspan": 1, "colspan": 1, "is_header": False},
        {"bbox": [200, 0, 350, 80], "row": 0, "col": 1, "rowspan": 1, "colspan": 1, "is_header": False},
    ]
    lines = [
        {"text": "โครงการพัฒนา", "bbox": [10, 10, 180, 32]},
        {"text": "เกษตรกรปราดเปรื่อง", "bbox": [10, 42, 180, 64]},
        {"text": "ปีงบประมาณ", "bbox": [210, 10, 330, 32]},
        {"text": "2567", "bbox": [210, 42, 290, 64]},
    ]
    html_out = grid_to_html(cells, lines)
    assert "<td>โครงการพัฒนาเกษตรกรปราดเปรื่อง</td>" in html_out
    assert "<td>ปีงบประมาณ 2567</td>" in html_out


def test_rectify_skips_frame_touching_closeup_receipt():
    # Close-up thermal receipt held in hand touching top, right, and bottom borders MUST NOT be clipped
    img = np.full((600, 800, 3), 50, dtype=np.uint8)
    # White paper occupying x=140..799, y=0..599 (touches 3 edges -> >= 2 border corners)
    img[:, 140:] = 240
    cv2.putText(img, "14.00N", (690, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    out, did_rect = rectify_card_or_doc(img)
    assert did_rect is False
    assert out.shape == img.shape

