"""Unit tests for Phase 5A/5B runtime: Cross-Tokenizer CTC Lattice Fusion, Prefix Beam Search, 4-View TTA,
Zero-Halu rescue guards, Thai diacritic absorption, and layout/orientation reading-order fixes (no torch)."""
from __future__ import annotations

import numpy as np

from aksonocr_lite.fusion import (
    ctc_forward_log_prob,
    ctc_prefix_beam_search,
    encode_for_charset,
    make_tta_views,
    rescore_dual_ctc_candidates,
)


def test_cross_tokenizer_ctc_lattice_fusion_beam_search_and_tta():
    # Heterogeneous tokenizers: H48 has multi-char Thai clusters ('ที่'), H64 has single chars ('ท','ี','่')
    h48_chars = ["", "ที่", "4", "3", ".", ",", "0"]
    h64_chars = ["", "ท", "ี", "่", "4", "3", ".", ",", "0"]

    assert encode_for_charset("ที่4.30", h48_chars) == [1, 2, 4, 3, 6]
    assert encode_for_charset("ที่4.30", h64_chars) == [1, 2, 3, 4, 6, 5, 8]

    # Build a tricky CTC posterior where H48 slightly prefers '4,30' (syntax invalid!) while H64 strongly prefers '4.30'
    def _mk_probs(chars, frames):
        p = np.full((len(frames), len(chars)), 1e-4, dtype=np.float32)
        for t, d in enumerate(frames):
            for k, v in d.items():
                p[t, chars.index(k)] = v
            p[t] /= p[t].sum()
        return p

    p48 = _mk_probs(h48_chars, [
        {"4": 0.98}, {",": 0.55, ".": 0.43}, {"3": 0.98}, {"0": 0.98},
    ])
    p64 = _mk_probs(h64_chars, [
        {"4": 0.99}, {"": 0.90}, {".": 0.97, ",": 0.02}, {"": 0.90}, {"3": 0.99}, {"": 0.90}, {"0": 0.99},
    ])

    # Exact CTC forward prob must be finite and higher for '4.30' under H64
    lp64 = np.log(p64)
    assert ctc_forward_log_prob(lp64, encode_for_charset("4.30", h64_chars)) > ctc_forward_log_prob(lp64, encode_for_charset("4,30", h64_chars))

    # Beam search recovers both '4,30' and '4.30' from H48
    beams48 = [t for t, _ in ctc_prefix_beam_search(p48, h48_chars, beam_width=4)]
    assert "4,30" in beams48 and "4.30" in beams48

    # Cross-tokenizer joint lattice rescoring selects '4.30' cleanly!
    ranked = rescore_dual_ctc_candidates(["4,30", "4.30"], p48, h48_chars, p64, h64_chars, alpha_h64=0.60)
    assert ranked[0][0] == "4.30"
    assert ranked[0][1] > ranked[1][1]

    # 4-view TTA produces 4 valid BGR crops
    crop = np.full((28, 96, 3), 240, dtype=np.uint8)
    views = make_tta_views(crop)
    assert len(views) == 4
    assert views[1].shape[0] > crop.shape[0]  # padded view
    assert views[3].shape[1] < crop.shape[1]  # 0.94x width view


def test_vacuous_margin_and_short_stub_rescue_guards():
    from aksonocr_lite.num_h64 import AksonNumH64Verifier
    from aksonocr_lite.schema import LineAudit

    class _FakeEngine:
        def __init__(self, outs):
            self._outs = outs
        def recognize_detailed(self, crops, collect_audit=True):
            return self._outs[:len(crops)]

    v = object.__new__(AksonNumH64Verifier)
    # Case 1: 18-char prose line where H64 drops all digits (vacuous min_num_margin=1.0) -> MUST NOT rescue!
    # Case 2: 2-char pure integer stub '25' with low_ak_m and no '.'/',' -> MUST NOT rescue!
    # Case 3: 6-char decimal '159,43' -> '159.43' (syntax anomaly) -> MUST rescue!
    v.engine = _FakeEngine([
        {"text": "ข้อความภาษาไทยยาว", "char_confidence": 0.82, "audit": {"min_num_margin": 1.0, "min_dotcomma_margin": 1.0, "risk_score": 0.05}},
        {"text": "26", "char_confidence": 0.99, "audit": {"min_num_margin": 0.99, "min_dotcomma_margin": 1.0, "risk_score": 0.0}},
        {"text": "159.43", "char_confidence": 0.99, "audit": {"min_num_margin": 0.99, "min_dotcomma_margin": 0.99, "risk_score": 0.0}},
    ])
    crops = [np.full((32, 160, 3), 255, dtype=np.uint8) for _ in range(3)]
    lines = [
        {"text": "ข้อความภาษาไทยยาว1", "bbox": [0, 0, 100, 20], "confidence": 0.87, "char_confidence": 0.87},
        {"text": "25", "bbox": [0, 0, 40, 20], "confidence": 0.80, "char_confidence": 0.80},
        {"text": "159,43", "bbox": [0, 0, 80, 20], "confidence": 0.90, "char_confidence": 0.90},
    ]
    audits = [
        LineAudit(
            has_numeric=True, risk_score=0.35, min_char_conf=0.80, min_margin=0.55,
            min_num_conf=0.80, min_num_margin=0.55, min_dotcomma_margin=1.0,
            max_blank_num_alt=0.0, max_blank_dotcomma_alt=0.0, needs_review=True,
        ),
        LineAudit(
            has_numeric=True, risk_score=0.40, min_char_conf=0.75, min_margin=0.30,
            min_num_conf=0.75, min_num_margin=0.30, min_dotcomma_margin=1.0,
            max_blank_num_alt=0.0, max_blank_dotcomma_alt=0.0, needs_review=True,
        ),
        LineAudit(
            has_numeric=True, risk_score=0.60, min_char_conf=0.85, min_margin=0.50,
            min_num_conf=0.95, min_num_margin=0.95, min_dotcomma_margin=0.50,
            max_blank_num_alt=0.0, max_blank_dotcomma_alt=0.0, needs_review=True,
        ),
    ]
    v.verify_lines(crops, lines, audits, numeric_rescue=True)
    assert lines[0]["text"] == "ข้อความภาษาไทยยาว1"  # protected by vacuous-margin guard!
    assert lines[1]["text"] == "25"                  # protected by no-context short-stub guard!
    assert lines[2]["text"] == "159.43"              # syntax error cleanly rescued!


def test_thai_diacritic_absorption_and_orphan_block_ordering():
    from aksonocr_lite.det import drop_mark_fragments
    from aksonocr_lite.pipeline import assign_lines, sort_block_lines, xy_cut_order

    def _q(x0, y0, x1, y1):
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)

    # 1. Parent Thai line + detached DBNet-unclipped ascender & descender marks + real separate line below
    parent = _q(150, 420, 1100, 500)      # H=80, W=950
    asc = _q(570, 380, 690, 440)          # overlapping top fringe (h=60 < 0.85*80, ar=2.0) -> MUST absorb & expand y0!
    desc = _q(800, 480, 845, 525)         # overlapping bottom fringe (h=45, protrusion=25) -> MUST absorb & expand y1!
    next_line = _q(150, 560, 430, 640)    # separate line below (H=80, gap=60) -> MUST stay separate!
    res = drop_mark_fragments([parent, asc, desc, next_line])
    assert len(res) == 2
    assert float(res[0][:, 1].min()) < 400.0  # expanded upward to include ascender!
    assert float(res[0][:, 1].max()) > 515.0  # expanded downward to include descender!

    # 1b. Dense ID-card layout guard: normal-height lines above/below a tall header must NEVER be absorbed!
    id_header = _q(55, 88, 844, 209)      # tall name line (H=121)
    id_num = _q(430, 51, 791, 105)        # 13-digit ID (h=54 >= 0.85*med_h, ar=6.7) -> MUST stay separate!
    id_en = _q(385, 181, 621, 232)        # English name (h=51, ar=4.6) -> MUST stay separate!
    id_dob = _q(322, 268, 669, 334)       # DOB (h=66) -> MUST stay separate!
    assert len(drop_mark_fragments([id_header, id_num, id_en, id_dob])) == 4

    # 2. Distant body orphan lines must NEVER be sucked into small top header blocks (royal_gazette bug!)
    regions = [
        {"label": "header", "bbox": [140, 150, 460, 205], "score": 0.9, "order": 0},
        {"label": "header", "bbox": [540, 130, 725, 208], "score": 0.9, "order": 1},
        {"label": "header", "bbox": [900, 170, 1140, 207], "score": 0.9, "order": 2},
    ]
    lines = [
        {"bbox": [150, 170, 450, 200], "text": "เล่ม ๑๔๓"},
        {"bbox": [560, 140, 710, 175], "text": "หน้า ๕๙"},
        {"bbox": [220, 400, 1050, 435], "text": "๓. สำนักงานใหญ่"},
        {"bbox": [220, 460, 1050, 495], "text": "๔. คณะกรรมการ"},
    ]
    orph_blocks = assign_lines(lines, [0, 1, 2, 3], regions, create_orphan_blocks=True)
    assert len(orph_blocks) == 1
    assert orph_blocks[0]["_lines"] == [2, 3]
    assert regions[0]["_lines"] == [0] and regions[1]["_lines"] == [1]
    ordered = xy_cut_order(regions + orph_blocks)
    assert ordered[-1] is orph_blocks[0]

    # 3. DPI-adaptive sort_block_lines must keep same-row segments left-to-right even with 10px y jitter
    hi_lines = [
        {"bbox": [1056, 316, 1411, 376], "text": "เจียดทอง"},
        {"bbox": [1469, 314, 1805, 374], "text": "พานทอง"},
    ]
    assert sort_block_lines([0, 1], hi_lines) == [0, 1]


def test_heading_blocks_do_not_absorb_uncovered_lines_below():
    from aksonocr_lite.pipeline import assign_lines

    # 1. figure_title never absorbs uncovered lines outside its box
    regions = [{"label": "figure_title", "bbox": [100, 100, 600, 140], "score": 0.95, "order": 0}]
    lines = [
        {"bbox": [110, 105, 580, 135], "text": "หัวข้อตาราง"},
        {"bbox": [120, 155, 220, 185], "text": "1"},
        {"bbox": [260, 155, 360, 185], "text": "0.520"},
    ]
    orphs = assign_lines(lines, [0, 1, 2], regions, create_orphan_blocks=True)
    assert regions[0]["_lines"] == [0]
    assert len(orphs) == 1 and orphs[0]["_lines"] == [1, 2]

    # 2. paragraph_title and doc_title never reach upward above their top edge to steal lines
    for label in ("paragraph_title", "doc_title"):
        regions = [{"label": label, "bbox": [100, 200, 600, 240], "score": 0.95, "order": 0}]
        lines = [
            {"bbox": [120, 160, 500, 190], "text": "บรรทัดเหนือหัวข้อ"},
            {"bbox": [110, 205, 580, 235], "text": "หัวข้อ"},
        ]
        orphs = assign_lines(lines, [0, 1], regions, create_orphan_blocks=True)
        assert regions[0]["_lines"] == [1]
        assert len(orphs) == 1 and orphs[0]["_lines"] == [0]

    # 3. Orphan grouping never bridges across an intervening populated region
    regions = [{"label": "figure_title", "bbox": [100, 180, 600, 220], "score": 0.95, "order": 1}]
    lines = [
        {"bbox": [100, 100, 400, 130], "text": "บน"},
        {"bbox": [110, 185, 580, 215], "text": "กลาง"},
        {"bbox": [100, 270, 400, 300], "text": "ล่าง"},
    ]
    orphs = assign_lines(lines, [0, 1, 2], regions, create_orphan_blocks=True)
    assert regions[0]["_lines"] == [1]
    assert [o["_lines"] for o in orphs] == [[0], [2]]

    # 4. Orphan line above paragraph_title must not jump across it into a text block below
    regions = [
        {"label": "paragraph_title", "bbox": [148, 989, 226, 1018], "score": 0.95, "order": 0},
        {"label": "text", "bbox": [175, 1023, 208, 1047], "score": 0.95, "order": 1},
    ]
    lines = [
        {"bbox": [150, 961, 219, 993], "text": "อันตราย"},
        {"bbox": [149, 990, 227, 1019], "text": "ขนาดบรรจุ"},
        {"bbox": [170, 1018, 212, 1052], "text": "50"},
    ]
    orphs = assign_lines(lines, [0, 1, 2], regions, create_orphan_blocks=True)
    assert regions[0]["_lines"] == [1]
    assert regions[1]["_lines"] == [2]
    assert [o["_lines"] for o in orphs] == [[0]]


def test_sort_block_lines_splits_low_dpi_parallel_columns_and_keeps_kv_paired():
    from aksonocr_lite.pipeline import sort_block_lines

    # 1. Parallel bilingual/prose columns at low DPI (~12px line height, 18px gutter) under a wide header
    lines = [
        {"bbox": [20, 57, 483, 73], "text": "บริการความช่วยเหลือ 24 ชั่วโมง โดยบริษัทเอดับเบิลยูพีเซอร์วิสเซส จำกัด"},
        {"bbox": [22, 74, 273, 86], "text": "24-Hours Assistance services provided by AWP Services Ltd."},
        {"bbox": [22, 91, 260, 103], "text": "Sales Tel. +66 2 305 8512 Email info@example.com"},
        {"bbox": [22, 107, 260, 119], "text": "Claim Tel. +66 2 342 3237 Fax +66 2 342 3200"},
        {"bbox": [291, 74, 540, 86], "text": "898 อาคารเพลินจิตทาวเวอร์ ถนนเพลินจิต แขวงลุมพินี เขตปทุมวัน"},
        {"bbox": [291, 91, 540, 103], "text": "กรุงเทพมหานคร 10330 โทรศัพท์ 0 2657 2555 โทรสาร 0 2657 2500"},
        {"bbox": [291, 107, 540, 119], "text": "ทะเบียนนิติบุคคลเลขประจำตัวผู้เสียภาษีเลขที่ 0107566000062"},
    ]
    assert sort_block_lines(list(range(len(lines))), lines, split_columns=True) == [0, 1, 2, 3, 4, 5, 6]

    # 2. Item/amount key-value table stays row-paired
    kv = [
        {"bbox": [20, 100, 300, 125], "text": "ค่าใช้บริการรายเดือน กรกฎาคม"},
        {"bbox": [420, 100, 500, 125], "text": "590.00"},
        {"bbox": [20, 130, 300, 155], "text": "ภาษีมูลค่าเพิ่ม 7 เปอร์เซ็นต์"},
        {"bbox": [420, 130, 500, 155], "text": "41.30"},
        {"bbox": [20, 160, 300, 185], "text": "รวมจำนวนเงินทั้งสิ้นสุทธิ"},
        {"bbox": [420, 160, 500, 185], "text": "631.30"},
    ]
    assert sort_block_lines(list(range(len(kv))), kv, split_columns=True) == [0, 1, 2, 3, 4, 5]

    # 3. Two-line colon label column beside wrapped values stays row-paired
    colon_kv = [
        {"bbox": [220, 100, 320, 125], "text": "ภาคเหนือ:"},
        {"bbox": [380, 100, 820, 125], "text": "จังหวัดแม่ฮ่องสอน เชียงใหม่ เชียงราย ลำพูน ลำปาง ตาก"},
        {"bbox": [220, 130, 320, 155], "text": "ภาคกลาง:"},
        {"bbox": [380, 130, 820, 155], "text": "จังหวัดนครสวรรค์ อุทัยธานี ชัยนาท สิงห์บุรี อ่างทอง"},
        {"bbox": [380, 160, 820, 185], "text": "พระนครศรีอยุธยา กาญจนบุรี ราชบุรี นครปฐม สมุทรสาคร"},
        {"bbox": [380, 190, 650, 215], "text": "รวมทั้งกรุงเทพมหานครและปริมณฑล"},
    ]
    assert sort_block_lines(list(range(len(colon_kv))), colon_kv, split_columns=True) == [0, 1, 2, 3, 4, 5]

    # 4. Two-column Thai person/committee list stays row-paired
    people = [
        {"bbox": [100, 100, 360, 125], "text": "๑. นายสันติ พร้อมพัฒน์"},
        {"bbox": [480, 100, 760, 125], "text": "เป็นประธานคณะกรรมาธิการ"},
        {"bbox": [100, 130, 360, 155], "text": "๒. นายศักดิ์สยาม ชิดชอบ"},
        {"bbox": [480, 130, 760, 155], "text": "เป็นรองประธานคณะกรรมาธิการ คนที่หนึ่ง"},
        {"bbox": [100, 160, 360, 185], "text": "๓. นางสาวศิริกัญญา ตันสกุล"},
        {"bbox": [480, 160, 760, 185], "text": "เป็นรองประธานคณะกรรมาธิการ คนที่สอง"},
    ]
    assert sort_block_lines(list(range(len(people))), people, split_columns=True) == [0, 1, 2, 3, 4, 5]

    # 5. Centered straddling heading above two diagram columns reads title then left column then right column
    centered = [
        {"bbox": [1061, 100, 1612, 180], "text": "ทำความเข้าใจให้ตรงกัน"},
        {"bbox": [480, 200, 990, 250], "text": "Risk = probability"},
        {"bbox": [1220, 195, 2138, 245], "text": "A. สถานการณ์ที่อาจทำให้เกิด error ได้"},
        {"bbox": [480, 260, 990, 310], "text": "for an incident"},
        {"bbox": [1220, 255, 2138, 305], "text": "B. เกิด error แต่ไม่ถึงผู้ป่วย"},
        {"bbox": [480, 320, 990, 370], "text": "Error without harm"},
        {"bbox": [480, 380, 990, 430], "text": "Incident without harm"},
        {"bbox": [480, 440, 990, 490], "text": "(Near Miss)"},
        {"bbox": [1220, 315, 2138, 365], "text": "C. เกิด error ถึงผู้ป่วย"},
    ]
    assert sort_block_lines(list(range(len(centered))), centered, split_columns=True) == [0, 1, 3, 5, 6, 7, 2, 4, 8]

    # 6. Right-hand receipt metadata column with self-contained Label : Value lines splits cleanly
    receipt_hdr = [
        {"bbox": [12, 17, 245, 29], "text": "บมจ. บิกซี ซูเปอร์เซ็นเตอร์ สาขาที่ 01212"},
        {"bbox": [375, 17, 470, 29], "text": "เลขที่ : E41182501000531"},
        {"bbox": [13, 31, 316, 43], "text": "994/1 ถนนพระราม 4 เขตปทุมวัน กรุงเทพมหานคร 10330"},
        {"bbox": [375, 31, 419, 44], "text": "แผ่นที่ : 1/1"},
        {"bbox": [374, 44, 446, 60], "text": "วันที่ : 6 ก.พ. 2567"},
        {"bbox": [12, 76, 48, 89], "text": "ชื่อผู้ซื้อ :"},
    ]
    assert sort_block_lines(list(range(len(receipt_hdr))), receipt_hdr, split_columns=True) == [0, 2, 5, 1, 3, 4]

    # 7. Full-width bottom spanning line slightly overlapping padded parallel address columns stays at bottom
    addr = [
        {"bbox": [186, 64, 329, 79], "text": "900 อับดุลราฮิมเพลส ชั้น 12 ถนนพระราม 4"},
        {"bbox": [387, 68, 547, 77], "text": "900 Abdulrahim Place 12th Fl, Rama 4 Rd"},
        {"bbox": [186, 75, 299, 89], "text": "แขวงสีลม เขตบางรัก กรุงเทพฯ 10500"},
        {"bbox": [414, 77, 547, 89], "text": "Silom, Bangrak, Bangkok 10500 Thailand"},
        {"bbox": [185, 84, 337, 101], "text": "โทรศัพท์ 0-2119-3000 โทรสาร 0-2636-2340"},
        {"bbox": [411, 87, 548, 99], "text": "Tel. 0-2119-3000 Fax. 0-2636-2340"},
        {"bbox": [186, 97, 440, 110], "text": "ทะเบียนเลขที่/เลขประจำตัวผู้เสียภาษี 0107555000287"},
    ]
    assert sort_block_lines(list(range(len(addr))), addr, split_columns=True) == [0, 2, 4, 1, 3, 5, 6]


def test_sort_block_lines_splits_columns_above_wide_multi_segment_table_rows():
    from aksonocr_lite.pipeline import sort_block_lines

    lines = [
        # Left column (3 stacked lines)
        {"bbox": [20, 10, 220, 30], "text": "เรียน ผู้เอาประกันภัยตามกรมธรรม์"},
        {"bbox": [20, 35, 220, 55], "text": "เลขที่กรมธรรม์ 12001-108-2222"},
        {"bbox": [20, 60, 220, 80], "text": "สถานที่เอาประกันภัย เขตบางกะปิ"},
        # Right column (3 stacked lines)
        {"bbox": [310, 10, 540, 30], "text": "บริษัทประกันภัยจำกัด (มหาชน)"},
        {"bbox": [310, 35, 540, 55], "text": "วันที่ออกเอกสาร 26 มีนาคม 2568"},
        {"bbox": [310, 60, 540, 80], "text": "หมดอายุคุ้มครอง 30 เมษายน 2568"},
        # Wide multi-segment table row below
        {"bbox": [20, 110, 140, 130], "text": "รายการ"},
        {"bbox": [170, 110, 270, 130], "text": "ทุนประกัน"},
        {"bbox": [310, 110, 410, 130], "text": "เบี้ยสุทธิ"},
        {"bbox": [440, 110, 540, 130], "text": "รวมทั้งสิ้น"},
    ]
    assert sort_block_lines(list(range(len(lines))), lines, split_columns=True) == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]


def test_layout_reading_order_tilted_lines_and_orient_guards():
    from aksonocr_lite.layout import Block, fill_missing_order
    from aksonocr_lite.orient import PageOrientation
    from aksonocr_lite.pipeline import row_major, sort_block_lines

    # 1. Snowball-proof row_major: tall sidebar image MUST NOT swallow stacked text blocks into one row
    blocks = [
        {"label": "image", "bbox": [0, 0, 200, 540], "score": 0.9},
        {"label": "text", "bbox": [340, 86, 510, 163], "score": 0.9, "name": "top"},
        {"label": "text", "bbox": [275, 231, 500, 397], "score": 0.9, "name": "mid"},
        {"label": "text", "bbox": [242, 407, 537, 503], "score": 0.9, "name": "bot"},
    ]
    names = [b["name"] for b in row_major(blocks) if "name" in b]
    assert names == ["top", "mid", "bot"]

    # 2. Horizontally overlapping vertically stacked blocks MUST NOT swap even when slightly overlapping in y
    stacked = [
        {"label": "text", "bbox": [468, 1074, 1017, 1312], "score": 0.8, "name": "date"},
        {"label": "text", "bbox": [365, 1280, 1122, 1323], "score": 0.8, "name": "sig"},
    ]
    assert [b["name"] for b in row_major(stacked)] == ["date", "sig"]

    # 3. Column-aware, row-major fill_missing_order: 3-column caption grid + 3-part header read left-to-right
    grid_bs = [
        Block("header", 0.9, [547, 133, 726, 208], None),   # center header (slightly higher y0)
        Block("header", 0.9, [139, 168, 462, 207], None),   # left header
        Block("header", 0.9, [882, 177, 1137, 206], None),  # right header
        Block("text", 0.95, [140, 300, 1100, 500], 1.0),
        Block("vision_footnote", 0.9, [1118, 1108, 1305, 1165], None),
        Block("vision_footnote", 0.9, [369, 1105, 585, 1161], None),
        Block("vision_footnote", 0.9, [718, 1114, 951, 1173], None),
    ]
    fill_missing_order(grid_bs)
    ordered = sorted(grid_bs, key=lambda b: b.order)
    assert [int(b.bbox[0]) for b in ordered[:3]] == [139, 547, 882]
    assert ordered[3].label == "text"
    assert [int(b.bbox[0]) for b in ordered[4:]] == [369, 718, 1118]

    # 4. Tilted phone photo: slanted stacked lines overlapping in axis-aligned y MUST stay top-to-bottom
    tilted = [
        {"bbox": [45, 50, 680, 160], "text": "บรรทัดที่หนึ่ง"},
        {"bbox": [110, 95, 675, 205], "text": "บรรทัดที่สอง"},
        {"bbox": [35, 145, 670, 255], "text": "บรรทัดที่สาม"},
    ]
    assert sort_block_lines([0, 1, 2], tilted) == [0, 1, 2]

    # 5. Multi-column diagram block splits column-by-column, while budget item/amount list stays row-by-row
    diagram = [
        {"bbox": [100, 100 + i * 70, 420, 150 + i * 70], "text": f"หัวข้อย่อยด้านซ้ายบรรทัดที่ {i}"} for i in range(4)
    ] + [
        {"bbox": [700, 115 + i * 85, 1080, 165 + i * 85], "text": f"คำอธิบายคอลัมน์ด้านขวาบรรทัดที่ {i}"} for i in range(5)
    ]
    assert sort_block_lines(list(range(9)), diagram, split_columns=True) == [0, 1, 2, 3, 4, 5, 6, 7, 8]

    budget_kv = [
        {"bbox": [120, 200 + i * 45, 650, 232 + i * 45], "text": f"รายการงบประมาณที่ {i}"} for i in range(4)
    ] + [
        {"bbox": [1010, 204 + i * 45, 1155, 234 + i * 45], "text": f"{i + 1},000,000 บาท"} for i in range(4)
    ]
    assert sort_block_lines(list(range(8)), budget_kv, split_columns=True) == [0, 4, 1, 5, 2, 6, 3, 7]

    # 6. Tiny single-line snippet guard skips full-page doc_ori without touching model
    ori = PageOrientation.__new__(PageOrientation)
    tiny = np.full((86, 108, 3), 255, dtype=np.uint8)
    banner = np.full((180, 900, 3), 255, dtype=np.uint8)
    assert ori(tiny) == 0
    assert ori(banner) == 0


def test_single_digit_narrow_box_not_rotated_90_in_crop_quad_and_pipeline():
    from aksonocr_lite.det import crop_quad
    from aksonocr_lite.pipeline import Converter

    img = np.full((400, 600, 3), 255, dtype=np.uint8)
    # Single upright digit '1' box: w=22, h=40 (h/w = 1.82 >= 1.5), normal line height
    q_one = np.array([[50, 100], [72, 100], [72, 140], [50, 140]], dtype=np.float32)
    # Without guard (default allow_rot90=True) -> rotated sideways (w=40, h=22)
    assert crop_quad(img, q_one, allow_rot90=True).shape[:2] == (22, 40)
    # With allow_rot90=False -> stays upright (h=40, w=22)!
    assert crop_quad(img, q_one, allow_rot90=False).shape[:2] == (40, 22)

    # Full pipeline `_recognize_quads` guard: keeps single-digit '1' upright while still rotating true vertical text!
    q_h1 = np.array([[100, 40], [400, 40], [400, 78], [100, 78]], dtype=np.float32)
    q_h2 = np.array([[100, 100], [380, 100], [380, 140], [100, 140]], dtype=np.float32)
    q_h3 = np.array([[100, 160], [410, 160], [410, 198], [100, 198]], dtype=np.float32)
    q_vert = np.array([[520, 40], [550, 40], [550, 320], [520, 320]], dtype=np.float32)  # w=30, h=280 -> true vertical

    seen_shapes = []

    class _StubRec:
        analyzer = None

        def recognize_detailed(self, crops, collect_audit=False):
            seen_shapes.extend(c.shape[:2] for c in crops)
            return [("ok", 0.99, 0.99, None, False) for _ in crops]

    conv = Converter.__new__(Converter)
    conv.line_ori = lambda crops: [False] * len(crops)
    conv.rec = _StubRec()
    conv._recognize_quads(img, [q_h1, q_h2, q_h3, q_one, q_vert])
    # q_one (index 3) stays upright (h=40 > w=22); q_vert (index 4) rotates horizontal (h=30 < w=280)!
    assert seen_shapes[3][0] > seen_shapes[3][1], f"expected upright digit crop, got {seen_shapes[3]}"
    assert seen_shapes[4][1] > seen_shapes[4][0], f"expected rotated vertical text crop, got {seen_shapes[4]}"

