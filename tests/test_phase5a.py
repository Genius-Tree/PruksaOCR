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


def test_level_table_region_levels_wide_tilted_table_and_skips_narrow_receipt():
    import math
    from aksonocr_lite.pipeline import Converter

    img = np.full((1600, 3000, 3), 255, dtype=np.uint8)
    ang = math.radians(2.3)
    c, s = math.cos(ang), math.sin(ang)

    def _slanted_line(x0, y_row, x1, h, text):
        pts = np.array([
            [x0, y_row],
            [x1, y_row],
            [x1, y_row + h],
            [x0, y_row + h],
        ], dtype=np.float64)
        rot = np.stack([pts[:, 0] * c - pts[:, 1] * s, pts[:, 0] * s + pts[:, 1] * c], axis=1)
        return {
            "text": text,
            "poly": rot.tolist(),
            "bbox": [float(rot[:, 0].min()), float(rot[:, 1].min()), float(rot[:, 0].max()), float(rot[:, 1].max())],
        }

    # Wide tilted table (~2,700 px wide, +2.3 deg -> ~108 px vertical drop across width)
    wide_lines = [
        _slanted_line(100, 200, 1200, 50, "รายการยาวบรรทัดแรกของโรงพยาบาล"),
        _slanted_line(100, 400, 1100, 50, "รายการยาวบรรทัดที่สองของโรงพยาบาล"),
        _slanted_line(100, 600, 1100, 50, "รายการยาวบรรทัดที่สามของโรงพยาบาล"),
        _slanted_line(2400, 600, 2800, 50, "940.00"),
    ]
    wide_blk = {"bbox": [80.0, 180.0, 2880.0, 900.0]}
    tcrop, clines, m_full, m_inv, _, _ = Converter._level_table_region(img, wide_blk, wide_lines, wide_lines)
    assert tcrop.size > 0 and m_full is not None and m_inv is not None
    # Left item and right amount from the same printed row (y_row=600) must align within 6 px vertically!
    ly_mid = 0.5 * (clines[2]["bbox"][1] + clines[2]["bbox"][3])
    ry_mid = 0.5 * (clines[3]["bbox"][1] + clines[3]["bbox"][3])
    assert abs(ly_mid - ry_mid) < 6.0
    # Round-trip affine inverse maps back to original page coords within < 1 px
    orig_pt = np.array(wide_lines[3]["poly"][0], dtype=np.float64)
    crop_pt = m_full[:, :2] @ orig_pt + m_full[:, 2]
    back_pt = m_inv[:, :2] @ crop_pt + m_inv[:, 2]
    assert np.linalg.norm(back_pt - orig_pt) < 1.0

    # Narrow tilted receipt (w=380 px, tilt=+1.8 deg -> ~12 px drop < 0.85 * 30 px) must NOT warp
    narrow_blk = {"bbox": [100.0, 100.0, 480.0, 800.0]}
    ang_n = math.radians(1.8)
    cn, sn = math.cos(ang_n), math.sin(ang_n)
    narrow_lines = []
    for k in range(3):
        pts = np.array([[110, 150 + k * 60], [450, 150 + k * 60], [450, 180 + k * 60], [110, 180 + k * 60]], dtype=np.float64)
        rot = np.stack([pts[:, 0] * cn - pts[:, 1] * sn, pts[:, 0] * sn + pts[:, 1] * cn], axis=1)
        narrow_lines.append({
            "text": f"สินค้า {k}",
            "poly": rot.tolist(),
            "bbox": [float(rot[:, 0].min()), float(rot[:, 1].min()), float(rot[:, 0].max()), float(rot[:, 1].max())],
        })
    _, _, m_full_n, m_inv_n, _, _ = Converter._level_table_region(img, narrow_blk, narrow_lines, narrow_lines)
    assert m_full_n is None and m_inv_n is None


def test_dropped_decimal_comma_amounts_attach_without_matching_postal_codes():
    from aksonocr_lite.pipeline import _AMOUNT_RE, attach_row_amounts

    assert _AMOUNT_RE.fullmatch("25,90000")
    assert _AMOUNT_RE.fullmatch("1,69439")
    assert _AMOUNT_RE.fullmatch("24,205.61")
    assert not _AMOUNT_RE.fullmatch("10230")

    lines = [
        {"bbox": [100, 100, 260, 118], "text": "มูลค่าสินค้า/บริการ"},
        {"bbox": [100, 125, 260, 143], "text": "ราคาก่อนภาษีมูลค่าเพิ่ม"},
        {"bbox": [100, 150, 260, 168], "text": "ภาษีมูลค่าเพิ่ม"},
        {"bbox": [350, 100, 420, 118], "text": "25,90000"},
        {"bbox": [350, 125, 420, 143], "text": "24,205.61"},
        {"bbox": [350, 150, 420, 168], "text": "1,69439"},
    ]
    labels_blk = {"label": "text", "bbox": [100, 100, 260, 168], "_lines": [0, 1, 2]}
    sums_blk = {"label": "text", "bbox": [350, 100, 420, 168], "_lines": [3, 4, 5]}
    moved = attach_row_amounts([labels_blk, sums_blk], lines)
    assert moved == 1
    assert sums_blk["_lines"] == []
    assert sorted(labels_blk["_lines"]) == [0, 1, 2, 3, 4, 5]


def test_grouped_colon_kv_subcolumns_sort_independently_in_invoice_headers():
    from aksonocr_lite.pipeline import sort_block_lines

    # Geometry 1 (ty_D0741A06): [Label:, Value, RightCompanyAddr]
    lines_a = [
        {"bbox": [66, 530, 145, 548], "text": "รหัสลูกค้า:"},
        {"bbox": [190, 530, 310, 548], "text": "190023844719"},
        {"bbox": [460, 530, 740, 548], "text": "บริษัท ทรู อินเทอร์เน็ต จำกัด"},
        {"bbox": [66, 554, 158, 572], "text": "เลขที่ใบแจ้งบริการ:"},
        {"bbox": [190, 554, 310, 572], "text": "6010807601414"},
        {"bbox": [460, 554, 740, 572], "text": "1 อาคารฟอร์จูนทาวน์ ชั้น 14, 27"},
        {"bbox": [66, 578, 145, 596], "text": "รอบบิลเดือน:"},
        {"bbox": [190, 578, 250, 596], "text": "01/59"},
        {"bbox": [460, 578, 720, 596], "text": "ถนนรัชดาภิเษก แขวงดินแดง"},
    ]
    assert sort_block_lines(list(range(len(lines_a))), lines_a, split_columns=True) == [0, 1, 3, 4, 6, 7, 2, 5, 8]

    # Geometry 2 (ty_ACD760E5): [LeftLabel, LeftAddr, RightLabel:, RightValue]
    lines_b = [
        {"bbox": [23, 141, 52, 162], "text": "ชื่อ:"},
        {"bbox": [352, 140, 388, 163], "text": "วันที่ :"},
        {"bbox": [439, 144, 486, 162], "text": "30/1/2567"},
        {"bbox": [353, 157, 390, 177], "text": "เลขที่ :"},
        {"bbox": [440, 161, 556, 176], "text": "19B20112-012567/000037"},
        {"bbox": [77, 177, 246, 189], "text": "แขวง/ตำบลลาดพร้าว เขต/อำเภอลาดพร้าว"},
        {"bbox": [353, 174, 395, 193], "text": "อ้างอิง :"},
        {"bbox": [441, 178, 527, 190], "text": "RC1012567/002081"},
    ]
    assert sort_block_lines(list(range(len(lines_b))), lines_b, split_columns=True) == [0, 5, 1, 2, 3, 4, 6, 7]


def test_thai_verse_hemistich_blocks_join_row_by_row_but_prose_and_numbered_stay():
    from aksonocr_lite.pipeline import _is_verse_pair, join_row_lists

    left_txt = [
        "ต่อไปนี้จะเล่า", "คือส้มตำกินบ่อย", "วิธีทำก็ง่าย", "มันเป็นวิธี",
        "ไปซื้อมะละกอ", "สับสับเฉาะเฉาะ", "ตำพริกกับกระเทียม", "มะนาวน้ำปลาน้ำตาล",
    ]
    right_txt = [
        "ถึงอาหารอร่อย", "รสชาติแซบจัง", "จะกล่าวได้ดังนี้", "วิเศษเหลือหลาย",
        "ขนาดพอเหมาะเหมาะ", "ไม่ต้องมากมาย", "ให้ยอดเยี่ยมกลิ่นอาย", "น้ำตาลปี๊บถ้ามี",
    ]
    lines = []
    l_ids, r_ids = [], []
    for k, (lt, rt) in enumerate(zip(left_txt, right_txt)):
        y0 = 300 + k * 34
        l_ids.append(len(lines))
        lines.append({"bbox": [280, y0, 480, y0 + 28], "text": lt})
        r_ids.append(len(lines))
        lines.append({"bbox": [550, y0 + 2, 760, y0 + 30], "text": rt})
    blks = [
        {"label": "text", "bbox": [280, 300, 480, 570], "_lines": l_ids},
        {"label": "text", "bbox": [550, 302, 760, 572], "_lines": r_ids},
    ]
    assert _is_verse_pair(blks[0], blks[1], lines) is True
    assert join_row_lists(blks, lines) == 1
    assert blks[0]["_lines"] == [i for pair in zip(l_ids, r_ids) for i in pair]
    assert blks[1]["_lines"] == []

    # Guard 1: Long 2-column prose (len >= 38, multiple spaces) must NOT join
    prose_lines = []
    pl_ids, pr_ids = [], []
    for k in range(8):
        y0 = 300 + k * 34
        pl_ids.append(len(prose_lines))
        prose_lines.append({"bbox": [60, y0, 460, y0 + 28], "text": "ข้อความภาษาไทย คอลัมน์ซ้าย ที่ยาวเกิน สามสิบแปด ตัวอักษร"})
        pr_ids.append(len(prose_lines))
        prose_lines.append({"bbox": [520, y0, 920, y0 + 28], "text": "ข้อความภาษาไทย คอลัมน์ขวา ที่ยาวเกิน สามสิบแปด ตัวอักษร"})
    pb = [
        {"label": "text", "bbox": [60, 300, 460, 570], "_lines": pl_ids},
        {"label": "text", "bbox": [520, 300, 920, 570], "_lines": pr_ids},
    ]
    assert _is_verse_pair(pb[0], pb[1], prose_lines) is False

    # Guard 2: Numbered 2-column list must NOT join
    num_lines = []
    nl_ids, nr_ids = [], []
    for k in range(8):
        y0 = 300 + k * 34
        nl_ids.append(len(num_lines))
        num_lines.append({"bbox": [60, y0, 260, y0 + 28], "text": f"{k + 1}. รายการฝั่งซ้าย"})
        nr_ids.append(len(num_lines))
        num_lines.append({"bbox": [380, y0, 580, y0 + 28], "text": f"{k + 9}. รายการฝั่งขวา"})
    nb = [
        {"label": "text", "bbox": [60, 300, 260, 570], "_lines": nl_ids},
        {"label": "text", "bbox": [380, 300, 580, 570], "_lines": nr_ids},
    ]
    assert _is_verse_pair(nb[0], nb[1], num_lines) is False


def test_numbered_callout_split_and_wrapped_2col_study_table():
    from aksonocr_lite.pipeline import sort_block_lines

    # 1. Question prompt + numbered choices 1..5 + 1-line right callout note (B1D44CA8 geometry)
    mcq = [
        {"bbox": [191, 190, 1247, 234], "text": "ถ้าครูอิศราต้องการพานักเรียนไปดูโบราณสถานที่เกี่ยวข้องกับศิลปะลพบุรี"},
        {"bbox": [256, 238, 746, 277], "text": "1. พระราชวังนารายณ์ราชนิเวศน์ จังหวัดลพบุรี"},
        {"bbox": [253, 282, 782, 323], "text": "2. วัดพระศรีสรรเพชญ จังหวัดพระนครศรีอยุธยา"},
        {"bbox": [817, 284, 1178, 364], "text": 'ศิลปะลพบุรี → "ขอม"'},
        {"bbox": [254, 328, 650, 366], "text": "3. วัดพระธาตุหริภุญชัย จังหวัดลำพูน"},
        {"bbox": [253, 373, 616, 411], "text": "4. พระปฐมเจดีย์ จังหวัดนครปฐม"},
        {"bbox": [250, 413, 669, 456], "text": "5. ปราสาทเมืองสิงห์ จังหวัดกาญจนบุรี"},
    ]
    assert sort_block_lines(list(range(len(mcq))), mcq, split_columns=True) == [0, 1, 2, 4, 5, 6, 3]

    # 2. Horizontal 2-column choice grid + far-right callout note keeps choices 1..5 in row order before note
    mcq_grid = [
        {"bbox": [207, 949, 311, 990], "text": "1. ลพบุรี"},
        {"bbox": [446, 947, 560, 994], "text": "2. ลำปาง"},
        {"bbox": [676, 945, 1225, 1002], "text": "ภาคเหนือของไทยที่พบร่องรอยทวารวดี"},
        {"bbox": [205, 990, 326, 1037], "text": "3. ราชบุรี"},
        {"bbox": [449, 989, 599, 1038], "text": "4. กาฬสินธุ์"},
        {"bbox": [674, 995, 868, 1064], "text": "มีแค่จังหวัดลำพูนเท่านั้น"},
        {"bbox": [209, 1038, 364, 1078], "text": "5. เพชรบูรณ์"},
    ]
    assert sort_block_lines(list(range(len(mcq_grid))), mcq_grid, split_columns=True) == [0, 1, 3, 4, 6, 2, 5]

    # 3. Synchronized multi-line wrapped 2-column study table (178F2951 geometry)
    study = [
        {"bbox": [464, 43, 1052, 162], "text": "สังคม A-level"},
        {"bbox": [84, 223, 813, 397], "text": "เศรษฐศาสตร์"},
        {"bbox": [105, 685, 343, 755], "text": "กลไกราคา"},
        {"bbox": [577, 691, 1346, 752], "text": "ให้เคสโจทย์มาแล้วถามการเปลี่ยนแปลงดุลยภาพ"},
        {"bbox": [105, 770, 459, 838], "text": "การเปลี่ยนแปลง"},
        {"bbox": [575, 758, 1236, 813], "text": "บางข้อเราต้องพล็อตกราฟจะได้คำตอบจาก"},
        {"bbox": [108, 866, 301, 933], "text": "ดุลยภาพ"},
        {"bbox": [574, 822, 1157, 875], "text": "การ shift-move เส้นอุปสงค์ อุปทาน"},
        {"bbox": [110, 1202, 485, 1261], "text": "เศรษฐกิจพอเพียง"},
        {"bbox": [575, 1205, 1125, 1263], "text": "ถามเรื่องแผนพัฒนา ศก ฉบับต่างๆ"},
        {"bbox": [103, 1275, 293, 1351], "text": "สหกรณ์"},
        {"bbox": [575, 1265, 1044, 1323], "text": "ประยุกต์ใช้เศรษฐกิจพอเพียง"},
        {"bbox": [103, 1446, 550, 1520], "text": "นโยบายการเงิน คลัง"},
        {"bbox": [572, 1454, 1353, 1517], "text": "ถามเรื่องการแก้ไขปัญหาเศรษฐกิจเงินเฟ้อ เงินฝืด"},
        {"bbox": [107, 1624, 496, 1683], "text": "การค้าต่างประเทศ"},
        {"bbox": [577, 1653, 1110, 1706], "text": "ถามการแก้ไขปัญหาขาดดุลการค้า"},
    ]
    assert sort_block_lines(list(range(len(study))), study, split_columns=True) == [
        0, 1, 2, 4, 6, 3, 5, 7, 8, 10, 9, 11, 12, 13, 14, 15,
    ]


def test_latin_rescorer_expansions_neighbor_guard_and_thai_context_ai():
    from aksonocr_lite.lm import CharLM, Rescorer, default_latin_document_words

    chars = [""] + sorted(set("โมเดลกขคABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz "))
    rescorer = Rescorer(CharLM(), frozenset(), chars, latin_words=default_latin_document_words())

    def _probs(spec: list[dict[str, float]]) -> np.ndarray:
        p = np.full((len(spec), len(chars)), 1e-5, dtype=np.float32)
        for t, d in enumerate(spec):
            for ch, val in d.items():
                p[t, chars.index(ch)] = val
            p[t] /= p[t].sum()
        return p

    def _word_probs(word: str, overrides: dict[int, dict[str, float]] | None = None) -> np.ndarray:
        spec = []
        for idx, ch in enumerate(word):
            if idx > 0:
                spec.append({"": 0.999})
            spec.append(overrides[idx] if overrides and idx in overrides else {ch: 0.99})
        return _probs(spec)

    # 1. Expanded document English words rescue uncertain CTC letters
    assert rescorer(_word_probs("Insuranxe", {7: {"x": 0.58, "c": 0.38}})) == "Insurance"
    assert rescorer(_word_probs("Authorizod", {8: {"o": 0.56, "e": 0.40}})) == "Authorized"

    # 2. Balanced neighbor guard: greedy 'Tear' stays 'Tear' even when 'Y' is a runner-up
    assert rescorer(_word_probs("Tear", {0: {"T": 0.58, "Y": 0.38}})) is None

    # 3. Thai-context 'โมเดล Al' disambiguates to 'โมเดล AI', while English-only 'Al Gore' stays untouched
    assert rescorer(_word_probs("โมเดล Al", {7: {"l": 0.62, "I": 0.37}})) == "โมเดล AI"
    assert rescorer(_word_probs("Al Gore", {1: {"l": 0.62, "I": 0.37}})) is None


def test_drop_mark_fragments_preserves_wide_real_header_with_reader():
    from aksonocr_lite.det import drop_mark_fragments

    img = np.full((300, 1000, 3), 255, dtype=np.uint8)
    parent = np.array([[50, 120], [950, 120], [950, 190], [50, 190]], dtype=np.float32)
    # Wide real text header above parent (ar = 252 / 21 = 12.0, h = 21 < 0.5 * med_h)
    wide_hdr = np.array([[649, 100], [901, 100], [901, 121], [649, 121]], dtype=np.float32)
    norm_a = np.array([[50, 210], [950, 210], [950, 260], [50, 260]], dtype=np.float32)
    # Narrow floating mark (ar = 24 / 20 = 1.2)
    mark = np.array([[200, 100], [224, 100], [224, 120], [200, 120]], dtype=np.float32)
    # Wide noise box that does NOT read as writing
    noise = np.array([[300, 100], [420, 100], [420, 120], [300, 120]], dtype=np.float32)

    def _mock_reader(crops):
        h, w = crops[0].shape[:2]
        if w >= 200:
            return [("สถาบันทดสอบทางการศึกษาแห่งชาติ", 0.95, 0.97)]
        return [("44", 0.40, 0.40)]

    kept = drop_mark_fragments([parent, wide_hdr, norm_a, mark, noise], img_bgr=img, reader=_mock_reader)
    widths = sorted(round(float(q[:, 0].max() - q[:, 0].min())) for q in kept)
    assert widths == [252, 900, 900]
    # Parent MUST NOT expand upward over the rescued `wide_hdr` box (Carbon review)
    parent_kept = next(q for q in kept if abs(float(q[:, 1].max() - q[:, 1].min()) - 70.0) < 2.0)
    assert float(parent_kept[:, 1].min()) >= 120.0


def test_assign_lines_orphan_column_tight_mate_guard():
    from aksonocr_lite.pipeline import assign_lines

    # Lazada-style header block + two tightly stacked uncovered right-column metadata lines
    regions = [{"label": "text", "score": 0.95, "bbox": [148, 58, 445, 125], "_lines": []}]
    lines = [
        {"bbox": [150, 78, 443, 124], "text": "LAZADA LIMITED"},
        {"bbox": [356, 150, 476, 168], "text": "เลขที่ / No. IN0018918431"},  # 25px below header
        {"bbox": [357, 169, 464, 186], "text": "วันที่ / Date 26/01/2023"},  # 1px below line 1
        {"bbox": [358, 191, 511, 203], "text": "Ref. Order No. 649344100"},
    ]
    orphs = assign_lines(lines, [0, 1, 2, 3], regions, create_orphan_blocks=True)
    assert regions[0]["_lines"] == [0]
    assert len(orphs) == 1
    assert sorted(orphs[0]["_lines"]) == [1, 2, 3]

    # Single isolated uncovered line (no tight orphan mate) still snaps into nearby body region
    regions2 = [{"label": "text", "score": 0.95, "bbox": [100, 50, 400, 120], "_lines": []}]
    lines2 = [
        {"bbox": [110, 70, 390, 110], "text": "header line"},
        {"bbox": [110, 138, 350, 156], "text": "single adjacent orphan"},
    ]
    orphs2 = assign_lines(lines2, [0, 1], regions2, create_orphan_blocks=True)
    assert orphs2 == []
    assert sorted(regions2[0]["_lines"]) == [0, 1]

    # Low-DPI 3-line cascading orphan column (Carbon review): fixed-point pruning keeps ALL 3 lines together
    regions3 = [{"label": "text", "score": 0.95, "bbox": [148, 58, 445, 100], "_lines": []}]
    lines3 = [
        {"bbox": [150, 62, 440, 96], "text": "LAZADA LIMITED"},
        {"bbox": [356, 112, 476, 123], "text": "เลขที่ / No. IN001"},
        {"bbox": [357, 125, 464, 136], "text": "วันที่ / Date 26/01"},
        {"bbox": [358, 138, 511, 149], "text": "Ref. Order No. 649"},
    ]
    orphs3 = assign_lines(lines3, [0, 1, 2, 3], regions3, create_orphan_blocks=True)
    assert regions3[0]["_lines"] == [0]
    assert len(orphs3) == 1
    assert sorted(orphs3[0]["_lines"]) == [1, 2, 3]


def test_sort_block_lines_three_column_equal_height_banner():
    from aksonocr_lite.pipeline import sort_block_lines

    banner = [
        {"bbox": [60, 127, 194, 175], "text": "ART &"},
        {"bbox": [301, 115, 545, 169], "text": "OPEN TIME"},
        {"bbox": [581, 115, 730, 163], "text": "CLOSE"},
        {"bbox": [60, 169, 203, 218], "text": "CRAFT"},
        {"bbox": [301, 163, 468, 212], "text": "10 AM-"},
        {"bbox": [581, 160, 730, 209], "text": "EVERY"},
        {"bbox": [60, 212, 244, 260], "text": "VILLAGE"},
        {"bbox": [301, 209, 414, 257], "text": "6PM"},
        {"bbox": [574, 193, 805, 258], "text": "MONDAY*"},
    ]
    assert sort_block_lines(list(range(len(banner))), banner, split_columns=True) == [
        0, 3, 6, 1, 4, 7, 2, 5, 8,
    ]

    # Negative test: 3-column numeric table must stay row-by-row
    num_tbl = [
        {"bbox": [60, 120, 180, 150], "text": "กาแฟเย็น"},
        {"bbox": [300, 120, 360, 150], "text": "2"},
        {"bbox": [520, 120, 620, 150], "text": "120.00"},
        {"bbox": [60, 152, 180, 182], "text": "ชามะนาว"},
        {"bbox": [300, 152, 360, 182], "text": "1"},
        {"bbox": [520, 152, 620, 182], "text": "55.00"},
        {"bbox": [60, 184, 180, 214], "text": "ขนมปัง"},
        {"bbox": [300, 184, 360, 214], "text": "3"},
        {"bbox": [520, 184, 620, 214], "text": "90.00"},
    ]
    assert sort_block_lines(list(range(len(num_tbl))), num_tbl, split_columns=True) == list(range(9))

    # Banner placed directly under a wide spanning title line still splits 3 columns cleanly (Carbon review)
    banner_titled = [{"bbox": [60, 50, 805, 95], "text": "WELCOME TO BAAN KANG WAT VILLAGE"}] + banner
    assert sort_block_lines(list(range(len(banner_titled))), banner_titled, split_columns=True) == [
        0, 1, 4, 7, 2, 5, 8, 3, 6, 9,
    ]


def test_wave3_ctc_grounded_rescorer_fixes():
    from aksonocr_lite.lm import CharLM, Rescorer, default_latin_document_words

    chars = [""] + sorted(set("โมเดลกขคโครงการอื่นๆกรุงเทพฯลค่าธรรมเนียมข่าวICSP0123456789.,:-()ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz "))
    lm = CharLM(n=6)
    for _ in range(100):
        lm.train("โครงการฯ")
        lm.train("ฯลฯ")
        lm.train("อื่นๆ")
        lm.train("กรุงเทพฯ")
    rescorer = Rescorer(lm, frozenset(), chars, latin_words=default_latin_document_words())

    def _word_probs(word: str, overrides: dict[int, dict[str, float]] | None = None, gap_overrides: dict[int, dict[str, float]] | None = None) -> np.ndarray:
        spec = []
        for idx, ch in enumerate(word):
            if idx > 0:
                spec.append(gap_overrides[idx - 1] if gap_overrides and (idx - 1) in gap_overrides else {"": 0.999})
            spec.append(overrides[idx] if overrides and idx in overrides else {ch: 0.999})
        p = np.full((len(spec), len(chars)), 1e-5, dtype=np.float32)
        for t, d in enumerate(spec):
            for ch, val in d.items():
                p[t, chars.index(ch)] = val
            p[t] /= p[t].sum()
        return p

    # 1. Thai-context (Al) with p('I') = 0.064 (>= latin_floor=0.05) -> (AI); hyphenated stays untouched
    assert rescorer(_word_probs("(Al) กขค", {2: {"l": 0.91, "I": 0.064}})) == "(AI) กขค"
    assert rescorer(_word_probs("Al-Jazeera ข่าว", {1: {"l": 0.91, "I": 0.064}})) is None

    # 2. Double-dot thousands separator with CTC comma runner-up (including duplicates & local prefix)
    assert rescorer(_word_probs("63.000.00", {2: {".": 0.80, ",": 0.15}})) == "63,000.00"
    assert rescorer(_word_probs("1  1.000.00  1.000.00", {4: {".": 0.80, ",": 0.15}, 14: {".": 0.80, ",": 0.15}})) == "1  1,000.00  1,000.00"
    assert rescorer(_word_probs("ISO 9001 ค่าธรรมเนียม 10.000.00", {24: {".": 0.80, ",": 0.15}})) == "ISO 9001 ค่าธรรมเนียม 10,000.00"
    assert rescorer(_word_probs("63.000.00", {2: {".": 0.999, ",": 0.0001}})) is None
    assert rescorer(_word_probs("ICS : 59.140.30", {8: {".": 0.80, ",": 0.15}})) is None
    assert rescorer(_word_probs("1,2.345.67", {3: {".": 0.80, ",": 0.15}})) is None

    # 3. CTC blank-frame dropped-decimal repair (25,90000 -> 25,900.00)
    assert rescorer(_word_probs("25,90000", gap_overrides={5: {"": 0.92, ".": 0.05}})) == "25,900.00"
    assert rescorer(_word_probs("25,90000")) is None

    # 4. Thai ๆ -> ฯ when directly attached and LM + CTC agree
    assert rescorer(_word_probs("โครงการๆ", {7: {"ๆ": 0.80, "ฯ": 0.19}})) == "โครงการฯ"
    assert rescorer(_word_probs("ฯลๆ", {2: {"ๆ": 0.80, "ฯ": 0.19}})) == "ฯลฯ"
    # Negative tests: 'อื่นๆ' (LM prefers ๆ) and 'กรุงเทพ ๆ' (preceded by space) stay unchanged
    assert rescorer(_word_probs("อื่นๆ", {4: {"ๆ": 0.80, "ฯ": 0.19}})) is None
    assert rescorer(_word_probs("กรุงเทพ ๆ", {8: {"ๆ": 0.80, "ฯ": 0.19}})) is None



