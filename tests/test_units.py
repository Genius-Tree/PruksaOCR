"""Pure-python unit tests (no model weights needed)."""
import numpy as np

from aksonocr_lite.det import drop_mark_fragments, sorted_boxes
from aksonocr_lite.layout import Block, fill_missing_order
from aksonocr_lite.orient import rotate
from aksonocr_lite.mdtext import table_rows
from aksonocr_lite.pipeline import assign_lines, block_markdown, filter_bad_lines, row_major
from aksonocr_lite.rec import Recognizer
from aksonocr_lite.table import grid_cells, grid_to_html


def q(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def test_sorted_boxes_row_then_column():
    out = sorted_boxes([q(200, 12, 300, 30), q(0, 10, 100, 30), q(0, 60, 100, 80)])
    assert [int(b[0][0]) for b in out] == [0, 200, 0]


def test_drop_mark_fragment_above_line():
    lines = [q(0, 100, 400, 130), q(0, 200, 400, 230), q(50, 92, 62, 100)]  # tiny box on top edge of line 1
    assert len(drop_mark_fragments(lines)) == 2


def test_fill_missing_order_no_ties():
    bs = [Block("text", 1, [0, 300, 10, 310], 1), Block("table", 1, [0, 10, 10, 20], None),
          Block("doc_title", 1, [0, 0, 10, 5], None)]
    fill_missing_order(bs)
    assert len({b.order for b in bs}) == 3
    assert sorted(bs, key=lambda b: b.order)[0].label == "doc_title"


def test_rotate_matches_pil_ccw():
    a = np.arange(6, dtype=np.uint8).reshape(2, 3, 1).repeat(3, 2)
    assert rotate(a, 90).shape[:2] == (3, 2)
    assert rotate(a, 90)[0, 0, 0] == a[0, 2, 0]  # top-right corner moves to top-left


def test_grid_cells_and_html_with_span():
    objs = [{"label": "table row", "score": .9, "bbox": [0, 0, 200, 20]},
            {"label": "table row", "score": .9, "bbox": [0, 20, 200, 40]},
            {"label": "table column", "score": .9, "bbox": [0, 0, 100, 40]},
            {"label": "table column", "score": .9, "bbox": [100, 0, 200, 40]},
            {"label": "table column header", "score": .9, "bbox": [0, 0, 200, 20]},
            {"label": "table spanning cell", "score": .9, "bbox": [0, 0, 200, 20]}]
    cells, score = grid_cells(objs)
    assert len(cells) == 3 and score > 0.8
    html = grid_to_html(cells, [{"text": "หัวตาราง", "bbox": [50, 2, 150, 18]},
                                {"text": "ก", "bbox": [10, 22, 40, 38]}, {"text": "1 < 2", "bbox": [110, 22, 150, 38]}])
    assert html == '<table><tr><th colspan="2">หัวตาราง</th></tr><tr><td>ก</td><td>1 &lt; 2</td></tr></table>'


def test_assign_lines_nearest_fallback():
    lines = [{"bbox": [10, 10, 50, 20]}, {"bbox": [500, 500, 520, 510]}]
    regions = [{"label": "text", "bbox": [0, 0, 100, 100]}]
    assign_lines(lines, [0, 1], regions)
    assert regions[0]["_lines"] == [0, 1]


def test_filter_drops_tiny_nested_mark():
    lines = [{"text": f"บรรทัด {i}", "bbox": [0, 40 * i, 400, 40 * i + 30]} for i in range(5)]
    lines.append({"text": "่", "bbox": [30, 1, 36, 8]})
    assert len(filter_bad_lines(lines)) == 5


def test_markdown_rendering():
    assert block_markdown({"label": "paragraph_title", "score": 1}, "หัวข้อ", 1) == "## หัวข้อ"
    assert block_markdown({"label": "image", "score": .95}, "x", 1) == "<figure>\n</figure>"
    assert table_rows("<table><tr><td>a</td></tr></table>") == "<table>\n<tr><td>a</td></tr>\n</table>"      # one printed row, one line


def b(label, x0, y0, x1, y1):
    return {"label": label, "score": 1.0, "bbox": [x0, y0, x1, y1]}


def test_row_major_reads_a_grid_row_left_to_right():
    """The layout head sequences a 3-column figure grid as column 1 -> column 3 -> column 2."""
    row = [b("vision_footnote", 369, 1105, 585, 1161),
           b("vision_footnote", 1118, 1108, 1305, 1165),
           b("vision_footnote", 718, 1114, 951, 1173)]
    assert [int(x["bbox"][0]) for x in row_major(row)] == [369, 718, 1118]


def test_row_major_keeps_vertically_stacked_blocks_in_order():
    """Two footnote lines stacked under a table share an x but must not share a row.

    Their centres are only ~60px apart, so grouping rows by centre distance pulls them
    together and then orders them by a 1px difference in x, reversing the two lines.
    """
    stacked = [b("vision_footnote", 194, 1157, 567, 1209),
               b("vision_footnote", 193, 1222, 748, 1268)]
    assert [int(x["bbox"][1]) for x in row_major(stacked)] == [1157, 1222]


def test_row_major_orders_rows_top_to_bottom():
    out = row_major([b("text", 0, 200, 100, 230), b("text", 400, 10, 500, 40),
                     b("text", 0, 10, 100, 40)])
    assert [(int(x["bbox"][1]), int(x["bbox"][0])) for x in out] == [(10, 0), (10, 400), (200, 0)]


class _Rec:
    """Just enough of Recognizer for the pure CTC decode."""
    chars = ["", "ก", "ข", "ค"]
    _decode = Recognizer._decode


def test_char_confidence_is_comparable_across_lengths():
    """`confidence` is the product, so a long clean line scores below a short poor one."""
    long_clean = _Rec()._decode([1, 2, 1, 2] * 8, [0.97] * 32)
    short_poor = _Rec()._decode([1, 2], [0.5, 0.5])
    assert long_clean[1] < short_poor[1] + 0.2      # products say they are comparable
    assert long_clean[2] > 0.95 > short_poor[2]     # char confidence separates them


def test_char_confidence_survives_an_underflowing_product():
    text, prod, cconf = _Rec()._decode([1, 2] * 5, [0.99] * 9 + [0.0])
    assert len(text) == 10 and prod == 0.0          # one dead character zeroes the product
    assert cconf > 0.0                              # the log-space mean still ranks the line


def test_block_markdown_can_keep_a_short_caption():
    figure = {"label": "image", "score": .95}
    assert block_markdown(figure, "ข้าวแดงดอย", 1) == "<figure>\n</figure>"
    assert block_markdown(figure, "ข้าวแดงดอย", 1, True) == "<figure>\n</figure>\n\nข้าวแดงดอย"


# ---------------------------------------------------------------- lm rescoring
def _rescorer(**kw):
    from aksonocr_lite.lm import CharLM, Rescorer

    lm = CharLM()
    lm.train("หน่วยงาน ตลาดกลาง การเกษตร ทั้งสิ้น สินค้า " * 30)
    chars = ["", "ต", "ด", "ล", "า", "ก", "1", "7", "สิ", "สิ้", "น", "ทั้", "ง", "ค้", "."]
    words = frozenset({"ตลาด", "กลาง", "สินค้า", "ทั้งสิ้น", "ทั้ง", "สิน"})
    return Rescorer(lm, words, chars, **kw), chars


def _post(chars, frames):
    """frames: list of {cluster: prob}; the rest of the mass goes nowhere (rows need not sum to 1)."""
    p = np.zeros((len(frames), len(chars)), np.float32)
    for t, f in enumerate(frames):
        for c, v in f.items():
            p[t, chars.index(c)] = v
    return p


def test_rescorer_picks_the_candidate_that_makes_a_word():
    """ตลาต is what the greedy decode reads; ด is the runner-up on the last frame and ตลาด is a word."""
    r, chars = _rescorer()
    p = _post(chars, [{"ต": .99}, {"": .99}, {"ล": .99}, {"": .99}, {"า": .99}, {"": .99}, {"ต": .6, "ด": .4}])
    assert r(p) == "ตลาด"


def test_rescorer_leaves_confident_lines_alone():
    r, chars = _rescorer()
    p = _post(chars, [{"ต": .99}, {"": .99}, {"ล": .99}, {"": .99}, {"า": .99}, {"": .99}, {"ต": .99, "ด": .01}])
    assert r(p) is None


def test_rescorer_never_touches_digits_or_punctuation():
    """A 1 with a strong 7 runner-up, and a '.' with a Thai runner-up, stay exactly as read."""
    r, chars = _rescorer()
    p = _post(chars, [{"1": .5, "7": .45}, {"": .99}, {".": .5, "า": .45}, {"": .99}, {"7": .5, "1": .45}])
    assert r(p) is None


def test_rescorer_refuses_a_change_that_leaves_the_dictionary():
    """สินค้า read correctly but unsurely: the runner-up สิ้ would make a non-word, however the LM scores it."""
    r, chars = _rescorer(alpha=5.0, margin=0.0)
    p = _post(chars, [{"สิ": .55, "สิ้": .45}, {"": .99}, {"น": .99}, {"": .99}, {"ค้": .99}, {"": .99}, {"า": .99}])
    assert r(p) is None


def test_rescorer_needs_a_margin_to_swap_one_real_word_for_another():
    """ทั้งสิน -> ทั้งสิ้น: both segment into dictionary words, so only the score margin decides."""
    frames = [{"ทั้": .99}, {"": .99}, {"ง": .99}, {"": .99}, {"สิ": .52, "สิ้": .48}, {"": .99}, {"น": .99}]
    r, chars = _rescorer(margin=0.0)
    assert r(_post(chars, frames)) == "ทั้งสิ้น"
    r, chars = _rescorer(margin=1e9)
    assert r(_post(chars, frames)) is None


def test_rescorer_leaves_short_lines_to_the_greedy_decode():
    """สิง -> สิน would pass every other rule (it enters the dictionary), but three Thai characters are no context."""
    frames = [{"สิ": .99}, {"": .99}, {"ง": .6, "น": .4}]
    r, chars = _rescorer()
    assert r(_post(chars, frames)) is None
    r, chars = _rescorer(min_thai=0)
    assert r(_post(chars, frames)) == "สิน"


def test_charlm_roundtrip(tmp_path):
    from aksonocr_lite.lm import CharLM

    lm = CharLM()
    lm.train("การเกษตร การตลาด")
    lm.save(str(tmp_path / "m.json.gz"))
    again = CharLM.load(str(tmp_path / "m.json.gz"))
    assert abs(lm.p("การเกษ", "ต") - again.p("การเกษ", "ต")) < 1e-12 and lm.p("การเกษ", "ต") > lm.p("การเกษ", "ด")


def test_rescorer_latin_ctc_grounded_and_zero_halu():
    """Uncertain thermal U->V becomes VAT/Vat when V is in CTC top-K; confident UAT and digit codes stay untouched."""
    from aksonocr_lite.lm import CharLM, Rescorer, default_latin_document_words

    lm = CharLM()
    lm.train("ใบเสร็จรับเงิน " * 10)
    chars = ["", "U", "V", "A", "T", "a", "t", " ", "(", ")", "P", "0", "8", "O", "S", "#", "C", "o", "d", "e"]
    r = Rescorer(lm, frozenset({"ใบเสร็จ", "รับเงิน"}), chars, latin_words=default_latin_document_words())

    # Uncertain thermal '(UAT)' with V as CTC runner-up (12%) -> '(VAT)'
    p_vat = _post(chars, [{"(": .99}, {"U": .88, "V": .12}, {"A": .99}, {"T": .99}, {")": .99}])
    assert r(p_vat) == "(VAT)"

    # Razor-thin 'Uat Code' (U=54%, V=46%) -> 'Vat Code'
    p_vat2 = _post(chars, [
        {"U": .54, "V": .46}, {"a": .99}, {"t": .99}, {" ": .99},
        {"C": .99}, {"o": .99}, {"d": .99}, {"e": .99},
    ])
    assert r(p_vat2) == "Vat Code"

    # Confident printed 'UAT' (U=99%) -> MUST stay 'UAT' (Zero Hallucination on IT docs)
    p_clean_uat = _post(chars, [{"U": .99, "V": .005}, {"A": .99}, {"T": .99}])
    assert r(p_clean_uat) is None

    # Digit-containing token 'P08#' with O/S runner-ups -> NEVER touched
    p_code = _post(chars, [{"P": .99}, {"0": .57, "O": .22}, {"8": .61, "S": .33}, {"#": .99}])
    assert r(p_code) is None

    # Calendar month 'Mnr' -> 'Mar' and word-initial 'lasue' -> 'Issue' via CTC top-K
    chars2 = ["", "M", "n", "a", "r", ".", " ", "l", "i", "I", "s", "u", "e"]
    r2 = Rescorer(lm, frozenset({"ใบเสร็จ"}), chars2, latin_words=default_latin_document_words())
    p_mar = _post(chars2, [{"M": .99}, {"n": .70, "a": .25}, {"r": .99}, {".": .99}])
    assert r2(p_mar) == "Mar."
    p_iss = _post(chars2, [{"l": .87, "I": .06}, {"a": .54, "s": .42}, {"s": .99}, {"u": .99}, {"e": .99}])
    assert r2(p_iss) == "Issue"
    p_iss_low = _post(chars2, [{"l": .87, "i": .06}, {"a": .54, "s": .42}, {"s": .99}, {"u": .99}, {"e": .99}])
    assert r2(p_iss_low) == "issue"


def test_rescorer_oov_beam_rescue_thai_place_name():
    """ปากเกร็ต (OOV) with ด at 10% runner-up rescues to ปากเกร็ด (in-dict) without leaving dictionary."""
    from aksonocr_lite.lm import CharLM, Rescorer

    lm = CharLM(n=5)
    for w in ("ปาก", "เกร็ด", "แจ้ง", "วัฒนะ"):
        lm.train(w)
    chars = ["", "ป", "า", "ก", "เ", "ร็", "ต", "ด"]
    r = Rescorer(lm, frozenset({"ปาก", "เกร็ด"}), chars, alpha=0.25, gate=0.98, margin=2.0, min_thai=4)
    p = _post(chars, [{"ป": .99}, {"า": .99}, {"ก": .99}, {"เ": .99}, {"ก": .99}, {"ร็": .95}, {"ต": .90, "ด": .10}])
    assert r(p) == "ปากเกร็ด"


def test_rec_prep_pads_narrow_single_char_crops():
    """Ultra-narrow single-digit crops (e.g. receipt qty '1', 54x110) must be symmetrically padded to W >= 48."""
    from aksonocr_lite.rec import _prep

    narrow = np.full((110, 54, 3), 240, dtype=np.uint8)
    arr = _prep(narrow)
    assert arr.shape[0] == 3 and arr.shape[1] == 48 and arr.shape[2] >= 48
    # Normal wide crop should remain proportional without extra horizontal padding
    wide = np.full((48, 240, 3), 240, dtype=np.uint8)
    arr_w = _prep(wide)
    assert arr_w.shape == (3, 48, 240)


# ---------------------------------------------------------------- text inside pictures
def _photo_block(n_lines):
    return {"label": "image", "score": 0.99, "bbox": [0, 0, 300, 220], "_lines": list(range(n_lines))}


def test_figure_text_modes_decide_what_a_picture_contributes():
    from aksonocr_lite.pipeline import promote_text_rich_figures

    # What the recognizer makes of the packaging in a product photo, against a slide's printed lines
    photo = [{"text": t, "char_confidence": c} for t, c in (("KNDKTD", 0.51), ("ข้าวคิดคิอ", 0.75), ("ทุ่งกคารื่องไห้", 0.65))]
    slide = [{"text": t, "char_confidence": c} for t, c in (("แผนงานปี 2569", 0.99), ("งบประมาณ 3 ล้านบาท", 0.98), ("ผู้รับผิดชอบ", 0.97))]

    b = _photo_block(3)
    promote_text_rich_figures([b], photo, 1e6)                       # keep (default): 1.0.0 behaviour
    assert b["label"] == "text" and not b.get("_mute_text")

    b = _photo_block(3)
    promote_text_rich_figures([b], photo, 1e6, mode="confident")
    assert b["label"] == "image" and b["_mute_text"] is True

    b = _photo_block(3)
    promote_text_rich_figures([b], slide, 1e6, mode="confident")     # print inside a picture is still content
    assert b["label"] == "text" and not b.get("_mute_text")

    b = _photo_block(3)
    promote_text_rich_figures([b], slide, 1e6, mode="drop")
    assert b["label"] == "image" and b["_mute_text"] is True

    chart = {"label": "chart", "score": 0.95, "bbox": [0, 0, 300, 220], "_lines": [0, 1, 2]}
    promote_text_rich_figures([chart], slide, 1e6, mode="confident")  # axis labels read like print: kept
    assert chart["label"] == "chart" and not chart.get("_mute_text")
    promote_text_rich_figures([chart], slide, 1e6, mode="drop")
    assert chart["_mute_text"] is True

    empty = _photo_block(0)
    promote_text_rich_figures([empty], [], 1e6, mode="drop")         # nothing inside: nothing to mute
    assert not empty.get("_mute_text")


# ---------------------------------------------------------------- option names
def test_cli_spelling_and_typos_of_config_options():
    import pytest
    from aksonocr_lite.pipeline import config_from_kwargs

    assert config_from_kwargs(table_cell_recovery=True).table_cell_recovery is True
    assert config_from_kwargs(cell_recovery=True).table_cell_recovery is True      # as in `--cell-recovery`
    with pytest.raises(TypeError, match=r"'table_cel_recovery' \(did you mean 'table_cell_recovery'\?\)"):
        config_from_kwargs(table_cel_recovery=True)
    with pytest.raises(TypeError, match="unknown Config option: 'zzz'$"):
        config_from_kwargs(zzz=1)
    with pytest.raises(TypeError, match="got multiple values for Config option 'table_cell_recovery'"):
        config_from_kwargs(cell_recovery=True, table_cell_recovery=False)


def test_unknown_figure_text_mode_is_rejected_before_any_model_loads():
    import pytest
    from aksonocr_lite.pipeline import Config, config_from_kwargs

    with pytest.raises(ValueError, match="unsupported figure_text"):
        Config(figure_text="sometimes")
    with pytest.raises(ValueError, match="unsupported figure_text"):
        config_from_kwargs(figure_text="sometimes")


# ---------------------------------------------------------------- detector tiers
def test_det_model_names_resolve_to_registered_weights():
    import pytest
    from aksonocr_lite.models import MODEL_FILES
    from aksonocr_lite.pipeline import DET_MODELS, Config, config_from_kwargs

    assert DET_MODELS["medium"] == "det.onnx"                       # the default keeps the 1.0.0 detector
    assert set(DET_MODELS) == {"medium", "small", "tiny"}
    assert all(name in MODEL_FILES for name in DET_MODELS.values())
    assert Config().det_model == "medium"
    assert config_from_kwargs(det_model="small").det_model == "small"
    with pytest.raises(ValueError, match="unsupported det_model"):
        Config(det_model="large")


def test_table_crops_are_detected_by_the_table_detector_not_the_page_one():
    """A smaller page detector does not box a lone '-' in a cell, so the crop pass must not use it."""
    from aksonocr_lite.pipeline import Config, Converter

    class FakeDet:
        def __init__(self):
            self.calls = []

        def __call__(self, img, unclip_ratio=None):
            self.calls.append((img.shape[:2], unclip_ratio))
            return []

    conv = object.__new__(Converter)                                # no weights: only the routing is under test
    conv.cfg = Config(rotate=False, tables=False, audit=False)
    conv.layout = lambda img: [Block("table", 0.99, [100.0, 200.0, 500.0, 420.0], 1), Block("text", 0.99, [100.0, 40.0, 500.0, 120.0], 0)]
    conv.det, conv.table_det = FakeDet(), FakeDet()
    conv.verifier = conv.page_ori = conv.tatr = conv.dewarper = None
    conv.rec = None
    conv._last_table_carry = None
    page = conv.page(np.full((600, 640, 3), 255, np.uint8))

    assert conv.det.calls == [((600, 640), conv.cfg.det_unclip_ratio)]              # one full-page pass
    assert conv.table_det.calls == [((220, 400), conv.cfg.table_det_unclip_ratio)]  # one pass over the table crop
    assert page.lines == []


# ---------------------------------------------------------------- 180-degree line re-read
def test_line_flip_defaults_to_auto_and_rejects_strings_that_would_mean_always():
    import pytest
    from aksonocr_lite.pipeline import Config

    assert Config().line_flip == "auto"
    assert Config(line_flip=True).line_flip is True and Config(line_flip=False).line_flip is False
    for typo in ("Auto", "on", "off", "true"):                      # truthy strings the recognizer would read as True
        with pytest.raises(ValueError, match="unsupported line_flip"):
            Config(line_flip=typo)


def test_auto_flip_rereads_only_the_lines_the_upright_pass_was_unsure_of():
    from aksonocr_lite.rec import Recognizer

    class _Rec(Recognizer):
        def __init__(self, flip):
            self.flip, self.flip_margin = flip, 0.05
            self.flip_auto_cconf, self.flip_auto_min = 0.92, 0.72
            self.analyzer = None
            self.batches = []

        def _run(self, crops, want_audit=False, pairs=0, evidence=None):
            self.batches.append([int(c[0, 0, 0]) for c in crops])
            # crop tag 1 reads confidently upright; tag 2 reads poorly upright and well upside down; tag 3 is empty
            # either way. A flipped crop carries its tag in the opposite corner.
            out = []
            for c in crops:
                upright, tag = (True, int(c[0, 0, 0])) if c[0, 0, 0] else (False, int(c[-1, -1, 0]))
                text, conf = {(1, True): ("ก", 0.99), (1, False): ("x", 0.30), (2, True): ("x", 0.40), (2, False): ("ข", 0.98),
                              (3, True): ("", 0.0), (3, False): ("", 0.0)}[(tag, upright)]
                out.append((text, conf, conf, None))
            return out

    def crop(tag):
        c = np.zeros((4, 8, 3), np.uint8)
        c[0, 0] = tag
        return c

    auto = _Rec("auto")
    got = auto.recognize_detailed([crop(1), crop(2), crop(3)], collect_audit=False)
    assert [(t, f) for t, _, _, _, f in got] == [("ก", False), ("ข", True), ("", False)]
    assert auto.batches[0] == [1, 2, 3] and len(auto.batches[1]) == 2          # second pass: the two unsure crops only

    always = _Rec(True)
    assert [(t, f) for t, _, _, _, f in always.recognize_detailed([crop(1), crop(2), crop(3)], collect_audit=False)] == \
           [(t, f) for t, _, _, _, f in got]                                    # same answers, six readings instead of five
    assert len(always.batches[0]) == 6

