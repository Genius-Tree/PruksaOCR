"""Bundled language model (`Config.lm`), its audit trail (`lm_rescored`), row-joined block text and the
page-lines fallback (`Config.line_fallback`).

Pure-python: no model weights needed.
"""
import sys

import numpy as np

from aksonocr_lite import lm as lm_mod
from aksonocr_lite.audit import materialize_line_audit
from aksonocr_lite.pipeline import Config, block_text, layout_misses_lines, read_as_page_lines
from aksonocr_lite.rec import Recognizer


def line(x0, y0, x1, y1, text="ข้อความ"):
    return dict(text=text, confidence=0.9, char_confidence=0.9, bbox=[x0, y0, x1, y1],
                poly=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


# ---------------------------------------------------------------- bundled data
def test_bundled_model_and_word_list_load_without_pythainlp(monkeypatch):
    monkeypatch.setitem(sys.modules, "pythainlp", None)        # `import pythainlp` now raises ImportError
    monkeypatch.setitem(sys.modules, "pythainlp.corpus", None)
    lm_mod.load_words.cache_clear()
    words = lm_mod.load_words()
    assert len(words) > 50_000 and "ใบเสร็จ" in words and "ยอด" in words
    assert all(len(w) >= 2 and " " not in w for w in list(words)[:500])
    model = lm_mod.load_lm()
    assert model.n == 6 and len(model.c) > 100_000
    assert lm_mod.load_lm() is model                           # parsed once


def test_bundled_model_prefers_the_real_word():
    model = lm_mod.load_lm()
    good, _ = model.logp(model.start, "ยอดสุทธิ")
    bad, _ = model.logp(model.start, "ยอตสุทธิ")
    assert good > bad


def test_lm_is_on_by_default_and_can_be_turned_off():
    assert Config().lm is True and Config().lm_path is None and Config().lm_latin is True
    assert Config(lm=False).lm is False


# ---------------------------------------------------------------- rec: the greedy reading stays on record
class _FakeSession:
    """Posteriors for a 3-class charset ['', 'ต', 'ด']: one frame, 'ต' wins greedily at 0.6."""

    def run(self, _out, feed):
        n = next(iter(feed.values())).shape[0]
        p = np.zeros((n, 1, 3), np.float32)
        p[:, 0, 1], p[:, 0, 2] = 0.6, 0.4
        return [p]


def _recognizer(rescorer, analyzer):
    rec = Recognizer.__new__(Recognizer)
    rec.sess, rec.input, rec.chars = _FakeSession(), "x", ["", "ต", "ด"]
    rec.gpu, rec.bucket, rec.budget = False, 1, 3_000_000
    rec.rescorer, rec.analyzer = rescorer, analyzer
    return rec


def _analyzer(seen):
    class A:
        def analyze(self, p, text):
            seen.append(text)
            return {"risk_score": 0.0}
    return A()


CROP = np.full((48, 96, 3), 255, np.uint8)


def test_recognizer_records_the_reading_the_language_model_replaced():
    seen = []
    rec = _recognizer(lambda p: "ด", _analyzer(seen))
    text, _pconf, cconf, raw = rec._run([CROP], want_audit=True)[0]
    assert text == "ด" and seen == ["ด"]                       # the audit analyses the text that is emitted
    assert raw["lm_rescored"] == {"from": "ต", "to": "ด", "conf": round(float(cconf), 4)}


def test_recognizer_records_nothing_when_the_language_model_agrees_or_is_off():
    for rescorer in (None, lambda p: None, lambda p: "ต"):
        text, _p, _c, raw = _recognizer(rescorer, _analyzer([]))._run([CROP], want_audit=True)[0]
        assert text == "ต" and "lm_rescored" not in raw
    # audit off: the text still changes, there is simply no record to attach it to
    assert _recognizer(lambda p: "ด", None)._run([CROP], want_audit=False)[0][:1] == ("ด",)


# ---------------------------------------------------------------- audit: lm_rescored span
RAW = dict(risk_score=0.05, needs_review=False, has_numeric=False, min_char_conf=0.9, min_margin=0.8,
           min_num_conf=1.0, min_num_margin=1.0, min_dotcomma_margin=1.0, max_blank_num_alt=0.0,
           max_blank_dotcomma_alt=0.0, reasons=[], suggested_fix=None, raw_spans=[])
POLY = [[100, 200], [400, 200], [400, 240], [100, 240]]


def test_lm_rescored_span_carries_both_readings_and_does_not_flag_the_line():
    raw = dict(RAW, lm_rescored={"from": "ยอตสุทธิ", "to": "ยอดสุทธิ", "conf": 0.8874})
    audit = materialize_line_audit(raw, POLY, line_id=7)
    assert audit.needs_review is False
    (span,) = audit.spans
    assert (span.kind, span.severity, span.line_id) == ("lm_rescored", "low", 7)
    assert span.text == "ยอดสุทธิ" and span.candidates == [["ยอตสุทธิ", 0.8874]]
    assert "ยอตสุทธิ" in span.message and "ยอดสุทธิ" in span.message
    assert span.bbox == [100.0, 200.0, 400.0, 240.0]           # the whole line


def test_no_lm_span_when_the_line_was_not_rescored():
    assert materialize_line_audit(dict(RAW), POLY, line_id=0).spans == []


# ---------------------------------------------------------------- block_text: one output line per visual row
def test_block_text_joins_cells_of_one_printed_row():
    lines = [line(285, 608, 310, 660, "1"), line(376, 614, 642, 671, "กล้วยหอมทอง"), line(1126, 613, 1276, 688, "9.00N"),
             line(286, 692, 312, 743, "1"), line(372, 692, 745, 766, "กล้วยหอมทองแพ็กคู่"), line(1099, 696, 1267, 769, "14.00N")]
    assert block_text([0, 1, 2, 3, 4, 5], lines) == "1 กล้วยหอมทอง 9.00N\n1 กล้วยหอมทองแพ็กคู่ 14.00N"
    assert block_text([0, 1, 2], lines, join_rows=False) == "1\nกล้วยหอมทอง\n9.00N"


def test_block_text_keeps_stacked_lines_and_out_of_order_neighbours_apart():
    para = [line(100, 100, 900, 140, "บรรทัดที่หนึ่ง"), line(100, 150, 900, 190, "บรรทัดที่สอง")]
    assert block_text([0, 1], para) == "บรรทัดที่หนึ่ง\nบรรทัดที่สอง"
    # same row but the later line sits to the LEFT (end of one column, start of the next): not a continuation
    cols = [line(600, 100, 900, 140, "ขวา"), line(100, 100, 400, 140, "ซ้าย")]
    assert block_text([0, 1], cols) == "ขวา\nซ้าย"
    # a tall box overlapping two rows only slightly does not chain them
    tall = [line(100, 100, 400, 140, "บน"), line(450, 132, 700, 200, "ล่าง")]
    assert block_text([0, 1], tall) == "บน\nล่าง"


def test_block_text_skips_blank_readings():
    lines = [line(100, 100, 300, 140, "ยอดสุทธิ"), line(320, 100, 380, 140, "   "), line(400, 100, 600, 140, "40.00")]
    assert block_text([0, 1, 2], lines) == "ยอดสุทธิ 40.00"


# ---------------------------------------------------------------- page-lines fallback
def _receipt():
    header = [line(288, 188, 1300, 267, "CP ALL"), line(380, 266, 1200, 347, "TAX#")]
    body = [line(285, 526 + 84 * k, 310, 575 + 84 * k, "1") for k in range(3)]
    body += [line(376, 530 + 84 * k, 700, 590 + 84 * k, "สินค้า") for k in range(3)]
    body += [line(1100, 532 + 84 * k, 1260, 600 + 84 * k, "9.00") for k in range(3)]
    regions = [dict(label="text", score=0.9, bbox=[288, 184, 1299, 267], order=1.0),
               dict(label="text", score=0.9, bbox=[387, 271, 1201, 347], order=2.0)]
    return header + body, regions


def test_layout_misses_lines_when_regions_hold_at_most_half_of_them():
    lines, regions = _receipt()
    idxs = list(range(len(lines)))
    assert layout_misses_lines(lines, idxs, regions)                       # 2 of 11 lines covered
    assert not layout_misses_lines(lines, idxs[:5], regions)               # too few lines to judge
    body_region = dict(label="text", score=0.9, bbox=[270, 500, 1280, 800], order=3.0)
    assert not layout_misses_lines(lines, idxs, regions + [body_region])   # all covered


def test_read_as_page_lines_makes_one_text_block_and_leaves_pictures_alone():
    lines, regions = _receipt()
    logo = dict(label="image", score=0.9, bbox=[600, 20, 900, 170], order=0.0)
    lines.append(line(650, 60, 850, 120, "LOGO"))                          # text inside the picture
    idxs = list(range(len(lines)))
    blocks = regions + [logo]
    new_blocks, new_regions, left = read_as_page_lines(lines, idxs, blocks, regions + [logo])
    page = new_blocks[-1]
    assert [b["label"] for b in new_blocks] == ["image", "text"] and new_regions == [logo, page]
    assert page["_lines"] == idxs[:-1] and left == [idxs[-1]]              # the logo's line is still to be assigned
    assert page["order"] == 1.0                                            # takes the place of the first text region
    assert page["bbox"] == [285, 188, 1300, 768]


def test_read_as_page_lines_is_a_no_op_when_every_line_is_inside_a_picture():
    lines = [line(650, 60 + 30 * k, 850, 85 + 30 * k, "x") for k in range(6)]
    photo = dict(label="image", score=0.9, bbox=[600, 20, 900, 300], order=0.0)
    idxs = list(range(6))
    assert read_as_page_lines(lines, idxs, [photo], [photo]) == ([photo], [photo], idxs)
