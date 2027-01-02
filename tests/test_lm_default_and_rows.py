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
    lm_mod._load_words.cache_clear()
    words = lm_mod.load_words()
    assert len(words) > 50_000 and "ใบเสร็จ" in words and "ยอด" in words
    assert all(len(w) >= 2 and " " not in w for w in list(words)[:500])
    model = lm_mod.load_lm()
    assert model.n == 6 and len(model) > 100_000 and model.packed
    assert lm_mod.load_lm() is model                           # read once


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


# ---------------------------------------------------------------- packed model: same numbers, a fraction of the memory
def _small_model():
    m = lm_mod.CharLM(4)
    for w in ["ยอดสุทธิ", "ใบเสร็จรับเงิน", "กล้วยหอมทอง", "abc abd"]:
        m.train(w)
    return m


PROBE = [("^^^", "ย"), ("ยอด", "ส"), ("xyz", "ก"), ("ใบเ", "ส"), ("", "a"), ("ab", "z"), ("กล้", "ว"), ("ยอ", "?")]


def test_packed_model_gives_the_same_probabilities_through_both_file_formats(tmp_path):
    m = _small_model()
    want = [m.p(h, c) for h, c in PROBE]
    as_json, as_npz = str(tmp_path / "m.json.gz"), str(tmp_path / "m.npz")
    m.save(as_json)
    m.save(as_npz)
    from_json, from_npz = lm_mod.CharLM.load(as_json), lm_mod.CharLM.load(as_npz)
    assert from_json.packed and from_npz.packed and len(from_json) == len(from_npz) == len(m)
    assert [from_json.p(h, c) for h, c in PROBE] == want == [from_npz.p(h, c) for h, c in PROBE]
    assert from_npz.logp(from_npz.start, "ยอดสุทธิ") == m.logp(m.start, "ยอดสุทธิ")
    # a packed model writes back the n-grams it was read from, and packing in place changes nothing either
    again = str(tmp_path / "again.json.gz")
    from_npz.save(again)
    assert lm_mod.CharLM.load(again)._grams() == m._grams()
    assert [m.pack().p(h, c) for h, c in PROBE] == want


def test_packed_model_is_read_only():
    import pytest

    with pytest.raises(RuntimeError):
        _small_model().pack().train("ข้อความ")


def test_load_lm_reads_a_rebuilt_file_again(tmp_path):
    path = str(tmp_path / "m.npz")
    _small_model().save(path)
    first = lm_mod.load_lm(path)
    assert lm_mod.load_lm(path) is first
    other = lm_mod.CharLM(4)
    other.train("ข้อความอื่นที่ยาวกว่าเดิมมาก")
    other.save(path)
    second = lm_mod.load_lm(path)
    assert second is not first and len(second) != len(first)


# ---------------------------------------------------------------- rec: only the kept reading is rescored and audited
class _PairSession:
    """One batch of two crops, a line and its 180-degree turn: 'ต' wins both, at the given probabilities."""

    def __init__(self, tops):
        self.tops = tops

    def run(self, _out, feed):
        n = next(iter(feed.values())).shape[0]
        p = np.zeros((n, 1, 3), np.float32)
        for i in range(n):
            p[i, 0, 1], p[i, 0, 2] = self.tops[i], 1.0 - self.tops[i]
        return [p]


def test_language_model_and_audit_run_only_on_the_reading_that_is_kept():
    for tops, flipped in (((0.6, 0.9), True), ((0.9, 0.6), False)):
        calls, seen = [], []
        rec = _recognizer(lambda p: calls.append(round(float(p[0, 1]), 2)), _analyzer(seen))
        rec.sess, rec.flip, rec.flip_margin = _PairSession(tops), True, 0.05
        ((text, _pconf, cconf, raw, was_flipped),) = rec.recognize_detailed([CROP])
        assert (text, was_flipped, round(cconf, 2)) == ("ต", flipped, 0.9) and raw == {"risk_score": 0.0}
        assert calls == [0.9] and seen == ["ต"]                # the discarded reading cost neither call


# ---------------------------------------------------------------- Latin rescoring
def _post(chars, frames):
    """One frame per entry with a blank frame between entries; each entry maps cluster -> probability."""
    p = np.zeros((2 * len(frames) - 1, len(chars)), np.float32)
    p[1::2, 0] = 0.99
    for t, f in enumerate(frames):
        for c, v in f.items():
            p[2 * t, chars.index(c)] = v
    return p


def _latin_rescorer(chars):
    model = lm_mod.CharLM()
    model.train("ทั้งสิ้น " * 30)
    return lm_mod.Rescorer(model, frozenset({"ทั้งสิ้น"}), chars, latin_words=lm_mod.default_latin_document_words())


def test_latin_fix_lands_on_the_uncertain_word_after_thai_rescoring_changed_the_line_length():
    chars = ["", "ทั้", "ง", "สิ", "สิ้", "น", " ", "N", "a", "n", "m", "e"]
    sure = lambda s: [{c: 0.99} for c in s]
    frames = ([{"ทั้": 0.99}, {"ง": 0.99}, {"สิ": 0.6, "สิ้": 0.4}, {"น": 0.99}, {" ": 0.99}]
              + sure("Nane") + [{" ": 0.99}] + sure("Na") + [{"n": 0.9, "m": 0.08}, {"e": 0.99}])
    # สิ -> สิ้ makes the line one character longer; the second "Nane" is the one with a letter in doubt
    assert _latin_rescorer(chars)(_post(chars, frames)) == "ทั้งสิ้น Nane Name"


def test_non_thai_suffix_does_not_penalize_real_thai_word_in_beam_decode():
    # Frequent Thai word ending `ขนาด` followed by unseen ASCII digits `20X15` must NOT suffer
    # Witten-Bell backoff against OOV typo `ขนาค` (regression from ocr104/31).
    model = lm_mod.CharLM(6)
    model.train("ก่อห้องขนาดใหญ่ " * 500)
    chars = ["", "-", "ก่", "อ", "ห้", "ง", "ข", "น", "า", "ด", "ค", " ", "2", "0", "X", "1", "5"]
    rescorer = lm_mod.Rescorer(model, frozenset({"ก่อ", "ห้อง", "ขนาด", "นาค"}), chars)
    frames = [
        {"-": 0.99}, {"ก่": 0.99}, {"อ": 0.99}, {"ห้": 0.99}, {"อ": 0.99}, {"ง": 0.99},
        {"ข": 0.99}, {"น": 0.99}, {"า": 0.99}, {"ค": 0.71, "ด": 0.23},
        {" ": 0.99}, {"2": 0.99}, {"0": 0.99}, {"X": 0.99}, {"1": 0.99}, {"5": 0.99},
    ]
    assert rescorer(_post(chars, frames)) == "-ก่อห้องขนาด 20X15"


def test_seen_non_thai_transition_keeps_full_lm_contrast_when_oov_is_zero():
    # When both candidates are in-dictionary (greedy_oov == 0), raw lm.logp must keep seen
    # Thai -> digit transitions such as `เลขที่ 5` vs `เลขที 5`.
    model = lm_mod.CharLM(6)
    model.train("เลขที่ 5 " * 200 + "เลขที ทดสอบ " * 20)
    chars = ["", "เ", "ล", "ข", "ที", "ที่", " ", "5"]
    rescorer = lm_mod.Rescorer(model, frozenset({"เลขที่", "เลขที"}), chars)
    frames = [{"เ": 0.99}, {"ล": 0.99}, {"ข": 0.99}, {"ที": 0.55, "ที่": 0.44}, {" ": 0.99}, {"5": 0.99}]
    assert rescorer(_post(chars, frames)) == "เลขที่ 5"


def test_abbreviation_period_and_competing_oov_word_guards():
    # 1. Single abbreviation period attached to Thai (`ผอ.`) must NOT be clamped up to unigram
    #    (would otherwise erase lexical `.` signal and flip `ผอ.` -> `ขอ.`).
    model_abbr = lm_mod.CharLM(6)
    model_abbr.train("ผอ. สมชาย " * 200 + "ขออนุญาต " * 500)
    chars_abbr = ["", "ผ", "ข", "อ", ".", " ", "ส", "ม", "ช", "า", "ย"]
    r_abbr = lm_mod.Rescorer(model_abbr, frozenset({"ขอ", "สมชาย"}), chars_abbr)
    frames_abbr = [
        {"ผ": 0.72, "ข": 0.22}, {"อ": 0.99}, {".": 0.99}, {" ": 0.99},
        {"ส": 0.99}, {"ม": 0.99}, {"ช": 0.99}, {"า": 0.99}, {"ย": 0.99},
    ]
    assert r_abbr(_post(chars_abbr, frames_abbr)) is None

    # 2. Competing dictionary words at the same slot with non-Thai suffix must use the backoff guard
    #    in the single loop (no Pass-1 short-circuit picking rarer `ขนาน` over higher-prob `ขนาด`).
    model_comp = lm_mod.CharLM(6)
    model_comp.train("ก่อห้องขนาดใหญ่ " * 500 + "ก่อห้องขนาน " * 10)
    chars_comp = ["", "-", "ก่", "อ", "ห้", "ง", "ข", "น", "า", "ด", "ค", " ", "2", "0", "X", "1", "5"]
    r_comp = lm_mod.Rescorer(model_comp, frozenset({"ก่อ", "ห้อง", "ขนาด", "ขนาน"}), chars_comp)
    frames_comp = [
        {"-": 0.99}, {"ก่": 0.99}, {"อ": 0.99}, {"ห้": 0.99}, {"อ": 0.99}, {"ง": 0.99},
        {"ข": 0.99}, {"น": 0.99}, {"า": 0.99}, {"ค": 0.36, "ด": 0.35, "น": 0.29},
        {" ": 0.99}, {"2": 0.99}, {"0": 0.99}, {"X": 0.99}, {"1": 0.99}, {"5": 0.99},
    ]
    assert r_comp(_post(chars_comp, frames_comp)) == "-ก่อห้องขนาด 20X15"


def test_weekday_and_everyday_words_are_not_repaired_into_a_neighbour():
    chars = ["", " ", "T", "h", "u", "e", "D", "o", "c"]
    r = _latin_rescorer(chars)
    thu = [{"T": 0.99}, {"h": 0.99}, {"u": 0.9, "e": 0.08}]          # "The" is one doubtful letter away
    doc = [{"D": 0.99}, {"o": 0.9, "e": 0.08}, {"c": 0.99}]          # and so is "Dec"
    assert r(_post(chars, thu)) is None and r(_post(chars, doc)) is None
    assert r(_post(chars, [{"T": 0.99}, {"h": 0.99}, {"c": 0.9, "e": 0.08}])) == "The"   # "Thc" is no word: repaired


# ---------------------------------------------------------------- numeric audit on a line the model re-read
def test_numeric_audit_is_the_same_on_a_line_the_language_model_re_read():
    from aksonocr_lite.audit import CTCAnalyzer, _carry_figures, _same_figures

    chars = ["", "ต", "ด", "1", "2", "3", "4", "5", "6", "9", ",", "."]
    an = CTCAnalyzer(chars)
    doubt = {"ต": 0.6, "ด": 0.4}
    # 92,42 is not a number and '.' is the runner-up of the ',': the 1-click fix is proposed either way
    p = _post(chars, [doubt, {"9": 0.99}, {"2": 0.99}, {",": 0.7, ".": 0.3}, {"4": 0.99}, {"2": 0.99}])
    assert an.analyze(p, "ต92,42")["suggested_fix"] == "ต92.42"
    assert an.analyze(p, "ด92,42")["suggested_fix"] == "ด92.42"       # the model's reading keeps its letters
    # in 1,234.56 the '.' cannot be a ',' (1,234,56 is not a number): its doubt is settled either way
    p = _post(chars, [doubt, {"1": 0.99}, {",": 0.99}, {"2": 0.99}, {"3": 0.99}, {"4": 0.99},
                      {".": 0.7, ",": 0.3}, {"5": 0.99}, {"6": 0.99}])
    plain, reread = an.analyze(p, "ต1,234.56"), an.analyze(p, "ด1,234.56")
    for key in ("min_dotcomma_margin", "needs_review", "risk_score", "reasons"):
        assert plain[key] == reread[key], key
    assert plain["needs_review"] is False and plain["min_dotcomma_margin"] > 0.9
    assert _same_figures("ยอตสุทธิ 1,234.56", "ยอดสุทธิ 1,234.56") and not _same_figures("ยอด 1,234.56", "ยอด 1,234,56")
    assert _carry_figures("ยอตสุทธิ 92.42 บาท", "ยอดสุทธิ 92,42 บาท") == "ยอดสุทธิ 92.42 บาท"
    assert _carry_figures("ยอต 12 และ 3", "ยอด 12") is None          # not the same figures: no fix


# ---------------------------------------------------------------- CLI
def test_long_line_full_text_beam_key_preserves_early_oov_fix():
    # Regression from Wave 5: dedup key `(hist, txt[-12:])` dropped an early OOV fix
    # once >12 identical characters followed and a second uncertain slot appeared at the end.
    model = lm_mod.CharLM(6)
    model.train("โควิดกำลังแพร่ระบาดอย่างต่อเนื่องในทุกจังหวัดทั่วประเทศ " * 200)
    chars = ["", "โ", "ค", "วิ", "ต", "ด", "ก", "ำ", "ลั", "ง", "แ", "พ", "ร่", "ร", "ะ", "บ", "า", "ใ", "น", "ทุ", "จั", "ห", "วั", "ด่"]
    r = lm_mod.Rescorer(model, frozenset({"โควิด", "กำลังแพร่ระบาด", "ในทุกจังหวัด"}), chars, beam=12)
    frames = [
        {"โ": 0.99}, {"ค": 0.99}, {"วิ": 0.99}, {"ต": 0.65, "ด": 0.34},
        {"ก": 0.99}, {"ำ": 0.99}, {"ลั": 0.99}, {"ง": 0.99}, {"แ": 0.99}, {"พ": 0.99}, {"ร่": 0.99},
        {"ร": 0.99}, {"ะ": 0.99}, {"บ": 0.99}, {"า": 0.99}, {"ด": 0.99},
        {"ใ": 0.99}, {"น": 0.99}, {"ทุ": 0.99}, {"ก": 0.99}, {"จั": 0.99}, {"ง": 0.99}, {"ห": 0.99}, {"วั": 0.99},
        {"ด": 0.52, "ต": 0.45},
    ]
    assert r(_post(chars, frames)) == "โควิดกำลังแพร่ระบาดในทุกจังหวัด"


def test_word_consolidation_breaks_ties_when_oov_is_unchanged():
    # `ชื่อ|สัตย์|สุจริต` (3 words, oov=0) vs `ซื่อสัตย์สุจริต` (1 word, oov=0, dw=-2).
    # With word_margin_drop=1.0, required margin drops from 2.0 -> 0.0, so a modest positive
    # score gain (0 < sc - gs < 2.0) consolidates, while a negative score gain still refuses.
    model = lm_mod.CharLM(6)
    model.train("ความซื่อสัตย์สุจริต " * 100 + "ความชื่อสัตย์สุจริต " * 60)
    chars = ["", "ค", "ว", "า", "ม", "ชื่", "ซื่", "อ", "สั", "ต", "ย์", "สุ", "จ", "ริ"]
    r = lm_mod.Rescorer(model, frozenset({"ความ", "ชื่อ", "ซื่อ", "สัตย์", "สุจริต", "ซื่อสัตย์สุจริต"}), chars)
    # Modest positive gain -> consolidates to single compound word
    frames_pos = [
        {"ค": 0.99}, {"ว": 0.99}, {"า": 0.99}, {"ม": 0.99},
        {"ชื่": 0.48, "ซื่": 0.47}, {"อ": 0.99}, {"สั": 0.99}, {"ต": 0.99}, {"ย์": 0.99},
        {"สุ": 0.99}, {"จ": 0.99}, {"ริ": 0.99}, {"ต": 0.99},
    ]
    assert r(_post(chars, frames_pos)) == "ความซื่อสัตย์สุจริต"
    # Strong acoustic preference for greedy (sc - gs < 0) -> refuses even with dw=-2
    frames_neg = list(frames_pos)
    frames_neg[4] = {"ชื่": 0.90, "ซื่": 0.09}
    assert r(_post(chars, frames_neg)) is None


def test_native_thai_digit_keeps_full_lm_contrast_in_oov_rescue():
    # Regression from ws4_59456: Thai digits ๐-๙ are native script (\u0e50-\u0e59), so
    # `_non_thai_backoff_penalty` must NOT erase `เล่ม ๖๓` vs `เติม ๖๓` contrast.
    model = lm_mod.CharLM(6)
    model.train("ตอนที่ ๓๐ เล่ม ๖๓ " * 300 + "เติมน้ำ " * 300)
    chars = ["", "ต", "อ", "น", "ที่", " ", "๓", "๐", "เ", "ต่", "ล่", "ติ", "ม", "๖"]
    r = lm_mod.Rescorer(model, frozenset({"ตอน", "ที่", "เล่ม", "เติม"}), chars)
    frames = [
        {"ต": 0.99}, {"อ": 0.99}, {"น": 0.99}, {"ที่": 0.99}, {" ": 0.99}, {"๓": 0.99}, {"๐": 0.99}, {" ": 0.99},
        {"เ": 0.99}, {"ต่": 0.50, "ล่": 0.20, "ติ": 0.28}, {"ม": 0.99}, {" ": 0.99}, {"๖": 0.99}, {"๓": 0.99},
    ]
    assert r(_post(chars, frames)) == "ตอนที่ ๓๐ เล่ม ๖๓"


def test_old_book_pen_compounds_and_baht_symbol_and_space_consolidation_guards():
    # 1. Pre-1940 `เปน` compounds (`ความเปนจริง`) must NOT be consolidated into `ความเป็นจริง`
    #    even when word_margin_drop is active and `ความเป็นจริง` is a single compound entry.
    model_pen = lm_mod.CharLM(6)
    model_pen.train("ความเป็นจริง " * 400)
    chars_pen = ["", "ค", "ว", "า", "ม", "เ", "ป", "ป็", "น", "จ", "ริ", "ง"]
    r_pen = lm_mod.Rescorer(model_pen, frozenset({"ความ", "เป็น", "จริง", "ความเป็นจริง"}), chars_pen)
    assert "ความเปนจริง" in r_pen.words
    frames_pen = [
        {"ค": 0.99}, {"ว": 0.99}, {"า": 0.99}, {"ม": 0.99},
        {"เ": 0.99}, {"ป": 0.97, "ป็": 0.01}, {"น": 0.99},
        {"จ": 0.99}, {"ริ": 0.99}, {"ง": 0.99},
    ]
    assert r_pen(_post(chars_pen, frames_pen)) is None

    # 2. `฿` (\u0e3f) is NOT in `_THAI_SCRIPT`, so unseen `฿` still triggers backoff guard.
    assert lm_mod._THAI_SCRIPT.match("฿") is None
    assert lm_mod._THAI_SCRIPT.match("๕") is not None

    # 3. `self.maxw` comes from `self.words` (so empty `words` still matches `_OLD_SPELLING`).
    r_empty = lm_mod.Rescorer(model_pen, frozenset(), chars_pen)
    assert r_empty.maxw == 3 and r_empty.seg("เปน") == (0, 1)

    # 4. Phantom cross-space consolidation: `"ความ ชื่อ ตรง"` must NOT count as consolidating
    #    to 1 word across spaces (`cand_w == greedy_w`).
    assert r_pen.seg("ความ ชื่อ ตรง")[1] == r_pen.seg("ความ ซื่อ ตรง")[1]


def test_cli_rejects_a_model_path_together_with_no_lm(capsys):
    import pytest

    from aksonocr_lite.cli import main

    with pytest.raises(SystemExit) as e:
        main(["page.png", "--no-lm", "--lm-path", "model.npz"])
    assert e.value.code == 2 and "--lm-path" in capsys.readouterr().err
