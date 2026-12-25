"""The optional second recognizer (`Config.second_rec_path`): who is asked, whose reading is kept, what is recorded.

Pure-python: no model weights needed.
"""

import numpy as np
import pytest

from aksonocr_lite.audit import materialize_line_audit
from aksonocr_lite.combine import Clusters, Evidence, log_probabilities, mixes
from aksonocr_lite.lm import Rescorer, load_lm, load_words
from aksonocr_lite.pipeline import Config
from aksonocr_lite.rec import Recognizer, _numbers


CHARS = [""] + [chr(c) for c in (*range(0x20, 0x7F), *range(0x0E01, 0x0E5C), 0x2013, 0xB0)]


def evidence(text, sure):
    """What a recognizer that reads `text` saw: one frame per character, `sure` or a list of how sure at each."""
    each = sure if isinstance(sure, (list, tuple)) else [sure] * len(text)
    p = np.zeros((2 * len(text) + 1, len(CHARS)))
    p[::2, 0] = 1.0
    for k, (c, q) in enumerate(zip(text, each)):
        p[2 * k + 1, CHARS.index(c)], p[2 * k + 1, 0] = q, 1 - q
    return Evidence(p)


class Fake(Recognizer):
    """Answers from a list of (text, char_confidence, flipped) and remembers the crops it was given."""

    def __init__(self, answers, second=None, gate=0.98, margin=0.0, least=0.6, lm=None):
        self.answers, self.seen, self.clusters, self.analyzer = answers, [], Clusters(CHARS), None
        self.second, self.second_gate, self.second_margin, self.second_min = second, gate, margin, least
        self.second_lm, self.rescorer = 0.1, lm and Rescorer(lm, load_words(), [])

    def _read(self, crops, collect_audit, seen=None):
        self.seen += list(crops)
        if seen is not None:
            seen.update({k: evidence(t, c) for k, (t, c, _) in enumerate(self.answers[: len(crops)])})
        return [(t, c, c, dict(tag=t) if collect_audit else None, f) for t, c, f in self.answers[: len(crops)]]


def crops(n):
    return [np.full((4, 8, 3), k, np.uint8) for k in range(n)]


def test_only_unsure_lines_are_read_again():
    second = Fake([("ข", 0.95, False)])
    first = Fake([("ก", 0.99, False), ("ค", 0.60, False), ("", 0.0, False)], second)
    out = first.recognize_detailed(crops(3))
    assert [r[0] for r in out] == ["ก", "ข", ""]
    assert len(second.seen) == 1 and second.seen[0][0, 0, 0] == 1


def test_the_first_recognizer_can_be_asked_alone():
    """The bars that tell a row of tone marks from writing (`det._is_writing`) are those of the first recognizer."""
    second = Fake([("44", 0.95, False)])
    assert Fake([("ก", 0.60, False)], second).read_alone(crops(1)) == [("ก", 0.60, 0.60)] and not second.seen


def test_a_line_with_a_digit_is_always_read_again():
    out = Fake([("๕,๐๐๐", 0.990, False), ("5.00", 0.999, False)], Fake([("๙,๐๐๐", 0.995, False), ("5.00", 1.0, False)])).recognize_detailed(crops(2))
    assert [r[0] for r in out] == ["๙,๐๐๐", "5.00"]


def test_the_surer_reading_wins_and_the_first_one_is_recorded():
    out = Fake([("ค่", 0.60, False)], Fake([("ค้", 0.90, False)])).recognize_detailed(crops(1))
    assert out[0][:3] == ("ค้", 0.90, 0.90)
    assert out[0][3]["second_reader"] == {"from": "ค่", "to": "ค้", "conf": 0.6}


def test_a_less_sure_equal_or_empty_second_reading_changes_nothing():
    for answer, margin in ((("ข", 0.65, False), 0.0), (("ก", 0.95, False), 0.0), (("", 0.0, False), 0.0), (("ข", 0.85, False), 0.3)):
        out = Fake([("ก", 0.70, False)], Fake([answer]), margin=margin).recognize_detailed(crops(1))
        assert out[0][0] == "ก" and "second_reader" not in out[0][3]


def test_where_both_guess_the_first_reading_stays():
    assert Fake([("ก", 0.40, False)], Fake([("ข", 0.59, False)])).recognize_detailed(crops(1))[0][0] == "ก"
    assert Fake([("ก", 0.40, False)], Fake([("ข", 0.60, False)])).recognize_detailed(crops(1))[0][0] == "ข"


def test_the_language_model_has_a_say_in_words_and_none_in_digits():
    lm = load_lm()
    ask = lambda a, b: Fake([a], Fake([b]), lm=lm).recognize_detailed(crops(1))[0][0]
    assert ask(("ห้างหุ้นส่วนจำกัด", 0.90, False), ("ห้างหุ้นส่วนจากัด", 0.92, False)) == "ห้างหุ้นส่วนจำกัด"
    assert ask(("ห้างหุ้นส่วนจากัด", 0.92, False), ("ห้างหุ้นส่วนจำกัด", 0.90, False)) == "ห้างหุ้นส่วนจำกัด"
    assert ask(("พ.ศ. ๒๕๔๙", 0.90, False), ("พ.ศ. ๙๕๔๙", 0.92, False)) == "พ.ศ. ๙๕๔๙"


def test_the_margin_protects_the_numbers_of_the_first_reading_too():
    ask = lambda margin: Fake([("รวม 1,250", 0.90, False)], Fake([("รวม 1,280", 0.93, False)]), margin=margin).recognize_detailed(crops(1))[0][0]
    assert ask(0.0) == "รวม 1,280" and ask(1.0) == "รวม 1,250"


@pytest.mark.parametrize("a,b", [("1,250.50", "1,25050"), ("-250.00", "250.00"), ("250.00-", "250.00"), ("ลด .50 บาท", "ลด 50 บาท"), ("ส่วนลด -฿250.00", "ส่วนลด ฿250.00")])
def test_only_the_picture_speaks_for_the_points_and_signs_of_a_number(a, b):
    """The same mark, seen well by one reader and by the other or not: the language model changes nothing."""
    at = next(k for k, c in enumerate(a) if a[:k] + a[k + 1:] == b)
    for doubt, kept in ((0.4, a), (0.001, b)):
        seen = [0.99] * len(a)
        rec = Fake([], lm=load_lm())
        for rec.second_lm in (0.1, 0.0):
            sure = evidence(a, seen[:at] + [0.9] + seen[at + 1:]), evidence(a, seen[:at] + [doubt] + seen[at + 1:])
            assert rec._choose((a, 0.9, 0.9), (b, 0.9, 0.9), *sure) == kept


def test_each_part_of_a_line_comes_from_the_reader_who_saw_it():
    a, b = "ค้ามันฝรั่ง 12 แถม", "ค่ามันฝรั่ง 72 แกม"
    rec = Fake([], lm=load_lm())
    pa = evidence(a, [0.5 if k == 1 else 0.99 for k in range(len(a))])
    pb = evidence(b, [0.4 if k == b.index("ก") else 0.7 if k == b.index("7") else 0.99 for k in range(len(b))])
    assert rec._choose((a, 0.9, 0.9), (b, 0.9, 0.9), pa, pb) == "ค่ามันฝรั่ง 12 แถม"
    out = Fake([(a, 0.9, False)], None, lm=load_lm())
    text, conf, each, audit = out._mixed("ค่ามันฝรั่ง 12 แถม", (a, 0.8, 0.95), (b, 0.7, 0.9), pa, pb, True)
    assert (conf, each, audit) == (0.7, 0.9, None)


def test_a_number_is_never_put_together_from_two_readings():
    pieces = Clusters(CHARS).pieces
    texts = {"".join(t) for t in mixes(pieces("รวม 1,250.00 บาท"), pieces("รวม 1,860.50 บาห"))}
    assert texts == {"รวม 1,250.00 บาท", "รวม 1,860.50 บาท", "รวม 1,250.00 บาห", "รวม 1,860.50 บาห"}


def test_the_groups_of_an_id_number_are_one_number_a_quantity_and_a_price_are_two():
    numbers = lambda text: ["".join(p) for p in Clusters(CHARS).pieces(text) if p[0].isdigit()]
    assert numbers("รวม 1 2345 67890 12 1") == ["1 2345 67890 12 1"]
    assert numbers("รวม 2 120.00 บาท") == ["2", "120.00"]
    assert numbers("รวม 3 15.00 45.00 บาท") == ["3", "15.00", "45.00"]
    assert numbers("25 12 2566 14:30") == ["25 12 2566", "14:30"] and numbers("0 2123 4567-9, 0 2123 4570") == ["0 2123 4567-9", "0 2123 4570"]


def test_the_probability_of_a_text_is_the_sum_over_its_alignments():
    p = np.array([[0.1, 0.6, 0.3], [0.5, 0.2, 0.3], [0.2, 0.7, 0.1]])
    paths = lambda text: sum(p[0, i] * p[1, j] * p[2, k] for i in range(3) for j in range(3) for k in range(3)
                             if [c for n, c in enumerate((i, j, k)) if c and (n == 0 or c != (i, j, k)[n - 1])] == text)
    for text in ([1], [1, 1], [1, 2], [2, 1, 2], []):
        assert np.exp(log_probabilities(p, [text]))[0] == pytest.approx(paths(text))
    assert np.exp(log_probabilities(p, [[1], [1, 2, 1], [2]])) == pytest.approx([paths([1]), paths([1, 2, 1]), paths([2])])


def test_the_choice_between_two_readings_knows_words_and_scripts():
    lm = load_lm()
    ask = lambda a, b: Fake([a], Fake([b]), lm=lm).recognize_detailed(crops(1))[0][0]
    assert ask(("IWศ", 0.985, False), ("เพศ", 0.95, False)) == "เพศ"            # asked although the first was sure
    assert ask(("เพศ", 0.95, False), ("IWศ", 0.97, False)) == "เพศ"
    assert ask(("อำเภอขางปะกง", 0.95, False), ("อำเภอบางปะกง", 0.94, False)) == "อำเภอบางปะกง"


def test_abbreviations_and_room_codes_are_not_held_against_a_reading():
    lm = load_lm()
    ask = lambda a, b: Fake([a], Fake([b]), lm=lm).recognize_detailed(crops(1))[0][0]
    assert ask(("ที่ อว ๐๖๐๒", 0.97, False), ("ที่ อา ๐๖๐๒", 0.95, False)) == "ที่ อว ๐๖๐๒"
    assert ask(("แบบ ภ.พ. 20", 0.97, False), ("แบบ ก.พ. 20", 0.95, False)) == "แบบ ภ.พ. 20"
    assert ask(("ห้องB1", 0.97, False), ("ห้อง฿1", 0.95, False)) == "ห้องB1"


def test_a_number_that_one_reader_saw_is_not_lost_to_a_smoother_text():
    """The language model likes a line better without its number; it has no say in that."""
    lm = load_lm()
    a, b, rec = "2 ข้าวสวย", "ข้าวสวย", Fake([], lm=lm)
    for rec.second_lm in (0.1, 2.0):                                 # however much weight it is given
        assert rec._choose((a, 0.9, 0.9), (b, 0.9, 0.9), evidence(a, 0.9), evidence(a, [0.3, 0.5] + [0.99] * 7)) == a


def test_a_label_of_two_scripts_that_was_clearly_seen_is_kept():
    """Thai and Latin letters in one word speak against a reading, but do not rule it out."""
    def saw(g, other):
        p = evidence("ตึกG12", [0.99, 0.99, 0.99, g, 0.99, 0.99]).dense()
        p[7, CHARS.index("ฐ")], p[7, 0] = other, 1 - g - other
        return Evidence(p)

    rec = Fake([], lm=load_lm())
    assert rec._choose(("ตึกG12", 0.95, 0.95), ("ตึกฐ12", 0.9, 0.9), saw(0.95, 0.01), saw(0.40, 0.55)) == "ตึกG12"
    assert rec._choose(("ตึกG12", 0.95, 0.95), ("ตึกฐ12", 0.9, 0.9), saw(0.60, 0.35), saw(0.20, 0.75)) == "ตึกฐ12"


def test_what_makes_two_numbers_differ():
    assert _numbers("พ.ศ.2549 ม.3") == _numbers("พ.ศ. 2549 ม. 3") == ["2549", "3"]
    assert _numbers("บทนำ ........5") == _numbers("บทนำ ....... 5") == ["5"]
    assert _numbers("ราคา 500.") == ["500"] and _numbers("(1,200.50)") == ["(1,200.50)"]
    assert _numbers("10–20") == _numbers("10 - 20") and _numbers("1,250.50") != _numbers("1,25050")


def test_two_readers_that_disagree_about_a_number_ask_for_a_check():
    read = lambda a, b: Fake([(a, 0.90, False)], Fake([(b, 0.95, False)])).recognize_detailed(crops(1))[0][3]
    kept = read("เตาอบที่ 80.0 °C", "เตาอบที่ 0.0 °C")
    assert kept["needs_review"] and kept["has_numeric"] and kept["second_reader"]["numbers_differ"]
    assert read("ราคา 116", "ราคา 11.6")["needs_review"]
    assert "needs_review" not in read("จากัด 80.0", "จำกัด 80.0")
    first = Fake([("ภาษี 0105536", 0.99, False)], Fake([("ภาษี 0105586", 0.95, False)])).recognize_detailed(crops(1))[0]
    assert first[0] == "ภาษี 0105536" and first[3]["needs_review"] and "second_reader" not in first[3]
    assert first[3]["second_reader_differs"] == {"text": "ภาษี 0105586", "conf": 0.95}
    guess = Fake([("ภาษี 0105536", 0.99, False)], Fake([("ภาษี 0105586", 0.55, False)])).recognize_detailed(crops(1))[0]
    assert "needs_review" not in guess[3]


def test_an_upside_down_line_is_handed_over_upright_and_stays_marked():
    crop = np.arange(4 * 8 * 3, dtype=np.uint8).reshape(4, 8, 3)
    second = Fake([("ข", 0.95, False)])
    out = Fake([("ก", 0.60, True)], second).recognize_detailed([crop], collect_audit=False)
    assert np.array_equal(second.seen[0], crop[::-1, ::-1])
    assert out[0] == ("ข", 0.95, 0.95, None, True)


def test_the_audit_trail_shows_both_readings():
    raw = dict(risk_score=0.0, needs_review=False, has_numeric=False, min_char_conf=0.9, min_margin=0.9, min_num_conf=1.0,
               min_num_margin=1.0, min_dotcomma_margin=1.0, max_blank_num_alt=0.0, max_blank_dotcomma_alt=0.0,
               spans=[], second_reader={"from": "๕", "to": "๙", "conf": 0.6})
    show = lambda: [(s.kind, s.severity, s.text, s.candidates, s.line_id) for s in materialize_line_audit(raw, [[0, 0], [10, 0], [10, 4], [0, 4]], 3).spans]
    assert show() == [("second_reader", "low", "๙", [["๕", 0.6]], 3)]
    raw["second_reader"]["numbers_differ"] = True
    assert show()[0][1] == "medium"
    raw.pop("second_reader")
    raw.update(text="๙", second_reader_differs={"text": "๕", "conf": 0.9})
    assert show() == [("second_reader_differs", "medium", "๙", [["๕", 0.9]], 3)]


def test_the_record_of_a_line_put_together_from_two_readings():
    a, b = "ค้ามันฝรั่ง แถม", "ค่ามันฝรั่ง แกม"
    out = Fake([(a, 0.9, False)], None, lm=load_lm())
    raw = dict(risk_score=0.0, needs_review=False, has_numeric=False, min_char_conf=0.9, min_margin=0.9, min_num_conf=1.0,
               min_num_margin=1.0, min_dotcomma_margin=1.0, max_blank_num_alt=0.0, max_blank_dotcomma_alt=0.0, spans=[],
               text="ค่ามันฝรั่ง แถม", second_reader={"from": a, "to": "ค่ามันฝรั่ง แถม", "conf": 0.8, "second": b, "second_conf": 0.7})
    span, = materialize_line_audit(raw, [[0, 0], [10, 0], [10, 4], [0, 4]], 3).spans
    assert span.text == "ค่ามันฝรั่ง แถม" and span.candidates == [[a, 0.8], [b, 0.7]] and "two readings" in span.message


def test_the_record_of_a_line_read_again_from_a_wider_cut():
    raw = dict(risk_score=0.0, needs_review=False, has_numeric=False, min_char_conf=0.9, min_margin=0.9, min_num_conf=1.0,
               min_num_margin=1.0, min_dotcomma_margin=1.0, max_blank_num_alt=0.0, max_blank_dotcomma_alt=0.0, spans=[],
               text="อัตรา (%)", read_again={"from": "อัตรา ()", "to": "อัตรา (%)", "conf": 0.8})
    span, = materialize_line_audit(raw, [[0, 0], [10, 0], [10, 4], [0, 4]], 3).spans
    assert (span.kind, span.severity, span.text, span.candidates) == ("read_again", "low", "อัตรา (%)", [["อัตรา ()", 0.8]])


def test_it_is_off_by_default():
    assert Config().second_rec_path is None
