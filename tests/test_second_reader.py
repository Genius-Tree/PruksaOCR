"""The optional second recognizer (`Config.second_rec_path`): who is asked, whose reading is kept, what is recorded.

Pure-python: no model weights needed.
"""
from types import SimpleNamespace

import numpy as np

from aksonocr_lite.audit import materialize_line_audit
from aksonocr_lite.lm import load_lm
from aksonocr_lite.pipeline import Config
from aksonocr_lite.rec import Recognizer, _numbers


class Fake(Recognizer):
    """Answers from a list of (text, char_confidence, flipped) and remembers the crops it was given."""

    def __init__(self, answers, second=None, gate=0.98, margin=0.0, least=0.8, lm=None):
        self.answers, self.seen = answers, []
        self.second, self.second_gate, self.second_margin, self.second_min = second, gate, margin, least
        self.second_lm, self.rescorer = 0.1, lm and SimpleNamespace(lm=lm)

    def _read(self, crops, collect_audit):
        self.seen += list(crops)
        return [(t, c, c, dict(tag=t) if collect_audit else None, f) for t, c, f in self.answers[: len(crops)]]


def crops(n):
    return [np.full((4, 8, 3), k, np.uint8) for k in range(n)]


def test_only_unsure_lines_are_read_again():
    second = Fake([("ข", 0.95, False)])
    first = Fake([("ก", 0.99, False), ("ค", 0.60, False), ("", 0.0, False)], second)
    out = first.recognize_detailed(crops(3))
    assert [r[0] for r in out] == ["ก", "ข", ""]
    assert len(second.seen) == 1 and second.seen[0][0, 0, 0] == 1


def test_a_line_with_a_digit_is_always_read_again():
    out = Fake([("๕,๐๐๐", 0.990, False), ("5.00", 0.999, False)], Fake([("๙,๐๐๐", 0.995, False), ("5.00", 1.0, False)])).recognize_detailed(crops(2))
    assert [r[0] for r in out] == ["๙,๐๐๐", "5.00"]


def test_the_surer_reading_wins_and_the_first_one_is_recorded():
    out = Fake([("ค่", 0.60, False)], Fake([("ค้", 0.90, False)])).recognize_detailed(crops(1))
    assert out[0][:3] == ("ค้", 0.90, 0.90)
    assert out[0][3]["second_reader"] == {"from": "ค่", "to": "ค้", "conf": 0.6}


def test_a_less_sure_equal_or_empty_second_reading_changes_nothing():
    for answer, margin in ((("ข", 0.50, False), 0.0), (("ก", 0.95, False), 0.0), (("", 0.0, False), 0.0), (("ข", 0.85, False), 0.3)):
        out = Fake([("ก", 0.60, False)], Fake([answer]), margin=margin).recognize_detailed(crops(1))
        assert out[0][0] == "ก" and "second_reader" not in out[0][3]


def test_where_both_guess_the_first_reading_stays():
    assert Fake([("ก", 0.40, False)], Fake([("ข", 0.79, False)])).recognize_detailed(crops(1))[0][0] == "ก"
    assert Fake([("ก", 0.40, False)], Fake([("ข", 0.80, False)])).recognize_detailed(crops(1))[0][0] == "ข"


def test_the_language_model_has_a_say_in_words_and_none_in_digits():
    lm = load_lm()
    ask = lambda a, b: Fake([a], Fake([b]), lm=lm).recognize_detailed(crops(1))[0][0]
    assert ask(("ห้างหุ้นส่วนจำกัด", 0.90, False), ("ห้างหุ้นส่วนจากัด", 0.92, False)) == "ห้างหุ้นส่วนจำกัด"
    assert ask(("ห้างหุ้นส่วนจากัด", 0.92, False), ("ห้างหุ้นส่วนจำกัด", 0.90, False)) == "ห้างหุ้นส่วนจำกัด"
    assert ask(("พ.ศ. ๒๕๔๙", 0.90, False), ("พ.ศ. ๙๕๔๙", 0.92, False)) == "พ.ศ. ๙๕๔๙"
    # the points, commas and signs of a number are part of it
    assert ask(("รวมเงิน 1,250.50 บาท", 0.97, False), ("รวมเงิน 1,25050 บาท", 0.955, False)) == "รวมเงิน 1,250.50 บาท"
    for a, b in (("-250.00", "250.00"), ("- 250.00", "250.00"), ("250.00-", "250.00"), ("+250.00", "250.00"), ("ลด .50 บาท", "ลด 50 บาท"), ("ส่วนลด -฿250.00", "ส่วนลด ฿250.00")):
        assert ask((a, 0.95, False), (b, 0.93, False)) == a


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
    first = Fake([("ภาษี 0105536", 0.99, False)], Fake([("ภาษี 010556", 0.95, False)])).recognize_detailed(crops(1))[0]
    assert first[0] == "ภาษี 0105536" and first[3]["needs_review"] and "second_reader" not in first[3]
    assert first[3]["second_reader_differs"] == {"text": "ภาษี 010556", "conf": 0.95}
    guess = Fake([("ภาษี 0105536", 0.99, False)], Fake([("ภาษี 010556", 0.70, False)])).recognize_detailed(crops(1))[0]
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


def test_it_is_off_by_default():
    assert Config().second_rec_path is None
