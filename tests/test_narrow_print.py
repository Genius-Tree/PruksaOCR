"""Lines of condensed type are read from a wider picture (rec._widened). Pure-python: no model weights needed."""

import numpy as np
import pytest

from aksonocr_lite.rec import H, NARROW, WIDE_ENOUGH, Recognizer, _widened


def line(width, height=H):
    return np.full((height, width, 3), 200, np.uint8)


def test_only_narrow_characters_are_widened():
    text = "ราคา 5,327.00"                       # 13 characters
    roomy, narrow = line(13 * 16), line(13 * 10)
    assert _widened(roomy, text) is roomy
    assert _widened(narrow, text).shape == (H, 13 * WIDE_ENOUGH, 3)
    assert _widened(narrow, "") is narrow


def test_the_height_of_the_picture_does_not_matter():
    assert _widened(line(13 * 20, 2 * H), "ราคา 5,327.00").shape == (2 * H, 13 * 2 * WIDE_ENOUGH, 3)


def test_marks_above_and_below_take_no_width():
    crop = line(int(5 * NARROW) + 1)
    assert _widened(crop, "กี่ขี่คี่งี่จี่") is crop      # five letters under ten marks
    assert _widened(crop, "กขคงจฉ") is not crop


def test_a_line_is_not_stretched_without_limit():
    assert _widened(line(100), "0" * 40).shape[1] == 200


class Seen(Recognizer):
    """Reads any picture as its answer for that width, and keeps the widths it was given."""

    def __init__(self, answers, second=None):
        self.answers, self.widths, self.flip, self.analyzer, self.rescorer = answers, [], False, None, None
        self.second, self.second_gate, self.second_min, self.second_margin, self.second_lm = second, 1.01, 0.6, 0.0, 0.1

    def _run(self, crops, want_audit=False, pairs=0, evidence=None):
        self.widths += [c.shape[1] for c in crops]
        return [(*self.answers[c.shape[1]], None) for c in crops]


def test_a_narrow_line_is_read_again_and_the_second_recognizer_gets_the_wide_picture():
    first = Seen({60: ("5,27.0", 0.9, 0.97), 90: ("5,327.00", 0.8, 0.93), 160: ("ราคารวม", 0.9, 0.9)})
    first.second = second = Seen({120: ("5,327.00", 0.9, 0.99), 160: ("ราคารวม", 0.9, 0.9)})
    out = first.recognize_detailed([line(60), line(160)], collect_audit=False)
    assert first.widths == [60, 160, 90] and second.widths == [120, 160]
    assert [r[0] for r in out] == ["5,327.00", "ราคารวม"]


@pytest.mark.parametrize("again", [("", 0.0, 0.0), ("5,27.00", 0.8, 0.9)])
def test_the_wide_picture_counts_unless_nothing_is_read_from_it(again):
    out = Seen({60: ("5,27.0", 0.9, 0.97), 90: again}).recognize_detailed([line(60)], collect_audit=False)
    assert out[0][0] == (again[0] or "5,27.0")


@pytest.mark.parametrize("sure,wide_reading,kept", [
    (0.9, "วันที่ ------", False), (0.98, "วันที่ ------", True),       # the dots became dashes
    (0.9, "ราคา ........ 5,327.00", True),                          # they are all there: the wide picture shows the rest better
])
def test_where_the_dots_of_a_blank_are_lost_the_surer_reading_counts(sure, wide_reading, kept):
    text = "ราคา " + "." * 30 + "5,27.0" if "ราคา" in wide_reading else "วันที่ " + "." * 30
    wide = _widened(line(400), text).shape[1]
    out = Seen({400: (text, 0.9, 0.97), wide: (wide_reading, 0.9, sure)}).recognize_detailed([line(400)], collect_audit=False)
    assert wide > 400 and out[0][0] == (wide_reading if kept else text)
