"""The shape of the last glyph of a price, measured against the 0s before it: a V, a 0 that lost its top, an N, an H.

Pure-python: the glyphs are drawn here, the recognizer's posteriors are made up. No model weights needed.
"""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from aksonocr_lite.audit import CTCAnalyzer
from aksonocr_lite.rec import Recognizer, _ink, _last_glyph, _prep

CHARS = [""] + list("0123456789.,-VUNHบ ก")
CELL, TOP, BOT = 30, 9, 39          # px per character at the recognizer's 48 px; the digits stand from TOP to BOT


def glyph(img, c, x):
    """Draws one character of a narrow till type, centred on column `x`."""
    l, r, pen = x - 7, x + 7, dict(color=0, thickness=3, lineType=cv2.LINE_AA)
    mid = (TOP + BOT) // 2
    if c in "0O":
        cv2.ellipse(img, (x, mid), (7, 15), 0, 0, 360, **pen)
    elif c == "worn":                                   # a 0 whose top third did not print
        cv2.ellipse(img, (x, mid), (7, 15), 0, 0, 360, **pen)
        img[:TOP + 10, l - 3:r + 4] = 255
    elif c == "open":                                   # a 0 with only its top arc gone: as tall as before
        cv2.ellipse(img, (x, mid), (7, 15), 0, -20, 200, **pen)
    elif c == "U":
        cv2.line(img, (l, TOP), (l, BOT - 8), **pen), cv2.line(img, (r, TOP), (r, BOT - 8), **pen)
        cv2.ellipse(img, (x, BOT - 8), (7, 8), 0, 0, 180, **pen)
    elif c == "V":                                      # the till's V: nearly upright strokes that meet at the foot
        cv2.line(img, (l, TOP), (x - 1, BOT), **pen), cv2.line(img, (r, TOP), (x + 1, BOT), **pen)
    elif c == "บ":
        cv2.line(img, (l, TOP + 4), (l, BOT), **pen), cv2.line(img, (r, TOP), (r, BOT), **pen), cv2.line(img, (l, BOT), (r, BOT), **pen)
        cv2.circle(img, (l + 2, TOP + 3), 3, **pen)
    elif c == "4":                                      # of seven segments: open at the top, its foot under the right stroke
        cv2.line(img, (l, TOP), (l, mid), **pen), cv2.line(img, (r, TOP), (r, BOT), **pen), cv2.line(img, (l, mid), (r, mid), **pen)
    elif c in "NH":
        cv2.line(img, (l, TOP), (l, BOT), **pen), cv2.line(img, (r, TOP), (r, BOT), **pen)
        cv2.line(img, (l, TOP if c == "N" else mid), (r, BOT if c == "N" else mid), **pen)
    elif c == ".":
        cv2.circle(img, (x, BOT - 1), 2, 0, -1, cv2.LINE_AA)
    else:
        cv2.putText(img, c, (l - 4, BOT), cv2.FONT_HERSHEY_SIMPLEX, 1.35, 0, 3, cv2.LINE_AA)


def crop(*glyphs, blur=0.8):
    """A line crop (BGR, 48 px high) with these characters, each centred where `line` puts its frames."""
    n = len(glyphs)
    img = np.full((48, CELL * n + 8, 3), 255, np.uint8)
    for i, c in enumerate(glyphs):
        glyph(img, c, int(round((3 * i + 2) / (3 * n + 1) * img.shape[1])))
    return cv2.GaussianBlur(img, (0, 0), blur)


def line(text, last=None):
    """(T, classes) posteriors that decode to `text`: a blank and two frames a character. `last`: what the model sees
    under the last character."""
    rows = []

    def frame(seen):
        row = np.full(len(CHARS), 1e-7, np.float32)
        for c, v in seen.items():
            row[CHARS.index(c)] = v
        row[0] += max(0.0, 1.0 - row.sum())
        rows.append(row)

    for i, c in enumerate(text):
        seen = last if i == len(text) - 1 and last else {c: 0.999}
        frame({}), frame(seen), frame(seen)
    frame({})
    return np.stack(rows)


def read(*lines, analyzer=None):
    """What the recognizer makes of a page: lines are (crop, posteriors). -> [(text, product_conf, char_conf, raw_audit)]"""
    rec = Recognizer.__new__(Recognizer)
    left = [p for _, p in lines]
    rec.chars, rec.input = CHARS, "x"
    rec.sess = SimpleNamespace(run=lambda *_: [left.pop(0)[None]])
    rec.gpu, rec.bucket, rec.budget = False, 1, 1        # one line a batch, in the order given (widths differ)
    rec.rescorer, rec.analyzer = None, analyzer
    return rec._run([c for c, _ in lines], want_audit=analyzer is not None)


def shape(*glyphs, text, **how):
    c = crop(*glyphs, **how)
    return _last_glyph(_prep(c), line(text).argmax(-1), CHARS)


CLEAR = {"0": 0.80, "U": 0.12, "V": 0.03}
TRACE = {"0": 0.95, "U": 0.02, "V": 0.001}
NONE = {"0": 0.999}
PRICE = ("2", "7", ".", "0", "0")
BLANK = np.full((48, 190, 3), 255, np.uint8)             # nothing to measure: the recognizer alone decides


# ---------------------------------------------------------------- the measurement itself
@pytest.mark.parametrize("last, want", [("V", "V"), ("0", "0"), ("worn", "0"), ("open", "0"), ("U", "0"), ("บ", "0")])
def test_the_last_glyph_is_told_from_the_zeros_before_it(last, want):
    for blur in (0.6, 1.2, 1.8):
        assert shape(*PRICE, last, text="27.000", blur=blur) == want


def test_the_open_4_of_a_meter_is_no_v():
    """"253.004" on the display of a pump: open at the top and on one stroke, like a V, but on the right one."""
    for blur in (0.6, 1.2, 1.8):
        assert shape("5", "3", ".", "0", "0", "4", text="53.004", blur=blur) != "V"
    for page in ([], [(BLANK, line("19.00V")), (BLANK, line("5.00V"))]):
        assert read((crop("5", "3", ".", "0", "0", "4"), line("53.004", {"4": 0.95, "V": 0.01})), *page)[0][0] == "53.004"


def test_a_v_read_as_a_4_needs_a_clear_v_to_go_unmarked():
    for seen, sure in (({"4": 0.90, "V": 0.002, "U": 0.01}, False), ({"4": 0.60, "V": 0.20, "U": 0.10}, True)):
        text, _, _, raw = read((crop(*PRICE, "V"), line("27.004", seen)), analyzer=CTCAnalyzer(CHARS))[0]
        assert text == "27.00V" and raw["tax_letter"]["sure"] == sure and raw["needs_review"] != sure


def test_one_zero_before_it_is_enough_and_it_may_stand_further_left():
    assert shape("3", "3", ".", "5", "0", "V", text="33.500") == "V"
    assert shape("2", "0", ".", "7", "5", "V", text="20.750") == "V"
    assert shape("2", "0", ".", "7", "5", "0", text="20.750") == "0"


def test_without_a_zero_only_a_lost_top_is_seen():
    assert shape("2", "7", ".", "2", "5", "V", text="27.250") == ""
    assert shape("2", "7", ".", "2", "5", "worn", text="27.250") == "0"


def test_a_faint_or_empty_crop_is_not_measured():
    assert _ink(_prep(BLANK)) is None and _last_glyph(_prep(BLANK), line("27.000").argmax(-1), CHARS) == ""
    faint = 255 - (255 - crop(*PRICE, "V")) // 40      # 6 grey levels of 255
    assert _last_glyph(_prep(faint), line("27.000").argmax(-1), CHARS) == ""


@pytest.mark.parametrize("last, want", [("N", "N"), ("H", "")])
def test_the_diagonal_of_an_n_is_told_from_the_bar_of_an_h(last, want):
    for blur in (0.6, 1.2):
        assert shape("4", "2", ".", "5", "0", last, text="42.50H", blur=blur) == want
        assert shape("3", "7", ".", "2", "5", last, text="37.25H", blur=blur) == want     # needs no 0


# ---------------------------------------------------------------- what the recognizer does with it
@pytest.mark.parametrize("seen", [CLEAR, TRACE])
def test_a_v_in_the_picture_and_a_trace_of_it_are_enough_on_a_page_with_one_price(seen):
    text, _, _, raw = read((crop(*PRICE, "V"), line("27.000", seen)), analyzer=CTCAnalyzer(CHARS))[0]
    assert text == "27.00V" and not raw["needs_review"] and raw["tax_letter"] == {"from": "27.000", "to": "27.00V", "conf": raw["tax_letter"]["conf"], "sure": True}


def test_without_the_picture_the_same_line_is_left_or_marked():
    """... as before: nothing to measure in a blank crop."""
    assert read((BLANK, line("27.000", TRACE)))[0][0] == "27.000"
    text, _, _, raw = read((BLANK, line("27.000", CLEAR)), analyzer=CTCAnalyzer(CHARS))[0]
    assert text == "27.00V" and raw["needs_review"]


@pytest.mark.parametrize("last", ["0", "worn", "open", "U"])
@pytest.mark.parametrize("seen", [CLEAR, TRACE])
def test_a_zero_in_the_picture_stays_a_zero_on_a_page_full_of_tax_letters(last, seen):
    """A 0 that lost its top makes the recognizer see a U and a little V. The picture still shows the bottom of a 0."""
    taxed = (BLANK, line("19.00V")), (BLANK, line("5.00V")), (BLANK, line("42.50N"))
    for page in ([(crop(*PRICE, last), line("27.000", seen)), *taxed], [*taxed, (crop(*PRICE, last), line("27.000", seen))]):
        out = read(*page, analyzer=CTCAnalyzer(CHARS))
        text, _, _, raw = out[0] if page[0][0] is not BLANK else out[-1]
        assert text == "27.000" and "tax_letter" not in raw
        assert raw["needs_review"] or seen is TRACE      # two witnesses disagree about a clear one: have it checked


def test_a_v_in_the_picture_alone_is_not_enough_and_with_a_faint_trace_it_keeps_the_mark():
    """One witness is no reason to change a number, on any page. Two, of which one is faint: changed, and checked."""
    unseen = crop(*PRICE, "V"), line("27.000", NONE)
    assert read(unseen)[0][0] == "27.000"
    assert read(unseen, (BLANK, line("19.00V")), (BLANK, line("5.00V")))[0][0] == "27.000"
    faint = {"0": 0.99, "U": 0.0025, "V": 0.0003}       # under the 0.005 of a trace
    text, _, _, raw = read((crop(*PRICE, "V"), line("27.000", faint)), analyzer=CTCAnalyzer(CHARS))[0]
    assert text == "27.00V" and raw["needs_review"] and not raw["tax_letter"]["sure"]
    assert read((crop(*PRICE, "worn"), line("27.000", faint)))[0][0] == "27.000"
    assert read((BLANK, line("27.000", faint)), (BLANK, line("19.00V")), (BLANK, line("5.00V")))[0][0] == "27.000"


def test_a_price_with_no_zero_to_measure_by_keeps_its_mark():
    """"37.25V" has no 0 in front of the letter, so the picture cannot confirm it, whatever else is on the page."""
    price = crop("3", "7", ".", "2", "5", "V"), line("37.250", CLEAR)
    for page in ([price], [(crop(*PRICE, "V"), line("27.000", CLEAR))] * 3 + [price]):
        text, _, _, raw = read(*page, analyzer=CTCAnalyzer(CHARS))[-1]
        assert text == "37.25V" and raw["needs_review"] and not raw["tax_letter"]["sure"]


def test_every_line_is_judged_by_itself():
    """The same line comes out the same alone and on a page full of tax letters, in any order."""
    taxed = [(BLANK, line("19.00V")), (BLANK, line("5.00V")), (crop(*PRICE, "V"), line("27.000", CLEAR))]
    for last in ("V", "0", "worn", "U"):
        for seen in (CLEAR, TRACE, NONE):
            mine = crop(*PRICE, last), line("27.000", seen)
            assert read(mine)[0][0] == read(mine, *taxed)[0][0] == read(*taxed, mine)[-1][0]


def test_a_v_read_as_u_needs_a_clear_v_to_go_unmarked():
    """Under a U, "V or U" is there anyway: a trace of V is not yet the recognizer's own word."""
    text, _, _, raw = read((crop(*PRICE, "V"), line("27.00U", {"U": 0.97, "V": 0.002})), analyzer=CTCAnalyzer(CHARS))[0]
    assert text == "27.00V" and raw["needs_review"] and not raw["tax_letter"]["sure"]
    text, _, _, raw = read((crop(*PRICE, "V"), line("27.00U", {"U": 0.90, "V": 0.05})), analyzer=CTCAnalyzer(CHARS))[0]
    assert text == "27.00V" and not raw["needs_review"] and raw["tax_letter"]["sure"]
    assert read((crop(*PRICE, "U"), line("27.00U", {"U": 0.97, "V": 0.002})))[0][0] == "27.00U"


def test_a_v_read_as_baht_is_put_right_and_a_price_in_baht_stays():
    seen = {"บ": 0.60, "V": 0.20, "U": 0.10}
    text, _, _, raw = read((crop(*PRICE, "V"), line("27.00บ", seen)), analyzer=CTCAnalyzer(CHARS))[0]
    assert text == "27.00V" and raw["needs_review"] and not raw["tax_letter"]["sure"]      # baht is common: have it checked
    assert read((crop(*PRICE, "V"), line("27.00บ", {"บ": 0.999})))[0][0] == "27.00บ"      # no trace of a V
    for page in ([(crop(*PRICE, "บ"), line("27.00บ", seen))], [(crop(*PRICE, "บ"), line("27.00บ", seen)), (BLANK, line("19.00V")), (BLANK, line("5.00V"))]):
        assert read(*page)[0][0] == "27.00บ"
    assert read((BLANK, line("27.00บ", seen)), (BLANK, line("19.00V")), (BLANK, line("5.00V")))[0][0] == "27.00บ"


def test_an_n_read_as_h_is_put_right_and_an_h_stays():
    price = ("4", "2", ".", "5", "0")
    text, _, _, raw = read((crop(*price, "N"), line("42.50H", {"H": 0.80, "N": 0.15})), analyzer=CTCAnalyzer(CHARS))[0]
    assert text == "42.50N" and not raw["needs_review"] and raw["tax_letter"]["from"] == "42.50H"
    text, _, _, raw = read((crop(*price, "N"), line("42.50H", {"H": 0.97, "N": 0.02})), analyzer=CTCAnalyzer(CHARS))[0]
    assert text == "42.50N" and raw["needs_review"] and not raw["tax_letter"]["sure"]      # a trace of N only
    assert read((crop(*price, "N"), line("42.50H", {"H": 0.999})))[0][0] == "42.50H"      # the recognizer saw no N at all
    assert read((crop(*price, "H"), line("42.50H", {"H": 0.80, "N": 0.15})))[0][0] == "42.50H"
    assert read((BLANK, line("42.50H", {"H": 0.80, "N": 0.15})), (BLANK, line("19.00V")), (BLANK, line("5.00V")))[0][0] == "42.50H"


@pytest.mark.parametrize("text", ["1000", "27,000", "2.7.000", "27.0000", "27.005"])
def test_only_the_end_of_a_price_is_looked_at(text):
    glyphs = [c if c != "," else "." for c in text[:-1]] + ["V"]
    assert read((crop(*glyphs), line(text, {text[-1]: 0.70, "V": 0.20})))[0][0] == text
