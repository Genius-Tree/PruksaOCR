"""A lone '-' in a table cell: the recognizer answers blank (or guesses a glyph), the shape does not lie."""
import numpy as np

from aksonocr_lite.pipeline import recover_table_dashes
from aksonocr_lite.table import is_dash_ink

LINE_H = 32.0


def _crop(h=20, w=24):
    return np.full((h, w, 3), 255, np.uint8)


def _bar(img, x0, y0, x1, y1):
    img[y0:y1, x0:x1] = 0
    return img


def test_is_dash_ink_accepts_only_a_lone_horizontal_bar():
    assert is_dash_ink(_bar(_crop(), 7, 9, 17, 12), LINE_H)                        # 10 x 3 bar
    assert not is_dash_ink(_crop(), LINE_H)                                        # empty box
    assert not is_dash_ink(_bar(_crop(), 11, 4, 14, 16), LINE_H)                   # vertical stroke ('1', 'l', '|')
    assert not is_dash_ink(_bar(_crop(), 10, 8, 14, 12), LINE_H)                   # dot / bullet
    assert not is_dash_ink(_bar(_crop(), 0, 9, 24, 12), LINE_H)                    # ruling line crossing the box
    assert not is_dash_ink(_bar(_bar(_crop(), 5, 9, 15, 12), 17, 4, 20, 16), LINE_H)  # dash plus another glyph
    assert not is_dash_ink(_bar(_crop(20, 80), 10, 9, 70, 12), LINE_H)             # long rule, not a dash
    assert not is_dash_ink(_bar(_crop(40, 40), 8, 8, 32, 28), LINE_H)              # solid block ('■')

    slash = _crop()
    for i in range(12):                                                            # thin diagonal stroke ('/')
        slash[16 - i, 6 + i] = 0
    assert not is_dash_ink(slash, LINE_H)


def _page():
    img = np.full((400, 600, 3), 255, np.uint8)
    table = {"label": "table", "bbox": [50.0, 50.0, 550.0, 350.0]}
    return img, table


def _line(text, x0, y0, x1, y1, cconf=0.99):
    return {"text": text, "confidence": cconf, "char_confidence": cconf, "bbox": [float(x0), float(y0), float(x1), float(y1)],
            "poly": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


def _drop(x0, y0, x1, y1):
    return {"bbox": [float(x0), float(y0), float(x1), float(y1)], "poly": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


def test_boxed_dash_the_recognizer_left_blank_becomes_a_dash():
    img, table = _page()
    _bar(img, 304, 109, 314, 112)                      # a dash the detector boxed edge to edge
    _bar(img, 404, 104, 407, 116)                      # a boxed vertical speck: not a dash
    lines = [_line("72,000.00", 100, 95, 220, 127), _line("6,384.53", 100, 145, 220, 177), _line("8.87", 450, 95, 510, 127)]
    drops = [_drop(304, 108, 314, 113), _drop(400, 102, 411, 118)]

    out_lines, out_drops = recover_table_dashes(img, lines, drops, [table])
    dashes = [l for l in out_lines if l["text"] == "-"]
    assert len(dashes) == 1 and dashes[0]["bbox"] == [304.0, 108.0, 314.0, 113.0]
    assert dashes[0]["_raw_audit"]["reasons"] == ["dash_shape_recovered"]
    assert dashes[0]["_raw_audit"]["needs_review"] is False
    assert [d["bbox"] for d in out_drops] == [[400.0, 102.0, 411.0, 118.0]]   # still reported as unread
    assert [l["text"] for l in out_lines if l["text"] != "-"] == ["72,000.00", "6,384.53", "8.87"]


def test_dash_the_recognizer_guessed_a_glyph_for_is_read_from_its_shape():
    img, table = _page()
    _bar(img, 304, 109, 314, 112)                      # dash read as '1' at p=0.25: a made-up figure in a cell
    img[204:216, 304:316] = 0                          # blob read as '■' at p=0.36: not a dash, left as read
    lines = [
        _line("72,000.00", 100, 95, 220, 127), _line("6,384.53", 100, 145, 220, 177), _line("8.87", 450, 95, 510, 127),
        _line("1", 302, 104, 317, 119, cconf=0.25),
        _line("■", 300, 200, 320, 220, cconf=0.36),
    ]
    out_lines, out_drops = recover_table_dashes(img, lines, [], [table])
    assert [l["text"] for l in out_lines] == ["72,000.00", "6,384.53", "8.87", "-", "■"]
    assert out_lines[3]["bbox"] == [302.0, 104.0, 317.0, 119.0] and out_drops == []


def test_readings_that_stand_on_their_own_are_left_alone():
    img, table = _page()
    _bar(img, 304, 109, 314, 112)
    lines = [
        _line("72,000.00", 100, 95, 220, 127), _line("6,384.53", 100, 145, 220, 177), _line("8.87", 450, 95, 510, 127),
        _line("5", 302, 104, 317, 119, cconf=0.97),            # a confident small glyph is a reading
        _line("1", 302, 250, 317, 282, cconf=0.30),            # full line height: not a lone mark
        _line("-", 402, 104, 417, 119, cconf=0.30),            # already a dash
    ]
    out_lines, out_drops = recover_table_dashes(img, lines, [], [table])
    assert [l["text"] for l in out_lines] == [l["text"] for l in lines] and out_drops == []

    # Outside a table nothing is touched: a stray bar in running text is not a cell value
    _bar(img, 304, 379, 314, 382)
    outside = [_drop(304, 378, 314, 383)]
    out_lines, out_drops = recover_table_dashes(img, lines[:3], outside, [table])
    assert all(l["text"] != "-" for l in out_lines) and out_drops == outside
    assert recover_table_dashes(img, lines[:3], outside, []) == (lines[:3], outside)
