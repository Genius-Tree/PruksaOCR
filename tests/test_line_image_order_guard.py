"""Line-image re-read (`Config.line_image`) and the layout reading-order guard (`Config.order_guard`).

Pure-python: no model weights needed.
"""
import numpy as np

from aksonocr_lite.pipeline import (
    LINE_IMAGE_MIN_CONF,
    Config,
    Converter,
    is_line_image,
    layout_order_inverted,
)


def line(x0, y0, x1, y1, text="ข้อความ", cconf=0.9):
    return dict(text=text, confidence=cconf, char_confidence=cconf, bbox=[x0, y0, x1, y1],
                poly=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def block(x0, y0, x1, y1, order, label="text", lines=(0,), html=None):
    return dict(label=label, score=0.9, bbox=[x0, y0, x1, y1], order=order, _lines=list(lines), html=html)


# ---------------------------------------------------------------- is_line_image
def test_line_image_strip_with_one_spanning_line_or_none():
    assert is_line_image(600, 120, [line(0, 16, 600, 99)], [])
    assert is_line_image(600, 120, [], [])
    assert is_line_image(600, 120, [], [dict(bbox=[4, 10, 590, 100])])   # detector box whose reading came back empty


def test_line_image_rejects_pages_squares_and_structured_strips():
    assert not is_line_image(1273, 1800, [line(100, 100, 1100, 140)], [])   # a page with a single line on it
    assert not is_line_image(140, 120, [line(5, 10, 135, 110)], [])         # squarish: an icon, a stamp, one glyph
    assert not is_line_image(600, 120, [line(0, 10, 280, 100), line(300, 10, 600, 100)], [])   # two detections
    assert not is_line_image(600, 120, [line(20, 30, 200, 90)], [])         # short text inside a wider picture
    assert not is_line_image(600, 120, [line(0, 16, 600, 99)], [dict(bbox=[0, 100, 50, 118])])


# ---------------------------------------------------------------- Converter._read_line_image
def _converter_with_whole_image_reading(cand):
    """A Converter that never loaded a model: `_read_line_image` only needs `_recognize_quads`."""
    conv = Converter.__new__(Converter)
    conv.cfg = Config()
    seen = {}

    def fake_recognize(img, quads, keep_crops=False, empty_drops=None):
        seen["quad"] = quads[0]
        return [cand] if cand is not None else []

    conv._recognize_quads = fake_recognize
    return conv, seen


IMG = np.full((120, 600, 3), 255, np.uint8)


def test_line_image_reads_the_whole_picture_as_one_quad():
    conv, seen = _converter_with_whole_image_reading(line(0, 0, 600, 120, "3-91675", 0.99))
    conv._read_line_image(IMG, [line(0, 16, 600, 99, "   ", 0.41)], [])
    assert seen["quad"].tolist() == [[0, 0], [600, 0], [600, 120], [0, 120]]


def test_line_image_replaces_a_blank_reading_when_the_whole_picture_reads_well():
    cand = line(0, 0, 600, 120, "3-91675", 0.99)
    conv, _ = _converter_with_whole_image_reading(cand)
    lines, drops = conv._read_line_image(IMG, [line(0, 16, 600, 99, "   ", 0.41)], [dict(bbox=[0, 0, 5, 5])])
    assert lines == [cand] and drops == []
    # nothing detected at all: same rule
    lines, _ = conv._read_line_image(IMG, [], [])
    assert lines == [cand]


def test_line_image_keeps_nothing_rather_than_a_weak_reading_of_a_blank_strip():
    weak = line(0, 0, 600, 120, "ไl1", LINE_IMAGE_MIN_CONF - 0.05)
    conv, _ = _converter_with_whole_image_reading(weak)
    blank = [line(0, 16, 600, 99, "", 0.0)]
    assert conv._read_line_image(IMG, blank, []) == (blank, [])
    assert conv._read_line_image(IMG, [], []) == ([], [])


def test_line_image_keeps_the_more_confident_of_two_readings():
    det = [line(0, 16, 600, 99, "ระเบียบนีเรียกว่า", 0.942)]
    better = line(0, 0, 600, 120, "ระเบียบนี้เรียกว่า", 0.999)
    conv, _ = _converter_with_whole_image_reading(better)
    assert conv._read_line_image(IMG, det, [])[0] == [better]

    worse = line(0, 0, 600, 120, "63.000.00", 0.974)
    conv, _ = _converter_with_whole_image_reading(worse)
    sure = [line(0, 0, 600, 120, "63,000.00", 0.999)]
    assert conv._read_line_image(IMG, sure, [])[0] == sure


def test_line_image_ignores_an_empty_whole_picture_reading():
    det = [line(0, 16, 600, 99, "NAME", 0.6)]
    for cand in (None, line(0, 0, 600, 120, "  ", 0.99)):
        conv, _ = _converter_with_whole_image_reading(cand)
        assert conv._read_line_image(IMG, det, []) == (det, [])


# ---------------------------------------------------------------- layout_order_inverted
def test_order_guard_flags_a_single_column_read_bottom_up():
    # a letter: letterhead, three paragraphs, signature; predicted order runs from the signature up
    ys = [(100, 300), (400, 480), (500, 760), (780, 910), (1230, 1340)]
    blocks = [block(90, y0, 750, y1, order=len(ys) - k) for k, (y0, y1) in enumerate(ys)]
    assert layout_order_inverted(blocks)


def test_order_guard_accepts_top_down_single_and_multi_column_orders():
    ys = [(100, 300), (400, 480), (500, 760), (780, 910)]
    assert not layout_order_inverted([block(90, y0, 750, y1, order=k) for k, (y0, y1) in enumerate(ys)])
    # title across the top, then two columns read column by column (left column fully before the right one)
    two_col = [block(100, 50, 1100, 110, 0)]
    two_col += [block(100, 150 + 250 * k, 560, 380 + 250 * k, 1 + k) for k in range(4)]
    two_col += [block(640, 150 + 250 * k, 1100, 380 + 250 * k, 5 + k) for k in range(4)]
    assert not layout_order_inverted(two_col)


def test_order_guard_tolerates_one_misplaced_block():
    ys = [(100, 300), (400, 480), (500, 760), (780, 910), (1000, 1100)]
    blocks = [block(90, y0, 750, y1, order=k) for k, (y0, y1) in enumerate(ys)]
    blocks[-1]["order"] = -1   # a footer the model reads first: 4 of 10 stacked pairs inverted, under half
    assert not layout_order_inverted(blocks)


def test_order_guard_fires_on_a_heading_read_after_the_columns_under_it():
    # the benchmark case: a title across the top, read after the two columns it heads (and a note between them)
    page = [block(498, 227, 570, 277, order=0), block(275, 295, 542, 912, order=1), block(550, 300, 812, 917, order=2),
            block(262, 117, 816, 191, order=3), block(794, 1015, 928, 1033, order=4, label="footer")]
    assert layout_order_inverted(page)


def test_order_guard_ignores_blocks_without_text_and_unordered_blocks():
    # two empty figures read "bottom first" say nothing about the text order
    blocks = [block(90, 100, 750, 300, 0), block(90, 400, 750, 600, 1),
              block(90, 900, 750, 1000, -2, label="image", lines=()), block(90, 700, 750, 800, -1, label="image", lines=())]
    assert not layout_order_inverted(blocks)
    # order=None (not yet placed) sorts last and never raises
    blocks = [block(90, 100, 750, 300, None), block(90, 400, 750, 600, 0)]
    assert not layout_order_inverted(blocks)


def test_order_guard_counts_a_table_block_by_its_html():
    blocks = [block(90, 700, 750, 900, 0, label="table", lines=(), html="<table></table>"),
              block(90, 400, 750, 600, 1), block(90, 100, 750, 300, 2)]
    assert layout_order_inverted(blocks)
