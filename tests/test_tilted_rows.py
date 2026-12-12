"""Rows on a tilted page (`set_row_boxes`): a phone photo held a few degrees off must not pair a receipt's price
with the item of the next row.

Pure-python: no model weights needed.
"""
import math

import pytest

from aksonocr_lite.pipeline import block_text, set_row_boxes, sort_block_lines, text_tilt


def _rot(pt, th):
    c, s = math.cos(th), math.sin(th)
    return [pt[0] * c - pt[1] * s, pt[0] * s + pt[1] * c]


def line(x0, y0, x1, y1, text, th=0.0):
    poly = [_rot(p, th) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return dict(text=text, poly=poly, bbox=[min(xs), min(ys), max(xs), max(ys)], char_confidence=0.9)


def receipt(deg, rows=8, h=30, pitch=42):
    """Two header lines, `rows` rows of quantity / item / price, one total line, all turned by `deg` degrees."""
    th = math.radians(deg)
    out = [line(60, 20, 650, 50, "SHOP NAME ACROSS THE RECEIPT", th), line(60, 60, 650, 90, "ADDRESS ACROSS THE RECEIPT", th)]
    for k in range(rows):
        y = 140 + k * pitch
        out += [line(60, y, 80, y + h, f"q{k}", th), line(110, y, 360, y + h, f"item{k}", th),
                line(560, y, 650, y + h, f"p{k}", th)]
    out.append(line(60, 140 + rows * pitch + 20, 650, 140 + rows * pitch + 50, "TOTAL ACROSS THE RECEIPT", th))
    return out


def rows_text(lines):
    idx = sort_block_lines(list(range(len(lines))), lines, split_columns=True)
    return block_text(idx, lines).split("\n")


@pytest.mark.parametrize("deg", [-12, -7, -3, -2, -1, 0, 0.3, 1, 2, 3, 5, 8, 12, 20])
def test_rows_come_out_whole_at_any_tilt(deg):
    lines = receipt(deg)
    theta = set_row_boxes(lines)
    assert math.degrees(theta) == pytest.approx(deg if abs(deg) >= 1.5 else 0.0, abs=0.01)
    assert rows_text(lines)[2:10] == [f"q{k} item{k} p{k}" for k in range(8)]


def test_without_row_boxes_a_tilted_receipt_pairs_the_price_with_the_next_item():
    """What `set_row_boxes` is for: on axis-aligned boxes alone, 5 degrees shift every price down one row."""
    out = rows_text(receipt(5))
    assert "q1 item1 p0" in out and "q0 item0 p0" not in out


def test_level_pages_keep_their_plain_boxes():
    lines = receipt(1.0)                       # below 1.5 degrees plain boxes still line up
    assert set_row_boxes(lines) == 0.0 and not any("_rbox" in l for l in lines)
    tilted = receipt(4)
    set_row_boxes(tilted)
    assert all("_rbox" in l for l in tilted)
    for l, flat in zip(tilted, receipt(0)):    # a second pass over the same lines, now level, clears them again
        l["poly"], l["bbox"] = flat["poly"], flat["bbox"]
    assert set_row_boxes(tilted) == 0.0 and not any("_rbox" in l for l in tilted)


def test_tilt_needs_long_lines_and_stays_out_of_steep_angles():
    short = [line(60, 100 + 40 * k, 150, 130 + 40 * k, "ab", math.radians(6)) for k in range(10)]
    assert text_tilt(short) == 0.0             # 3:1 boxes: their direction is too uncertain to act on
    assert text_tilt(receipt(6)[:2]) == 0.0    # two long lines are not enough
    assert text_tilt(receipt(40)) == 0.0       # beyond 30 degrees a quad's top edge is no longer certain
    no_poly = [dict(text="x", bbox=[0, 40 * k, 500, 40 * k + 30]) for k in range(5)]
    assert text_tilt(no_poly) == 0.0
