"""Turning a page by the direction of its text lines. Pure numpy/OpenCV: no model weights needed."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from aksonocr_lite.orient import level, rotate, rotate_quads, text_direction, upright
from aksonocr_lite.pipeline import Config, Converter


def sheet(w=900, h=1200, n=12):
    """A page of black bars standing for text lines, each with a red start and a blue end, and their boxes."""
    img, quads = np.full((h, w, 3), 235, np.uint8), []
    for k in range(n):
        x0, y0, x1, y1 = 150, 200 + 60 * k, 150 + 500 - 20 * (k % 3), 230 + 60 * k
        img[y0:y1, x0:x1] = 30
        img[y0:y1, x0:x0 + 30], img[y0:y1, x1 - 30:x1] = (0, 0, 220), (220, 0, 0)
        quads.append(np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
    return img, quads


def bars(img):
    """What a text detector would find: the box of every bar, corners from its own top left."""
    dark = (img.min(2) < 90).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    out = []
    for k in range(1, n):
        if st[k][4] < 2000:
            continue
        p = cv2.boxPoints(cv2.minAreaRect(np.argwhere(lab == k)[:, ::-1].astype(np.float32)))
        p = p[np.argsort(p[:, 0], kind="stable")]
        left, right = p[:2][np.argsort(p[:2, 1])], p[2:][np.argsort(p[2:, 1])]
        out.append(np.float32([left[0], right[0], right[1], left[1]]))
    return out


def starts_left(img):
    """Share of the found bars with their red end on the left."""
    ends = [(img[int(q[:, 1].mean()), int(q[0][0]) + 12], img[int(q[:, 1].mean()), int(q[1][0]) - 12]) for q in bars(img)]
    return np.mean([a[2] > 150 and b[0] > 150 for a, b in ends])


class Reader:
    """Reads a bar as upright when its red end is on the left, like a recognizer that tries a line both ways."""
    def recognize_detailed(self, crops, collect_audit=True):
        return [("กขค", 0.9, 0.9, None, bool(c[c.shape[0] // 2, 10, 2] < 150)) for c in crops]


def converter(**cfg):
    c = Converter.__new__(Converter)
    c.cfg, c.rec, c.det = Config(**cfg), Reader(), lambda img, unclip_ratio=None: bars(img)
    return c


@pytest.mark.parametrize("turn", [0, 3, 12, 35, 45, 60, 90, 118, 135, 155, 200, 270, 301, 315])
def test_a_page_lying_anyhow_comes_out_upright(turn):
    img, _ = sheet()
    photo = level(img, turn)                                     # the sheet as photographed
    out, quarter, rest, quads = converter()._follow_lines(photo, bars(photo))
    if turn == 3:
        assert out is photo and (quarter, rest) == (0, 0.0)      # a slight tilt is left to the row sorter
        return
    assert abs(text_direction(bars(out))) < 1.0                  # level now
    assert len(quads) == 12 and starts_left(out) == 1.0
    assert all(abs(q[0][1] - q[1][1]) < 6 for q in quads)
    page = SimpleNamespace(rotation=quarter, deskew=rest)
    assert np.array_equal(upright(photo, page), out)             # the page says how to get back to its coordinates


def test_a_level_page_is_returned_untouched():
    img, quads = sheet()
    out = converter()._follow_lines(img, quads)
    assert out[0] is img and out[3] is quads


def test_boxes_turn_with_the_picture():
    img, quads = sheet()
    for angle in (0, 90, 180, 270):
        turned = rotate(img, angle)
        for q, was in zip(rotate_quads(quads, img.shape[1], img.shape[0], angle), quads):
            x0, y0 = np.floor(q.min(0)).astype(int)
            x1, y1 = np.ceil(q.max(0)).astype(int)
            part = turned[y0:y1, x0:x1]
            assert part.shape[:2] in (((30, int(was[1][0] - was[0][0]))), ((int(was[1][0] - was[0][0]), 30)))
            assert (part.min(2) < 90).all()
            assert (q[0] <= q[2]).all()                          # starts at the new top left


def box(x, y, w, h, deg=0.0):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    q = np.float32([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return (q @ np.float32([[c, s], [-s, c]]) + [x, y]).astype(np.float32)


def test_direction_of_a_sheet():
    on_its_side = [box(100 + 50 * k, 500, 30, 600) for k in range(12)]
    assert abs(text_direction(on_its_side)) == pytest.approx(90)
    figures = [box(100 + 50 * k, 900, 30, 45) for k in range(12)]                    # its short lines lie on their side too
    assert abs(text_direction(on_its_side + figures)) == pytest.approx(90)
    assert text_direction([box(500, 60 * k, 600, 30, 20) for k in range(12)]) == pytest.approx(20)
    fan = [box(500, 60 * k, 600, 30, 14 + k) for k in range(12)]                     # perspective
    assert 14 < text_direction(fan) < 25


def test_unclear_pages_have_no_direction():
    assert text_direction([]) is None
    assert text_direction([box(500, 60 * k, 600, 30, 20) for k in range(3)]) is None          # too few
    assert text_direction([box(60 * k, 0, 30, 30) for k in range(12)]) is None                # squares say nothing
    every_way = [box(500, 60 * k, 600, 30, a) for k, a in enumerate(range(-85, 90, 15))]
    assert text_direction(every_way) is None


def test_a_page_that_is_partly_level_is_the_right_way_round():
    headings = [box(100 + 60 * k, 200, 30, 250) for k in range(12)]                  # column headings set on end
    marks = [box(100 + 60 * k, 400 + 50 * j, 42, 30) for k in range(12) for j in range(10)]
    assert text_direction(headings + marks) is None
    names = [box(100 + 60 * k, 900, 180, 28, -45) for k in range(10)]                # slanted labels under a chart
    values = [box(100 + 60 * k, 500, 44, 28) for k in range(10)]
    assert text_direction(names + values + [box(400, 60, 500, 40)]) is None
    straight = [box(300, 100 + 50 * k, 400, 30) for k in range(12)]                  # two receipts in one picture
    askew = [box(900, 100 + 50 * k, 400, 30, 25) for k in range(12)]
    assert text_direction(straight + askew) is None


def test_square_boxes_tell_a_level_page_from_a_slanted_one():
    names = [box(100 + 60 * k, 900, 180, 28, -60) for k in range(10)]                # labels under a chart
    level_figures = [box(100 + 60 * k, 500, 32, 28) for k in range(10)]
    slanted_figures = [box(100 + 60 * k, 500, 32, 28, -60) for k in range(10)]       # the whole sheet is slanted
    assert text_direction(names + level_figures) is None
    assert text_direction(names + slanted_figures) == pytest.approx(-60, abs=1)


@pytest.mark.parametrize("on_its_side", [False, True])
def test_headings_set_on_end_do_not_turn_a_table(on_its_side):
    """Square boxes cannot say whether a page lies on its side, so some are read."""
    img = np.full((1200, 1000, 3), 235, np.uint8)
    headings = [box(100 + 60 * k, 250, 30, 250) for k in range(12)]
    figures = [box(100 + 60 * k, 450 + 60 * j, 32, 28) for k in range(12) for j in range(4)]
    c = converter()
    c.rec.recognize_detailed = lambda crops, collect_audit=True: [
        ("12", 0.9, 0.9 if (p.shape[1] < p.shape[0]) == on_its_side else 0.2, None, False) for p in crops]
    assert abs(text_direction(headings + figures)) == pytest.approx(90)
    turned = c._follow_lines(img, headings + figures)[1]
    assert (turned != 0) == on_its_side


def test_the_whole_picture_is_kept():
    """A QR code below the text of a slanted slip is still there for the audit."""
    img, _ = sheet()
    img[1050:1150, 700:800] = (0, 200, 0)
    out = converter()._follow_lines(level(img, 15), bars(level(img, 15)))[0]
    green = (out[..., 1] > 150) & (out[..., 0] < 60) & (out[..., 2] < 60)
    assert green.sum() > 9000


def test_levelling_does_not_turn_white_paper_into_glare():
    """The corners that levelling adds make the sheet a smaller share of the picture."""
    from aksonocr_lite.mobile import detect_glare_occlusion
    photo = np.full((1000, 1000, 3), (60, 40, 30), np.uint8)
    photo[180:820, 180:820] = 255                                   # 41% of the photo
    lines = lambda: [{"text": "1,234.00", "bbox": [500.0, 500.0, 900.0, 540.0], "_line_id": 0}]
    turned = level(photo, 30)
    assert detect_glare_occlusion(photo, lines()) == []
    assert detect_glare_occlusion(turned, lines(), photo_area=1000 * 1000) == []


def test_a_sheet_on_its_side_is_searched_again_once_turned():
    img, _ = sheet()
    side = rotate(img, 90)
    found = converter()._follow_lines(side, bars(side)[:8])[3]      # lines on their side are often missed
    assert len(found) == 12


def test_which_way_is_up_is_read_even_when_lines_are_read_one_way_only():
    img, _ = sheet()
    c = converter(line_flip=False)
    c.rec.recognize_detailed = lambda crops, collect_audit=True: [
        ("กขค", 0.9, 0.9 if p[p.shape[0] // 2, 10, 2] > 150 else 0.3, None, False) for p in crops]
    photo = level(img, 200)
    assert starts_left(c._follow_lines(photo, bars(photo))[0]) == 1.0
