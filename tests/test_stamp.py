"""Round stamps: their words are left out, the print under them is not. Drawn pages, no weights needed."""
import cv2
import numpy as np
import pytest

from aksonocr_lite.stamp import Stamp, crosses, drop_stamp_lines, find_stamps, lift_stamps, shares_ink
from test_page_steps import converter, line, paper

RED, BLUE, BLACK = (50, 40, 200), (180, 70, 35), (40, 40, 40)         # B, G, R


def seal(img, x, y, r, colour, inner=0.66, words=True, thick=2):
    """A stamp: a ring, a second one within it, marks like letters round the rim."""
    cv2.circle(img, (x, y), r, colour, thick, cv2.LINE_AA)
    if inner:
        cv2.circle(img, (x, y), int(inner * r), colour, thick, cv2.LINE_AA)
    for a in np.arange(0, 2 * np.pi, 0.2) if words else []:
        c, s = np.cos(a), np.sin(a)
        for d in (-0.03, 0.03):
            p, q = [(int(x + k * r * np.cos(a + d)), int(y + k * r * np.sin(a + d))) for k in (0.76, 0.9)]
            cv2.line(img, p, q, colour, 2, cv2.LINE_AA)
    return img


def words(img, x0, x1, y, colour=(0, 0, 0)):
    for x in range(x0, x1, 12):
        cv2.line(img, (x, y - 10), (x, y + 10), colour, 3)
    return img


def darkness(img, box):
    x0, y0, x1, y1 = box
    return float((255 - img[y0:y1, x0:x1].min(2)).mean())


@pytest.mark.parametrize("colour", [RED, BLUE, (150, 45, 110)])
@pytest.mark.parametrize("inner", [0.66, None])
def test_a_stamp_in_coloured_ink_is_found(colour, inner):
    found = find_stamps(seal(paper(900, 900), 500, 400, 100, colour, inner))
    assert len(found) == 1 and found[0].ink is not None
    assert abs(found[0].x - 500) < 4 and abs(found[0].y - 400) < 4 and abs(found[0].r - 100) < 5


def test_circles_that_hold_text_are_not_stamps():
    venn = paper(900, 900)
    for x, y, r in ((400, 400, 180), (400, 460, 110), (520, 330, 50)):
        cv2.circle(venn, (x, y), r, RED, 2, cv2.LINE_AA)
    words(venn, 350, 450, 460)
    disc = paper(900, 900)
    cv2.circle(disc, (400, 400), 120, (80, 210, 250), -1)              # a filled circle of a diagram, with a word in it
    words(disc, 340, 460, 400)
    one = cv2.circle(paper(900, 900), (400, 400), 120, BLUE, 2, cv2.LINE_AA)
    for img in (venn, disc, words(one, 340, 460, 400, BLUE), paper(900, 900)):
        assert find_stamps(img) == [] and find_stamps(img, dark=True) == []


def test_dark_ink_needs_two_rings_and_is_asked_for():
    img = seal(paper(900, 900), 500, 400, 100, BLACK)
    assert find_stamps(img) == [] and [s.ink for s in find_stamps(img, dark=True)] == [None]
    assert find_stamps(seal(paper(900, 900), 500, 400, 100, BLACK, inner=None), dark=True) == []
    assert find_stamps(seal(paper(900, 900), 500, 400, 100, BLACK, words=False), dark=True) == []       # two bare circles
    sheet = np.full((900, 900, 3), (170, 225, 240), np.uint8)          # black on yellow paper is still black
    assert find_stamps(seal(sheet, 500, 400, 100, BLACK)) == []


def test_the_ink_goes_and_the_print_over_it_stays():
    img = words(seal(paper(900, 900), 500, 400, 100, RED), 420, 580, 400)
    out = lift_stamps(img, find_stamps(img))
    assert darkness(img, (480, 296, 520, 304)) > 20 and darkness(out, (480, 296, 520, 304)) < 6        # the ring
    assert darkness(out, (430, 390, 570, 410)) > 0.85 * darkness(words(paper(900, 900), 420, 580, 400), (430, 390, 570, 410))
    assert (out[:280] == img[:280]).all() and (out[:, :380] == img[:, :380]).all()
    assert lift_stamps(img, []) is img


def test_print_in_the_ink_of_the_stamp_is_noticed():
    plain = seal(paper(900, 900), 500, 400, 100, BLUE)
    black = words(plain.copy(), 300, 700, 400)
    blue = words(plain.copy(), 300, 700, 400, BLUE)
    l = line("บริษัท ตัวอย่าง", 295, 385, 705, 415)
    for img, same in ((plain, False), (black, False), (blue, True)):
        stamp = find_stamps(img)[0]
        assert shares_ink(img, stamp) == same
        assert img is plain or crosses(img, l, stamp) == same
    assert not crosses(blue, line("ในตรา", 440, 385, 560, 415), find_stamps(blue)[0])


def test_guesses_in_a_dark_stamp_go_and_good_readings_stay():
    stamp, log = Stamp(500, 400, 100, None), []
    guess, good = line("euoicppa", 440, 340, 560, 370, 0.54), line("นายทดสอบ สมมติ", 430, 390, 570, 420, 0.97)
    across, outside = line("ห้องสมุด ตัวอย่าง", 300, 450, 700, 480, 0.6), line("ม ๑", 100, 100, 160, 130, 0.3)
    assert drop_stamp_lines([guess, good, across, outside], [stamp], log) == [good, across, outside]
    assert [m["from"] for m in log] == ["euoicppa"]


def test_the_page_is_read_without_the_stamp():
    img = words(seal(paper(900, 900), 500, 400, 100, RED), 420, 580, 400)
    blocks, seen = [("text", 60, 40, 800, 300), ("image", 410, 310, 590, 490)], {}

    def read(**cfg):
        conv = converter(blocks, [line("อธิบดีกรมการค้าภายใน", 415, 385, 585, 415)], **cfg)
        conv.cfg.audit = True
        given, layout = conv._recognize_quads, conv.layout
        conv._recognize_quads = lambda page, quads, **kw: seen.update(read=page) or given(page, quads, **kw)
        conv.layout = lambda page: seen.update(layout=page) or layout(page)
        page = conv.page(img)
        assert conv.picture(img, page) is img                          # shown as it is
        assert seen["layout"] is seen["read"]                          # a stamp upsets the order of the blocks round it
        return page

    page = read()
    assert darkness(seen["read"], (480, 296, 520, 304)) < 6
    assert page.markdown.strip() == "อธิบดีกรมการค้าภายใน" and [a.kind for a in page.audit_issues if a.kind == "stamp"] == ["stamp"]
    page = read(skip_stamps=False)
    assert seen["read"] is img and "<figure>" in page.markdown and not any(a.kind == "stamp" for a in page.audit_issues)


def test_only_the_lines_at_the_stamp_are_found_anew():
    img = seal(paper(900, 900), 500, 400, 100, RED)
    box = lambda x0, y0, x1, y1: np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
    far, scrap, clean, moved = box(60, 60, 400, 90), box(410, 330, 480, 360), box(420, 385, 590, 415), box(61, 61, 401, 91)
    conv = converter([("text", 60, 40, 800, 700)], [line("ก", 60, 60, 400, 90)])
    conv.cfg.dewarp = "auto"
    conv._fetch_dewarper = lambda: None
    conv.det = lambda page, unclip_ratio=None: [far, scrap] if page is img else [moved, clean]
    conv.page(img)
    assert [q.tolist() for q in conv.given] == [far.tolist(), clean.tolist()]


def test_a_stamp_stays_where_print_in_its_ink_runs_through_it():
    img = words(seal(paper(900, 900), 500, 400, 100, BLUE), 300, 700, 400, BLUE)
    for conf, stays in ((0.97, True), (0.5, False)):
        conv = converter([], [line("บริษัท ตัวอย่าง จำกัด", 295 - 320, 385 - 220, 705 - 320, 415 - 220, conf)])
        assert (conv._without_stamps(img)[0] is img) == stays
