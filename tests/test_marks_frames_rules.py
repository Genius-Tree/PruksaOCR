"""Mark strips given back to their line, reading inside drawn frames, rows cut at drawn lines, sums tied to their item.

Pure-python: no model weights needed. Letters are drawn as open boxes and marks as short ticks, which is all the
rules look at.
"""
import cv2
import numpy as np
import pytest

from aksonocr_lite.det import _wide_blur, absorb_mark_strips
from aksonocr_lite.frames import find_frames, order_in_frames
from aksonocr_lite.pipeline import attach_row_amounts, mend_thai_page_scraps
from aksonocr_lite.table import fit_rows_to_rules, horizontal_rules


def quad(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def letters(img, x0, x1, y0, y1, step, color=0, thick=3):
    for x in range(x0, x1 - step + 1, step):
        cv2.rectangle(img, (x, y0), (x + int(step * 0.65), y1), (color,) * 3, thick)


def page(h=260, w=700, paper=255):
    return np.full((h, w, 3), paper, np.uint8)


# ---------------------------------------------------------------- absorb_mark_strips
def marks_page(ink=0, paper=255):
    """A line of letters 40 px tall at y 120..160 with a mark (as high as ้ or ี) over every third letter at y 94..114.
    The strip is boxed the way DBNet does it: padded until it is as tall as a text line."""
    img = page(paper=paper)
    letters(img, 40, 640, 120, 160, 30, color=ink)
    for x in range(50, 620, 90):
        cv2.rectangle(img, (x, 94), (x + 7, 114), (ink,) * 3, -1)
    return img, quad(36, 116, 644, 166), quad(44, 76, 610, 130)


@pytest.mark.parametrize("ink,paper", [(0, 255), (245, 30)])
def test_a_row_of_marks_goes_back_to_the_line_below(ink, paper):
    img, line, strip = marks_page(ink, paper)
    out = absorb_mark_strips([strip, line], img)
    assert len(out) == 1
    assert 80 <= out[0][0][1] <= 94 and out[0][3][1] == pytest.approx(166)   # grown up over the marks, bottom unchanged


def test_a_tilted_line_gets_its_marks_back():
    img, line, strip = marks_page()
    M = cv2.getRotationMatrix2D((350, 130), 2.0, 1.0)
    img = cv2.warpAffine(img, M, (700, 260), borderValue=(255, 255, 255))
    turn = lambda q: cv2.transform(q[None], M)[0].astype(np.float32)
    assert len(absorb_mark_strips([turn(strip), turn(line)], img)) == 1


def test_mark_strip_height_tolerates_float32_roundoff_only():
    img, line, strip = marks_page()
    # The 54 px strip lies exactly at 1.2 times the 45 px ink height.
    # Projecting the rotated box can give a height just below that boundary.
    strip[2:, 1] = np.nextafter(np.float32(130), np.float32(0))
    assert len(absorb_mark_strips([strip, line], img)) == 1
    strip[2:, 1] = 129.99
    assert len(absorb_mark_strips([strip, line], img)) == 2


def test_a_real_line_above_is_kept():
    img = page()
    letters(img, 40, 640, 120, 160, 30)
    letters(img, 40, 640, 70, 108, 30)
    assert len(absorb_mark_strips([quad(36, 64, 644, 122), quad(36, 116, 644, 166)], img)) == 2


def test_a_real_line_above_is_kept_across_the_edge_of_a_shadow():
    img = page().astype(np.float32)
    letters(img, 40, 640, 120, 160, 30, color=60)
    letters(img, 40, 640, 70, 108, 30, color=60)
    img[:, 200:] *= 0.45
    img = cv2.GaussianBlur(img, (0, 0), 1.2).astype(np.uint8)
    assert len(absorb_mark_strips([quad(36, 64, 644, 122), quad(36, 116, 644, 166)], img)) == 2


def test_marks_go_back_to_their_line_across_the_edge_of_a_shadow():
    img, line_, strip = marks_page()
    img = img.astype(np.float32)
    img[:, 300:] *= 0.45
    assert len(absorb_mark_strips([strip, line_], cv2.GaussianBlur(img, (0, 0), 1.2).astype(np.uint8))) == 1


def test_a_small_caption_over_large_print_is_kept():
    img = page()
    letters(img, 40, 640, 120, 200, 60, thick=6)
    letters(img, 60, 420, 92, 108, 12, thick=1)
    assert len(absorb_mark_strips([quad(56, 86, 424, 124), quad(36, 114, 644, 206)], img)) == 2


@pytest.mark.parametrize("width", [60, 300])
@pytest.mark.parametrize("y", [120, 140])
def test_small_print_touching_a_headline_is_kept(width, y):
    """Its letters, below 5 % of the headline's height, are too small to count as ink there: nothing seems to be in the box."""
    img = page(480, 900)
    letters(img, 40, 860, 150, 400, 140, thick=20)
    letters(img, 60, 60 + width, y, y + 8, 12, thick=1)
    small, headline = quad(56, y - 4, 64 + width, y + 12), quad(30, 126, 870, 410)
    assert len(absorb_mark_strips([small, headline], img)) == 2


@pytest.mark.parametrize("text,conf,kept", [("๒.๑๒", 0.99, True), ("YLD", 0.75, True), ("เลขรับ 8", 0.8, True),
                                            ("๒๙4", 0.81, False), ("44", 0.98, False), ("ะ", 0.99, False), ("ะะ", 0.95, False),
                                            ("A4", 0.99, True), ("มี", 0.95, True), ("5%", 0.97, True), ("4จ", 0.85, False), ("บคง", 0.5, False), ("", 0.0, False)])
def test_a_box_that_reads_as_writing_is_no_row_of_marks(text, conf, kept):
    img, line_, strip = marks_page()
    seen = []
    reader = lambda crops: [seen.append(c.shape[:2]) or (text, conf, conf) for c in crops]
    out = absorb_mark_strips([strip, line_], img, reader)
    assert len(out) == (2 if kept else 1) and seen == [(54, 566)]
    if kept:
        assert np.array_equal(out[1], line_)      # and the line below is not raised over it


def test_marks_far_above_the_line_are_kept_apart():
    img = page()
    letters(img, 40, 640, 150, 190, 30)
    for x in range(50, 620, 90):
        cv2.rectangle(img, (x, 100), (x + 7, 112), (0, 0, 0), -1)
    assert len(absorb_mark_strips([quad(44, 94, 610, 118), quad(36, 146, 644, 196)], img)) == 2


def test_one_or_no_box_is_returned_as_is():
    img = page()
    assert absorb_mark_strips([], img) == []
    assert len(absorb_mark_strips([quad(0, 0, 50, 20)], img)) == 1


# ---------------------------------------------------------------- frames
def frame_page():
    """Two drawn boxes side by side, two lines in each."""
    img = page(300, 800)
    cv2.rectangle(img, (40, 40), (360, 200), (0, 0, 0), 2)
    cv2.rectangle(img, (440, 40), (760, 200), (0, 0, 0), 2)
    return img, [[60, 60, 340, 90], [460, 60, 740, 90], [60, 130, 340, 160], [460, 130, 740, 160]]


def test_boxes_are_read_one_at_a_time():
    img, boxes = frame_page()
    frames = find_frames(img, 30)
    assert len(frames) == 2
    rows = lambda sub: sorted(sub, key=lambda i: (boxes[i][1], boxes[i][0]))
    assert order_in_frames([0, 1, 2, 3], lambda i: boxes[i], frames, rows, 30) == [0, 2, 1, 3]


def test_no_frames_or_one_around_everything_keeps_the_rows():
    img, boxes = frame_page()
    rows = lambda sub: sorted(sub)
    assert find_frames(page(), 30) == []
    assert order_in_frames([0, 1, 2, 3], lambda i: boxes[i], [], rows, 30) is None
    assert order_in_frames([0, 1, 2, 3], lambda i: boxes[i], [[0, 0, 800, 300]], rows, 30) is None


def columns_page(rules=(40, 120, 480, 620, 760)):
    """A table ruled from top to bottom only: number, item, price, four rows."""
    img = page(300, 800)
    cv2.rectangle(img, (rules[0], 40), (rules[-1], 260), (0, 0, 0), 2)
    for x in rules[1:-1]:
        cv2.line(img, (x, 40), (x, 260), (0, 0, 0), 2)
    cells = [(55, 100), (140, 400), (500, 600), (640, 740)]
    return img, [[a, 55 + 50 * r, b, 80 + 50 * r] for r in range(4) for a, b in cells]


@pytest.mark.parametrize("rows_n", [2, 4])
@pytest.mark.parametrize("below", [0, 3])
def test_a_short_table_with_lines_below_it_keeps_its_rows(rows_n, below):
    """The other lines of the block say nothing about how high the table is."""
    img = page(500, 800)
    y1 = 60 + 50 * rows_n
    cv2.rectangle(img, (40, 40), (760, y1), (0, 0, 0), 2)
    cv2.line(img, (400, 40), (400, y1), (0, 0, 0), 2)
    boxes = [[a, 55 + 50 * r, b, 80 + 50 * r] for r in range(rows_n) for a, b in ((55, 200), (420, 600))]
    boxes += [[55, y1 + 40 + 40 * k, 600, y1 + 65 + 40 * k] for k in range(below)]
    rows = lambda sub: sorted(sub, key=lambda i: (boxes[i][1], boxes[i][0]))
    every = list(range(len(boxes)))
    assert order_in_frames(every, lambda i: boxes[i], find_frames(img, 25), rows, 25) in (None, every)


def ruled(xs, ys, h=700):
    img = page(h, 800)
    for x in xs:
        cv2.line(img, (x, ys[0]), (x, ys[-1]), (0, 0, 0), 2)
    for y in ys:
        cv2.line(img, (xs[0], y), (xs[-1], y), (0, 0, 0), 2)
    return img


def test_text_that_wraps_in_the_cells_of_a_grid_is_read_cell_by_cell():
    img = ruled((40, 280, 520, 760), (40, 150, 260, 370))
    boxes = [[x + 15, y + 15 + 45 * k, x + 200, y + 40 + 45 * k] for y in (40, 150, 260) for x in (40, 280, 520) for k in (0, 1)]
    rows = lambda sub: sorted(sub, key=lambda i: (boxes[i][1], boxes[i][0]))
    assert order_in_frames(list(range(18)), lambda i: boxes[i], find_frames(img, 25), rows, 25) == list(range(18))


def test_two_panels_of_running_text_are_read_one_after_the_other():
    img = ruled((40, 400, 760), (40, 300))
    boxes = [[x + 15, 55 + 38 * k, x + (150 if k == 5 else 345), 83 + 38 * k] for x in (40, 400) for k in range(6)]
    boxes += [[55, 340 + 40 * k, 700, 368 + 40 * k] for k in range(2)]
    rows = lambda sub: sorted(sub, key=lambda i: (boxes[i][1], boxes[i][0]))
    assert order_in_frames(list(range(14)), lambda i: boxes[i], find_frames(img, 28), rows, 28) == list(range(14))


@pytest.mark.parametrize("last", [330, 250])
def test_columns_of_codes_and_dates_that_fill_their_cells_stay_side_by_side(last):
    img = ruled((40, 400, 760), (40, 215))
    boxes = [[x + 15, 55 + 38 * k, x + (last if k == 3 else 330), 83 + 38 * k] for k in range(4) for x in (40, 400)]
    boxes += [[55, 255 + 40 * k, 700, 283 + 40 * k] for k in range(2)]
    rows = lambda sub: sorted(sub, key=lambda i: (boxes[i][1], boxes[i][0]))
    assert order_in_frames(list(range(10)), lambda i: boxes[i], find_frames(img, 28), rows, 28) in (None, list(range(10)))


@pytest.mark.parametrize("below", [0, 4])
def test_a_heading_row_over_ruled_columns_leaves_the_rows(below):
    img = ruled((40, 280, 520, 760), (40, 90, 310))
    boxes = [[x + 15, y, x + 200, y + 25] for y in (55, 105, 155, 205, 255) for x in (40, 280, 520)]
    boxes += [[55, 350 + 40 * k, 700, 375 + 40 * k] for k in range(below)]
    rows, every = (lambda sub: sorted(sub, key=lambda i: (boxes[i][1], boxes[i][0]))), list(range(len(boxes)))
    assert order_in_frames(every, lambda i: boxes[i], find_frames(img, 25), rows, 25) in (None, every)


def test_a_table_ruled_only_from_top_to_bottom_keeps_its_rows():
    img, boxes = columns_page()
    frames = find_frames(img, 25)
    assert len(frames) >= 4
    rows = lambda sub: sorted(sub, key=lambda i: (boxes[i][1], boxes[i][0]))
    got = order_in_frames(list(range(16)), lambda i: boxes[i], frames, rows, 25, figure=lambda i: i % 4 != 1)
    assert got in (None, list(range(16)))
    # and without a single figure in it: the columns share their drawn lines
    assert order_in_frames(list(range(16)), lambda i: boxes[i], frames, rows, 25) in (None, list(range(16)))


def test_amounts_outside_a_box_around_the_items_stay_on_their_rows():
    boxes = [b for r in range(4) for b in ([60, 55 + 50 * r, 380, 80 + 50 * r], [640, 55 + 50 * r, 740, 80 + 50 * r])]
    rows = lambda sub: sorted(sub, key=lambda i: (boxes[i][1], boxes[i][0]))
    got = order_in_frames(list(range(8)), lambda i: boxes[i], [[40, 40, 400, 260]], rows, 25, figure=lambda i: i % 2 == 1)
    assert got == list(range(8))


def test_no_lines_or_no_frames_say_nothing():
    assert order_in_frames([], lambda i: None, [[0, 0, 9, 9]], sorted, 10) is None


# ---------------------------------------------------------------- rows against drawn lines
def ruled_table():
    img = page(200, 600)
    for y in (20, 80, 140):
        cv2.line(img, (20, y), (580, y), (0, 0, 0), 2)
    letters(img, 60, 540, 35, 62, 24)
    letters(img, 60, 540, 95, 122, 24)
    return img


def row(y0, y1):
    return dict(label="table row", score=0.9, bbox=[20, y0, 580, y1])


def spans(objs):
    return sorted((round(o["bbox"][1]), round(o["bbox"][3])) for o in objs if o["label"] == "table row")


def test_drawn_lines_are_found():
    assert [round(y) for y in horizontal_rules(ruled_table())] == pytest.approx([20, 80, 140], abs=2)
    assert horizontal_rules(page()) == []


def test_a_row_over_a_drawn_line_is_cut_there():
    got = spans(fit_rows_to_rules([row(20, 140)], ruled_table()))
    assert len(got) == 2 and got[0][1] == pytest.approx(80, abs=2) == got[1][0]


def test_a_missed_row_between_lines_is_added():
    assert len(spans(fit_rows_to_rules([row(20, 80)], ruled_table()))) == 2


def test_rows_that_agree_and_unruled_tables_are_untouched():
    objs = [row(20, 80), row(80, 140)]
    assert spans(fit_rows_to_rules(objs, ruled_table())) == [(20, 80), (80, 140)]
    assert fit_rows_to_rules(objs, page(200, 600)) == objs
    assert fit_rows_to_rules([], ruled_table()) == []


# ---------------------------------------------------------------- sums
def line(text, x0, y0, x1, y1):
    return dict(text=text, bbox=[x0, y0, x1, y1], poly=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def region(lines, *idx, label="text"):
    b = [lines[i]["bbox"] for i in idx]
    return dict(label=label, bbox=[min(q[0] for q in b), min(q[1] for q in b), max(q[2] for q in b), max(q[3] for q in b)],
                _lines=list(idx))


def test_sums_join_the_item_on_their_row():
    L = [line("๑. ค่าวัสดุสำนักงาน", 50, 100, 400, 130), line("๒. ค่าจ้างเหมา", 50, 160, 380, 190),
         line("1,029,000 บาท", 700, 102, 860, 130), line("๒๕๐.๕๐", 720, 161, 860, 190)]
    items, a, b = region(L, 0, 1), region(L, 2), region(L, 3)
    assert attach_row_amounts([items, a, b], L) == 2
    assert sorted(items["_lines"]) == [0, 1, 2, 3] and a["_lines"] == [] == b["_lines"]
    assert items["bbox"] == [50, 100, 860, 190]


def test_a_figure_with_text_of_its_own_column_around_it_stays():
    L = [line("ข้อความของคอลัมน์ซ้าย", 50, 100, 400, 130), line("ร้อยละของผู้ตอบ", 600, 62, 900, 92),
         line("15.20 %", 640, 100, 760, 130), line("จากทั้งหมด", 600, 138, 900, 168)]
    assert attach_row_amounts([region(L, 0), region(L, 1), region(L, 2), region(L, 3)], L) == 0
    # a price much larger than the short name it stands under
    L = [line("สั่งซื้อได้ที่ร้านทุกสาขา", 50, 130, 400, 156), line("ชุดของขวัญ", 600, 62, 760, 90), line("1,290 บาท", 600, 100, 960, 180)]
    assert attach_row_amounts([region(L, 0), region(L, 1), region(L, 2)], L) == 0
    # but the heading of the sums is not what the first sum belongs to
    L = [line("แผนงานบริหารทั่วไป", 50, 100, 400, 130), line("บาท", 760, 62, 820, 92), line("5,677,160.00", 700, 100, 860, 130)]
    assert attach_row_amounts([region(L, 0), region(L, 1), region(L, 2)], L) == 1
    L[1] = line("บาท", 760, 138, 820, 168)         # below a price it is the unit of that price
    assert attach_row_amounts([region(L, 0), region(L, 1), region(L, 2)], L) == 0
    # a long item that wraps over the whole width is not a column of its own
    L = [line("๑. ค่าใช้จ่ายในการจัดประชุมเชิงปฏิบัติการทั้งหมดของหน่วยงาน", 50, 62, 900, 92), line("ประจำปี", 50, 100, 200, 130),
         line("1,029,000 บาท", 700, 100, 860, 130)]
    assert attach_row_amounts([region(L, 0, 1), region(L, 2)], L) == 1


@pytest.mark.parametrize("text", ["2565", "๑๒", "-", "หน้า 5", "02-123-4567", "1.", "ข้อ 1,000"])
def test_years_pages_and_text_are_not_sums(text):
    L = [line("รายการ", 50, 100, 400, 130), line(text, 700, 100, 860, 130)]
    assert attach_row_amounts([region(L, 0), region(L, 1)], L) == 0


def test_a_sum_without_an_item_or_in_a_table_stays():
    L = [line("รายการ", 50, 100, 400, 130), line("1,000 บาท", 700, 300, 860, 330)]
    assert attach_row_amounts([region(L, 0), region(L, 1)], L) == 0
    L[1]["bbox"][1], L[1]["bbox"][3], L[1]["poly"] = 100, 130, [[700, 100], [860, 100], [860, 130], [700, 130]]
    assert attach_row_amounts([region(L, 0), region(L, 1, label="table")], L) == 0
    assert attach_row_amounts([region(L, 0), region(L, 1)], L) == 1


# ---------------------------------------------------------------- quotation marks and stray marks read as Latin
def thai_page(*extra):
    """Six long lines printed in Thai, 40 px tall and 60 px apart, plus `extra` (text, box, confidence)."""
    L = [dict(line("พระบาทสมเด็จพระเจ้าอยู่หัวทรงพระกรุณาโปรดเกล้า", 50, 100 + 60 * k, 700, 140 + 60 * k), char_confidence=0.95)
         for k in range(6)]
    return L + [dict(line(t, *box), char_confidence=c) for t, box, c in extra]


def texts(lines):
    return [l["text"] for l in lines[6:]]


def test_quotation_marks_read_as_digits():
    L = thai_page(("นามสกุล", (900, 100, 1100, 140), 0.9), ("66", (868, 98, 892, 120), 0.7), ("99", (1104, 98, 1128, 120), 0.99))
    assert texts(mend_thai_page_scraps(L)) == ["นามสกุล", "“", "”"]


def test_the_number_66_on_the_baseline_stays():
    L = thai_page(("นามสกุล", (900, 100, 1100, 140), 0.9), ("66", (1110, 104, 1150, 138), 0.95))
    assert texts(mend_thai_page_scraps(L)) == ["นามสกุล", "66"]


def test_the_number_66_in_a_box_of_a_form_stays():
    L = thai_page(("อายุ", (900, 100, 980, 145), 0.95), ("66", (1000, 101, 1030, 130), 0.99), ("ปี", (1050, 96, 1090, 134), 0.95))
    assert texts(mend_thai_page_scraps(L)) == ["อายุ", "66", "ปี"]


def test_a_number_written_into_the_blank_of_a_line_stays():
    assert texts(mend_thai_page_scraps(thai_page(("250", (300, 106, 360, 134), 0.5)))) == ["250"]


def test_what_was_mended_is_on_record():
    log = []
    mend_thai_page_scraps(thai_page(("นามสกุล", (900, 100, 1100, 140), 0.9), ("66", (868, 98, 892, 120), 0.7), ("44", (200, 85, 260, 110), 0.6)), log)
    assert sorted((m["from"], m["to"], m["conf"]) for m in log) == [("44", "", 0.6), ("66", "“", 0.7)]


def test_an_unsure_mark_across_a_line_is_dropped_and_a_sure_one_stays():
    assert texts(mend_thai_page_scraps(thai_page(("44", (200, 85, 260, 110), 0.6)))) == []
    assert texts(mend_thai_page_scraps(thai_page(("44", (200, 85, 260, 110), 0.95)))) == ["44"]
    assert texts(mend_thai_page_scraps(thai_page(("44", (800, 700, 860, 725), 0.6)))) == ["44"]      # stands alone


def test_a_page_with_arabic_digits_or_little_thai_is_left_alone():
    L = thai_page(("44", (200, 85, 260, 110), 0.6), ("ยอดรวม 12,500.00 ใบแจ้งหนี้ INV-2024", (50, 600, 700, 640), 0.95))
    assert len(mend_thai_page_scraps(L)) == 8
    assert len(mend_thai_page_scraps(L[:1] + L[6:7])) == 2
    assert mend_thai_page_scraps([]) == []


def test_the_wide_blur_matches_the_direct_one():
    rng = np.random.default_rng(0)
    page = np.full((240, 1600), 210, np.float32) - np.linspace(0, 90, 1600, dtype=np.float32)   # light falls off to the right
    page[90:150, 100:1500][rng.random((60, 1400)) < 0.3] = 40
    page = page.astype(np.uint8)
    direct = cv2.GaussianBlur(page, (0, 0), 48.0).astype(np.float32)
    assert np.abs(_wide_blur(page, 48.0) - direct).max() < 4
    assert np.array_equal(_wide_blur(page, 5.0), cv2.GaussianBlur(page, (0, 0), 5.0).astype(np.float32))
