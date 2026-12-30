"""Boxes that are no lines, the order of heads and lists, dashes and rows of tables, letters of two scripts in one word.

Pure-python: no model weights needed (the bundled language model and word list are read from the package)."""
import cv2
import numpy as np
import pytest

from aksonocr_lite.cleanup import drop_background, drop_scraps, split_at_gutters
from aksonocr_lite.det import absorb_mark_strips
from aksonocr_lite.lm import Rescorer, load_lm, load_words
import math

from aksonocr_lite.mdtext import table_rows
from aksonocr_lite.pipeline import (Converter, _sort_lines_rows_only, add_lone_dashes, attach_row_amounts, join_row_lists, join_running_head)
from aksonocr_lite.table import find_lone_dashes, fit_rows_to_print


def line(text, x0, y0, x1, y1, conf=0.99):
    return dict(text=text, bbox=[float(x0), float(y0), float(x1), float(y1)], confidence=conf, char_confidence=conf,
                poly=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], _flipped=False)


def region(lines, *idx, label="text"):
    b = [lines[i]["bbox"] for i in idx]
    return dict(label=label, score=0.95, _lines=list(idx), bbox=[min(q[0] for q in b), min(q[1] for q in b), max(q[2] for q in b), max(q[3] for q in b)])


def texts(lines):
    return [l["text"] for l in lines]


def paper(h=600, w=800, value=255):
    return np.full((h, w, 3), value, np.uint8)


def ink(img, box, value, step=9):
    """Upright strokes across a box, dark or pale: what the rules see of print."""
    x0, y0, x1, y1 = (int(v) for v in box)
    for x in range(x0 + 3, x1 - 3, step):
        img[y0 + 3:y1 - 3, x:x + 3] = value


# ---------------------------------------------------------------- a pattern behind the text
def seal_page(n, value=215, conf=0.6, height=600):
    img = paper(height)
    lines = [line("ข้อความจริงของหน้านี้", 60, 40 + 50 * k, 700, 70 + 50 * k) for k in range(5)]
    seals = [line("ส", 60 + 60 * k, 400, 90 + 60 * k, 430, conf) for k in range(n)]
    for l in lines:
        ink(img, l["bbox"], 0)
    for l in seals:
        ink(img, l["bbox"], value)
    return img, lines, seals


def test_a_pale_pattern_repeated_over_the_page_is_left_out_and_on_record():
    img, lines, seals = seal_page(10)
    log = []
    assert drop_background(img, lines + seals, log) == lines
    assert len(log) == 10 and log[0]["from"] == "ส" and log[0]["to"] == ""


def test_a_second_recognizer_that_is_sure_of_the_seals_does_not_save_them():
    img, lines, seals = seal_page(10)
    for k, l in enumerate(seals):
        l.update(text="06QS๗ขMวค8"[k], char_confidence=0.85)
    assert drop_background(img, lines + seals) == lines + seals
    asked = []
    alone = lambda some: asked.append(texts(some)) or [dict(l, text="ส", char_confidence=0.6) for l in some]
    assert drop_background(img, lines + seals, alone=alone) == lines and asked == [texts(seals)]
    assert drop_background(img, lines + seals, alone=lambda some: []) == lines + seals


def test_a_few_pale_marks_dark_ones_and_pale_numbers_stay():
    img, lines, seals = seal_page(4)
    assert len(drop_background(img, lines + seals)) == 9                              # read with confidence, not repeated
    img, lines, seals = seal_page(10, value=0)
    assert len(drop_background(img, lines + seals)) == 15                             # as dark as the text
    img, lines, seals = seal_page(10)
    for l in seals:
        l["text"] = "1250"
    assert len(drop_background(img, lines + seals)) == 15


@pytest.mark.parametrize("value,conf", [(215, 0.97), (215, 0.75), (175, 0.6)])
def test_grey_labels_and_grey_days_of_a_calendar_stay(value, conf):
    """Pale but each of them different, or not that pale: print, not a pattern."""
    img, lines, days = seal_page(10, value=value, conf=conf)
    for k, l in enumerate(days):
        l["text"] = str(22 + k)
    assert len(drop_background(img, lines + days)) == 15


@pytest.mark.parametrize("words", [["DD", "MM", "YYYY"], ["THB"], ["10", "20", "30", "40"], ["28", "29", "30", "31", "1"]])
def test_pale_print_that_reads_well_stays_however_often_it_is_repeated(words):
    """Placeholders in the boxes of a form, units beside prices, the scales of charts, days of the next month."""
    img, lines, labels = seal_page(10, conf=0.97)
    for k, l in enumerate(labels):
        l["text"] = words[k % len(words)]
    assert drop_background(img, lines + labels) == lines + labels


def test_marks_that_fill_the_page_are_a_pattern_however_well_they_read():
    """The logo all over the cover of a report: the same mark, four times as many as there are lines of text."""
    img, lines, _ = seal_page(0)
    logos = [line("MFA", 60 + 90 * (k % 8), 320 + 60 * (k // 8), 110 + 90 * (k % 8), 350 + 60 * (k // 8), 0.97) for k in range(24)]
    for l in logos:
        ink(img, l["bbox"], 215)
    assert drop_background(img, lines + logos) == lines
    assert drop_background(img, lines + logos[:12]) == lines + logos[:12]


def test_pale_figures_on_the_lines_of_a_table_stay():
    img, lines, _ = seal_page(0)
    zeros = [line("0", 720 + 24 * (k % 2), 42 + 50 * (k // 2), 738 + 24 * (k % 2), 68 + 50 * (k // 2), 0.6) for k in range(10)]
    for l in zeros:
        ink(img, l["bbox"], 215, step=5)
    assert drop_background(img, lines + zeros) == lines + zeros


def test_grey_zeros_beside_short_labels_stay():
    """A table by months as a spreadsheet prints it: the zeros in light grey, read with little confidence."""
    img, lines, _ = seal_page(0)
    months = [line(t, 60, 320 + 60 * k, 110, 350 + 60 * k) for k, t in enumerate(["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย."])]
    zeros = [line("0", 240 + 190 * (k % 3), 322 + 60 * (k // 3), 256 + 190 * (k % 3), 348 + 60 * (k // 3), 0.78) for k in range(12)]
    for l in months:
        ink(img, l["bbox"], 0)
    for l in zeros:
        ink(img, l["bbox"], 210, step=5)
    assert drop_background(img, lines + months + zeros) == lines + months + zeros
    assert drop_background(img, lines + zeros) == lines                               # with no labels beside them they are a pattern


def test_the_rest_of_a_pattern_goes_with_it_next_to_paler_text():
    """Beside a pale title the same ink has a larger share of the contrast; print of another ink stays."""
    img, lines, seals = seal_page(10, height=900)
    title, label = line("รายงานประจำปี", 60, 720, 700, 750), line("หน้า", 60, 660, 120, 690)
    near = [line("ส", 60 + 200 * k, 755, 90 + 200 * k, 785, 0.93) for k in range(3)]
    for l, value in ((title, 120), (label, 175), *((l, 215) for l in near)):
        ink(img, l["bbox"], value)
    assert drop_background(img, lines + seals + [title, label] + near) == lines + [title, label]


def test_pale_words_stay_beside_a_pattern():
    """A column of pale grey "ผ่าน" is print, also when much around it reads badly."""
    img, lines, seals = seal_page(10)
    words = [line("ผ่าน", 60 + 90 * k, 460, 120 + 90 * k, 490, 0.65) for k in range(6)]
    for l in words:
        ink(img, l["bbox"], 215)
    assert drop_background(img, lines + seals + words) == lines + words


def test_a_single_pale_mark_goes_only_when_its_reading_is_a_guess():
    img, lines, seals = seal_page(1)
    seals[0]["char_confidence"] = 0.4
    assert drop_background(img, lines + seals) == lines


# ---------------------------------------------------------------- scraps of a line
HOST = line("ประกาศสำนักนายกรัฐมนตรี", 50, 100, 600, 150)


@pytest.mark.parametrize("scrap,stays", [
    (line("ุ", 200, 125, 260, 149, 0.95), False),               # what a mark is read as
    (line("ปรกศ", 200, 125, 260, 149, 0.4), False),             # a guess
    (line("ปรกศ", 200, 125, 260, 149, 0.95), True),             # sure, and more than a mark
    (line("120", 200, 125, 260, 149, 0.95), True),              # a number
    (line("ข้อ", 200, 125, 260, 149, 0.95), True),              # a word the line does not hold
    (line("ุ", 200, 140, 260, 190, 0.95), True),                # hardly touches the line
])
def test_a_scrap_inside_a_line(scrap, stays):
    log = []
    assert (scrap in drop_scraps([HOST, scrap], log)) == stays and len(log) == (not stays)


def test_on_a_slanted_page_only_what_lies_in_the_line_itself_is_a_scrap():
    """The upright box of a slanted line takes in the ends of its neighbours: "38" on the next row is none of its scraps."""
    host = dict(HOST, bbox=[50.0, 100.0, 1250.0, 200.0], poly=[[50, 100], [1248, 152], [1246, 200], [48, 148]])
    under = line("38", 100, 162, 140, 198, 0.7)
    assert under in drop_scraps([host, under])
    inside = dict(line("ุ", 0, 0, 1, 1, 0.95), bbox=[600.0, 140.0, 660.0, 162.0], poly=[[600, 140], [660, 142], [660, 162], [600, 160]])
    assert inside not in drop_scraps([host, inside])


def test_nothing_is_a_scrap_of_a_line_that_is_itself_unsure():
    host = dict(HOST, char_confidence=0.6)
    assert len(drop_scraps([host, line("ุ", 200, 125, 260, 149, 0.95)])) == 2


# ---------------------------------------------------------------- one box across two columns
def columns(gap_ink=False):
    img = paper(400, 900)
    box = np.array([[50, 100], [850, 100], [850, 130], [50, 130]], np.float32)
    ink(img, (50, 100, 430, 130), 0)
    ink(img, (470, 100, 850, 130), 0)
    if gap_ink:
        ink(img, (425, 100, 475, 130), 0, step=5)
    blocks = [dict(label="text", score=0.9, bbox=[50, 40, 432, 300]), dict(label="text", score=0.9, bbox=[468, 40, 850, 300])]
    return img, box, blocks


def test_a_box_across_the_gap_between_two_columns_is_cut_there():
    img, box, blocks = columns()
    left, right = split_at_gutters([box], blocks, img)
    assert left[1, 0] == right[0, 0] and 430 <= left[1, 0] <= 472
    assert left[0, 0] == 50 and right[1, 0] == 850


def test_a_box_stays_whole_where_print_fills_the_gap_or_the_layout_is_unsure():
    img, box, blocks = columns(gap_ink=True)
    assert len(split_at_gutters([box], blocks, img)) == 1
    img, box, blocks = columns()
    assert len(split_at_gutters([box], blocks[:1], img)) == 1
    assert len(split_at_gutters([box], [dict(b, score=0.4) for b in blocks], img)) == 1


# ---------------------------------------------------------------- marks stacked on one or two letters
def test_a_short_box_of_stacked_marks_goes_back_to_its_line_if_that_has_thai_letters():
    img = paper(260, 700)
    for x in range(40, 611, 30):
        cv2.rectangle(img, (x, 120), (x + 19, 160), (0, 0, 0), 3)
    for x in (160, 190):                                                 # a vowel and a tone mark that touch: as tall as a letter
        cv2.rectangle(img, (x + 4, 78), (x + 12, 116), (0, 0, 0), -1)
    line_, strip = np.array([[36, 116], [644, 116], [644, 166], [36, 166]], np.float32), np.array([[156, 70], [212, 70], [212, 124], [156, 124]], np.float32)
    assert len(absorb_mark_strips([strip, line_], img)) == 1
    reads = lambda strip_, line_: lambda crops: [((strip_ if c.shape[1] < 200 else line_), 1.0, 0.8 if c.shape[1] < 200 else 0.99) for c in crops]
    assert len(absorb_mark_strips([strip, line_], img, reader=reads("35064", "วันคืนก็ไม่ใคร่มี"))) == 2          # it reads as something itself
    assert len(absorb_mark_strips([strip, line_], img, reader=reads("30", "วันคืนก็ไม่ใคร่มี"))) == 1
    # A column of quantities set solid looks the same, but no mark stands on a figure.
    assert len(absorb_mark_strips([strip, line_], img, reader=reads("30", "18"))) == 2


# ---------------------------------------------------------------- reading order
def test_a_running_head_is_read_row_by_row():
    lines = [line("เล่ม ๑๒๔ ตอนที่ ๑๑ ก", 60, 100, 300, 130), line("หน้า ๑", 380, 60, 460, 90), line("ราชกิจจานุเบกษา", 340, 100, 520, 130),
             line("๒ มีนาคม ๒๕๕๐", 600, 100, 780, 130), line("ประกาศ", 380, 200, 460, 230)]
    seq = [region(lines, 0, label="header"), region(lines, 1, 2, label="header"), region(lines, 3, label="header"), region(lines, 4)]
    assert join_running_head(seq, lines) == 2
    assert [lines[i]["text"] for b in seq for i in b["_lines"]] == ["หน้า ๑", "เล่ม ๑๒๔ ตอนที่ ๑๑ ก", "ราชกิจจานุเบกษา", "๒ มีนาคม ๒๕๕๐", "ประกาศ"]


def test_a_head_of_two_columns_with_rows_of_their_own_stays():
    lines = [line("วารสารวิชาการ", 60, 60, 300, 90), line("ปีที่ ๓ ฉบับที่ ๒", 60, 100, 300, 130), line("Journal of", 500, 75, 700, 105), line("Applied Science", 500, 115, 700, 145)]
    seq = [region(lines, 0, 1, label="header"), region(lines, 2, 3, label="header")]
    assert join_running_head(seq, lines) == 0


def names(left, right):
    lines = [line(t, 60, 100 + 40 * k, 60 + 9 * len(t), 126 + 40 * k) for k, t in enumerate(left)]
    lines += [line(t, 460, 100 + 40 * k, 460 + 9 * len(t), 126 + 40 * k) for k, t in enumerate(right)]
    return lines, [region(lines, *range(len(left))), region(lines, *range(len(left), len(lines)))]


def test_a_list_of_names_in_two_columns_is_read_row_by_row():
    lines, seq = names(["นายหนึ่ง", "นายสอง", "นายสาม", "นางสี่"], ["นายห้า", "นายหก", "นายเจ็ด", "นางแปด"])
    assert join_row_lists(seq, lines) == 1
    assert [lines[i]["text"] for i in seq[0]["_lines"]][:4] == ["นายหนึ่ง", "นายห้า", "นายสอง", "นายหก"]


def test_columns_with_headings_or_running_numbers_are_two_lists():
    people = (["นายหนึ่ง", "นายสอง", "นายสาม", "นางสี่"], ["นายห้า", "นายหก", "นายเจ็ด", "นางแปด"])
    lines, seq = names(["ผู้มาประชุม"] + people[0], ["ผู้ไม่มาประชุม"] + people[1])
    assert join_row_lists(seq, lines) == 0
    lines, seq = names(*people)                                                    # the headings as blocks of their own
    lines += [line("ผู้มาประชุม", 60, 60, 180, 90), line("ผู้ไม่มาประชุม", 460, 60, 600, 90)]
    assert join_row_lists([region(lines, 8, label="paragraph_title"), region(lines, 9), *seq], lines) == 0
    lines, seq = names(*([f"{k}. {t}" for k, t in enumerate(side, n)] for side, n in zip(people, (1, 5))))       # numbered down
    assert join_row_lists(seq, lines) == 0
    lines, seq = names(*([f"{2 * k + n}. {t}" for k, t in enumerate(side)] for side, n in zip(people, (1, 2))))  # numbered across
    assert join_row_lists(seq, lines) == 1
    lines, seq = names([f"{k}. {t}" for k, t in enumerate(people[0], 1)], people[1])                             # one number to a row
    assert join_row_lists(seq, lines) == 1
    lines, seq = names([f"ข้อ {k} ตอบ ก" for k in range(1, 6)], [f"ข้อ {k} ตอบ ข" for k in range(6, 11)])
    assert join_row_lists(seq, lines) == 0


def test_three_columns_of_names_are_read_down():
    sides = (["นายหนึ่ง", "นายสอง", "นายสาม"], ["นายสี่", "นายห้า", "นายหก"], ["นายเจ็ด", "นายแปด", "นายเก้า"])
    lines = [line(t, 60 + 400 * c, 100 + 40 * k, 60 + 400 * c + 9 * len(t), 126 + 40 * k) for c, side in enumerate(sides) for k, t in enumerate(side)]
    assert join_row_lists([region(lines, *range(3 * c, 3 * c + 3)) for c in range(3)], lines) == 0
    assert join_row_lists([region(lines, *range(3 * c, 3 * c + 3)) for c in range(2)], lines) == 1


def test_names_in_alphabetical_order_down_the_columns_are_read_down():
    lines, seq = names(["นางเกษร ใจดี", "นายขจร มั่นคง", "นางสาวจันทร์ งามตา"], ["นายชาติ กล้าหาญ", "นางดวงใจ สุขสม", "นายไตรภพ ยิ่งยง"])
    assert join_row_lists(seq, lines) == 0


def test_an_index_and_other_lists_sorted_down_the_column_stay():
    lines, seq = names(["การกีฬา, 138", "การขนส่ง, 93", "การขาย, 80", "การคลัง, 133"], ["การผลิต, 92", "การพิมพ์, 6", "การรถไฟ, 39", "การศึกษา, 7"])
    assert join_row_lists(seq, lines) == 0
    lines, seq = names(["วันจันทร์", "วันอังคาร", "วันพุธ"], ["วันพฤหัสบดี", "วันศุกร์", "วันเสาร์"])
    assert join_row_lists(seq, lines) == 0


def test_two_captions_or_two_addresses_side_by_side_are_not_a_list():
    lines, seq = names(["ภาพซ้าย", "ถ่ายที่เชียงใหม่", "โดยช่างภาพ"], ["รายละเอียด", "ของงาน", "อยู่หน้าถัดไป"])
    assert join_row_lists(seq, lines) == 0


def test_a_short_word_whose_box_overlaps_its_neighbour_by_padding_stays_on_the_row():
    lines = [line("บรรทัดแรกยาวมาก", 50, 100, 500, 140), line("นั้น", 485, 101, 535, 141), line("บรรทัดที่สอง", 50, 160, 500, 200)]
    assert _sort_lines_rows_only([1, 0, 2], lines) == [0, 1, 2]


def test_a_word_right_under_another_is_a_row_of_its_own():
    lines = [line("ชื่อ", 50, 100, 120, 140), line("สกุล", 60, 128, 130, 168)]
    assert _sort_lines_rows_only([0, 1], lines) == [0, 1]
    lines = [line("หัวข้อ", 50, 100, 300, 140), line("ก", 60, 101, 120, 141), line("ข", 320, 100, 400, 140)]
    assert len(_sort_lines_rows_only([0, 1, 2], lines)) == 3


def test_sums_boxed_as_a_page_head_and_a_stray_sum_go_back_to_their_rows():
    lines = [line("ค่าจ้าง", 60, 60, 200, 90), line("1,200.00", 600, 60, 700, 90), line("ค่าวัสดุ", 60, 300, 200, 330), line("3,400.00", 600, 300, 700, 330)]
    seq = [region(lines, 0), region(lines, 1, label="header"), region(lines, 2), region(lines, 3)]
    attach_row_amounts(seq, lines)
    assert [b["_lines"] for b in seq] == [[0, 1], [], [2, 3], []]
    lines = [line("ค่าจ้างเหมาบริการ", 60, 60, 300, 90), line("ค่าวัสดุสำนักงาน", 60, 160, 300, 190), line("1,200.00", 600, 60, 700, 90)]
    seq = [region(lines, 0), region(lines, 1, 2)]
    attach_row_amounts(seq, lines)
    assert [b["_lines"] for b in seq] == [[0, 2], [1]]


def test_a_stray_sum_goes_back_although_the_others_of_its_column_have_their_items():
    lines = [line("งบเงินอุดหนุน", 60, 60, 300, 90), line("152,100 บาท", 600, 60, 720, 90), line("ค่าครุภัณฑ์", 60, 100, 300, 130), line("55,391 บาท", 600, 100, 720, 130),
             line("ค่าวัสดุ", 60, 140, 200, 170), line("(ปรับลด)", 420, 140, 520, 170), line("1,029 บาท", 600, 140, 720, 170)]
    seq = [region(lines, 0), region(lines, 1, 2, 3, 4, 6), region(lines, 5)]
    attach_row_amounts(seq, lines)
    assert [sorted(b["_lines"]) for b in seq] == [[0, 1], [2, 3, 4, 6], [5]]


def test_the_unit_price_and_the_amount_of_a_row_go_back_to_their_item_together():
    lines = [line("ปากกาลูกลื่น", 90, 292, 374, 332), line("349.50", 686, 294, 790, 332), line("12,931.50 บาท", 898, 294, 1112, 332),
             line("รวมเป็นเงิน", 560, 355, 712, 394), line("12,931.50 บาท", 898, 355, 1112, 394)]
    seq = [region(lines, 0), region(lines, 1, 2), region(lines, 3, 4)]
    attach_row_amounts(seq, lines)
    assert [sorted(b["_lines"]) for b in seq] == [[0, 1, 2], [], [3, 4]]
    lines[3] = line("รวมเป็นเงิน", 640, 345, 792, 384)                             # right under the unit price: that stays, and so does the amount
    seq = [region(lines, 0), region(lines, 1, 2), region(lines, 3, 4)]
    attach_row_amounts(seq, lines)
    assert [sorted(b["_lines"]) for b in seq] == [[0], [1, 2], [3, 4]]


def test_sums_stay_where_a_leaning_page_puts_them_between_two_rows():
    from aksonocr_lite.pipeline import set_row_boxes
    def page(deg):
        out, c, s = [], math.cos(math.radians(deg)), math.sin(math.radians(deg))
        for l in ([line(t, 90, 300 + 39 * k, 400, 338 + 39 * k) for k, t in enumerate(["รายการ", "กระดาษ", "หมึกพิมพ์", "แฟ้มเอกสาร"])]
                  + [line(t, 1000, 339 + 39 * k, 1110, 377 + 39 * k) for k, t in enumerate(["1,200.00", "700.00", "2,500.00"])]
                  + [line("รวมเป็นเงิน", 560, 573, 700, 611), line("4,400.00", 1000, 573, 1110, 611)]):
            x0, y0, x1, y1 = l["bbox"]
            q = [[x * c - y * s, x * s + y * c] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            out.append(dict(l, poly=q, bbox=[min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q)]))
        return out
    for deg, moves in ((0, 3), (-1.0, 3), (-1.2, 0), (-1.4, 0), (-1.6, 3)):       # from 1.5 degrees on the rows are levelled
        lines = page(deg)
        set_row_boxes(lines)
        assert attach_row_amounts([region(lines, 0, 1, 2, 3), region(lines, 4, 5, 6, 7, 8)], lines) == moves, deg
        assert attach_row_amounts([region(lines, 0, 1, 2, 3), region(lines, 4, 5, 6)], lines) == (moves > 0), deg      # a block of sums only


def test_times_of_a_programme_and_a_column_of_prices_are_no_stray_sums():
    left = [line(f"{8 + k:02d}.30 รายการของวันแรก", 60, 100 + 40 * k, 330, 126 + 40 * k) for k in range(3)]
    right = [l for k in range(3) for l in (line(f"{10 + k}.00", 460, 100 + 40 * k, 520, 126 + 40 * k), line("รายการของวันที่สอง", 540, 100 + 40 * k, 760, 126 + 40 * k))]
    lines = left + right
    seq = [region(lines, 0, 1, 2), region(lines, *range(3, 9))]
    attach_row_amounts(seq, lines)
    assert [b["_lines"] for b in seq] == [[0, 1, 2], [3, 4, 5, 6, 7, 8]]
    lines = [line(t, 60, 100 + 40 * k, 300, 126 + 40 * k) for k, t in enumerate(["ค่าจ้างเหมา", "ค่าวัสดุ"])]
    lines += [line("ราคา", 610, 60, 690, 86), line("1,200.00", 600, 100, 700, 126), line("3,400.00", 600, 140, 700, 166), line("5,600.00", 600, 180, 700, 206)]
    seq = [region(lines, 0, 1), region(lines, 2, 3, 4, 5)]                         # the last price has no item: none of them moves
    attach_row_amounts(seq, lines)
    assert [b["_lines"] for b in seq] == [[0, 1], [2, 3, 4, 5]]


# ---------------------------------------------------------------- tables
def test_one_printed_row_is_one_line_of_html():
    assert table_rows("<table><tr><td>a</td><td>b</td></tr></table>") == "<table>\n<tr><td>a</td><td>b</td></tr>\n</table>"


def dash_table(dashes=((300, 116), (300, 156)), specks=0):
    img, lines = paper(260, 600), []
    for k in range(4):
        y = 60 + 40 * k
        ink(img, (40, y, 200, y + 26), 0)
        lines.append(line("รายการที่หนึ่ง", 40, y, 200, y + 26))
        if k in (0, 3):
            ink(img, (270, y, 330, y + 26), 0)
            lines.append(line("1,250", 270, y, 330, y + 26))
    for x, y in dashes:
        img[y - 1:y + 2, x - 5:x + 5] = 0
    for k in range(specks):
        img[20 + 5 * k:23 + 5 * k, 400 + 13 * k:403 + 13 * k] = 0
    return img, lines


def test_a_speck_is_no_dash():
    img, lines = dash_table(dashes=())
    for y in (116, 156):
        img[y - 1:y + 1, 299:302] = 0
    assert find_lone_dashes(img, lines, 26) == []


def test_lone_dashes_in_a_column_of_figures_are_put_back():
    img, lines = dash_table()
    assert [[round(v) for v in b] for b in find_lone_dashes(img, lines, 26)] == [[295, 115, 305, 118], [295, 155, 305, 158]]
    out = add_lone_dashes(img, lines, [dict(label="table", bbox=[0, 0, 600, 260])])
    assert texts(out)[len(lines):] == ["-", "-"] and add_lone_dashes(img, lines, []) == lines


def test_what_is_no_lone_dash():
    img, lines = dash_table(dashes=((300, 140),))                        # between two rows
    assert find_lone_dashes(img, lines, 26) == []
    img, lines = dash_table(dashes=((450, 116),))                        # alone, in no column of figures
    assert find_lone_dashes(img, lines, 26) == []
    img, lines = dash_table(dashes=((300, 116), (312, 116), (324, 116)))  # a broken rule
    assert find_lone_dashes(img, lines, 26) == []
    img, lines = dash_table(specks=12)                                    # a dirty scan
    assert find_lone_dashes(img, lines, 26) == []


def test_a_coloured_bar_beside_black_print_is_the_key_of_a_chart():
    img, lines = dash_table()
    for l in lines:
        ink(img, l["bbox"], 0)
    assert len(find_lone_dashes(img, lines, 26)) == 2
    for b in find_lone_dashes(img, lines, 26):
        x0, y0, x1, y1 = (int(round(v)) for v in b)
        img[y0:y1, x0:x1] = (200, 30, 30)
    assert find_lone_dashes(img, lines, 26) == []


def rows(*ys):
    return [dict(label="table row", score=0.9, bbox=[0.0, float(a), 500.0, float(b)]) for a, b in zip(ys, ys[1:])]


def printed(*ys, sums=True):
    out = []
    for k, y in enumerate(ys):
        out.append(line(f"รายการที่ {k}", 20, y, 200, y + 24))
        if sums:
            out.append(line(f"{k + 1},200", 400, y, 480, y + 24))
    return out


def spans(objs):
    return [[round(v) for v in o["bbox"][1::2]] for o in objs if o["label"] == "table row"]


def test_a_row_edge_through_a_printed_row_moves_and_a_row_with_two_sums_is_cut():
    canvas = paper(300, 520)
    assert spans(fit_rows_to_print(rows(10, 60, 98, 160), printed(20, 80, 124), canvas)) == [[10, 60], [60, 114], [114, 160]]
    assert spans(fit_rows_to_print(rows(10, 60, 160), printed(20, 80, 124), canvas)) == [[10, 60], [60, 114], [114, 160]]


def test_rows_stay_where_lines_are_drawn_or_columns_do_not_share_their_rows():
    canvas = paper(300, 520)
    for y in (10, 60, 110, 160):
        canvas[y:y + 2] = 0
    given = rows(10, 60, 92, 160)
    assert fit_rows_to_print(given, printed(20, 80, 124), canvas) == given
    assert fit_rows_to_print(given, printed(20, 80, 124) + [line("ข้อความ", 220, 36, 380, 60)], paper(300, 520)) == given


def test_the_items_in_a_box_without_lines_between_them_are_rows_of_their_own():
    """The body of an invoice is ruled above and below only."""
    canvas = paper(300, 520)
    for y in (60, 160):
        canvas[y:y + 2] = 0
    assert spans(fit_rows_to_print(rows(10, 60, 160), printed(20, 80, 124), canvas)) == [[10, 60], [60, 114], [114, 160]]


def test_an_edge_through_a_printed_row_moves_also_where_there_are_no_sums():
    text = [line(t, x, y, x + 150, y + 24) for y in (20, 80, 124) for t, x in (("รายการ", 20), ("หมายเหตุ", 300))]
    assert spans(fit_rows_to_print(rows(10, 60, 98, 160), text, paper(300, 520))) == [[10, 60], [60, 114], [114, 160]]


@pytest.mark.parametrize("sum_", ["฿1,200", "1,200.-", "1,200 บาท", "1,200.00", "-1,200.00", "$1,200", "1,200 THB", "1,200 บ."])
def test_the_ways_a_sum_is_written(sum_):
    text = [line(t, x, y, x + 150, y + 24) for y in (20, 80, 124) for t, x in (("รายการ", 20), (sum_, 330))]
    assert len(spans(fit_rows_to_print(rows(10, 60, 160), text, paper(300, 520)))) == 3


def test_two_sums_in_one_cell_stay_one_row():
    """A salary from "15,000" to "- 18,000", a price in two currencies, a holding with its gain below."""
    for first, second in (("15,000", "- 18,000"), ("$1,200", "42,000 บาท"), ("12,500.00", "+1,250.00")):
        text = [line(t, x, y, x + 150, y + 24) for y, t, x in ((20, "ตำแหน่ง", 20), (20, "เงินเดือน", 330), (80, "พนักงานขาย", 20), (80, first, 330), (110, second, 330),
                                                               (160, "ผู้จัดการ", 20), (160, first, 330), (190, second, 330))]
        assert spans(fit_rows_to_print(rows(10, 60, 145, 225), text, paper(300, 520))) == [[10, 60], [60, 145], [145, 225]]


def test_only_sums_of_their_own_cut_a_row():
    text = [line("รายการที่ 1", 20, 20, 200, 44), line("งวดแรก 1,200", 380, 20, 480, 44), line("รายการที่ 2", 20, 80, 200, 104), line("งวดแรก 1,200", 380, 80, 480, 104),
            line("ต่อจากข้างบน", 20, 124, 200, 148), line("งวดหลัง 2,200", 380, 124, 480, 148)]
    assert spans(fit_rows_to_print(rows(10, 60, 160), text, paper(300, 520))) == [[10, 60], [60, 160]]


# ---------------------------------------------------------------- one more look at a line
class Again:
    """A stand-in recognizer: answers the wider cuts with the given readings."""

    def __init__(self, *answers):
        self.answers, self.flip = answers, "auto"

    def recognize_detailed(self, crops, collect_audit=True):
        return [(t, c, c, None, False) for t, c in self.answers[:len(crops)]]


def read_again(lines, *answers):
    conv = Converter.__new__(Converter)
    conv.rec = Again(*answers)
    conv._read_again_wider(paper(), lines)
    assert conv.rec.flip == "auto"
    return lines


def test_empty_brackets_are_read_again_and_need_two_agreeing_readings():
    assert read_again([line("อัตรา ()", 50, 50, 200, 80)], ("อัตรา (%)", 0.9), ("อัตรา (%)", 0.9))[0]["text"] == "อัตรา (%)"
    assert read_again([line("อัตรา ()", 50, 50, 200, 80)], ("อัตรา (%)", 0.9), ("อัตรา ()", 0.9))[0]["text"] == "อัตรา ()"
    assert read_again([line("อัตรา ()", 50, 50, 200, 80)], ("อัครา (%)", 0.9), ("อัครา (%)", 0.9))[0]["text"] == "อัตรา ()"


def test_a_lone_letter_turned_round_on_an_upright_page_is_read_as_it_stands():
    page = lambda: [line("บรรทัดปกติของหน้า", 50, 50 + 40 * k, 400, 80 + 40 * k) for k in range(5)] + [dict(line("6", 50, 300, 70, 330, 0.9), _flipped=True)]
    out = read_again(page(), ("ง", 0.97), ("ง", 0.96))[-1]
    assert out["text"] == "ง" and not out["_flipped"]
    upside_down = [dict(l, _flipped=True) for l in page()]
    assert read_again(upside_down, ("ง", 0.97), ("ง", 0.96))[-1]["text"] == "6"


def test_the_record_of_a_line_read_again_is_that_of_the_new_reading():
    class Recorded(Again):
        def recognize_detailed(self, crops, collect_audit=True):
            assert collect_audit
            return [(t, c, c, dict(tag=t, conf=c, reasons=[]), False) for t, c in self.answers[:len(crops)]]

    lines = [line("บรรทัดปกติของหน้า", 50, 50 + 40 * k, 400, 80 + 40 * k) for k in range(5)]
    lines.append(dict(line("6", 50, 300, 70, 330, 0.9), _flipped=True, _raw_audit=dict(tag="6", reasons=[]), _crop=np.zeros((3, 3, 3), np.uint8)))
    conv = Converter.__new__(Converter)
    conv.rec = Recorded(("9", 0.97), ("9", 0.65))
    conv._read_again_wider(paper(), lines)
    out = lines[-1]
    assert (out["text"], out["char_confidence"], out["_flipped"]) == ("9", 0.65, False)
    assert out["_crop"].shape[0] > 30
    assert out["_raw_audit"] == dict(tag="9", conf=0.65, reasons=[], read_again={"from": "6", "to": "9", "conf": 0.9})


def read_lower(lines, *answers):
    conv = Converter.__new__(Converter)
    conv.rec = Again(*answers)
    conv._read_again_lower(paper(), lines)
    assert conv.rec.flip == "auto"
    return lines


def swallowed(conf=0.7):
    """A box 90 high whose lower part takes in the 40-high line below it."""
    return [line("ข้อความที่อ่านผิด", 50, 50, 450, 140, conf), line("บรรทัดถัดไปของหน้า", 50, 100, 450, 140)]


def test_a_box_that_takes_in_its_neighbour_is_read_again_from_a_lower_cut():
    out = read_lower(swallowed(), ("ข้อความที่อ่านถูก", 0.95))
    assert out[0]["text"] == "ข้อความที่อ่านถูก" and out[0]["bbox"][3] == 140
    assert out[1]["text"] == "บรรทัดถัดไปของหน้า"


def test_the_lower_cut_counts_only_when_it_is_surer_and_not_much_shorter():
    assert read_lower(swallowed(), ("ข้อความที่อ่านถูก", 0.7))[0]["text"] == "ข้อความที่อ่านผิด"
    assert read_lower(swallowed(), ("ข้อ", 0.99))[0]["text"] == "ข้อความที่อ่านผิด"


def test_lines_that_only_touch_are_not_cut_again():
    apart = [line("บรรทัดแรกของหน้า", 50, 50, 450, 94, 0.7), line("บรรทัดถัดไปของหน้า", 50, 90, 450, 130)]
    assert read_lower(apart, ("ไม่ควรถูกใช้", 0.99))[0]["text"] == "บรรทัดแรกของหน้า"


# ---------------------------------------------------------------- words
def posteriors(chars, *frames):
    """One frame per character with a blank frame after it; each frame a dict {character: probability}."""
    p = np.zeros((2 * len(frames), len(chars)), np.float32)
    p[1::2, 0] = 1.0
    for t, f in enumerate(frames):
        for c, v in f.items():
            p[2 * t, chars.index(c)] = v
    return p


@pytest.fixture(scope="module")
def rescorer():
    return lambda chars: Rescorer(load_lm(), load_words(), chars)


def test_latin_letters_inside_a_thai_word_become_the_thai_letters_seen_behind_them(rescorer):
    chars = ["", "I", "W", "ศ", "เ", "พ", "A", "4", "ก"]
    p = posteriors(chars, {"I": .9, "เ": .05}, {"W": .8, "พ": .1}, {"ศ": .99})
    assert rescorer(chars)(p) == "เพศ"
    assert rescorer(chars)(posteriors(chars, {"I": 1.0}, {"W": .8, "พ": .1}, {"ศ": .99})) is None      # nothing Thai seen there
    assert rescorer(chars)(posteriors(chars, {"A": .9, "เ": .05}, {"4": .99})) is None                 # no Thai letter beside it


def test_a_latin_letter_after_a_whole_thai_word_is_a_label(rescorer):
    chars = ["", "L", "ป", "ล", "า", "ย"]
    read = lambda sure: rescorer(chars)(posteriors(chars, {"ป": .99}, {"ล": .99}, {"า": .99}, {"L": sure, "ย": .05}))
    assert read(.9) is None and read(.4) is None                     # ปลาL: a size, as printed


def test_a_latin_letter_between_two_words_goes_only_when_it_was_hardly_seen(rescorer):
    chars = ["", "s", "ร", "มา", "ดา", "ตา"]
    read = lambda sure, seen: rescorer(chars)(posteriors(chars, {"มา": .99}, {"s": sure, "ร": seen}, {"ดา": .99}))
    assert read(.4, .2) == "มารดา"
    assert read(.9, .05) is None and read(.55, .004) is None


def test_old_spelling_is_left_as_printed(rescorer):
    chars = ["", "เ", "ป", "ป็", "น", "ค", "ว", "า", "ม"]
    word = [{"เ": .99}, {"ป": .87, "ป็": .13}, {"น": .99}, {"ค": .99}, {"ว": .99}, {"า": .99}, {"ม": .99}]
    assert rescorer(chars)(posteriors(chars, *word)) is None
    word[1] = {"ป": .3, "ป็": .29}
    assert rescorer(chars)(posteriors(chars, *word)) in (None, "เป็นความ")
