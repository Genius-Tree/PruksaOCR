"""Dotted blanks of a form are found, counted and put back; dotted rules under text, ornaments and tints are not blanks.

Pure-python: no model weights needed."""
import cv2
import numpy as np

import pytest

from aksonocr_lite.blanks import add_dotted_blanks, find_dot_rows, put_dots


def paper(h=400, w=1200):
    return np.full((h, w, 3), 255, np.uint8)


def dots(img, x, y, n, step=12, r=2):
    for k in range(n):
        cv2.circle(img, (x + k * step, y), r, (0, 0, 0), -1, cv2.LINE_AA)
    return x + (n - 1) * step


def word(img, text, x0, y0, x1, y1):
    x, k = x0 + 2, 0
    while x < x1 - 4:                                              # letters like ก, not all of one width
        w = 9 + 3 * (k % 3)
        cv2.polylines(img, [np.array([[x, y1 - 10], [x, y0 + 12], [x + w, y0 + 12], [x + w, y1 - 10]])], False, (0, 0, 0), 2)
        x, k = x + w + 6, k + 1
    return dict(text=text, bbox=[float(x0), float(y0), float(x1), float(y1)], poly=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                confidence=0.99, char_confidence=0.99, _flipped=False)


def never(crops):
    raise AssertionError("nothing to read here")


def texts(lines):
    return [l["text"] for l in lines]


def date_row(img, y=100):
    a = word(img, "วันที่", 50, y, 130, y + 50)
    dots(img, 145, y + 38, 10)
    b = word(img, "เดือน", 270, y, 350, y + 50)
    end = dots(img, 365, y + 38, 24)
    return [a, b], end


def test_blanks_between_the_words_of_a_date_go_to_the_word_before_them():
    img = paper()
    lines, end = date_row(img)
    out = add_dotted_blanks(img, lines, never)
    assert texts(out) == ["วันที่ " + "." * 10, "เดือน " + "." * 24]
    assert abs(out[1]["bbox"][2] - end) <= 2 and abs(out[1]["poly"][1][0] - end) <= 2
    assert texts(lines) == ["วันที่", "เดือน"]                                  # the lines given are not changed


def test_a_blank_before_a_word_and_a_short_reading_of_one():
    img = paper()
    dots(img, 60, 138, 30)
    after = word(img, "ผู้รับเงิน", 430, 100, 560, 150)
    assert texts(add_dotted_blanks(img, [after], never)) == ["." * 30 + " ผู้รับเงิน"]
    img = paper()
    before = word(img, "ลงชื่อ..", 50, 100, 160, 150)
    dots(img, 170, 138, 20)
    assert texts(add_dotted_blanks(img, [before], never)) == ["ลงชื่อ " + "." * 20]


def test_dots_read_with_the_words_are_not_given_twice():
    img = paper()
    lines, _ = date_row(img)
    lines[0]["text"], lines[1]["text"] = "วันที่.", "...เดือน .."
    speck = dict(lines[0], text=". ..", bbox=[180.0, 100.0, 230.0, 150.0])
    assert texts(add_dotted_blanks(img, lines + [speck], never)) == ["วันที่ " + "." * 10, "เดือน " + "." * 24]
    lines[0]["text"], lines[1]["text"] = "พ.ศ.", "โทร."
    assert texts(add_dotted_blanks(img, lines, never)) == ["พ.ศ. " + "." * 10, "โทร. " + "." * 24]


def test_a_blank_inside_a_line_is_filled_between_the_pieces_read_again():
    img = paper()
    l = word(img, "ข้าพเจ้า. .ตำแหน่ง", 50, 100, 210, 150)
    img[100:150, 210:] = 255
    dots(img, 225, 138, 20)
    word(img, "", 470, 100, 640, 150)
    l["bbox"][2], l["poly"][1][0], l["poly"][2][0] = 640.0, 640, 640
    seen = []

    def read(crops):
        seen.extend(c.shape[1] for c in crops)
        return [("ข้าพเจ้า", 0.99), ("ตำแหน่ง", 0.99)]

    assert texts(add_dotted_blanks(img, [l], read)) == ["ข้าพเจ้า " + "." * 20 + " ตำแหน่ง"]
    assert len(seen) == 2 and max(seen) < 200
    assert texts(add_dotted_blanks(img, [l], lambda crops: [("ขเ", 0.5), ("นง", 0.5)])) == ["ข้าพเจ้า. .ตำแหน่ง"]   # the words must stay the same


def test_a_row_to_write_on_is_a_line_of_its_own_and_an_ornament_is_not():
    img = paper()
    lines, _ = date_row(img)
    dots(img, 50, 238, 60)
    out = add_dotted_blanks(img, lines, never)
    assert texts(out)[2:] == ["." * 60] and out[2]["bbox"][1] < 238 < out[2]["bbox"][3]
    img = paper()
    title = word(img, "ประกาศ", 400, 100, 700, 150)
    dots(img, 450, 238, 16)
    assert texts(add_dotted_blanks(img, [title], never)) == ["ประกาศ"]
    dots(img, 400, 338, 26)
    assert texts(add_dotted_blanks(img, [title], never)) == ["ประกาศ"]


def test_a_dotted_rule_with_text_on_it_is_no_blank():
    img = paper()
    head = word(img, "ส่วนราชการ", 50, 100, 200, 150)
    typed = word(img, "สำนักงานเลขานุการ", 240, 90, 620, 140)
    dots(img, 215, 142, 70)
    assert texts(add_dotted_blanks(img, [head, typed], never)) == ["ส่วนราชการ", "สำนักงานเลขานุการ"]


def test_a_fine_rule_and_one_at_half_height_are_no_blanks():
    img = paper()
    lines, _ = date_row(img)
    dots(img, 720, 138, 150, step=3, r=1)
    after = word(img, "ข้อความ", 700, 200, 860, 250)
    dots(img, 400, 222, 24)
    assert texts(add_dotted_blanks(img, lines + [after], never)) == ["วันที่ " + "." * 10, "เดือน " + "." * 24, "ข้อความ"]


def test_the_rest_of_a_rule_that_text_stands_on_is_no_blank():
    img = paper()
    line = word(img, "ส่วนราชการ สำนัก", 50, 100, 400, 150)        # the letters end at y = 140
    dots(img, 412, 145, 40, step=9)
    assert find_dot_rows(img, 50) == []
    assert texts(add_dotted_blanks(img, [line], never)) == ["ส่วนราชการ สำนัก"]
    img = paper()
    word(img, "ลงชื่อ", 50, 100, 400, 150)
    dots(img, 412, 138, 40, step=9)                                # level with the foot of the letters
    assert len(find_dot_rows(img, 50)) == 1


def test_a_rule_that_was_written_on_is_no_blank():
    img = paper()
    line = word(img, "อาคาร 32 ชั้น", 300, 100, 640, 150)            # the letters end at y = 140
    dots(img, 100, 139, 80, step=11)
    assert find_dot_rows(img, 50) == []
    assert texts(add_dotted_blanks(img, [line], never)) == ["อาคาร 32 ชั้น"]


def test_the_short_rows_of_a_filled_in_form_are_no_blanks_either():
    def form(filled):
        img = paper(700)
        for k in range(filled):
            word(img, "", 300, 100 + 80 * k, 640, 150 + 80 * k)
            dots(img, 100, 139 + 80 * k, 80, step=11)
        dots(img, 100, 639, 30, step=11)
        return find_dot_rows(img, 50)
    assert form(4) == []
    assert [r[3] for r in form(1)] == [30]


def test_squared_paper_and_the_dotted_lines_of_a_drawing_are_no_blanks():
    img = paper()
    for y in range(20, 400, 35):
        dots(img, 10, y, 33, step=35)
    line = word(img, "หัวข้อ", 50, 100, 200, 150)
    assert find_dot_rows(img, 50) == []
    assert texts(add_dotted_blanks(img, [line], never)) == ["หัวข้อ"]


def test_tints_and_three_dots_are_left_alone():
    img = paper()
    a = word(img, "ข้อความ", 50, 100, 200, 150)
    for y in range(200, 390, 12):
        dots(img, 60, y, 60)
    dots(img, 215, 138, 3)
    assert find_dot_rows(img, 50) == [] and texts(add_dotted_blanks(img, [a], never)) == ["ข้อความ"]


def test_in_a_table_a_blank_stays_in_its_cell_and_a_dotted_rule_is_none():
    img = paper()
    a = word(img, "สนง.จังหวัด", 50, 100, 200, 150)
    dots(img, 214, 138, 15)
    b = word(img, "ผู้อนุมัติ", 50, 200, 200, 250)
    dots(img, 290, 238, 15)
    dots(img, 20, 290, 95)
    out = add_dotted_blanks(img, [a, b], never, [dict(bbox=[0, 60, 1200, 320])])
    assert texts(out) == ["สนง.จังหวัด " + "." * 15, "ผู้อนุมัติ", "." * 15]


def test_a_dot_lost_in_the_scan_is_counted():
    img = paper()
    a = word(img, "ชื่อ", 50, 100, 130, 150)
    dots(img, 145, 138, 12)
    dots(img, 145 + 13 * 12, 138, 12)
    assert texts(add_dotted_blanks(img, [a], never)) == ["ชื่อ " + "." * 25]


# ---------------------------------------------------------------- nothing but dots may change
@pytest.mark.parametrize("text,pieces,counts,result", [
    ("Scan to file ...... .75 baht", ["Scan to file", ".75 baht"], [6], "Scan to file ...... .75 baht"),
    ("Scan to file ......75 baht", ["Scan to file", "75 baht"], [6], "Scan to file ...... 75 baht"),
    (".5 กก. ...... บาท", [".5 กก.", "บาท"], [6], ".5 กก. ...... บาท"),
    ("โทร. 02-......... ต่อ", ["โทร. 02", "ต่อ"], [9], "โทร. 02- ......... ต่อ"),
    ("ที่ อว ๐๖๑๕/..", ["ที่ อว ๐๖๑๕", ""], [9], "ที่ อว ๐๖๑๕/........."),
    ("ที่ อว ๐๖๑๕/..", ["ที่ อว ๐๖๑๕/", ""], [9], "ที่ อว ๐๖๑๕/........."),
    ("ที่ อว ๐๖๑๕/.-.", ["ที่ อว ๐๖๑๕", ""], [9], "ที่ อว ๐๖๑๕/........."),
    ("ที่ อว ๐๖๑๕/---", ["ที่ อว ๐๖๑๕", ""], [9], "ที่ อว ๐๖๑๕/........."),
    ("ที่ อว ๐๖๑๕/............/2567", ["ที่ อว ๐๖๑๕", "/2567"], [12], "ที่ อว ๐๖๑๕/............ /2567"),
    ("ที่ อว ๐๖๑๕/............/2567", ["ที่ อว ๐๖๑๕", "12567"], [12], "ที่ อว ๐๖๑๕/............ /2567"),
    ("บัญชี/.. เลขที่", ["บัญชี/", "เลขที่"], [9], "บัญชี/......... เลขที่"),
    ("วันที่ ../../..", ["วันที่", "", "/", ""], [6, 6, 6], None),
    ("เลขที่ 5---- หมู่", ["เลขที่ 5", "หมู่"], [9], "เลขที่ 5 ......... หมู่"),
    ("ภายใน ...7... วัน", ["ภายใน", "7", "วัน"], [12, 13], "ภายใน ............ 7 ............. วัน"),        # filled in: the digit stays
    ("ภายใน ...7... วัน", ["ภายใน", "1", "วัน"], [12, 13], "ภายใน ............ 7 ............. วัน"),        # and stays what it was read as first
    ("ภายใน ...7... วัน", ["ภายใน", "", "วัน"], [12, 13], None),                                          # not found again: the line stays
    ("เวลา ...-... น.", ["เวลา", "-", "น."], [8, 8], "เวลา ........ - ........ น."),
    ("วันที่ ../../..", ["วันที่", "/", "/", ""], [6, 6, 6], "วันที่ ...... / ...... / ......"),
    ("ส่วนลด ... 1%", ["ส่วนลด", "1"], [20], "ส่วนลด .................... 1%"),                              # a sign the second look misses
    ("พ.ศ...... โทร", ["พ.ศ.", "โทร"], [9], "พ.ศ. ......... โทร"),                                          # the full stop of an abbreviation
    ("ข้าพเจ้า--~ ตำแหน่ง", ["ข้าพเจ้า", "ตำแหน่ง"], [20], "ข้าพเจ้า .................... ตำแหน่ง"),              # what a row of dots is misread as
    ("ราคา......1,250 บาท", ["ราคา", ".1,250 บาท"], [7], "ราคา ....... 1,250 บาท"),                         # the last dot of the row, not a point
    ("พ.ศ. ......2567", ["พ.ศ.", ".2567"], [7], "พ.ศ. ....... 2567"),
    ("ราคา ........50 บาท", ["ราคา", "...50 บาท"], [7], "ราคา ....... 50 บาท"),
    ("ราคา ........50 บาท", ["ราคา", ".50 บาท"], [7], "ราคา ....... .50 บาท"),
    ("อายุ....................35 ปี", ["อายุ.............", "35 ปี"], [6], None),                                 # twenty were read, six were found
    ("จำนวน..................12 คน", ["จำนวน", "", "12 คน"], [6, 5], None),
    ("จำนวน..................12 คน", ["จำนวน", "", "12 คน"], [6, 9], "จำนวน ......  ......... 12 คน"),              # two rows in one gap count together
    ("รวมเงิน 1,250.75 บาท", ["ชื่อ", "สกุล"], [9], None),                                                  # other words: another place
])
def test_the_counted_dots_go_between_the_letters_that_were_read(text, pieces, counts, result):
    got = put_dots(text, pieces, counts)
    assert got == result
    assert got is None or "".join(c for c in got if c not in ". -~") == "".join(c for c in text if c not in ". -~")


def test_a_mark_written_between_two_rows_of_dots_keeps_them_apart():
    img = paper()
    a = word(img, "เลขที่", 50, 100, 130, 150)
    end = dots(img, 145, 138, 10)
    dots(img, end + 30, 138, 10)
    assert sorted(r[3] for r in find_dot_rows(img, 50)) == [21]                    # one dot lost in the scan
    cv2.line(img, (end + 12, 134), (end + 20, 112), (0, 0, 0), 3)                  # a stroke of the pen
    assert sorted(r[3] for r in find_dot_rows(img, 50)) == [10, 10]
    assert "21" not in texts(add_dotted_blanks(img, [a], never))[0] and "." * 21 not in texts(add_dotted_blanks(img, [a], never))[0]


@pytest.mark.parametrize("read,kept", [("..1,250.75 บาท", "1,250.75 บาท"), (".5 กก.", ".5 กก."), (" .50", ".50"), ("...เดือน", "เดือน"), (". เดือน", "เดือน")])
def test_dots_read_at_the_head_of_what_follows_a_blank(read, kept):
    img = paper()
    a = word(img, "รวม", 50, 100, 130, 150)
    end = dots(img, 145, 138, 20)
    b = word(img, read, end + 16, 100, end + 180, 150)
    b["bbox"][0], b["poly"][0][0], b["poly"][3][0] = float(end - 20), end - 20, end - 20      # its box takes in the last dots
    out = add_dotted_blanks(img, [a, b], never)
    assert texts(out) == ["รวม " + "." * 20, kept]
    if kept != read:                                                               # the dots left its box as well
        assert out[1]["bbox"][0] >= end and out[1]["_read_poly"] == b["poly"]


def test_a_second_blank_after_a_word_leaves_the_first_one_as_it_is():
    img = paper()
    a = word(img, "วันที่", 50, 100, 130, 150)
    end = dots(img, 145, 138, 12)
    cv2.line(img, (end + 14, 142), (end + 26, 108), (0, 0, 0), 3)                  # "/", which the detector left out
    dots(img, end + 42, 138, 9)
    out = texts(add_dotted_blanks(img, [a], never))
    assert out[0].startswith("วันที่ " + "." * 12) and sum(t.count(".") for t in out) == 21


def test_a_row_right_under_a_text_is_its_rule_and_one_with_room_above_it_is_to_write_on():
    for foot, blanks in ((8, 0), (20, 0), (48, 5)):                                # line height 50: 0.16, 0.4 and 0.96 of it
        img = paper(700)
        lines = []
        for k in range(5):
            lines.append(word(img, f"ข้อ {'กขคงจ'[k]}", 50, 40 + 120 * k, 400, 90 + 120 * k))
            dots(img, 50, 90 + foot + 120 * k, 60)
        lines += [word(img, "ราคา", 900, 40, 980, 90)]
        dots(img, 990, 78, 12)
        dots(img, 1000, 198, 12)
        out = [t for t in texts(add_dotted_blanks(img, lines, never)) if not set(t) - {"."}]
        assert out == ["." * 60] * blanks


def test_specks_all_over_a_picture_are_no_blank():
    rng = np.random.default_rng(5)
    img = paper(1200, 1600)
    lines, _ = date_row(img)
    for x, y in zip(rng.integers(0, 1590, 9000), rng.integers(200, 1190, 9000)):
        img[y:y + 3, x:x + 3] = 0
    assert texts(add_dotted_blanks(img, lines, never)) == ["วันที่", "เดือน"]


def test_a_tint_of_dots_does_not_hide_the_blanks_of_the_page():
    """A shaded box of a form, turned into dots by a black-and-white scan."""
    img = paper(900)
    lines, _ = date_row(img)
    img[400:560, 60:900][np.random.default_rng(3).random((160, 840)) < 0.08] = 0
    assert texts(add_dotted_blanks(img, lines, never)) == ["วันที่ " + "." * 10, "เดือน " + "." * 24]


@pytest.mark.parametrize("rise", [0.0, 0.015, -0.015])
def test_on_a_tilted_page_a_row_to_write_on_is_told_from_a_rule_by_the_outline_of_the_text(rise):
    """The upright box of a tilted line reaches further down than the line itself."""
    img = paper(760)
    lines = []
    for k in range(3):
        y = 100 + 200 * k
        l = word(img, "ความเห็น", 50, y, 350, y + 50)
        l["poly"] = [[50, y], [350, y + 300 * rise], [350, y + 50 + 300 * rise], [50, y + 50]]
        l["bbox"] = [50.0, y + min(0.0, 300 * rise), 350.0, y + 50 + max(0.0, 300 * rise)]
        lines.append(l)
        for n in range(60):
            cv2.circle(img, (50 + 12 * n, round(y + 74 + 12 * n * rise)), 2, (0, 0, 0), -1, cv2.LINE_AA)      # 0.48 of the height below
    assert sum(set(t) == {"."} for t in texts(add_dotted_blanks(img, lines, never))) == 3


def test_the_blanks_of_a_grainy_photo_are_found():
    rng = np.random.default_rng(5)
    img = paper(1200, 1600)
    img[:] = 215
    lines, _ = date_row(img)
    noisy = np.clip(img.astype(np.float32) + rng.normal(0, 14, img.shape[:2])[..., None], 0, 255).astype(np.uint8)
    assert texts(add_dotted_blanks(noisy, lines, never)) == ["วันที่ " + "." * 10, "เดือน " + "." * 24]


def test_a_blank_ends_where_the_next_box_of_the_row_begins():
    """A digit written on the blank keeps the box to its left from running over it: two that overlap would be two rows."""
    img = paper()
    a = word(img, "จำนวน", 50, 100, 170, 150)
    dots(img, 185, 138, 40)
    cv2.rectangle(img, (420, 104), (436, 130), (0, 0, 0), 2)
    digit = dict(a, text="5", bbox=[418.0, 102.0, 438.0, 132.0], poly=[[418, 102], [438, 102], [438, 132], [418, 132]])
    out = add_dotted_blanks(img, [a, digit], never)
    assert "5" in texts(out) and out[0]["bbox"][2] <= 418


def test_the_blanks_inside_a_line_are_taken_from_left_to_right():
    """Two rows of dots of one line, the right one a pixel or two higher."""
    img = paper()
    a = word(img, "เลขที่ .. หมู่ .. ซอย", 50, 100, 1000, 150)
    img[96:156, 200:500] = 255
    img[96:156, 620:900] = 255
    dots(img, 210, 139, 24)
    dots(img, 630, 133, 22)
    seen = []

    def read(crops):
        seen.extend(c.shape[1] for c in crops)
        return list(zip(["เลขที่", "หมู่", "ซอย"], [0.99] * 3))

    assert texts(add_dotted_blanks(img, [a], read)) == ["เลขที่ " + "." * 24 + " หมู่ " + "." * 22 + " ซอย"] and len(seen) == 3


def test_the_slashes_of_a_date_stay_where_they_are_although_too_narrow_to_be_read_again():
    img = paper()
    a = word(img, "วันที่............/............/2567", 50, 100, 640, 150)
    img[96:156, 140:560] = 255
    end = dots(img, 150, 138, 12)
    cv2.line(img, (end + 9, 146), (end + 13, 108), (0, 0, 0), 2)
    dots(img, end + 22, 138, 12)

    def read(crops):
        assert len(crops) == 2                                                      # the gap with the slash is not read
        return [("วันที่", 0.99), ("12567", 0.99)]                                 # a slash read as a one

    assert texts(add_dotted_blanks(img, [a], read)) == ["วันที่ " + "." * 12 + " / " + "." * 12 + " /2567"]


def test_letters_whose_feet_meet_the_step_of_the_dots_are_not_on_a_rule():
    """The upright strokes of Thai letters stand on the foot line, some of them as far apart as the dots of the blank."""
    img = paper()
    dots(img, 400, 138, 20, step=11)
    for k in range(1, 13):
        img[112:140, 399 - 11 * k:402 - 11 * k] = 0
    img[112:115, 268:392] = 0
    assert [r[3] for r in find_dot_rows(img, 50)] == [20]
