"""A phrase printed in pale ink all over the page is left out; print stays, also pale print and the same words in full ink.

Pure-python: detector, layout model and recognizer are stand-ins, so no weights are needed."""
import numpy as np
import pytest

from aksonocr_lite.layout import Block
from aksonocr_lite.pipeline import Config, Converter
from aksonocr_lite.watermark import drop_copies, lift_watermark, put_back

OFFICE = "สำนักงานคณะกรรมการกฤษฎีกา"
PALE = 230


def line(text, x0, y0, x1, y1, conf=0.99):
    return dict(text=text, bbox=[float(x0), float(y0), float(x1), float(y1)], confidence=conf, char_confidence=conf,
                poly=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], _flipped=False)


def write(img, l, value, seed):
    """Print: strokes of uneven height and spacing, the same ones for the same seed. Dark ink covers pale ink."""
    x0, y0, x1, y1 = (int(v) for v in l["bbox"])
    rng, x = np.random.default_rng(seed), x0 + 4
    while x < x1 - 6:
        top, foot = rng.integers(4, 14, 2)
        part = img[y0 + top:y1 - foot, x:x + 3]
        np.minimum(part, value, out=part)
        x += int(rng.integers(6, 14))
    return l


def law_page(value=PALE, rows=6, under=True):
    """(picture, lines of print, clear copies of the watermark). With `under`, two lines of print run over copies."""
    img = np.full((1000, 900, 3), 255, np.uint8)
    copies = [write(img, line(OFFICE, x, y, x + 240, y + 40), value, 1) for y in range(140, 140 + 130 * rows, 130) for x in (40, 330, 620)]
    text = [write(img, line(OFFICE, 620, 40, 860, 80), 0, 1)]              # the header: the same words in full ink
    text += [write(img, line(f"ข้อ {k} ข้อความจริงของหน้านี้", 60, 200 + 130 * k, 800, 240 + 130 * k), 0, 10 + k) for k in range(5)]
    if under:
        text += [write(img, line("หมวดหนึ่ง", 60, 148, 560, 188), 0, 30), write(img, line("บททั่วไป", 380, 278, 840, 318), 0, 31)]
        copies = [c for c in copies if c["bbox"][1] not in (140, 270)]
    return img, text, copies


def pale_left(img, box):
    x0, y0, x1, y1 = (int(v) for v in box)
    part = img[y0:y1, x0:x1]
    return int(((part > 200) & (part < 255)).sum())


def test_the_phrase_is_taken_out_also_where_print_runs_over_it():
    img, text, copies = law_page()
    out, mark = lift_watermark(img, text + copies)
    assert mark.text == OFFICE and len(mark.places) == 18 and mark.crossed >= 2
    assert pale_left(img, (0, 0, 900, 1000)) > 10000 and pale_left(out, (0, 0, 900, 1000)) == 0
    assert np.array_equal(out < 100, img < 100)                                        # every stroke of the print is still there


def test_the_picture_that_came_in_is_not_changed():
    img, text, copies = law_page()
    before = img.copy()
    out, _ = lift_watermark(img, text + copies)
    assert out is not img and np.array_equal(img, before)


def test_other_pale_print_on_the_page_stays():
    img, text, copies = law_page()
    note = write(img, line("หมายเหตุสีจาง", 60, 930, 500, 970), PALE, 50)
    before = pale_left(img, note["bbox"])
    out, mark = lift_watermark(img, text + copies + [note])
    assert mark is not None and pale_left(out, note["bbox"]) == before
    assert drop_copies(out, text + [note], mark) == text + [note]


@pytest.mark.parametrize("change", [dict(value=170), dict(rows=2), dict(under=False)])
def test_print_that_is_repeated_stays(change):
    """Grey rather than pale, in two rows only, or with nothing printed over it: buttons, captions, headings of cards."""
    img, text, copies = law_page(**change)
    out, mark = lift_watermark(img, text + copies)
    assert out is img and mark is None


def test_two_rows_are_no_watermark_however_many_copies_they_hold():
    img, text, copies = law_page(rows=2, under=False)
    write(img, dict(copies[0]), 0, 77), write(img, dict(copies[4]), 0, 78)                # print over two of them
    assert lift_watermark(img, text[:1] + text[4:] + copies, repeats=6)[1] is None


def test_a_few_copies_are_no_watermark():
    img, text, copies = law_page()
    assert lift_watermark(img, text + copies, repeats=18)[1] is not None and lift_watermark(img, text + copies, repeats=19)[1] is None


def test_a_page_of_little_more_than_the_phrase_needs_no_print_over_it():
    img, text, copies = law_page(under=False)
    out, mark = lift_watermark(img, text[:3] + copies)
    assert mark is not None and len(mark.places) == 18


def test_hints_beside_the_labels_of_a_form_stay_also_where_they_are_written_over():
    img = np.full((1000, 900, 3), 255, np.uint8)
    labels = [write(img, line(f"ช่องที่ {k} ของแบบ", 40, 60 + 80 * k, 300, 100 + 80 * k), 0, 10 + k) for k in range(10)]
    hints = [write(img, line("กรุณากรอกข้อมูล", 340, 60 + 80 * k, 580, 100 + 80 * k), PALE, 1) for k in range(10)]
    for l in hints[:3]:
        write(img, l, 0, 77)
    out, mark = lift_watermark(img, labels + hints[3:])
    assert out is img and mark is None


def test_a_piece_cut_off_by_the_edge_is_left_out_and_on_record():
    img, text, copies = law_page()
    out, mark = lift_watermark(img, text + copies)
    piece, misread = (write(out, line(t, x, 940, x + 90, 980), PALE, 60) for t, x in (("กฤษฎีกา", 40), ("สำนกงานคณะ", 330)))
    log = []
    assert drop_copies(out, text + [piece, misread], mark, log) == text                # the header in full ink stays
    assert [e["from"] for e in log] == ["กฤษฎีกา", "สำนกงานคณะ"] and all(e["to"] == "" for e in log)


def test_what_only_the_first_reading_found_is_put_back():
    img, text, copies = law_page()
    number = write(img, line("๒๔", 20, 200, 50, 225), 0, 70)
    guess = write(img, line("ขฃ", 20, 330, 50, 355, 0.5), 0, 71)
    out, mark = lift_watermark(img, text + copies)
    assert put_back(out, text + copies + [number, guess], text, mark) == text + [number]
    mixed = dict(text[-1], text="สำบททั่วไปกฤษฎีกา")                                      # stood on the watermark: may hold words of it
    assert put_back(out, text[:-1] + [mixed], text[:-1], mark) == text[:-1]


@pytest.mark.parametrize("joined,first_stays", [
    (line("ข้อ ๙๐๑", 14, 196, 48, 236, 0.90), True),              # less sure than the two lines it is made of
    (line("ข้อ ๙๐ ๑๕", 14, 196, 48, 236, 0.999), False),          # surer
    (line("ข้อ ๙๐๑", 14, 196, 120, 236, 0.90), False),            # holds more than they do
])
def test_where_the_picture_has_not_changed_the_surer_reading_stands(joined, first_stays):
    img, text, copies = law_page()
    text = [l for l in text if l["bbox"][1] != 200]
    img[196:240, :] = 255
    parts = [write(img, line("ข้อ ๙๐", 16, 206, 36, 236, 0.998), 0, 70), write(img, line("๑๕", 34, 196, 54, 222), 0, 71)]
    out, mark = lift_watermark(img, text + copies)
    assert put_back(out, text + copies + parts, text + [joined], mark) == text + (parts if first_stays else [joined])


def test_an_unsure_first_reading_stands_only_against_a_less_sure_second():
    """The page number "- ๒ -", read with 0.89 and then as "- ด -" with 0.80."""
    img, text, copies = law_page()
    number = write(img, line("- ๒ -", 380, 40, 460, 80, 0.89), 0, 72)
    out, mark = lift_watermark(img, text + copies)
    for second, stands in ((dict(number, text="- ด -", char_confidence=0.80), True), (dict(number, text="- ๒-", char_confidence=0.95), False)):
        assert put_back(out, text + copies + [number], text + [second], mark) == text + [number if stands else second]
    assert put_back(out, text + copies + [number], text, mark) == text                    # nothing there now: it may be a scrap


# ---------------------------------------------------------------- in the page step
def converter(first, second, img, **cfg):
    """A Converter that reads `first` on the page `img` and `second` on any other picture."""
    conv = object.__new__(Converter)
    conv.cfg = Config(rotate=False, dewarp=False, tables=False, lm=False, dotted_blanks=False, raised_numbers=False, audit_ink_loss=False, audit_glare=False,
                      audit_slip_qr=False, **cfg)
    conv.layout = lambda page: [Block("text", 0.97, [0.0, 0.0, 900.0, 1000.0], 0)]
    conv.det = conv.table_det = lambda page, unclip_ratio=None: []
    conv.verifier = conv.page_ori = conv.dewarper = conv.tatr = conv._last_table_carry = None
    conv._recognize_quads = lambda page, quads, keep_crops=False, empty_drops=None: [dict(l) for l in (first if page is img else second)]
    return conv


def test_the_page_is_read_again_without_its_watermark():
    img, text, copies = law_page()
    mixed = [dict(l, text="สำนักง" + l["text"] + "ฤษฎีกา") if "หมวด" in l["text"] else l for l in text]
    number = write(img, line("๒๔", 20, 200, 50, 225), 0, 70)                             # found only the first time
    conv = converter(mixed + copies + [number], text, img, audit=True)
    page = conv.page(img)
    assert page.markdown.count(OFFICE) == 1 and "ฤษฎีกา" not in page.markdown.replace(OFFICE, "") and "หมวดหนึ่ง" in page.markdown and "๒๔" in page.markdown
    marks = [s for s in page.audit_issues if s.kind == "watermark"]
    assert len(marks) == 1 and OFFICE in marks[0].message and "18 times" in marks[0].message
    assert conv.picture(img, page) is img                                              # whoever looks at the page sees it as printed


def test_the_layout_of_the_second_reading_is_that_of_the_page_without_its_watermark():
    img, text, copies = law_page()
    conv, seen = converter(text + copies, text, img), []
    blocks = conv.layout
    conv.layout = lambda page: seen.append(page) or blocks(page)
    conv.page(img)
    assert len(seen) == 2 and seen[0] is img
    assert pale_left(img, copies[0]["bbox"]) > 0 and pale_left(seen[1], copies[0]["bbox"]) == 0


def test_the_watermark_is_kept_on_request():
    img, text, copies = law_page()
    page = converter(text + copies, text, img, skip_watermark=False).page(img)
    assert page.markdown.count(OFFICE) == 1 + len(copies)


def test_a_page_without_a_watermark_is_read_once():
    img, text, _ = law_page(rows=0, under=False)
    conv, seen = converter(text, [], img), []
    read = conv._recognize_quads
    conv._recognize_quads = lambda page, *a, **k: seen.append(page) or read(page, *a, **k)
    assert OFFICE in conv.page(img).markdown and len(seen) == 1 and seen[0] is img
