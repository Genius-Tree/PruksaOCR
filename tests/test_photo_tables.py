"""Tables on photographed pages: `tables="sure"` makes one only where its rows stand as they are printed.

The table model often glues rows of a photo together (the header to the first item, two items of a curled till receipt to each
other), while the plain lines of the same page have every item beside its price. No weights are needed here: the readers are stubs."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from aksonocr_lite.layout import Block
from aksonocr_lite.pipeline import Config, Converter
from aksonocr_lite.router import route_document_pre
from aksonocr_lite.table import rows_as_printed

COLS = [0, 200, 300, 400, 500]
HEAD = ["รายการ", "จำนวน", "ราคา", "รวมเงิน"]
ITEMS = [["กระดาษ", "2", "10.00", "20.00"], ["ปากกา", "3", "5.00", "15.00"], ["แฟ้ม", "1", "40.00", "40.00"]]


def _lines(rows, pitch=40):
    return [dict(text=t, bbox=[COLS[c] + 5.0, r * pitch + 8.0, COLS[c + 1] - 5.0, r * pitch + 32.0])
            for r, row in enumerate(rows) for c, t in enumerate(row) if t]


def _grid(edges, cols=COLS):
    return [dict(bbox=[float(x0), float(y0), float(x1), float(y1)], row=r, col=c, rowspan=1, colspan=1, is_header=r == 0)
            for r, (y0, y1) in enumerate(zip(edges, edges[1:])) for c, (x0, x1) in enumerate(zip(cols, cols[1:]))]


def test_a_grid_that_follows_the_print_is_kept():
    assert rows_as_printed(_grid([0, 40, 80, 120, 160]), _lines([HEAD] + ITEMS))


def test_a_header_glued_to_the_first_item_is_refused():
    assert not rows_as_printed(_grid([0, 80, 120, 160]), _lines([HEAD] + ITEMS))


def test_two_items_in_one_row_are_refused():
    assert not rows_as_printed(_grid([0, 40, 120, 160]), _lines([HEAD] + ITEMS))


def test_two_sums_in_one_cell_across_rows_are_refused():
    """What the table model did to a photographed exam page: the last column came out as one cell, '70,493 44,491 26,202'."""
    cells = [c for c in _grid([0, 40, 80, 120, 160]) if not (c["col"] == 3 and c["row"] > 1)]
    for c in cells:
        if c["col"] == 3 and c["row"] == 1:
            c["rowspan"], c["bbox"][3] = 3, 160.0
    assert not rows_as_printed(cells, _lines([HEAD] + ITEMS))


def test_a_price_in_the_row_of_the_next_item_is_refused():
    """A curled sheet: under the header, the right end of every printed row lies one row further down in the grid."""
    edges, late = [0, 40, 80, 120, 160, 164], [0, 40, 44, 84, 124, 164]
    cells = [c for c in _grid(edges) if c["col"] < 3] + [c for c in _grid(late) if c["col"] == 3]
    assert rows_as_printed(_grid(edges), _lines([HEAD] + ITEMS))
    assert not rows_as_printed(cells, _lines([HEAD] + ITEMS))


def test_a_first_row_with_one_cell_names_no_columns():
    assert not rows_as_printed(_grid([0, 40, 80, 120, 160]), _lines([["ขอบคุณที่ใช้บริการ", "", "", ""]] + ITEMS))


@pytest.mark.parametrize("price", ["20.00", "20.00V", "1,250", "20,00"])
def test_a_till_receipt_has_no_row_of_column_names(price):
    rows = [["กระดาษ", "", "", price]] + ITEMS[1:]
    assert not rows_as_printed(_grid([0, 40, 80, 120]), _lines(rows))


def test_years_may_name_the_columns_and_text_may_wrap():
    rows = [["ภูมิภาค", "2560", "2561", "2562"]] + ITEMS
    assert rows_as_printed(_grid([0, 40, 80, 120, 160]), _lines(rows))
    wrapped = [HEAD, ITEMS[0], ["ชนิดหนา", "", "", ""], ITEMS[1]]              # the name of the first item goes on below it
    assert rows_as_printed(_grid([0, 40, 120, 160]), _lines(wrapped))


def test_no_grid_to_speak_of_is_refused():
    lines = _lines([HEAD] + ITEMS)
    assert not rows_as_printed([], lines)
    assert not rows_as_printed(_grid([0, 40, 80, 120, 160], cols=[0, 500]), lines)       # one column
    assert not rows_as_printed(_grid([0, 160]), lines)                                 # one row
    assert not rows_as_printed(_grid([0, 40, 80]), [])


def _converter(tables, grids):
    """A page of a title and one table block per entry of `grids` (its row edges), 200 pixels apart; nothing neural."""
    class Rec:
        second = analyzer = None

    conv = object.__new__(Converter)
    conv.cfg = Config(rotate=False, dewarp=False, audit=False, tables=tables, reading_order="rows", table_ocr=False,
                      table_dashes=False, dotted_blanks=False, line_image=False, timings=False)
    top = [100 + 200 * n for n in range(len(grids))]
    conv.layout = lambda img: [Block("text", 0.99, [0.0, 10.0, 500.0, 60.0], 0)] + [
        Block("table", 0.99, [0.0, float(y), 500.0, y + 160.0], n + 1) for n, y in enumerate(top)]
    page = [dict(text="ใบแจ้งหนี้", bbox=[5.0, 20.0, 200.0, 50.0])]
    for y in top:
        page += [dict(l, bbox=[l["bbox"][0], l["bbox"][1] + y, l["bbox"][2], l["bbox"][3] + y]) for l in _lines([HEAD] + ITEMS)]
    for l in page:
        x0, y0, x1, y1 = l["bbox"]
        l.update(poly=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]], confidence=0.99, char_confidence=0.99)
    conv.det = conv.table_det = lambda img, unclip_ratio=None: []
    conv._recognize_quads = lambda *a, **k: [dict(l) for l in page]
    conv.rec, conv.verifier, conv.page_ori, conv.dewarper, conv._last_table_carry = Rec(), None, None, None, None
    left = []

    def tatr(crop, lines=None):
        if not left:
            left.extend(grids)
        return _grid(left.pop(0)), 1.0

    conv.tatr = tatr if tables else None
    return conv


GOOD, GLUED = [0, 40, 80, 120, 160], [0, 80, 120, 160]


def _read(tables, grids):
    return _converter(tables, grids).page(np.full((120 + 200 * len(grids), 520, 3), 255, np.uint8)).markdown


def test_sure_makes_the_same_table_as_true_where_the_rows_are_right():
    assert "<table>" in _read("sure", [GOOD])
    assert _read("sure", [GOOD]) == _read(True, [GOOD])


def test_sure_reads_as_without_tables_where_the_rows_are_wrong():
    assert "<table>" in _read(True, [GLUED])
    assert _read("sure", [GLUED]) == _read(False, [GLUED])


def test_one_doubtful_table_leaves_the_whole_page_as_lines():
    """The site prints a page with a table block by block: the refused table beside a good one would lose its rows there."""
    assert _read("sure", [GOOD, GLUED]) == _read(False, [GOOD, GLUED])


def test_tables_option_rejects_a_string_that_would_mean_always():
    assert Config().tables is True
    for typo in ("Sure", "auto", "off"):
        with pytest.raises(ValueError, match="unsupported tables"):
            Config(tables=typo)


def _sheet_on_desk(w, h, sheet_w, sheet_h):
    img = np.full((h, w, 3), 45, np.uint8)
    x, y = (w - sheet_w) // 2, (h - sheet_h) // 2
    cv2.rectangle(img, (x, y), (x + sheet_w, y + sheet_h), (240, 240, 240), -1)
    return img


def test_photographed_sheets_ask_for_sure_tables_and_cards_for_none():
    sheet = route_document_pre(_sheet_on_desk(900, 800, 620, 500), check_qr=False)
    assert (sheet.pre_doc_hint, sheet.tables, sheet.cell_recovery) == ("mobile_photo", "sure", False)
    card = route_document_pre(_sheet_on_desk(800, 600, 476, 300), check_qr=False)
    assert (card.pre_doc_hint, card.tables) == ("id_card", False)
