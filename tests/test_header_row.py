"""The header of a table is a row of its own.

On invoices the table model often joined it to the first item: a cell came out as "จำนวนเงิน 5,332.80" and the item number
stood in the header. The print decides where the header ends, and a real cell over two header rows stays whole."""
import re

import numpy as np
import pytest

from aksonocr_lite.table import TableStructure, grid_to_html, part_header_from_items

COLUMNS = (20, 100, 320, 420, 520, 640)


def obj(label, x0, y0, x1, y1):
    return dict(label=f"table {label}", score=0.9, bbox=[float(x0), float(y0), float(x1), float(y1)])


def text(t, x0, y, x1):
    return dict(text=t, bbox=[float(x0), float(y), float(x1), float(y + 24)])


def printed(y, *cells):
    """One printed row, a text in each of the five columns; None leaves the column empty."""
    return [text(t, a + 8, y, b - 8) for t, a, b in zip(cells, COLUMNS, COLUMNS[1:]) if t]


HEADER = ("ลำดับ", "รายการ", "จำนวน", "ราคาต่อหน่วย", "จำนวนเงิน")
ITEMS = printed(60, "1", "กล่องพัสดุ", "4", "1,333.20", "5,332.80") + printed(110, "2", "เทปใส", "10", "25.00", "250.00")


def table(model_output, lines):
    """What a page gets for this answer of the table model: the texts of each row, and the whole HTML."""
    t = TableStructure.__new__(TableStructure)
    t.pad, t.detect = 0, lambda canvas: model_output
    cells, _ = t(np.full((170, 660, 3), 255, np.uint8), lines)
    html = grid_to_html(cells, lines)
    return [re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r) for r in re.findall(r"<tr>(.*?)</tr>", html)], html


def model(row_edges, *more):
    return ([obj("row", 20, a, 640, b) for a, b in zip(row_edges, row_edges[1:])]
            + [obj("column", a, 0, b, 160) for a, b in zip(COLUMNS, COLUMNS[1:])] + list(more))


WHOLE = [list(HEADER), ["1", "กล่องพัสดุ", "4", "1,333.20", "5,332.80"], ["2", "เทปใส", "10", "25.00", "250.00"]]


def test_cells_predicted_over_header_and_first_item_are_parted():
    """The clean invoices: the rows are right, but the model sees cells that stand over the header and the first item."""
    over = [obj("spanning cell", a, 0, b, 98) for a, b in ((20, 100), (100, 320), (520, 640))]
    rows, html = table(model((0, 48, 98, 160), *over), printed(10, *HEADER) + ITEMS)
    assert rows == WHOLE
    assert "rowspan" not in html


def test_a_row_that_holds_the_header_and_the_first_item_is_cut():
    rows, _ = table(model((0, 98, 160)), printed(10, *HEADER) + ITEMS)
    assert rows == WHOLE


def test_a_header_that_leans_a_little_is_one_row():
    """A photo: the right half of each row stands a third of a line higher than the left half."""
    lines = [dict(l, bbox=[l["bbox"][0], l["bbox"][1] - 11 * (l["bbox"][0] > 300), l["bbox"][2], l["bbox"][3] - 11 * (l["bbox"][0] > 300)])
             for l in printed(14, *HEADER) + ITEMS]
    rows, _ = table(model((0, 48, 98, 160), obj("spanning cell", 20, 0, 100, 98)), lines)
    assert rows == WHOLE


def test_the_first_item_is_no_header():
    _, html = table(model((0, 48, 98, 160), obj("column header", 20, 0, 640, 98)), printed(10, *HEADER) + ITEMS)
    assert html.count("<th>") == 5 and "<td>5,332.80</td>" in html


def test_a_group_title_keeps_its_columns():
    """A wrong cell over two columns and both rows: only the part over the item goes."""
    lines = printed(10, "ลำดับ", "รายการ", None, None, "รวม") + [text("จำนวนและราคา", 330, 10, 510)] + ITEMS
    rows, html = table(model((0, 48, 98, 160), obj("spanning cell", 320, 0, 520, 98)), lines)
    assert rows == [["ลำดับ", "รายการ", "จำนวนและราคา", "รวม"]] + WHOLE[1:]
    assert 'colspan="2"' in html and "rowspan" not in html


def two_header_rows(second):
    """ลำดับ and รายการ stand over both header rows, the second one names the columns of a group."""
    return printed(10, "ลำดับ", "รายการ", None, "จำนวนเงิน", None) + printed(60, None, None, *second) + printed(110, "1", "เทปใส", "10.00", "25.00", "250.00")


@pytest.mark.parametrize("second", [("ค่าวัสดุ", "ค่าแรง", "รวม"), ("1.50", "2.00", "2.50")], ids=["names", "sizes"])
def test_a_cell_over_two_header_rows_stays_whole(second):
    given = model((0, 48, 98, 160), obj("column header", 20, 0, 640, 98), obj("spanning cell", 20, 0, 100, 98),
                  obj("spanning cell", 100, 0, 320, 98), obj("spanning cell", 320, 0, 640, 48))
    assert part_header_from_items(given, two_header_rows(second)) == given
    rows, html = table(given, two_header_rows(second))
    assert rows == [["ลำดับ", "รายการ", "จำนวนเงิน"], list(second), ["1", "เทปใส", "10.00", "25.00", "250.00"]]
    assert html.count('<th rowspan="2">') == 2


def test_a_cell_over_two_header_rows_and_the_first_item_keeps_the_header_rows():
    given = model((0, 48, 98, 160), obj("spanning cell", 20, 0, 100, 160), obj("spanning cell", 100, 0, 320, 98), obj("spanning cell", 320, 0, 640, 48))
    rows, html = table(given, two_header_rows(("ค่าวัสดุ", "ค่าแรง", "รวม")))
    assert rows == [["ลำดับ", "รายการ", "จำนวนเงิน"], ["ค่าวัสดุ", "ค่าแรง", "รวม"], ["1", "เทปใส", "10.00", "25.00", "250.00"]]
    assert html.count('rowspan="2"') == 2


@pytest.mark.parametrize("lines", [
    # the first line of an item over the line with its amounts: nothing stands above the amounts
    printed(10, "1", "กล่องพัสดุ", None, None, None) + printed(60, None, "ขนาดใหญ่", "4", "1,333.20", "5,332.80") + printed(110, "2", "เทปใส", "10", "25.00", "250.00"),
    # one text alone above the first item: a title or a group of items, not a header
    printed(10, None, None, None, None, "จำนวนเงิน") + ITEMS,
    # an amount in the first row: the table has no header
    printed(10, "1", "ปากกา", "2", "10.00", "20.00") + ITEMS,
    # no amounts at all
    printed(10, *HEADER) + printed(60, "1", "กล่องพัสดุ", "4", "ชิ้น", "ครบ") + printed(110, "2", "เทปใส", "10", "ม้วน", "ขาด"),
    # columns that do not share their rows
    printed(10, *HEADER) + printed(24, "1", "กล่องพัสดุ", "4", "1,333.20", "5,332.80") + printed(110, "2", "เทปใส", "10", "25.00", "250.00"),
], ids=["item-of-two-lines", "one-text", "no-header", "no-amounts", "rows-overlap"])
def test_where_the_print_shows_no_header_the_model_is_left_alone(lines):
    given = model((0, 98, 160), obj("column header", 20, 0, 640, 98), obj("spanning cell", 100, 0, 320, 98))
    assert part_header_from_items(given, lines) == given


@pytest.mark.parametrize("amount", ["5,332.80", "745.70", "฿1,200", "1,200.-", "1,200 บาท", "(1,200.00)", "๑,๒๐๐.๕๐", "-1,200.00", "$1,200", "1,200 THB"])
def test_the_ways_an_amount_is_written(amount):
    lines = printed(10, *HEADER) + printed(60, "1", "กล่องพัสดุ", "4", None, amount) + printed(110, "2", "เทปใส", "10", None, amount)
    assert sum(o["label"] == "table row" for o in part_header_from_items(model((0, 98, 160)), lines)) == 3


@pytest.mark.parametrize("other", ["2569", "24.12.2569", "1.5", "4", "02-123-4567"])
def test_years_dates_and_counts_are_no_amounts(other):
    lines = printed(10, *HEADER) + printed(60, "1", "กล่องพัสดุ", "4", None, other) + printed(110, "2", "เทปใส", "10", None, other)
    given = model((0, 98, 160))
    assert part_header_from_items(given, lines) == given
