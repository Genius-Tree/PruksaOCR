"""Correct tables that the arithmetic check used to warn about, and wrong ones it must go on finding.

A page with `table_math_mismatch` or `table_row_math_mismatch` is shown with a red warning and read again by a slower
model, so a warning about a correct table costs time and trust. Each layout here was met in a real document and is
rebuilt with made-up figures. The same layouts with one figure changed keep the check honest: silence is easy.
"""
import pytest

from aksonocr_lite.audit import audit_table_arithmetic, extract_table_continuation_state

BBOX = [0.0, 0.0, 900.0, 400.0]


def table(*rows):
    """Rows of cells; a (text, n) cell spans n columns."""
    out = []
    for i, row in enumerate(rows):
        tag = "th" if i == 0 else "td"
        cells = [c if isinstance(c, tuple) else (c, 1) for c in row]
        out.append("".join(f"<{tag}" + (f' colspan="{n}"' if n > 1 else "") + f">{t}</{tag}>" for t, n in cells))
    return "<table>" + "".join(f"<tr>{r}</tr>" for r in out) + "</table>"


def kinds(html, **kw):
    return {i.kind for i in audit_table_arithmetic(html, BBOX, **kw)}


INVOICE = [
    ["ลำดับ", "รายการ", "จำนวน", "ราคาต่อหน่วย", "จำนวนเงิน"],
    ["1", "กระดาษ", "12", "105.50", "1,266.00"],
    ["2", "หมึกพิมพ์", "3", "890.00", "2,670.00"],
    ["3", "แฟ้มเอกสาร", "25", "38.00", "950.00"],
]
BUDGET = [
    ["ตัวชี้วัด/แหล่งเงิน", "หน่วยนับ", "ปี 2566", "ปี 2567"],
    ["เชิงปริมาณ : ผู้เข้าอบรม", "ราย", "200", "250"],
    ["เชิงคุณภาพ : ความพึงพอใจ", "ร้อยละ", "80", "85"],
    ["รวมทั้งสิ้น", "ล้านบาท", "46.4740", "55.1230"],
    ["- งบดำเนินงาน", "ล้านบาท", "31.2510", "40.0230"],
    ["- งบลงทุน", "ล้านบาท", "15.2230", "15.1000"],
]

# name -> (correct table, [(figure, the same figure misread)]): silent as it is, a warning with any of the changes
LAYOUTS = {
    "a note beside an item says รวมเป็นเงิน": (
        table(
            ["ลำดับ", "รายการ", "ค่าใช้จ่าย (บาท)", "รายละเอียด"],
            ["๑", "ค่าวิทยากร", "๗,๒๐๐", "๒ วัน"],
            ["๒", "ค่าอาหารว่าง", "๑,๗๕๐", "๕๐ คน รวมเป็นเงิน ๑,๗๕๐ บาท"],
            ["๓", "ค่าเอกสาร", "๓,๔๐๐", "๕๐ ชุด"],
            [("รวมเป็นเงิน", 2), "๑๒,๓๕๐", ""],
        ),
        [("๗,๒๐๐", "๗,๓๐๐"), (">๑,๗๕๐", ">๑,๑๕๐"), ("๑๒,๓๕๐", "๑๒,๘๕๐")],
    ),
    "unit price printed before quantity": (
        table(
            ["ลำดับ", "รายการ", "ราคาต่อหน่วย", "จำนวน", "จำนวนเงิน"],
            ["1", "กระดาษ", "105.50", "12", "1,266.00"],
            ["2", "หมึกพิมพ์", "890.00", "3", "2,670.00"],
            ["", "รวมเป็นเงิน", "", "", "3,936.00"],
        ),
        [("105.50", "106.50"), (">12<", ">72<"), ("2,670.00", "2,610.00"), ("3,936.00", "3,986.00")],
    ),
    "one header cell over quantity and unit price": (
        table(
            ["ลำดับ", "รายการ", ("จำนวน ราคาต่อหน่วย", 2), "จำนวนเงิน"], *INVOICE[1:], ["", "รวมเป็นเงิน", "", "", "4,886.00"],
        ),
        [("105.50", "106.50"), (">25<", ">26<"), ("2,670.00", "2,610.00"), ("4,886.00", "4,836.00")],
    ),
    "total in the unit price column": (
        table(*INVOICE, ["", "รวมเป็นเงิน", "", "4,886.00", ""]),
        [("890.00", "800.00"), ("950.00", "960.00"), ("4,886.00", "4,836.00")],
    ),
    "total among the running numbers": (
        table(*INVOICE, ["4,886.00", "รวมเป็นเงิน", "", "", ""]),
        [("950.00", "960.00"), ("4,886.00", "4,836.00")],
    ),
    "total, VAT and grand total in the unit price column": (
        table(
            *INVOICE, ["", "รวมเป็นเงิน", "", "4,886.00", ""], ["", "ภาษีมูลค่าเพิ่ม 7%", "", "342.02", ""],
            ["", "รวมทั้งสิ้น", "", "5,228.02", ""],
        ),
        [("950.00", "960.00"), ("342.02", "842.02"), ("5,228.02", "5,223.02")],
    ),
    "prices before and with VAT named by the word VAT": (
        table(
            *INVOICE, ["", "ราคาก่อนภาษีมูลค่าเพิ่ม", "", "", "4,886.00"], ["", "ภาษีมูลค่าเพิ่ม 7%", "", "", "342.02"],
            ["", "ราคารวมภาษีมูลค่าเพิ่ม", "", "", "5,228.02"],
        ),
        [("4,886.00", "4,836.00"), ("342.02", "842.02"), ("5,228.02", "5,223.02")],
    ),
    "VAT already inside the total": (
        table(*INVOICE, ["", "รวมทั้งสิ้น", "", "", "4,886.00"], ["", "ภาษีมูลค่าเพิ่ม 7% (รวมในราคาแล้ว)", "", "", "319.64"]),
        [("4,886.00", "4,836.00"), ("319.64", "819.64")],
    ),
    "a discount printed without a minus sign, VAT after it": (
        table(
            *INVOICE, ["", "รวมเป็นเงิน", "", "", "4,886.00"], ["", "ส่วนลด", "", "", "386.00"],
            ["", "ยอดหลังหักส่วนลด", "", "", "4,500.00"], ["", "ภาษีมูลค่าเพิ่ม 7%", "", "", "315.00"],
            ["", "รวมทั้งสิ้น", "", "", "4,815.00"],
        ),
        [("4,886.00", "4,836.00"), ("386.00", "336.00"), ("315.00", "815.00"), ("4,815.00", "4,875.00")],
    ),
    "a budget with a unit per row and the total above its parts": (
        table(*BUDGET),
        [("46.4740", "46.4140"), ("55.1230", "53.1230"), ("31.2510", "37.2510"), ("15.1000", "15.7000")],
    ),
    "numbered headings with the amount of what stands below them": (
        table(
            ["รายการ", "งบประมาณ"], ["1. งบดำเนินงาน", "5,350.00"], ["1.1 ค่าวัสดุ", "2,150.00"], ["1.2 ค่าจ้าง", "3,200.00"],
            ["2. งบลงทุน", "18,400.00"], ["2.1 ค่าครุภัณฑ์", "7,900.00"], ["2.2 ค่าก่อสร้าง", "10,500.00"],
            ["รวมทั้งสิ้น", "23,750.00"],
        ),
        [("23,750.00", "28,750.00")],
    ),
    "headings without any mark": (
        table(
            ["สังกัด", "ชาย", "หญิง"], ["สำนักงาน ก", "1,234", "2,345"], ["โรงเรียน 1", "534", "1,045"],
            ["โรงเรียน 2", "700", "1,300"], ["สำนักงาน ข", "412", "377"], ["รวมทั้งสิ้น", "1,646", "2,722"],
        ),
        [("1,646", "1,346"), ("2,722", "2,122")],
    ),
    "an item with รวม in its name": (
        table(
            ["ลำดับ", "รายการ", "จำนวนเงิน"], ["1", "ค่าวิทยากร", "7,200.00"], ["2", "ค่าอาหารรวมเครื่องดื่ม", "1,750.00"],
            ["3", "ค่าเอกสาร", "3,400.00"], ["", "รวมทั้งสิ้น", "12,350.00"],
        ),
        [("7,200.00", "7,300.00"), ("1,750.00", "1,150.00"), ("12,350.00", "12,850.00")],
    ),
    "a total of subtotals below the subtotals of something else": (
        table(
            ["รายการ", "บาท"], ["เงินสด", "1,520.25"], ["ลูกหนี้", "3,310.50"], ["รวมสินทรัพย์หมุนเวียน", "4,830.75"],
            ["ที่ดิน", "9,400.00"], ["อาคาร", "2,615.10"], ["รวมสินทรัพย์ไม่หมุนเวียน", "12,015.10"], ["รวมสินทรัพย์", "16,845.85"],
            ["เจ้าหนี้", "2,120.40"], ["ภาษีค้างจ่าย", "310.15"], ["รวมหนี้สินหมุนเวียน", "2,430.55"],
            ["เงินกู้", "5,000.00"], ["หุ้นกู้", "1,250.30"], ["รวมหนี้สินไม่หมุนเวียน", "6,250.30"], ["รวมหนี้สิน", "8,680.85"],
        ),
        [("4,830.75", "4,880.75"), ("16,845.85", "16,345.85"), ("5,000.00", "6,000.00"), ("8,680.85", "8,630.85")],
    ),
    "the last page of a longer list": (
        table(
            ["ลำดับ", "หน่วยงาน", "จำนวน"], ["72", "หน่วยงาน ก", "3"], ["73", "หน่วยงาน ข", "5"], ["74", "หน่วยงาน ค", "2"],
            ["", "รวม", "400"],
        ),
        [("400", "4")],                         # rows on other pages can only add to 3 + 5 + 2
    ),
}


@pytest.mark.parametrize("name", LAYOUTS)
def test_a_correct_table_gets_no_warning(name):
    assert kinds(LAYOUTS[name][0]) == set()


@pytest.mark.parametrize("name, right, wrong", [(n, *change) for n, (_, changes) in LAYOUTS.items() for change in changes])
def test_one_misread_figure_is_still_found(name, right, wrong):
    html = LAYOUTS[name][0]
    assert html.count(right) == 1
    assert kinds(html.replace(right, wrong))


@pytest.mark.parametrize("rows", [
    [["Group", "Total"], ["Private cultivators", "812"], ["State farms", "95"], ["Total", "907"]],
    [["กลุ่ม", "สัดส่วน", "จำนวน"], ["ก", "68.7%", "687"], ["ข", "31.3%", "313"], ["รวม", "100%", "1,000"]],
    [["Item", "Amount (VAT included)"], ["Paper", "120.00"], ["Ink", "480.00"], ["Total (VAT included)", "600.00"]],
])
def test_vat_is_a_word_and_seven_percent_a_rate(rows):
    assert kinds(table(*rows)) == set()


def test_a_heading_with_both_names_over_one_column_says_nothing_about_the_product():
    rows = [["รายการ", "จำนวน/ราคาต่อหน่วย", "จำนวนเงิน"], ["กระดาษ", "12", "1,266.00"], ["หมึก", "3", "2,670.00"]]
    assert kinds(table(*rows)) == set()


def test_the_amount_covers_more_items_than_are_printed():
    rows = [["รายการ", "งบประมาณ"], ["ครุภัณฑ์การศึกษา", "7,300.00"], ["ครุภัณฑ์สำนักงาน", "2,100.00"]]
    assert kinds(table(*rows, ["รวม 5 รายการ (รวม 26 หน่วย)", "31,600.00"])) == set()
    assert kinds(table(*rows, ["รวม 2 รายการ (รวม 9 หน่วย)", "31,600.00"])) == {"table_math_mismatch"}


def test_a_small_wrong_total_is_not_moved_to_the_quantities_it_happens_to_equal():
    rows = [["รายการ", "จำนวน", "ราคา"], ["ข้าวผัด", "1", "45.00"], ["น้ำเปล่า", "1", "27.00"]]
    assert kinds(table(*rows, ["รวม", "", "72.00"])) == set()
    assert kinds(table(*rows, ["รวม", "", "2.00"])) == {"table_math_mismatch"}


def test_a_wrong_total_among_the_running_numbers_is_held_against_the_amounts():
    found = audit_table_arithmetic(table(*INVOICE, ["4,836.00", "รวมเป็นเงิน", "", "", ""]), BBOX)
    assert [i.kind for i in found] == ["table_math_mismatch"]
    assert "4,886.00" in found[0].message                                       # not 1 + 2 + 3


def test_sections_of_small_counts_do_not_hide_a_wrong_subtotal():
    """Among many small numbers some sum always fits: 4 is also 1 + 3 further up."""
    rows = [["กลุ่ม", "จำนวน (คน)"], ["หน่วย ก", "1"], ["หน่วย ข", "3"], ["รวม", "4"], ["หน่วย ค", "5"], ["หน่วย ง", "4"]]
    assert kinds(table(*rows, ["รวม", "9"], ["รวมทั้งสิ้น", "13"])) == set()
    assert kinds(table(*rows, ["รวม", "8"], ["รวมทั้งสิ้น", "13"])) == {"table_math_mismatch"}


def test_a_list_that_goes_on_from_the_page_before():
    head = ["ลำดับ", "รายการ", "จำนวนเงิน"]
    first = table(head, ["1", "กระดาษ", "1,266.00"], ["2", "หมึกพิมพ์", "2,670.00"])
    last = table(head, ["3", "แฟ้มเอกสาร", "950.00"], ["4", "ปากกา", "114.00"], ["", "รวมทั้งสิ้น", "5,000.00"])
    carry = extract_table_continuation_state(first, BBOX, 1000.0)
    assert not carry["began_earlier"]
    assert kinds(last, carry_in=carry) == set()
    assert kinds(last.replace("5,000.00", "5,600.00"), carry_in=carry) == {"table_math_mismatch"}
    # Pages 2 and 3 alone: what page 1 held is not known, so a larger total says nothing and a smaller one is wrong
    middle = extract_table_continuation_state(first.replace(">1<", ">41<").replace(">2<", ">42<"), BBOX, 1000.0)
    third = last.replace(">3<", ">43<").replace(">4<", ">44<")
    assert middle["began_earlier"]
    assert kinds(third.replace("5,000.00", "85,000.00"), carry_in=middle) == set()
    assert kinds(third) == set()
    assert kinds(third.replace("5,000.00", "1,000.00")) == {"table_math_mismatch"}


@pytest.mark.parametrize("span", ['"2"', '"\\"2\\""', "'\"2\"'", '"2px"'])
def test_a_span_quoted_twice_by_a_vlm_does_not_stop_the_audit(span):
    html = (
        f"<table><tr><th rowspan={span}>รายการ</th><th>งบประมาณ</th></tr><tr><th>บาท</th></tr>"
        "<tr><td>ค่าวัสดุ</td><td>2,150.00</td></tr><tr><td>ค่าจ้าง</td><td>3,200.00</td></tr>"
        "<tr><td>รวม</td><td>5,350.00</td></tr></table>"
    )
    assert kinds(html) == set()
    assert kinds(html.replace("5,350.00", "5,850.00")) == {"table_math_mismatch"}


@pytest.mark.parametrize("span", ["", "x", "0", "-1", "999999999"])
def test_a_senseless_span_does_not_stop_the_audit(span):
    kinds(f'<table><tr><td colspan="{span}">รายการ</td><td>1</td></tr><tr><td>ก</td><td>2</td></tr><tr><td>รวม</td><td>3</td></tr></table>')
