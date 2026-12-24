"""What a Markdown viewer shows is what was printed: every line on its own, every character there, tables as tables."""
import random
import re
import time

import pytest

from aksonocr_lite import schema
from aksonocr_lite.highlight import build_flag_index, render_blocks_html, render_receipt_rows_html
from aksonocr_lite.mdtext import hard_breaks, heading_block, join_blocks, pipe_tables, table_rows, text_block
from aksonocr_lite.pipeline import _sort_lines_rows_only, block_markdown
from aksonocr_lite.vlm import elements_to_markdown


def viewer():
    markdown_it = pytest.importorskip("markdown_it")
    return markdown_it.MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])


def shown(md: str) -> list[str]:
    """The lines a viewer shows. List items get the number or the dash the viewer puts in front of them."""
    out, lists, item = [], [], ""
    for k in viewer().parse(md):
        if k.type in ("ordered_list_open", "bullet_list_open"):
            lists.append(int(k.attrGet("start") or 1) if k.type[0] == "o" else None)
        elif k.type in ("ordered_list_close", "bullet_list_close"):
            lists.pop()
        elif k.type == "list_item_open":
            item = "- " if lists[-1] is None else f"{lists[-1]}{k.markup} "
            lists[-1] = None if lists[-1] is None else lists[-1] + 1
        elif k.type == "list_item_close" and item:
            out.append(item)
            item = ""
        elif k.type == "inline":
            text = "".join("\n" if c.type == "hardbreak" else c.content if c.type in ("text", "text_special") else f"<{c.type}>"
                           for c in k.children)
            out += (item + text).split("\n")
            item = ""
        elif k.type in ("html_block", "code_block", "fence", "hr"):
            out.append(f"<{k.type}>")
    return [" ".join(l.split()) for l in out if l.strip()]


def as_read(blocks: list[str]) -> list[str]:
    return [" ".join(l.split()) for b in blocks for l in b.split("\n") if l.strip()]


@pytest.mark.parametrize("blocks", [
    ["ผู้ซื้อ บริษัท ตัวอย่าง จำกัด\nที่อยู่ 12 ถนนสมมุติ\nโทร 0 2123 4567"],
    ["ขนาด 2*3*4 ซม.", "10~20 หรือ 30~40", "**หมายเหตุ** และ __ชื่อ__", "* หมายเหตุท้ายตาราง", "`รหัส` กับ `คีย์`"],
    ["ยอดรวม\n-----", "ยอดรวม\n=====", "จ่ายแล้ว\n-", "~~~~~~~~\nท้ายใบเสร็จ", "+", "|--|--|"],
    ["9. ข้อเก้า", "5. ข้อห้า", "1. ก\n3. ค\n3. ค", "07. เลขศูนย์นำ", "8) 1. ข้อย่อย", "2566. ปี"],
    ["- 500.00", "- 12 -", "- ข้อย่อย", "- - -"],
    ["# 5", "#1 ใช้เวลา 0.2 นาที", "> 100", "ค่า <b> กับ </td> และ <!-- ก", "R&amp;D", "[ก](ข)", "[1]: http://x", r"ก\*ข"],
])
def test_a_viewer_shows_every_line_and_character_as_read(blocks):
    assert shown(join_blocks([text_block(b) for b in blocks])) == as_read(blocks)


def test_no_mix_of_signs_is_taken_for_a_command():
    signs = ["*", "**", "_", "__", "~", "~~", "`", "```", "-", "--", "=", "==", "#", "+", ">", "|", "<b>", "</td>", "<!--", "&amp;", "[1]:", "[a](b)",
             "![x](y)", "\\", "\\*", "1.", "2.", "3)", "07.", "ก", "น้ำ", "abc", "12", "1,250.00", "฿", " ", " ", ".", ":", "(", ")", "\n", "\n", "$"]
    rng = random.Random(3)
    for _ in range(4000):
        blocks = [b for b in ("".join(rng.choice(signs) for _ in range(rng.randint(1, 9))) for _ in range(rng.randint(1, 4))) if b.strip()]
        head = [rng.random() < 0.2 for _ in blocks]
        md = join_blocks([heading_block(b) if h else text_block(b) for h, b in zip(head, blocks)])
        assert shown(md) == as_read(blocks), md


def test_ordinary_text_gets_no_backslash():
    text = "เลขที่ INV-2026/08_42 (สำเนา)\n1. รายการ A+B = 5*2 ชิ้น\n2. ส่วนลด -5% #12 & ค่าส่ง\nx_1, y_2 ~ 3 | a@b.co"
    assert text_block(text).replace("  \n", "\n") == text


def test_what_follows_a_table_is_not_taken_for_a_part_of_it():
    table = block_markdown({"label": "table", "html": "<table><tr><td>ก</td><td>1</td></tr></table>", "score": 1}, "", 0)
    md = join_blocks([table, heading_block("หัวข้อ\nบรรทัดสอง"), text_block("เนื้อความ")])
    assert md == "<table>\n<tr><td>ก</td><td>1</td></tr>\n</table>\n\n## หัวข้อ\n## บรรทัดสอง\n\nเนื้อความ"
    assert shown(md) == ["<html_block>", "หัวข้อ", "บรรทัดสอง", "เนื้อความ"]
    figure = block_markdown({"label": "image", "score": 0.9}, "คำใต้ภาพ\nสองบรรทัด", 2)
    assert shown(figure) == ["<html_block>", "คำใต้ภาพ", "สองบรรทัด"]


def test_no_blank_line_stays_inside_a_table():
    assert table_rows("ก\n\n<table>\n\n<tr>\n<td>1</td>\n\n<td>2</td></tr>\n</table>\n\nข") == "ก\n\n<table>\n<tr><td>1</td><td>2</td></tr>\n</table>\n\nข"


def test_a_table_becomes_a_pipe_table_with_figures_to_the_right():
    html = ("<table><tr><th>รายการ</th><th>จำนวนเงิน</th></tr><tr><td>น้ำ | ไฟ &amp; อื่นๆ</td><td>1,250.00</td></tr>"
            "<tr><td></td><td>-</td></tr><tr><td>2*3*4</td></tr></table>")
    assert pipe_tables("ก่อน\n\n" + html + "\n\nหลัง").split("\n") == [
        "ก่อน", "", "| รายการ | จำนวนเงิน |", "| --- | ---: |", "| น้ำ \\| ไฟ & อื่นๆ | 1,250.00 |", "|  | - |", "| 2\\*3\\*4 |  |", "", "หลัง"]
    cells = [c.content for k in viewer().parse(pipe_tables(html)) if k.type == "inline" for c in k.children if c.type == "text"]
    assert "น้ำ | ไฟ & อื่นๆ" in cells or "".join(cells).count("น้ำ | ไฟ & อื่นๆ") == 1


def test_a_table_without_a_heading_row_gets_an_empty_one():
    assert pipe_tables("<table><tr><td>ก</td><td>5</td></tr><tr><td>ข</td><td>7</td></tr></table>") == "|  |  |\n| --- | ---: |\n| ก | 5 |\n| ข | 7 |"


@pytest.mark.parametrize("html", [
    "<table><tr><td colspan=\"2\">ก</td></tr><tr><td>1</td><td>2</td></tr></table>",
    "<table><tr><td rowspan=2>ก</td><td>1</td></tr><tr><td>2</td></tr></table>",
])
def test_merged_cells_keep_a_table_in_html(html):
    assert pipe_tables(html) == html


def test_text_of_a_vision_model_keeps_its_markdown_and_its_lines():
    md = elements_to_markdown([{"category": "text", "text": "**ผู้ซื้อ** ก\nที่อยู่ ข\n\n| a | b |\n|---|---|\n| 1 | 2 |"}, {"category": "table", "text": "<table><tr><td>1</td></tr></table>"}])
    assert md == "**ผู้ซื้อ** ก  \nที่อยู่ ข\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n<table>\n<tr><td>1</td></tr>\n</table>"
    assert hard_breaks("# หัวข้อ\nก") == "# หัวข้อ\nก"


# ---- the two views of the web demo
def _line(text, bbox):
    return schema.Line(text=text, confidence=0.99, char_confidence=0.99, bbox=bbox, poly=[])


def _page(lines, blocks=()):
    return schema.Page(index=0, width=1000, height=800, rotation=0, dewarped=False, markdown="", lines=lines, blocks=list(blocks), timings={})


def test_the_text_view_keeps_the_pieces_of_a_printed_row_together():
    lines = [_line("1", [10, 10, 20, 30]), _line("น้ำดื่ม <ใหญ่>", [60, 10, 200, 30]), _line("9.00N", [400, 10, 460, 30]), _line("ขอบคุณ", [10, 50, 90, 70])]
    block = lambda text: schema.Block(id=0, label="text", bbox=[0, 0, 500, 80], score=1, order=0, text=text, line_ids=[0, 1, 2, 3])
    view = lambda text: re.sub(r'.*<div class="pk-doc-para">(.*?)</div>.*', r"\1", render_blocks_html(p := _page(lines, [block(text)]), build_flag_index(p)))
    gap = '<span class="pk-gap"> </span>'
    assert view("1 น้ำดื่ม <ใหญ่> 9.00N\nขอบคุณ") == f"1{gap}น้ำดื่ม &lt;ใหญ่&gt;{gap}9.00N<br>ขอบคุณ"
    assert view("ข้อความอื่น") == "1<br>น้ำดื่ม &lt;ใหญ่&gt;<br>9.00N<br>ขอบคุณ"      # nothing is left out where the rows are not known


def test_the_items_of_a_receipt_are_a_table_in_markdown():
    rows = [("ร้านตัวอย่าง",), ("1", "น้ำดื่ม", "9.00"), ("2", "ขนม 2*3*4", "30.00"), ("รวม", "39.00"), ("*" * 20,)]
    lines = [_line(t, [x, 10 + 40 * k, x + 80, 35 + 40 * k]) for k, r in enumerate(rows) for t, x in zip(r, (10, 200, 600))]
    p = _page(lines)
    view, md = render_receipt_rows_html(p, build_flag_index(p), sort_rows_fn=_sort_lines_rows_only)
    assert md.split("\n")[:7] == ["ร้านตัวอย่าง", "", "|  |  |  |", "| ---: | --- | ---: |", "| 1 | น้ำดื่ม | 9.00 |", "| 2 | ขนม 2\\*3\\*4 | 30.00 |", ""]
    assert shown(md)[-2:] == ["รวม 39.00", "*" * 20]
    assert sum(k.type == "table_open" for k in viewer().parse(md)) == 1
    assert "2*3*4" in view


T = "<table><tr><th>รายการ</th><th>ราคา</th></tr><tr><td>น้ำ</td><td>17.00</td></tr></table>"


@pytest.mark.parametrize("table", [
    "<table><tr><td>น้ำ</td><td>9</td></tr><tr><td>รวม</td><td>9.00</tr></table>",            # a cell that is not closed
    "<table><caption>ตาราง 1</caption><tr><td>น้ำ</td><td>9</td></tr></table>",
    "<table><tr><td>a</td><td>b</td>หลุด</tr></table>",
    "<table><tr><td>10<sup>3</sup></td><td>x</td></tr></table>",
    "<table><tr><td><table><tr><td>a</td><td>b</td></tr></table></td><td>c</td></tr></table>",
])
def test_a_table_that_pipes_cannot_show_stays_html(table):
    assert pipe_tables(table) == table


def test_text_and_tables_right_below_a_table_stay_out_of_it():
    md = pipe_tables(f"ร้าน ก\n{T}\nรวม 9.00\nขอบคุณ")
    assert viewer().render(md).count("<tr>") == 2 and md.endswith("|\n\nรวม 9.00\nขอบคุณ")
    assert viewer().render(pipe_tables(T + "\n" + T)).count("<table>") == 2
    shown = viewer().render(elements_to_markdown([{"category": "text", "text": f"ร้าน ก\n{T}\nรวม 9.00\nเงินสด 20.00"}]))
    assert "<p>รวม 9.00<br />\nเงินสด 20.00</p>" in shown
    assert viewer().render(hard_breaks("| a | b |\n|---|---|\n| 1 | 2 |\nขอบคุณ")).endswith("</table>\n<p>ขอบคุณ</p>\n")


def test_a_table_that_was_printed_as_code_is_text():
    assert pipe_tables(text_block(T)) == text_block(T)


def test_a_blank_line_after_an_inner_table_does_not_end_the_outer_one():
    md = table_rows("<table><tr><td><table><tr><td>a</td></tr></table></td>\n\n    <td>b</td></tr></table>")
    assert "\n\n" not in md and "<pre>" not in viewer().render(md)


@pytest.mark.parametrize("text, shown", [
    ("#1 น้ำ 9.00\n#2 ขนม 5.00", "<p>#1 น้ำ 9.00<br />\n#2 ขนม 5.00</p>\n"),
    ("ผู้ซื้อ\n<u>ก</u>\nข", "<p>ผู้ซื้อ<br />\n<u>ก</u><br />\nข</p>\n"),
    ("ก\n| ข\nค", "<p>ก<br />\n| ข<br />\nค</p>\n"),
    ("ก\\\nข", "<p>ก<br />\nข</p>\n"),
    ("```\na\n5. b\n```", "<pre><code>a\n5. b\n</code></pre>\n"),
])
def test_lines_of_a_vision_model(text, shown):
    assert viewer().render(join_blocks([hard_breaks(text)])) == shown


def test_every_line_of_a_title_of_a_vision_model_is_a_heading():
    assert elements_to_markdown([{"category": "title", "text": "บริษัท ก\nสาขา ข"}]) == "## บริษัท ก\n## สาขา ข"


def test_small_things_a_viewer_would_change():
    assert viewer().render(text_block("สมชาย <081@example.com>")) == "<p>สมชาย &lt;081@example.com&gt;</p>\n"
    assert "<code>" not in viewer().render(join_blocks([text_block("1.      ก\n2.\t\tข\n-      ค")]))
    assert "<td>a\\<br>b</td>" in viewer().render(pipe_tables("<table><tr><td>a\\<br>b</td><td>c</td></tr></table>"))
    assert "5. ค" in join_blocks(["<table>\n<tr><td>1. ก\n5. ค</td></tr>\n</table>"])


def test_long_lines_of_dashes_are_quick():
    start = time.perf_counter()
    for line in ("-" * 20000 + "a", "- " * 10000 + "a", "|-" * 10000 + "a"):
        text_block(line)
    assert time.perf_counter() - start < 1
