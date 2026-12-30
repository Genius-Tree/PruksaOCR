"""Right-edge punctuation and footnotes may move, never their recognized text."""
from collections import Counter
from copy import deepcopy

import pytest

from aksonocr_lite import Config, Converter
from aksonocr_lite.schema import Block, Line, Page
from aksonocr_lite.thai_segmentation import segment
from aksonocr_lite.thai_small_boxes import place_small_boxes
from eval.bench_thai_small_boxes import check_moves

A = "ที่ประชุมให้ตัดคำว่า"
B = "'ผู้แทนราษฎร'"
LEFT = [194, 334, 540, 369]
RIGHT = [550, 336, 667, 383]
RAISED = [656, 341, 673, 357]


def sample(marker="29", text=B, rows=((2,), (0, 1)), extra=()):
    parts = [(A, LEFT), (text, RIGHT), (marker, RAISED), *extra]
    lines = [Line(t, .93, list(box), []) for t, box in parts]
    raw = "\n".join(" ".join(lines[i].text for i in row if lines[i].text) for row in rows)
    block = Block(1, "text", [191, 325, 676, 510], .95, 0, raw, line_ids=[i for row in rows for i in row])
    return Page(0, 710, 1310, 0, False, raw, lines, [block], {})


def check(p):
    old = deepcopy(p)
    lines = list(p.lines)
    edits = place_small_boxes(p)
    check_moves(old, p, edits)
    assert all(a is b for a, b in zip(lines, p.lines, strict=True))
    assert Counter(old.markdown) == Counter(p.markdown)
    assert not place_small_boxes(p)
    if not edits:
        assert p == old
    return edits


def test_regression_52806_after_segmentation():
    p = sample(rows=((0, 2), (1,)))
    segment(p)
    assert p.markdown == "29\n"+A+" "+B
    p.audit_summary = {"total_issues": 1}
    assert check(p)[0]["moves"] == [(2, 1)]
    assert p.markdown == A+" "+B+"\n29"
    assert p.blocks[0].line_ids == [0, 1, 2]
    assert p.audit_issues[-1].line_id == 2
    assert p.audit_summary["issues_by_kind"] == {"thai_small_boxes": 1}


@pytest.mark.parametrize("marker", ["”", "’", "99", "๓", "²", "*", "†", "‡"])
def test_inline_markers_and_footnotes_keep_exact_text(marker):
    p = sample(marker, rows=((0, 2, 1),))
    assert check(p)
    assert p.text == A+" "+B+" "+marker


def test_carry_space_across_one_row_and_keep_hidden_ids():
    p = sample(rows=((0, 3, 2), (1,)), extra=(("", LEFT),))
    p.markdown = "# ส่วนแรก\n"+p.markdown+"\nจบ"
    assert check(p)
    assert p.blocks[0].line_ids == [0, 3, 1, 2]
    assert p.markdown == "# ส่วนแรก\n"+A+"\n"+B+" 29\nจบ"


@pytest.mark.parametrize("token", ["“", "‘", "ี่", "เ", "อ", "นาง", "Smith", "4ก", "๓.๙", "2026", ""])
def test_never_move_letters_marks_or_ambiguous_tokens(token):
    assert not check(sample(token))


@pytest.mark.parametrize("title", ["นายสมชาย", "คุณหญิง", "เจ้าพระยาทรงศักดิ์",
                                    "จังหวัดเชียงใหม่", "นางสาวน้ำฝน สุขใจ", "่ก่อน", "แยกเ"])
def test_protected_context(title):
    assert not check(sample(text=title))


def test_no_intrusion_between_thai_boxes_or_across_name_boundaries():
    for rows in [((2,), (0, 1, 3)), ((2,), (0, 1), (3,))]:
        assert not check(sample(rows=rows, extra=(("สุขใจ", [690, 338, 820, 377]),)))
    p = sample()
    p.markdown = "ชื่อ\n"+p.markdown
    assert not check(p)


@pytest.mark.parametrize("box", [
    [596, 341, 614, 357],  # over a word
    [646, 341, 666, 357],  # contained at the edge
    [666, 354, 683, 379],  # normal baseline
    [692, 341, 714, 357],  # too far from the word
    [657, 297, 677, 314],  # unrelated line
    [661, 338, 681, 379],  # too tall
    [660, 341, 659, 350], [float("nan"), 330, 672, 351],
])
def test_geometry_requires_clear_edge_and_raised_position(box):
    p = sample()
    p.lines[2].bbox = box
    assert not check(p)


@pytest.mark.parametrize("case", ["ambiguous", "two_hosts", "table", "html", "repeat", "unmapped", "shared", "placed"])
def test_refuse_ambiguous_or_unsupported_input(case):
    p = sample()
    if case == "ambiguous":
        p = sample(rows=((3, 2), (0, 1)), extra=(("๒", [658, 331, 674, 350]),))
    if case == "two_hosts":
        p = sample(rows=((3, 2), (0, 1)), extra=(("อีกคำหนึ่ง", RIGHT),))
    if case == "table":
        p.blocks[0].label = "table"
    if case == "html":
        p.blocks[0].html = "<table/>"
    if case == "repeat":
        p.markdown += "\n"+p.markdown
    if case == "unmapped":
        p.blocks[0].text += " "
    if case == "shared":
        p.blocks.append(Block(2, "title", LEFT, 1., 1, "29", line_ids=[2]))
    if case == "placed":
        p = sample(rows=((0, 1), (2,)))
    assert not check(p)


def test_opt_in_does_not_enable_text_changing_stages(monkeypatch):
    reader = object.__new__(Converter)
    reader.cfg = Config()
    monkeypatch.setattr(reader, "_page", lambda *a, **kw: sample())
    assert reader.page(None).markdown == sample().markdown
    reader.cfg = Config(thai_small_boxes=True)
    assert not any((reader.cfg.thai_line_segmentation, reader.cfg.thai_reading_order,
                    reader.cfg.thai_context_names, reader.cfg.thai_ornaments, reader.cfg.thai_recovery))
    assert [p.markdown for p in reader.document([None, None])] == [A+" "+B+"\n29"]*2


def test_validator_rejects_whitespace_or_undeclared_moves():
    before = sample()
    p = deepcopy(before)
    edits = place_small_boxes(p)
    edits[0]["moves"] = []
    with pytest.raises(ValueError):
        check_moves(before, p, edits)
    edits[0].update(moves=[(2, 1)], after=[[0, 1, 2]])
    p.markdown = p.blocks[0].text = p.markdown.replace("\n", " ")
    with pytest.raises(ValueError):
        check_moves(before, p, edits)
