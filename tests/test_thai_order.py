"""Coordinate ordering must permute whole boxes including punctuation and Thai marks."""
from collections import Counter
from copy import deepcopy
from itertools import permutations

import pytest

from aksonocr_lite import Config, Converter
from aksonocr_lite.schema import Block, Line, Page
from aksonocr_lite.thai_order import reorder
from eval.bench_thai_order import checked_order, verify_permutation


LEFT = "ก่อนออกเดินทาง"
MIDDLE = "แวะซื้อข้าว"
RIGHT = "ที่ตลาดเช้า"


def sample(parts=None, sep="\n"):
    if parts is None:
        parts = [(RIGHT, 239, 41), (LEFT, 10, 40), (MIDDLE, 125, 42)]
    lines = [Line(t, .95, [x, y, x+95, y+25], []) for t, x, y in parts]
    raw = sep.join(l.text for l in lines if l.text.strip())
    block = Block(7, "text", [0, 10, 340, 200], .9, 4., raw, line_ids=list(range(len(parts))))
    return Page(0, 350, 500, 0, False, raw, lines, [block], {})


@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_permute_an_entire_row_and_keep_every_box_byte_exact(order):
    a = [(LEFT, 10, 40), (MIDDLE, 125, 42), (RIGHT, 239, 41)]
    p = sample([a[i] for i in order])
    old = deepcopy(p)
    p.audit_summary = {"total_issues": 0}
    edits = checked_order(p)
    assert p.text == p.markdown == "\n".join([LEFT, MIDDLE, RIGHT])
    assert [p.lines[i].text for i in p.blocks[0].line_ids] == [LEFT, MIDDLE, RIGHT]
    assert p.lines == old.lines and Counter(p.text) == Counter(old.text)
    assert bool(edits) == (order != (0, 1, 2))
    if edits:
        assert p.audit_issues[-1].kind == "thai_order"
        assert p.audit_summary == {"total_issues": 1, "issues_by_kind": {"thai_order": 1}}
    assert not reorder(p)


def test_keep_whitespace_in_runs_and_do_not_resurrect_suppressed_lines():
    p = sample([(RIGHT, 239, 41), ("", 8, 15), (LEFT, 10, 40), (MIDDLE, 125, 42)])
    p.blocks[0].text = RIGHT+"\n"+LEFT+" "+MIDDLE
    p.markdown = "## หัวข้อ\n"+p.blocks[0].text+"\nหมายเหตุ"
    raw = deepcopy(p)
    assert checked_order(p)
    assert p.markdown == "## หัวข้อ\n"+LEFT+" "+MIDDLE+"\n"+RIGHT+"\nหมายเหตุ"
    assert p.blocks[0].line_ids == [2, 1, 3, 0] and p.lines == raw.lines


def test_keep_complete_names_and_marks_inside_their_original_box():
    name = "นางสาวน้ำฝน บุญช่วย"
    p = sample([(name, 180, 35), (LEFT, 20, 36)])
    before = deepcopy(p)
    assert checked_order(p)
    assert p.markdown == LEFT+"\n"+name
    assert p.lines == before.lines


@pytest.mark.parametrize("left,right", [
    ("สมชาย", "นาย"), ("ใจดี", "นายสมชาย"), ("สมชาย", "นางสาว"),
    ("่เริ่มต้น", "ข้อความ"), ("รูปเ", "เอกสารใหม่"), ("ินเดีย", "ประเทศ"),
])
def test_skip_bound_names_and_detached_marks(left, right):
    p = sample([(right, 180, 30), (left, 10, 31)])
    before = deepcopy(p)
    assert not reorder(p) and p == before


@pytest.mark.parametrize("reason", ["duplicate", "html", "table", "other_label", "cross_row", "overlap",
                                    "tall", "empty", "unseen", "embedded", "shared", "nan", "english"])
def test_ambiguous_or_unmapped_content_is_untouched(reason):
    p = sample([(RIGHT, 180, 35), (LEFT, 10, 36)])
    b = p.blocks[0]
    if reason == "duplicate":
        p.markdown += "\n"+b.text
    if reason == "html":
        b.html = "<table></table>"
    if reason in ("table", "other_label"):
        b.label = reason
    if reason == "cross_row":
        p.lines[0].bbox = [180, 6, 257, 30]
    if reason == "overlap":
        p.lines[0].bbox[0] = 23
    if reason == "tall":
        p.lines[0].bbox[3] = 160
    if reason == "empty":
        p = sample([])
    if reason == "unseen":
        p.markdown = ""
    if reason == "embedded":
        p.markdown = "prefix"+p.markdown
    if reason == "shared":
        p.blocks.append(Block(8, "table", [0, 0, 345, 100], .9, 2., "abc", line_ids=[0]))
    if reason == "nan":
        p.lines[1].bbox[1] = float("nan")
    if reason == "english":
        p = sample([("Smith", 180, 30), ("Jones", 15, 31)])
    old = deepcopy(p)
    assert not reorder(p) and p == old


def test_preserve_gutter_and_vertical_stack():
    cols = sample([(RIGHT, 230, 30), (MIDDLE, 230, 75), (LEFT, 10, 30), ("อีกบรรทัด", 10, 75)])
    assert not reorder(cols)
    stack = sample([(RIGHT, 240, 45), (MIDDLE, 110, 45), (LEFT, 110, 78)])
    assert not reorder(stack)


def test_a_short_intermediate_box_cannot_bridge_two_physical_rows():
    p = sample([(RIGHT, 236, 20), (LEFT, 10, 36), (MIDDLE, 126, 32)])
    p.lines[2].bbox[3] = 50
    # Right and middle look aligned in isolation. Left and right do not.
    before = deepcopy(p)
    assert not reorder(p) and p == before


def test_unchanged_name_crossing_a_block_boundary():
    p = sample([("สมชาย สุขใจ", 220, 20), (LEFT, 15, 20)])
    p.markdown = "นาย\n"+p.markdown
    before = deepcopy(p)
    assert not reorder(p) and p == before


def paragraphs(gap="\n"):
    lines = [Line(t, .9, [22, y, 316, y+26], [])
             for t, y in zip([LEFT, MIDDLE, RIGHT, "ข้าวเหนียวมะม่วง"], [180, 215, 20, 55])]
    blocks = [Block(i, "text", [20, y, 330, y+62], .9, float(i), lines[j].text+"\n"+lines[j+1].text,
                    line_ids=[j, j+1]) for i, j, y in [(0, 0, 180), (1, 2, 20)]]
    return Page(0, 350, 500, 0, False, gap.join(b.text for b in blocks), lines, blocks, {})


@pytest.mark.parametrize("gap", ["\n", "\n\n"])
def test_swap_stacked_paragraphs_preserves_block_ids_and_original_gap(gap):
    p = paragraphs(gap)
    old = deepcopy(p)
    changes = checked_order(p)
    assert changes[0]["kind"] == "paragraphs"
    assert p.markdown == old.blocks[1].text+gap+old.blocks[0].text
    assert p.blocks == old.blocks[::-1] and p.lines == old.lines
    assert not reorder(p)


def test_do_not_jump_over_intervening_markup_or_headings():
    assert not reorder(paragraphs("\n## หัวข้อ\n"))
    p = paragraphs()
    p.blocks[1].label = "paragraph_title"
    assert not reorder(p)


def test_independent_check_rejects_line_edits_and_unannounced_changes():
    p = sample()
    b = deepcopy(p)
    p.lines[0].text += "่"
    with pytest.raises(ValueError):
        verify_permutation(b, p, [])
    p = deepcopy(b)
    p.markdown = p.markdown[::-1]
    with pytest.raises(ValueError):
        verify_permutation(b, p, [])


def test_opt_in_standalone_document_and_recovery_path(monkeypatch):
    assert not Config().thai_reading_order
    reader = object.__new__(Converter)
    reader.cfg = Config()

    def fake_page(*a, _recoveries=None, **kw):
        if _recoveries is not None:
            _recoveries.append([])
        return sample()

    monkeypatch.setattr(reader, "_page", fake_page)
    assert reader.page(None).markdown == sample().markdown
    reader.cfg = Config(thai_reading_order=True)
    assert not reader.cfg.thai_recovery and not reader.cfg.thai_ornaments
    expected = "\n".join([LEFT, MIDDLE, RIGHT])
    assert reader.page(None).markdown == expected
    assert [p.markdown for p in reader.document([None, None])] == [expected]*2
    reader.cfg.thai_recovery = True
    assert next(reader.document([None])).markdown == expected
