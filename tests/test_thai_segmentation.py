"""Regroup OCR boxes without modifying their text, ink coordinates or identities."""
from copy import deepcopy

import pytest

from aksonocr_lite import Config, Converter
from aksonocr_lite.schema import Block, Line, Page
from aksonocr_lite.thai_segmentation import segment
from eval.bench_thai_segmentation import audit_pairs, summarize_labels, verify

A = "ก่อนออกเดินทาง"
B = "แวะซื้อข้าวเหนียว"
C = "ที่ตลาดหน้าโรงเรียน"


def sample(parts=None, sep="\n"):
    if parts is None:
        parts = [(A, 10, 31), (B, 154, 32)]
    lines = [Line(t, .91, [x, y, x+124, y+36], []) for t, x, y in parts]
    ids = list(range(len(lines)))
    raw = sep.join(l.text for l in lines if l.text.strip())
    b = Block(8, "text", [5, 10, 451, 260], .95, 0, raw, line_ids=ids)
    return Page(0, 460, 520, 0, False, raw, lines, [b], {})


def check(p):
    old = deepcopy(p)
    changes = segment(p)
    verify(old, p, changes)
    assert p.lines == old.lines
    assert not segment(p)
    return changes


def test_merge_only_existing_gaps_and_preserve_outer_markup():
    p = sample()
    p.markdown = "## หัวข้อ\n"+p.markdown+"\nหมายเหตุ"
    p.audit_summary = {"total_issues": 0}
    changes = check(p)
    assert p.markdown == "## หัวข้อ\n"+A+" "+B+"\nหมายเหตุ"
    assert p.text == A+" "+B and p.blocks[0].line_ids == [0, 1]
    assert p.audit_summary["issues_by_kind"] == {"thai_segmentation": 1}
    assert p.audit_issues[0].block_id == 8
    assert audit_pairs(changes, p.lines) == [dict(pair=[0, 1], same_before=False, same_after=True)]


def test_split_merged_different_baselines():
    p = sample([(A, 10, 40), (B, 150, 85)], sep=" ")
    assert check(p)[0]["after"] == [[0], [1]]
    assert p.markdown == A+"\n"+B


def test_small_upper_box_is_preserved_and_no_longer_splits_prose():
    p = sample([(A, 10, 40), ("4", 169, 33), (B, 153, 40)])
    p.lines[1].bbox = [169, 33, 186, 53]
    edits = check(p)
    assert edits[0]["after"] == [[1], [0, 2]]
    assert p.markdown == "4\n"+A+" "+B
    assert p.blocks[0].line_ids == [1, 0, 2]


def test_original_box_with_a_whole_name_keeps_all_its_characters():
    name = "นางสาวน้ำฝน สุขใจ เดินทางกลับบ้าน"
    p = sample([(C, 282, 44), (A, 10, 44), ("", 12, 2), (name, 148, 42)])
    check(p)
    assert p.markdown == A+" "+name+" "+C
    assert p.blocks[0].line_ids == [1, 3, 2, 0]


@pytest.mark.parametrize("left,right", [
    ("คุณสมชาย", "ใจดี"), ("ชื่อ", "น้ำฝน"), ("จังหวัด", "นครนายก"), ("คุณหญิง", "อารีย์"),
    ("พิมพ์ไว้เ", "ช่นนี้"), ("ก่อนอ่าน", "่อีกครั้ง"), ("บ้าน", "้ข้างหน้า"),
])
def test_skip_fragile_boundaries(left, right):
    p = sample([(left, 10, 44), (right, 152, 44)])
    old = deepcopy(p)
    assert not segment(p) and p == old


@pytest.mark.parametrize("case", ["table", "html", "shared", "repeated", "embedded", "nested",
                                  "nan", "english", "distant", "unmapped", "number", "empty"])
def test_skip_invalid_or_ambiguous_candidates(case):
    p = sample()
    b = p.blocks[0]
    if case == "table":
        b.label = "table"
    if case == "html":
        b.html = "<table/>"
    if case == "shared":
        p.blocks.append(Block(9, "seal", [], 1., 1., A, line_ids=[0]))
    if case == "repeated":
        p.markdown += "\n"+b.text
    if case == "embedded":
        p.markdown = "prefix"+p.markdown
    if case == "nested":
        p.lines[1].bbox = [21, 44, 98, 57]
    if case == "nan":
        p.lines[0].bbox[2] = float("nan")
    if case == "english":
        p = sample([("Smith", 10, 30), ("Johnson", 160, 30)])
    if case == "distant":
        p = sample([(A, 10, 30), (B, 335, 30)])
    if case == "unmapped":
        b.text = "other"
    if case == "number":
        p = sample([(A, 10, 44), ("๔", 145, 44), (B, 280, 44)])
    if case == "empty":
        p = sample([])
    old = deepcopy(p)
    assert not segment(p) and p == old


def test_columns_and_chained_overlap_do_not_collapse_to_one_row():
    p = sample([(A, 12, 15), (B, 254, 17), (B, 12, 60), (C, 254, 60)])
    assert not check(p)
    p = sample([(A, 10, 22), (B, 148, 36), (C, 287, 49)])
    check(p)
    assert "\n" in p.text


def test_opt_in_for_single_page_and_buffered_document(monkeypatch):
    reader = object.__new__(Converter)
    reader.cfg = Config()

    def fake(*args, _recoveries=None, **kw):
        if _recoveries is not None:
            _recoveries.append([])
        return sample()

    monkeypatch.setattr(reader, "_page", fake)
    assert reader.page(None).markdown == A+"\n"+B
    reader.cfg = Config(thai_line_segmentation=True)
    assert not reader.cfg.thai_recovery and not reader.cfg.thai_reading_order
    assert reader.page(None).markdown == A+" "+B
    reader.cfg.thai_reading_order = reader.cfg.thai_recovery = True
    assert [p.markdown for p in reader.document([None, None])] == [A+" "+B]*2


def test_validator_rejects_unrecorded_text_and_box_changes():
    old = sample()
    for attr, value in (("text", "ผิด"), ("bbox", [40, 1, 51, 5])):
        p = deepcopy(old)
        setattr(p.lines[0], attr, value)
        with pytest.raises(ValueError):
            verify(old, p, [])
    p = deepcopy(old)
    p.markdown += " "
    with pytest.raises(ValueError):
        verify(old, p, [])


def test_visual_labels_are_paired_and_uncertainty_is_reported():
    rows = [dict(id=str(i), pair=[0, 1], same_before=False, same_after=True) for i in range(3)]
    labels = [dict(id=str(i), pair=[0, 1], same_row=k) for i, k in enumerate([None, True, False])]
    assert summarize_labels(rows, labels) == dict(total=3, ambiguous=1, correct_before=1, correct_after=1)
    with pytest.raises(ValueError):
        summarize_labels(rows, labels[:2])
