"""The extra pass is a veto. No reader is allowed to rewrite a Thai line."""
import json
from pathlib import Path

import numpy as np
import pytest

from aksonocr_lite import Config
from aksonocr_lite.schema import Block, Line, Page
from aksonocr_lite.thai_overlap import suppress

TEXT = "เอกสารอื่น ๆ ซึ่งเกี่ยวเนื่องกัน"
IMAGE = np.zeros((110, 300, 3), dtype=np.uint8)


class Reader:
    def __init__(self, answer=TEXT, confidence=.97):
        self.visual = object()
        self.answer, self.confidence = answer, confidence
        self.shapes = []

    def __call__(self, crops):
        assert self.visual is None
        self.shapes.extend(c.shape[:2] for c in crops)
        return [(self.answer, 0., self.confidence) for _ in crops]


def fixture_page(token="8", main=TEXT):
    box = [5, 20, 290, 90]
    lines = [Line(token, .3, [35, 18, 67, 49], []), Line(main, .96, box, [])]
    text = token+"\n"+main
    block = Block(0, "text", box, .97, 0, text, line_ids=[0, 1])
    return Page(0, 300, 110, 0, False, text, lines, [block], {})


def test_off_by_default_and_only_removes_verified_noise_row():
    assert not Config().thai_overlap
    page, reader = fixture_page(), Reader(TEXT.replace("เอก", "เอค"))
    orig = reader.visual
    count, removed = suppress(page, IMAGE, reader)
    assert count["reread_lines"] == count["removed_boxes"] == 1
    assert reader.shapes[0][0] > 70 and reader.shapes[0][1] > 285
    assert reader.visual is orig and removed[0]["text"] == "8"
    assert page.text == page.markdown == page.lines[1].text == TEXT
    assert page.lines[0].text == ""
    assert page.audit_issues[0].text == "8" and page.audit_issues[0].line_id == 0
    assert suppress(page, IMAGE, reader)[1] == []


@pytest.mark.parametrize("token", ["ก", "อ", "พร", "คุณ", "๙ก", "นที", "A", "ิ", "ั", "เ", "่", "้", "๊", "๋", "์",
                                   "๘\nชื่อ", "๑๒๓๔๕๖๗"])
def test_preserve_letters_marks_and_ambiguous_fragments(token):
    page, reader = fixture_page(token), Reader()
    before = page.to_dict()
    assert not suppress(page, IMAGE, reader)[1]
    assert page.to_dict() == before and not reader.shapes


@pytest.mark.parametrize("answer,confidence", [
    (TEXT+"๘", .99), ("", .9), ("กำลังทดสอบอีกบรรทัด", .9), (TEXT, .40), (TEXT, float("nan"))])
def test_readback_can_veto(answer, confidence):
    page = fixture_page()
    before = page.to_dict()
    counts, removed = suppress(page, IMAGE, Reader(answer, confidence))
    assert counts["reread_lines"] == 1 and not removed
    assert page.to_dict() == before


def test_two_boxes_share_one_reread_and_whole_row_must_pass():
    page, reader = fixture_page(), Reader()
    page.lines.append(Line("44", .3, [120, 17, 150, 52], []))
    page.blocks[0].line_ids.insert(1, 2)
    page.blocks[0].text = page.markdown = "8 44\n"+TEXT
    stats, _ = suppress(page, IMAGE, reader)
    assert len(reader.shapes) == stats["removed_rows"] == 1
    assert stats["removed_boxes"] == 2 and page.markdown == TEXT


@pytest.mark.parametrize("reason", ["number", "name", "html", "table", "duplicate", "not_top", "outside", "misaligned"])
def test_uncertain_layout_or_name_context_is_untouched(reason):
    p = fixture_page(main=("ข้อ ๓ "+TEXT if reason == "number" else TEXT))
    if reason == "name":
        p.markdown = "พระรามที่\n"+p.markdown
    if reason == "html":
        p.blocks[0].html = "<table>"
    if reason == "table":
        p.blocks[0].label = "table"
    if reason == "duplicate":
        p.markdown += "\n"+p.markdown
    if reason == "not_top":
        p.lines[0].bbox = [35, 52, 67, 80]
    if reason == "outside":
        p.lines[0].bbox = [0, 19, 66, 46]
    if reason == "misaligned":
        p.lines[0].text = "9"
    before = p.to_dict()
    assert not suppress(p, IMAGE, Reader())[1]
    assert p.to_dict() == before


def test_published_totals_and_no_prior_image_overlap():
    root = Path(__file__).resolve().parents[1] / "eval"
    report = json.loads((root / "thai_overlap_results.json").read_text())
    rows = [json.loads(s) for s in (root / "thai_overlap_pages.jsonl").read_text().splitlines()]
    assert len({p["sha"] for p in rows}) == len(rows) == report["pages"]
    prior = (root / "thai_error_pages.csv").read_text()
    assert all(p["sha"] not in prior for p in rows)
    assert sum(p["reference_chars"] for p in rows) == report["reference_chars"]
    for mode, scores in report["modes"].items():
        assert sum(p["distances"][mode] for p in rows) == scores["edit_distance"]
    assert len(report["removals"]) == report["overlap_counts"]["removed_boxes"]
