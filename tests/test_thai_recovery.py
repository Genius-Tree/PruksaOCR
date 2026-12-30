"""Recovery may insert an unambiguous new reading, never rewrite the original."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from aksonocr_lite import Config, Converter
from aksonocr_lite.schema import AuditSpan, Block, Line, Page
from aksonocr_lite.thai_recovery import Reading, _consensus, propose, recover
from eval.bench_thai_recovery import mask_one, verify_additions

FIRST = "ข้าวที่ซื้อเมื่อเช้านี้"
LAST = "เป็นของนายสมชาย สุขใจ"
MISSING = "ถูกเก็บไว้ในห้องครัว"
BOX = (30, 84, 216, 100)


def sample(first=FIRST, last=LAST):
    lines = [Line(first, .92, [15, 60, 230, 80], []), Line(last, .91, [15, 104, 230, 124], [])]
    source = first+"\n"+last
    block = Block(7, "text", [15, 60, 230, 124], .99, 0, source, line_ids=[0, 1])
    return Page(0, 400, 300, 0, False, source, lines, [block], {})


def reading(text=MISSING, box=BOX):
    return Reading(box, text, .98, 3)


def test_disabled_by_default():
    assert not Config().thai_recovery and not Config(thai_ornaments=True).thai_recovery
    assert not Config(thai_recovery=True).thai_ornaments


def test_only_add_whole_line_without_mutating_old_lines_or_ids():
    p = sample()
    p.audit_summary = {"total_issues": 0}
    old = deepcopy(p)
    stats, edits = recover([p], [[reading()]])
    assert stats["row"] == len(edits) == 1
    assert p.markdown == p.text == "\n".join([FIRST, MISSING, LAST])
    assert p.lines[:2] == old.lines and p.blocks[0].line_ids == [0, 2, 1]
    assert p.audit_issues[0].line_id == 2 and p.audit_issues[0].block_id == 7
    assert p.audit_summary == {"total_issues": 1, "issues_by_kind": {"thai_recovery": 1}}
    verify_additions([old.markdown], [p], edits)
    assert not recover([p], [[reading()]])[1]
    assert mask_one(p) == (len(FIRST)+1, MISSING)
    assert p.markdown == old.markdown and p.lines == old.lines


def test_insertions_apply_right_to_left_and_invert_byte_for_byte():
    p = sample()
    original = p.markdown
    number = reading("๒๓", (186, 33, 216, 47))
    after = reading("ในตลาดสด", (243, 62, 302, 78))
    stats, edits = recover([p], [[number, after, reading()]])
    assert [e["kind"] for e in edits] == ["row", "fragment", "page_number"]
    assert p.markdown == "๒๓\n"+FIRST+" ในตลาดสด\n"+MISSING+"\n"+LAST
    assert p.blocks[0].id == 8 and p.blocks[1].line_ids == [0, 3, 2, 1]
    assert p.blocks[1].bbox[2] == 302 and stats["fragment"] == 1
    verify_additions([original], [p], edits)


@pytest.mark.parametrize("other,text", [
    ("ถูก เก็บไว้\nในห้องครัว", MISSING), ("ถูกเก็บไว้ในห้องคัว", MISSING),
    ("ทํางานหนัก", "ทำงานหนัก"), ("หน้าที่ 23", "๒๓"),
    ("เมื่อเช้านี้", "เมื่อเช้านี้มีตลาด"),
])
def test_skip_repetitions_on_other_pages_despite_spacing_and_ocr_variants(other, text):
    p, other_page = sample(), sample(other)
    before = deepcopy(p)
    candidate = reading(text, (186, 33, 216, 47)) if text.isdecimal() else reading(text)
    stats, edits = recover([p, other_page], [[candidate], []])
    assert not edits and stats["duplicate"] == 1 and p == before


def test_never_duplicate_a_previous_insertion():
    pages = [sample(), sample()]
    stats, edits = recover(pages, [[reading()], [reading()]])
    assert len(edits) == stats["duplicate"] == 1
    assert pages[0].markdown.count(MISSING) == 1 and MISSING not in pages[1].markdown


@pytest.mark.parametrize("reason", ["occupied", "name", "ambiguous", "table", "number", "html",
                                    "intervening", "repeated_block", "embedded", "mark", "partial"])
def test_skip_unsafe_positions(reason):
    p = sample()
    candidates = [reading()]
    if reason == "occupied":
        candidates = [reading(box=(32, 66, 187, 81))]
    if reason == "name":
        p = sample("ผู้เขียนชื่อนายสมชาย", "สุขใจ เป็นคนไทย")
    if reason == "ambiguous":
        candidates.append(reading("ตามปกติ", (130, 82, 218, 101)))
    if reason == "table":
        p.blocks[0].label = "table"
    if reason == "number":
        candidates = [reading("๓๔")]
    if reason == "html":
        p.blocks[0].html = "<table></table>"
    if reason == "intervening":
        p.lines.append(Line("123", .88, [270, 86, 301, 99], []))
        p.blocks[0].line_ids = [0, 2, 1]
        p.markdown = p.blocks[0].text = FIRST+"\n123\n"+LAST
    if reason == "repeated_block":
        p.markdown += "\n"+p.markdown
    if reason == "embedded":
        p.markdown = "ก"+p.markdown
        candidates = [reading(box=(0, 60, 12, 79))]
    if reason == "mark":
        p = sample(last="่"+LAST)
    if reason == "partial":
        candidates = [reading("เช้านี้ได้ออกเดินทางไปประชุมต่างจังหวัด")]
    before = deepcopy(p)
    assert not recover([p], [candidates])[1] and p == before


def test_agreement_requires_full_observed_reading_and_consistent_evidence():
    def read(*texts, conf=.96):
        return _consensus(BOX, [(s, 0, conf) for s in texts])
    assert not read(MISSING)
    assert not read(MISSING, MISSING, "อ่านไม่ตรงกัน", "อ่านไม่ตรงกัน")
    assert not read("่ข้อความ", "่ข้อความ") and not read("๓๒", "๓๒")
    assert not read(MISSING, MISSING, conf=float("nan"))
    assert not read(MISSING, MISSING, conf=.82)
    assert read(MISSING, MISSING, MISSING, MISSING[:-1]).text == MISSING
    assert read("๓๒", "๓๒", "๓๒").text == "๓๒"


def test_propose_redetects_ink_and_reads_pixels_without_language_hints(monkeypatch):
    p = sample()
    image = np.full((p.height, p.width, 3), 255, np.uint8)
    monkeypatch.setattr("aksonocr_lite.thai_recovery.detect_ink_loss",
                        lambda *_: [AuditSpan("ink_loss", "high", list(BOX))])

    class Reader:
        visual = rescorer = True

        def __call__(self, crops):
            assert self.visual is self.rescorer is None and len(crops) == 4
            return [(MISSING, .8, .97)]*4

    def detect(crop, unclip_ratio):
        assert unclip_ratio == 1.8 and crop.shape[:2] == (96, 606)
        return [np.array([[24, 24], [582, 24], [582, 72], [24, 72]])]

    reader = Reader()
    assert not propose(p, image, lambda *a, **k: [], reader)[0]
    result, stats = propose(p, image, detect, reader)
    assert result == [Reading(BOX, MISSING, .97, 4)]
    assert stats["redetected"] == 1 and reader.visual and reader.rescorer
    p.blocks.append(Block(8, "table", list(BOX), .98, 2))
    assert not propose(p, image, detect, reader)[0]


def test_document_looks_ahead_but_keeps_state_local(monkeypatch):
    reader = object.__new__(Converter)
    reader.cfg = SimpleNamespace(thai_recovery=True)

    def page(image, index=0, _table_carry=None, *, _recoveries):
        _recoveries.append([reading()] if index == 0 else [])
        return sample(image)

    monkeypatch.setattr(reader, "_page", page)
    pages = list(reader.document([FIRST, MISSING]))
    assert MISSING not in pages[0].markdown
    assert MISSING in reader.page(FIRST).markdown
    assert MISSING in next(reader.document([FIRST])).markdown


def test_validator_rejects_unrecorded_edits_and_internal_insertion():
    p = sample()
    old = p.markdown
    p.markdown = old.replace("่", "", 1)
    with pytest.raises(ValueError, match="Unrecorded"):
        verify_additions([old], [p], [])
    with pytest.raises(ValueError, match="Split"):
        verify_additions([old], [p], [dict(page=0, offset=1, inserted=MISSING)])


def test_published_holdout_is_distinct_and_paired():
    folder = Path(__file__).resolve().parents[1]/"eval"
    report = json.loads((folder/"thai_recovery_results.json").read_text())
    pages = [json.loads(s) for s in (folder/"thai_recovery_pages.jsonl").read_text().splitlines()]
    assert len({p["sha"] for p in pages}) == report["pages"] == len(pages)
    for older in ("overlap", "ornaments"):
        seen = {json.loads(s)["sha"] for s in (folder/f"thai_{older}_pages.jsonl").read_text().splitlines()}
        assert seen.isdisjoint(p["sha"] for p in pages)
    for mode, scores in report["modes"].items():
        assert sum(p["distances"][mode] for p in pages) == scores["edit_distance"]
    trial = report["simulated"]
    assert sum(r["gain"] for r in trial["rows"]) == trial["edits_saved"]
    assert trial["exact"] <= trial["restored"] <= trial["pages"]
