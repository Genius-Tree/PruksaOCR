"""The opt-in extension requires independent geometry, pixel and reread evidence."""
import json
from pathlib import Path

import numpy as np
import pytest

from aksonocr_lite import Config
from aksonocr_lite.schema import Block, Line, Page
from aksonocr_lite.thai_ornaments import _divider, suppress_artifacts

THAI = "ก่อนออกเดินทางที่หน้าตลาด"
JUNK = "zT ne T 8a 0 S 7x se se N"


class Reader:
    def __init__(self, trial=THAI, confidence=.98):
        self.trial = trial
        self.confidence = confidence
        self.visual = object()
        self.crops = []

    def __call__(self, crops):
        assert self.visual is None
        self.crops.extend(c.shape for c in crops)
        return [(self.trial, 0., self.confidence) for _ in crops]


def sample(token="x4", header="", divider=False):
    image = np.full((120, 340, 3), 255, np.uint8)
    if divider:
        image[12:14, 15:320] = 0
        small = [15, 4, 320, 24]
    else:
        image[26:32, 40:48] = 0
        small = [30, 15, 60, 39]
    image[51:75, 38:52] = 0
    lines = [Line(token, .3, small, []), Line(THAI, .94, [8, 20, 330, 85], [])]
    text = token+"\n"+THAI
    block = Block(0, "text", [0, 0, 340, 110], .99, 0, text, line_ids=[0, 1])
    p = Page(0, 340, 120, 0, False, header+text, lines, [block], {})
    return p, image


def test_previous_overlap_is_unchanged_by_default():
    assert not Config().thai_ornaments
    assert not Config(thai_overlap=True).thai_ornaments
    assert Config(thai_ornaments=True).thai_overlap


def test_upper_mark_duplicate_keeps_entire_original_line_and_audit():
    p, image = sample()
    p.audit_summary = {"total_issues": 0}
    recognizer = Reader(THAI.replace("อ", "ฮ", 1))
    stats, edits = suppress_artifacts(p, image, recognizer)
    assert len(edits) == stats["latin_removed_rows"] == 1
    assert recognizer.crops[0][1] >= 322 and recognizer.visual is not None
    assert p.text == p.markdown == p.lines[1].text == THAI
    assert p.lines[0].text == "" and p.audit_issues[0].text == "x4"
    assert p.audit_summary["issues_by_kind"] == {"thai_latin": 1}
    assert suppress_artifacts(p, image, recognizer)[1] == []


@pytest.mark.parametrize("token", [
    "ABC", "NASA", "IBM", "MAHIDOL SONGKLA M. D.", "M. K.", "A B", "Li", "Bo", "An", "Mr. A", "Dr.",
    "K7 คุณ", "Sก", "Aฤ", "Xฦ", "อ", "Pั", "Kา", "Kเ", "Pำ", "Kิ", "Xู", "G่", "E้", "K๊", "Y๋", "L์",
    "P\nก", "J@x", "7", "เลข 4", "A.P.", "๑๖", "e-mail",
])
def test_words_acronyms_names_marks_and_numbers_stay(token):
    p, im = sample(token)
    before = p.to_dict()
    assert suppress_artifacts(p, im, Reader())[1] == []
    assert p.to_dict() == before


@pytest.mark.parametrize("header", ["นาย\n", "สะพาน\n", "ชื่อ\n", "รัชกาลที่\n", "Prof.\n", "Dr John\n"])
def test_context_veto_for_single_initial(header):
    p, im = sample("K", header=header)
    assert not suppress_artifacts(p, im, Reader())[1]


@pytest.mark.parametrize("reason", ["no_ink", "no_base", "ambiguous", "name", "digit", "table", "confidence",
                                    "nan", "wrong_line", "header", "bad_span", "outside"])
def test_keep_when_evidence_is_weak(reason):
    p, im = sample("P")
    reader = Reader()
    if reason == "no_ink":
        im[:40] = 255
    if reason == "no_base":
        im[40:] = 255
    if reason == "ambiguous":
        p.markdown += "\n"+p.markdown
    if reason == "name":
        reader.trial = THAI+" John"
    if reason == "digit":
        reader.trial = THAI+"1"
    if reason in ("table", "header"):
        p.blocks[0].label = reason
    if reason == "confidence":
        reader.confidence = .4
    if reason == "nan":
        reader.confidence = float("nan")
    if reason == "wrong_line":
        reader.trial = "คนละบรรทัดกัน"
    if reason == "bad_span":
        p.lines[0].text = "G"
    if reason == "outside":
        p.lines[0].bbox = [10, 100, 25, 119]
    before = p.to_dict()
    assert not suppress_artifacts(p, im, reader)[1]
    assert p.to_dict() == before


def test_line_art_requires_visual_evidence_and_unstable_decode():
    for junk in (JUNK, "=============="):
        p, im = sample(junk, divider=True)
        counts, changes = suppress_artifacts(p, im, Reader("o e", .28))
        assert counts["divider_removed_rows"] == 1
        assert changes[0]["kind"] == "divider" and p.markdown == THAI
    p, im = sample(JUNK, divider=True)
    im[:40] = 255
    assert not suppress_artifacts(p, im, Reader("", 0.))[1]


@pytest.mark.parametrize("text,trial,confidence", [
    ("New York London", "", .1), ("MAHIDOL SONGKLA M. D.", "", .2), ("เลขที่ ๑", "", 0.),
    ("----------------นาย", "", .2), ("123456789", "", 0.), (JUNK, JUNK, .1),
    (JUNK, "A B", .97), (JUNK, "John Smith", .24), (JUNK, "ชื่อ", .18),
])
def test_preserve_meaningful_text_even_on_a_rule(text, trial, confidence):
    p, im = sample(text, divider=True)
    assert not suppress_artifacts(p, im, Reader(trial, confidence))[1]


def test_periodic_strokes_and_underlined_print():
    image = np.full((18, 280), 255, np.uint8)
    for i in range(4, 264, 12):
        image[5:13, i:i+5] = 0
    assert _divider(image)
    image[0:2] = 0
    image[3:17, 17:20] = 0
    assert not _divider(image)


def test_paired_holdout_report():
    root = Path(__file__).resolve().parents[1] / "eval"
    report = json.loads((root / "thai_ornaments_results.json").read_text())
    data = [json.loads(x) for x in (root / "thai_ornaments_pages.jsonl").read_text().splitlines()]
    assert len({r["sha"] for r in data}) == len(data) == report["pages"]
    old = (root / "thai_error_pages.csv").read_text() + (root / "thai_overlap_pages.jsonl").read_text()
    assert all(r["sha"] not in old for r in data)
    for mode in ("baseline", "previous", "expanded"):
        assert sum(r["distances"][mode] for r in data) == report["modes"][mode]["edit_distance"]
    assert all(not any("ก" <= c <= "๎" for c in box["text"]) for box in report["removals"])
