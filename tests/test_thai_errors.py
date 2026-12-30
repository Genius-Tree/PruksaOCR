"""Check the retrospective audit without private caches or OCR weights."""
from collections import Counter
import csv

import pytest

pytest.importorskip("rapidfuzz")
from eval import analyze_thai_errors as audit


def test_direction_and_character_types():
    assert audit.tally("กิน", "กน") == {("delete", "vowel"): 1}
    assert audit.tally("กา", "ก่า") == {("insert", "tone"): 1}
    assert audit.tally("ลิง", "๑ิง") == {("replace", "consonant"): 1}
    assert [audit.char_type(c) for c in "ฤ๊์๗Aๆ "] == [
        "vowel", "tone", "other_thai_mark", "digit", "other_letter", "symbol", "space"]


def test_diagnostic_reorder_does_not_change_inventory_or_double_count():
    a = "ข้อความคอลัมน์ซ้ายเล่าถึงฤดูฝน"
    b = "ประโยคทางขวามีรายละเอียดเกี่ยวกับภูเขา"
    ref, text = a+b, b+a
    cost = audit.Lev.distance(ref, text)
    assert audit.reorder(ref, text, cost) == (ref, cost)
    result = audit.analyze(dict(id="p", ref=ref, pred=text, cost=cost, dataset="", subset="", sha=""))
    assert result["counts"] == {"order": cost}
    assert sum(result["raw"].values()) == cost
    assert not result["adjusted"]


def test_filler_and_repeats_are_not_anchors():
    assert audit.anchors("........", "........", 8) == []
    assert audit.anchors("abcdefabcdef", "abcdef", 6) == []
    assert audit.reorder("abcdef", "abdef", 1) == ("abdef", 0)


def test_single_substitution_and_contiguous_gap():
    details, pairs = audit.local_details("กขจดมยน", "กขจตมยน" + "!"*20)
    assert details["long_insert"] == 20
    assert details["isolated_four_groups"] == details["isolated_consonant"] == 1
    assert pairs == {"ดต": 1}
    assert audit.local_details("กขจดมย", "กขจตมย")[0]["isolated_replace"] == 0


def test_line_and_box_diagnostics_require_exact_offsets():
    spans = audit.match_spans("abcd ef", enumerate(["abcd", "ef"]))
    assert spans == [(0, 4, 0), (5, 7, 1)]
    assert audit.match_spans("abcd ef", enumerate(["abc", "ef"])) is None
    assert audit.match_spans("abcd ef", enumerate(["abcd"])) is None
    extra = [1, 1, 1, 1, 0, 1, 0]
    assert audit.line_stats(spans, extra)["fully_extra_chars"] == 4
    boxes = [(0, 0, 100, 20), (10, -5, 30, 5)]
    stats = audit.box_stats(spans, boxes, extra, [1-x for x in extra], max_chars=6)
    assert stats["extra"] == stats["correct"] == stats["boxes"] == 1
    assert not audit.overlaps_larger((10, -6, 30, 4), boxes)


def test_published_page_counts_reconcile():
    report = audit.read(audit.ROOT / "thai_error_analysis.json")
    with (audit.ROOT / "thai_error_pages.csv").open(encoding="utf-8-sig") as f:
        pages = list(csv.DictReader(f))
    assert len(audit.index(pages)) == len({p["sha"] for p in pages}) == report["overall"]["pages"]
    assert Counter(p["dataset"] for p in pages) == {k: n for k, _, n in audit.SETS}
    for p in pages:
        net = int(p["output_chars"]) - int(p["reference_chars"])
        assert net == int(p["insert"]) - int(p["delete"]) == int(p["raw_insert"]) - int(p["raw_delete"])
        assert sum(int(p[k]) for k in audit.CLASSES) == int(p["distance"])
        assert sum(int(p["raw_"+k]) for k in audit.OPS) == int(p["distance"])
    for k, c in report["overall"]["categories"].items():
        assert sum(int(p[k]) for p in pages) == c["count"]
    assert sum(int(p["short_box_extra"] or 0) for p in pages) == (
        report["regions"]["short_overlapping_boxes"]["overall"]["extra"])
