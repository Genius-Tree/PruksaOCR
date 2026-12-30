"""Geometry, preservation, attribution and transcript review for modern Thai pages."""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import json

import numpy as np
import pytest

from aksonocr_lite import Config, Converter
from aksonocr_lite.schema import Block, Line, Page
from aksonocr_lite.thai_regions import assign, audit_body, audit_reference, capture
from eval.bench_modern_regions import (LABELS, MODES, REPORT, aggregate, ground_truth,
                                      partition, read, sha, split_reference, verify)


def example():
    boxes = [[20, 300, 400, 330], [40, 400, 409, 430], [50, 500, 411, 534],
             [500, 400, 580, 450], [600, 400, 660, 450], [20, 956, 242, 975]]
    texts = ["นางสาวเกื้อกูล แซ่ตั้ง", "ข้อความยาวสำหรับทดสอบบรรทัดแรก",
             "ผู้ใช้ต้องตรวจคำถอดอีกครั้งก่อนดำเนินงาน", "50.04", "๕๑.๗", "กุมภาพันธ์"]
    lines = [Line(t, .99, box, []) for t, box in zip(texts, boxes)]
    block = Block(0, "text", [0, 0, 800, 1000], .9, 0., text="\n".join(texts),
                  line_ids=list(range(len(lines))))
    return Page(0, 800, 1000, 0, False, block.text, lines, [block], {})


def test_compact_json_when_disabled_and_default_region_equivalence():
    p = example()
    old = p.to_dict()
    assert "regions" not in old and not Config(thai_regions=False).thai_regions
    engine = object.__new__(Converter)
    engine.cfg = Config()
    p.regions = [dict(kind="chart", bbox=[480, 375, 700, 510], basis="test")]
    page = engine._final_order(p)
    verify(old, page.to_dict())
    assert partition(page.regions, 6) == ["body"]*3 + ["chart", "chart", "footer"]
    assert page.to_dict()["lines"] == old["lines"]
    assert page.markdown == old["markdown"]


def test_audit_flags_do_not_modify_names_marks_or_layout():
    p = example()
    p.regions = assign(p, [dict(kind="chart", bbox=[480, 375, 700, 510], basis="test")])
    frozen = deepcopy(asdict(p))
    assert not audit_reference(p, p.markdown)
    assert not audit_body(p, p.markdown)
    assert audit_reference(p, p.lines[0].text)[0]["line_ids"] == [3, 4]
    assert audit_body(p, p.lines[0].text)[0]["line_ids"] == [1, 2]
    assert not audit_body(p, "\n".join(line.text for line in reversed(p.lines)))
    assert asdict(p) == frozen
    with pytest.raises(ValueError):
        audit_reference(p, "<figure></figure>")


def test_unruled_table_and_empty_image():
    p = example()
    p.lines = [Line("๑.๕๐", .99, [x, y, x+50, y+20], []) for y in range(200, 400, 40)
               for x in (100, 360)]
    p.blocks[0].line_ids = list(range(10))
    regions = assign(p, [dict(kind="image", bbox=[0, 600, 500, 800], basis="test")])
    assert regions[0]["line_ids"] == []
    assert partition(regions, 10) == ["table"]*10


def test_capture_retains_visual_boxes_and_avoids_mutating_raw_layout():
    p = example()
    blocks = [dict(label="chart", bbox=[480, 375, 700, 510])]
    lines = [asdict(line) for line in p.lines]
    raw = deepcopy((blocks, lines))
    frame = np.full((1000, 800, 3), 255, dtype=np.uint8)
    hints = capture(frame, blocks, lines)
    assert hints[0]["kind"] == "chart"
    assert (blocks, lines) == raw and (frame == 255).all()
    assert capture(frame[:1, :1], [], []) == []


def test_independent_spatial_reference_and_ownership_guards():
    p = example().to_dict()
    row = dict(key="x", zones={"table": [[600, 350, 950, 480]], "footer": [[0, 900, 1000, 1000]]},
               spans={"footer": [-1]})
    ref = split_reference(row, "ก\n<table><tr><td>ข</td></tr></table>\nหน้า 1")
    assert ref["body"] == "ก" and ref["footer"] == "หน้า 1" and "ข" in ref["table"]
    assert ground_truth(row, p) == ["body"]*3 + ["table", "table", "footer"]
    for ids in ([0, 0], [1], [2, 0]):
        with pytest.raises(ValueError):
            partition([dict(kind="body", line_ids=ids)], 2)
    changed = dict(p, markdown=p["markdown"]+"่", regions=[])
    with pytest.raises(ValueError):
        verify(p, changed)


def test_held_out_artifacts_reconcile():
    plan = read(LABELS)
    scores = read(REPORT / "modern_regions_pages.jsonl")
    checks = json.loads((REPORT / "modern_regions_screening.json").read_text())
    results = json.loads((REPORT / "modern_regions_results.json").read_text())
    assert len({r["sha"] for r in plan}) == len(plan) == results["pages"]
    assert results["reference_sha256"] == sha(LABELS.read_bytes())
    assert checks["previous"] == 3707
    unused = read(REPORT / "modern_regions_unused.jsonl")
    assert len(unused) == 35
    for key in ("id", "sha"):
        assert len({r[key] for r in plan + unused}) == len(plan) + len(unused)
    assert not {r["sha"] for r in plan} & {r["sha"] for r in read(REPORT/"modern_thai_v1_plan.jsonl")}
    for r, s, audit in zip(plan, scores, checks["checks"], strict=True):
        assert r["id"] == s["id"] == audit["id"]
        assert audit["phash_distance"] > 0 and audit["max_reference_similarity"] < 90
        assert s["latest"]["markdown_sha256"] == s["regions"]["markdown_sha256"]
        assert s["latest"]["full"] == s["regions"]["full"]
        for mode in MODES:
            counts = Counter()
            for k, role in s[mode]["roles"].items():
                counts["actual"] += role["actual"]
                counts["assigned"] += role["assigned"]
                assert role["hits"] <= min(role["assigned"], role["actual"])
                assert role["fixed"] == s["latest"]["roles"][k]["fixed"]
            assert counts["actual"] == counts["assigned"]
    for mode in MODES:
        assert aggregate(scores, mode) == results["overall"][mode]
