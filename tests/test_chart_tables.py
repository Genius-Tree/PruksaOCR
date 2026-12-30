"""The chart/table splitter must only change classification metadata."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from aksonocr_lite import Config, Converter
from aksonocr_lite.schema import Block, Line, Page
from aksonocr_lite.thai_chart_tables import rulings, split
from aksonocr_lite.thai_regions import capture
from eval.bench_chart_tables import AUDIT, GRAPHICS, MODES, PLAN, REPORT, compare, read, sha, summarize
from eval.bench_modern_regions import partition


def fixture(nrows=4, ncols=3):
    lines = [Line("นางสาวเกื้อกูล แซ่ตั้ง", .98, [10, 12, 172, 26], [])]
    for y in range(nrows):
        for x in range(ncols):
            txt = f"{y}{x}.๕%" if x else f"พื้นที่ที่ {y+1}"
            left, top = x*110+15, y*24+107
            lines.append(Line(txt, .99, [left, top, left+70, top+13], []))
    box = [0, 0, 340, 212]
    ids = list(range(len(lines)))
    block = Block(0, "chart", box, .9, 0., text="\n".join(l.text for l in lines), line_ids=ids)
    page = Page(0, 340, 212, 0, False, block.text, lines, [block], {})
    img = np.full((212, 340, 3), 255, dtype=np.uint8)
    img[102:200:24, :332] = 6
    img[102:200, :332:110] = 6
    return page, img


@pytest.mark.parametrize("options", [{"thai_chart_tables": True}, {"mode": "table"}])
def test_metadata_only_with_ruled_grid_and_thai_marks(options):
    p, image = fixture(nrows=3)
    old = p.to_dict()
    assert not Config().thai_chart_tables
    engine = object.__new__(Converter)
    engine.cfg = Config(**options)
    assert engine.cfg.thai_regions
    p.regions = capture(image, old["blocks"], old["lines"], chart_tables=True)
    assert all(p.regions[0]["rules"])
    after = engine._final_order(p).to_dict()
    assert after.pop("regions") == p.regions and after == old
    assert partition(p.regions, 10) == ["chart"]+["table"]*9
    assert all("rules" not in r for r in p.regions)
    assert p.regions[-1]["basis"] == "chart_grid"


def test_unruled_grid_and_duplicate_line_ownership():
    p, _ = fixture()
    regions = [dict(kind="chart", bbox=[0,0,340,212], line_ids=list(range(13)))]
    snapshot = deepcopy(regions)
    result = split(p, regions, [])
    assert regions == snapshot
    assert partition(result, 13) == ["chart"] + ["table"]*12
    before = p.to_dict() | dict(regions=regions)
    after = p.to_dict() | dict(regions=result)
    r = dict(key="fixture", zones=dict(chart=[[0,0,1000,480]], table=[[0,480,1000,1000]]))
    assert compare(r, before, after)["mixed_recovered"] == 12
    after["lines"][0]["text"] += "้"
    with pytest.raises(ValueError):
        compare(r, before, after)
    with pytest.raises(ValueError):
        partition(result+[result[1]], 13)


@pytest.mark.parametrize("nrows,ncols", [(2, 3), (4, 2), (1, 3)])
def test_sparse_rows_and_two_column_prose_abstain(nrows, ncols):
    p, _ = fixture(nrows, ncols)
    regions = [dict(kind="chart", bbox=[0,0,340,212], line_ids=list(range(len(p.lines))))]
    assert split(p, regions, []) == regions


def test_repeated_numeric_axis_without_grid_is_not_a_table():
    p, _ = fixture()
    for l in p.lines[1:]:
        l.text = "24.5%"
    regions = [dict(kind="chart", bbox=[0,0,340,212], line_ids=list(range(13)))]
    assert split(p, regions, []) == regions
    assert rulings(np.zeros((6,6), dtype=np.uint8), [0,0,6,6]) == ([], [])
    assert split(SimpleNamespace(lines=[]), [dict(kind="chart", bbox=[0,0,1,1], line_ids=[])], [])[0]["line_ids"] == []


def test_published_holdout_is_disjoint_and_scores_reconcile():
    rows = read(PLAN)
    scores = read(REPORT/"chart_tables_pages.jsonl")
    summary = json.loads((REPORT/"chart_tables_results.json").read_text())
    audit = json.loads(AUDIT.read_text())
    assert summary["plan_sha256"] == audit["plan_sha256"] == sha(PLAN.read_bytes())
    assert summary["graphics_sha256"] == sha(GRAPHICS.read_bytes())
    assert len(rows) == len({r["sha"] for r in rows}) == summary["pages"] == 46
    assert (audit["previous"], audit["train"], audit["dev"]) == (3782, 232, 64)
    for name in ["modern_regions_labels", "modern_regions_unused", "modern_thai_v1_plan"]:
        assert not {r["sha"] for r in rows} & {r["sha"] for r in read(REPORT/(name+".jsonl"))}
    for row, s, a in zip(rows, scores, audit["checks"], strict=True):
        assert s["key"] == a["key"] == row["key"]
        assert a["phash_distance"] > 0 and a["max_similarity"] < 90
        old, new = s["latest"], s["regions"]
        assert old["markdown_sha256"] == new["markdown_sha256"]
        assert old["full"] == new["full"]
        assert all(old["roles"][k]["fixed"] == new["roles"][k]["fixed"] for k in new["roles"])
        assert len(s["delta"]["changes"]) == sum(s["delta"]["changed_truth"].values())
        assert new["roles"]["table"]["assigned"]-old["roles"]["table"]["assigned"] == len(s["delta"]["changes"])
    for mode in MODES:
        assert summarize(scores, mode) == summary["overall"][mode]


def test_embedded_grid_with_wrapped_labels_and_one_value_row():
    # Four columns with a deep header and a single numerical series.
    from aksonocr_lite.thai_chart_tables import _under_plot

    chart = dict(kind="chart", bbox=[0,0,400,320])
    lines = [Line("40",.99,[12,76,30,88],[]), Line("0",.99,[12,187,28,199],[])]
    for pos in range(4):
        x = 75+80*pos
        for y, text in [(218,"ผู้เข้าชม"),(240,"รายวัน"),(285,"๒๕")]:
            lines.append(Line(text,.96,[x,y,x+36,y+18],[]))
    ids = list(range(len(lines)))
    horizontal = [(y,50,370) for y in (192,270,314)]
    vertical = [(x,192,314) for x in range(50,371,80)]
    actual = _under_plot(lines,ids,(horizontal,vertical),chart["bbox"])
    assert actual == set(ids[2:])
    assert not _under_plot(lines,ids,(horizontal,[]),chart["bbox"])
    assert not _under_plot(lines,ids,(horizontal[:2],vertical),chart["bbox"])
    for line in lines[2:]:
        line.text = "ข้อความ"
    assert not _under_plot(lines,ids,(horizontal,vertical),chart["bbox"])


def test_post_review_results_are_kept_separate():
    replay = json.loads((REPORT/"chart_tables_replay.json").read_text())
    after = read(REPORT/"chart_tables_replay_pages.jsonl")
    original = read(REPORT/"chart_tables_pages.jsonl")
    assert replay["plan_sha256"] == sha(PLAN.read_bytes())
    assert summarize(after, "refined") == replay["overall"]
    for prior, revised in zip(original, after, strict=True):
        assert prior["key"] == revised["key"]
        assert prior["latest"]["markdown_sha256"] == revised["refined"]["markdown_sha256"]
        assert prior["latest"]["full"] == revised["refined"]["full"]
        assert revised["delta"]["mixed_recovered"] <= revised["delta"]["mixed_table_lines"]
