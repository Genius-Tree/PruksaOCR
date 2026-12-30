"""Order metadata invariants, evaluation semantics and published results."""
from copy import deepcopy
import json

import numpy as np
import pytest

from tools.thai_table_order import table_order
from eval import bench_chart_confirmation as bench


def example():
    image = np.full((190, 320), 255, dtype=np.uint8)
    for y in [50, 110, 145]:
        image[y:y+2, 10:310] = 100
    for x in [10, 110, 210, 310]:
        image[50:146, x:x+2] = 100
    lines = [dict(text="ชื่อเอกสาร", bbox=[20, 10, 210, 28])]
    for y, words in [(60, ["องค์การ", "สถาบัน", "บริษัท"]), (84, ["เกื้อกูล", "น้ำใส", "มั่งมี"]),
                     (120, ["๑๒", "๓๔", "๕๖"])]:
        for x, s in zip([30, 130, 230], words):
            lines.append(dict(text=s, bbox=[x, y, x+58, y+14]))
    regions = [dict(kind="body", line_ids=[0]), dict(kind="table", basis="ruled_chart_grid", line_ids=list(range(1, 10)))]
    return dict(width=320, height=190, lines=lines, blocks=[dict(line_ids=list(range(10)))], regions=regions), image


def test_header_order_is_a_separate_view():
    p, image = example()
    raw = deepcopy(p)
    view = table_order(p, image)
    assert p == raw
    assert view["line_order"] == [0,1,4,2,5,3,6,7,8,9]
    assert len(view["tables"][0]["cells"]) == 6
    assert view["tables"][0]["cells"][0]["line_ids"] == [1,4]


def test_abstain_without_support_or_for_unrelated_tables():
    p, image = example()
    expected = dict(line_order=list(range(10)), tables=[])
    assert table_order(p, np.zeros_like(image)) == expected
    p["regions"][1]["basis"] = "layout:table"
    assert table_order(p, image) == expected
    p["regions"][1]["basis"] = "chart_grid"
    p["lines"][8]["text"] = "ชื่อ"
    assert table_order(p, image) == expected


def test_bad_inputs_fail_before_use():
    p, image = example()
    with pytest.raises(ValueError):
        table_order(p, image[:-1])
    p["regions"][1]["line_ids"].append(1)
    with pytest.raises(ValueError):
        table_order(p, image)


def test_link_metrics_distinguish_text_from_location():
    p, image = example()
    positions = [{n+1: (int(n>=6), n%3) for n in range(9)}]
    gold = [dict(header=["องค์การเกื้อกูล", "สถาบันน้ำใส", "บริษัทมั่งมี"], values=[["๑๒", "๓๔", "๕๗"]])]
    view = table_order(p, image)
    assert bench.links(p, positions, gold, view) == dict(numeric_cells=3, proposed=3, matched=3, exact=2)
    view["tables"][0]["cells"][0]["line_ids"] = [1]
    assert bench.links(p, positions, gold, view)["matched"] == 2
    assert bench.links(p, positions, gold, {"tables":[]})["numeric_cells"] == 3
    assert bench.pairs(list(range(10)), positions[0])[1] == 3
    assert bench.pairs(view["line_order"], positions[0])[1] == 0


def test_frozen_panel_integrity_and_results():
    rows = bench.read(bench.PLAN)
    audit = json.loads(bench.AUDIT.read_text())
    cells = json.loads(bench.CELLS.read_text())
    out = json.loads((bench.REPORT / "chart_confirmation_results.json").read_text())
    scores = bench.read(bench.REPORT / "chart_confirmation_pages.jsonl")
    assert out["plan_sha256"] == audit["plan_sha256"] == bench.sha(bench.PLAN.read_bytes())
    assert out["order_sha256"] == bench.sha(bench.Path("tools/thai_table_order.py").read_bytes())
    assert out["cells_sha256"] == bench.sha(bench.CELLS.read_bytes())
    assert out["audit_sha256"] == bench.sha(bench.AUDIT.read_bytes())
    assert audit["previous"] == 3828
    assert all(c["phash_distance"] and c["max_similarity"] < 90 for c in audit["checks"])
    previous = {r.get("pdf_sha256") for r in bench.read(bench.prior.PLAN)}
    assert not previous.intersection(r["pdf_sha256"] for r in rows)
    assert len({r["sha"] for r in rows}) == len(rows) == out["pages"] == 25
    assert len({r["pdf_sha256"] for r in rows}) == out["documents"] == 12
    assert out["detail"] == bench.total_details(scores)
    assert out["overall"] == bench.overview(scores)
    for row, s, check in zip(rows, scores, audit["checks"], strict=True):
        assert row["key"] == s["key"] == check["key"]
        for grid, gold in zip(row["grids"], cells.get(row["key"], []), strict=True):
            assert len(gold["header"]) == len(grid["x"])-1
            assert len(gold["values"]) == len(grid["y"])-2
            assert all(len(v) == len(gold["header"]) for v in gold["values"])
        assert s["latest"]["markdown_sha256"] == s["refined"]["markdown_sha256"] == s["ordered"]["markdown_sha256"]
        assert s["refined"]["full"] == s["ordered"]["full"]
        n = sum(r["actual"] for r in s["ordered"]["roles"].values())
        assert sorted(s["view"]["line_order"]) == list(range(n))
        if row["group"] == "control":
            assert not s["view"]["tables"] and not s["delta"]["changes"]
