"""Safety checks for the optional sparse chart-table split."""
from copy import deepcopy
import json

import numpy as np
import pytest

from tools.thai_sparse_tables import split_sparse


def example():
    image = np.full((300, 460), 255, dtype=np.uint8)
    for y in [140, 170, 200, 230, 260]:
        image[y:y+2, 100 if y == 140 else 15:432] = 140
    for x in [100, 210, 320, 430]:
        image[140:262, x:x+2] = 140
    lines = [dict(text="กราฟรายไตรมาส", bbox=[20, 10, 280, 26])]
    for y, words in [(147, [None, "เกื้อกูล", "น้ำใส", "มั่งมี"]),
                     (177, ["ต้นปี", "๑๒", None, "-"]),
                     (207, ["กลางปี", None, "๕๖", None]),
                     (237, ["ปลายปี", "–", "—", None])]:
        for x, text in zip([22, 130, 240, 350], words):
            if text:
                lines.append(dict(text=text, bbox=[x, y, x+55, y+16]))
    ids = list(range(len(lines)))
    return dict(width=460, height=300, lines=lines, blocks=[dict(line_ids=ids.copy())],
                markdown="\n".join(l["text"] for l in lines),
                regions=[dict(kind="chart", line_ids=ids, bbox=[15, 8, 432, 253])]), image


def test_sparse_grid_does_not_need_a_number_in_the_last_row():
    page, gray = example()
    raw = deepcopy(page)
    result = split_sparse(page, gray)
    assert page == raw
    assert dict(result, regions=raw["regions"]) == raw
    plot, table = result["regions"]
    assert plot["line_ids"] == [0]
    assert table["kind"] == "table"
    assert table["line_ids"] == list(range(1, len(page["lines"])))
    assert split_sparse(result, gray) == result


@pytest.mark.parametrize("case", ["no_rules", "no_dividers", "one_number", "no_headers", "non_chart"])
def test_weak_evidence_does_not_move_lines(case):
    page, gray = example()
    if case == "no_rules":
        gray.fill(255)
    elif case == "no_dividers":
        gray[:, 210:322] = 255
    elif case == "one_number":
        page["lines"][5]["text"] = "-"
    elif case == "no_headers":
        page["lines"][1]["bbox"] = [100, 8, 160, 24]
    else:
        page["regions"][0]["kind"] = "table"
    raw = deepcopy(page)
    assert split_sparse(page, gray) == raw


def test_reject_mismatched_coordinates_and_duplicates():
    page, gray = example()
    with pytest.raises(ValueError):
        split_sparse(page, gray[:-1])
    with pytest.raises(ValueError):
        split_sparse(dict(page, rotation=90), gray)
    page["regions"][0]["line_ids"].append(1)
    with pytest.raises(ValueError):
        split_sparse(page, gray)


def test_panel_provenance_and_scores():
    from eval import bench_sparse_tables as bench
    from eval import prepare_chart_confirmation as previous
    from eval.prepare_sparse_tables import SPARSE

    read = bench.base.read
    rows = read(bench.PLAN)
    audit = json.loads(bench.AUDIT.read_text())
    results = json.loads((bench.REPORT / "sparse_tables_results.json").read_text())
    scores = read(bench.REPORT / "sparse_tables_pages.jsonl")
    assert results["plan_sha256"] == audit["plan_sha256"] == bench.sha(bench.PLAN.read_bytes())
    assert results["screening_sha256"] == bench.sha(bench.AUDIT.read_bytes())
    assert results["sparse_sha256"] == bench.sha(SPARSE.read_bytes())
    assert results["order_sha256"] == bench.sha(previous.ORDER.read_bytes())
    assert audit["previous"] == 3853
    assert all(t["phash_distance"] > 0 and t["max_similarity"] < 90 for t in audit["checks"])
    assert len({r["sha"] for r in rows}) == len(rows) == 30
    assert len({r["pdf_sha256"] for r in rows}) == 13
    old = {r.get("pdf_sha256") for r in read(previous.PLAN) + read(previous.prior.PLAN)}
    assert not old.intersection(r["pdf_sha256"] for r in rows)
    main = [s for s in scores if s["category"] != "related"]
    assert len(main) == 29
    assert bench.summarize(main) == results["primary"]
    for row, s, check in zip(rows, scores, audit["checks"], strict=True):
        assert row["key"] == s["key"] == check["key"]
        assert s["category"] == row["group"]
        assert len({s[m]["markdown_sha256"] for m in bench.MODES}) == 1
        assert s["baseline"]["full"] == s["latest"]["full"] == s["sparse"]["full"]
        n = sum(r["actual"] for r in s["sparse"]["roles"].values())
        assert sorted(s["view"]["line_order"]) == list(range(n))
        assert set(s["delta"]["changed_truth"]) <= {"table"}
        assert len(s["delta"]["changes"]) == sum(t["recovered"] for t in s["targets"])
        if row["group"] in {"control", "standalone"}:
            assert not s["delta"]["changes"]
        for t in row["targets"]:
            assert row["cuts"][t["cut"]][0] == "table" and row["cuts"][t["cut"]-1][0] == "chart"
            assert t["cells"] / 4 <= t["blank"] + t["dash"] <= t["cells"]


def test_dash_hits_require_correct_cell_and_do_not_count_duplicates():
    from eval.audit_sparse_tables import dash_check

    row = dict(key="museum78", targets=[dict(cells=8, dash=2, blank=0)])
    dash = dict(text="-", bbox=[660, 402, 700, 414])
    image = dict(width=1000, height=1000, lines=[dash, dash, dict(dash, bbox=[350, 402, 370, 414])])
    assert dash_check(image, row) == dict(cells=2, boxes=3, hits=1)
