"""Body table detection and review metadata must leave all text untouched."""
from copy import deepcopy
import json

import numpy as np
import pytest

from tools.thai_body_tables import split_body, dash_candidates


def example():
    gray = np.full((350, 500), 255, dtype=np.uint8)
    for y in [35, 85, 140, 170, 200, 230]:
        gray[y:y+2, 100 if y <= 140 else 15:432] = 140
    for x in [100, 210, 320, 430]:
        gray[140:232, x:x+2] = 140
    lines = [dict(text="ชื่อเฉพาะข้างกราฟ", bbox=[14, 10, 246, 26])]
    for y, words in [(147, [None, "เกื้อกูล", "น้ำใส", "มั่งมี"]),
                     (177, ["ต้นปี", "๑๒", None, "123"]),
                     (207, ["กลางปี", None, "๕๖", None])]:
        for x, word in zip([22, 130, 240, 350], words):
            if word:
                lines.append(dict(text=word, bbox=[x, y, x+55, y+16]))
    lines.append(dict(text="ข้อความต่อท้าย", bbox=[20, 255, 250, 272]))
    ids = list(range(len(lines)))
    return dict(width=500, height=350, lines=lines, blocks=[dict(line_ids=ids.copy())],
                markdown="\n".join(l["text"] for l in lines),
                regions=[dict(kind="body", line_ids=ids, bbox=[15, 10, 432, 273])]), gray


def test_only_membership_changes_including_names_and_thai_marks():
    page, gray = example()
    raw = deepcopy(page)
    result = split_body(page, gray)
    assert page == raw
    assert dict(result, regions=page["regions"]) == page
    assert result["regions"][0]["line_ids"] == [0, len(page["lines"])-1]
    assert result["regions"][1]["line_ids"] == list(range(1, len(page["lines"])-1))
    assert result["regions"][1]["kind"] == "table"
    assert split_body(result, gray) == result


def test_preserve_other_regions_and_split_across_blocks():
    page, gray = example()
    page["regions"] = [dict(kind="body", line_ids=[0,1,2,3]), dict(kind="body", line_ids=[4,5,6,7,9]),
                       dict(kind="footer", line_ids=[8])]
    result = split_body(page, gray)
    assert result["regions"][2] == page["regions"][2]
    assert result["regions"][-1]["line_ids"] == [1,2,3,4,5,6,7]


@pytest.mark.parametrize("case", ["plain", "no_plot", "no_headings", "no_numbers", "not_body"])
def test_abstain(case):
    page, gray = example()
    if case == "plain":
        gray.fill(255)
    elif case == "no_plot":
        gray[:130] = 255
    elif case == "no_headings":
        page["lines"][1]["bbox"] = [10, 10, 70, 30]
    elif case == "no_numbers":
        for l in page["lines"]:
            if l["text"].isdigit():
                l["text"] = "—"
    elif case == "not_body":
        page["regions"][0]["kind"] = "chart"
    assert split_body(page, gray) == page


def test_dash_preview_does_not_emit_text_or_duplicate_existing_box():
    page, gray = example()
    gray[185:187, 263:270] = 0
    gray[185:187, 147:154] = 0
    raw = deepcopy(page)
    assert dash_candidates(page, gray) == [[263,185,270,187]]
    assert raw == page
    gray[185:187, 271:274] = 0
    assert dash_candidates(page, gray) == []


def test_reject_wrong_frame_and_missing_ids():
    page, gray = example()
    for f in (split_body, dash_candidates):
        with pytest.raises(ValueError):
            f(page, gray[:-1])
        with pytest.raises(ValueError):
            f(dict(page, dewarped=True), gray)
    page["regions"][0]["line_ids"].pop()
    with pytest.raises(ValueError):
        split_body(page, gray)


def test_body_panel_integrity_and_diagnostics():
    from eval import bench_body_tables as bench
    from eval import prepare_body_tables as prepare
    from eval.stress_body_tables import total

    scores = bench.base.read(bench.REPORT / "body_tables_pages.jsonl")
    rows = bench.base.read(bench.PLAN)
    report = json.loads((bench.REPORT / "body_tables_results.json").read_text())
    audit = json.loads(bench.AUDIT.read_text())
    assert report["plan_sha256"] == audit["plan_sha256"] == bench.sha(bench.PLAN.read_bytes())
    assert report["screening_sha256"] == bench.sha(bench.AUDIT.read_bytes())
    assert report["body_sha256"] == bench.sha(prepare.BODY.read_bytes())
    assert report["sparse_sha256"] == bench.sha(prepare.previous.SPARSE.read_bytes())
    assert audit["previous"] == 3883 and audit["train"] == 232 and audit["dev"] == 64
    assert len({r["sha"] for r in rows}) == len(rows) == 36
    assert len({r["pdf_sha256"] for r in rows}) == 11
    for prior in (prepare.previous.PLAN, prepare.previous.previous.PLAN, prepare.prior.PLAN):
        blocked = {r.get("pdf_sha256") for r in bench.base.read(prior)}
        assert not blocked.intersection(r["pdf_sha256"] for r in rows)
    for row, s, check in zip(rows, scores, audit["checks"], strict=True):
        assert row["key"] == s["key"] == check["key"]
        assert check["phash_distance"] > 0 and check["max_similarity"] < 90
        assert s["latest"]["markdown_sha256"] == s["body"]["markdown_sha256"]
        assert s["latest"]["full"] == s["body"]["full"]
        assert len(s["delta"]["changes"]) == sum(s["delta"]["changed_truth"].values())
        assert len(s["targets"]) == len(row["targets"])
    assert bench.summarize(scores) == report["overall"]
    stress = json.loads((bench.REPORT / "body_tables_stress.json").read_text())
    for data in stress.values():
        assert total(data["pages"]) == data["summary"]
    marks = json.loads((bench.REPORT / "body_tables_audit.json").read_text())["dash_total"]
    assert marks["detected"] + marks["added"] == marks["covered"] <= marks["dashes"]
    assert marks["proposed"] == report["overall"]["candidates"]


def test_primary_csv_matches_every_frozen_page():
    import csv

    from eval import bench_body_tables as bench

    scores = bench.base.read(bench.REPORT / "body_tables_pages.jsonl")
    with (bench.REPORT / "body_tables.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = [(s, mode) for s in scores for mode in bench.MODES]
    for row, (s, mode) in zip(rows, expected, strict=True):
        assert (row["page"], row["mode"]) == (s["key"], mode)
        metrics = s[mode]
        assert float(row["full_pct"]) == metrics["full"]["accuracy_pct"]
        assert int(row["correct_boxes"]) == sum(r["hits"] for r in metrics["roles"].values())
        assert int(row["all_boxes"]) == sum(r["actual"] for r in metrics["roles"].values())
        for role in ("body", "chart", "table", "header", "footer"):
            score = row[role + "_pct"]
            assert (float(score) if score else None) == metrics["roles"][role]["routed"]["accuracy_pct"]
