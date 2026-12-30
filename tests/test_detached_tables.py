"""Only existing body IDs in a ruled grid may move, including pieces of mixed blocks."""
from copy import deepcopy

import numpy as np
import pytest

from tools.thai_detached_tables import detached_tables


def fixture_page():
    gray = np.full((350, 560), 255, dtype=np.uint8)
    for y in (150, 184, 218, 252):
        gray[y:y+2, 142:544] = 78
    for x in (142, 242, 342, 442, 542):
        gray[150:254, x:x+2] = 78
    lines = [dict(text="เขต ๑", bbox=[165, 120, 223, 138]),
             dict(text="๒", bbox=[275, 120, 290, 138])]
    for y, words in [(158, ("พฤกษา", "๓๔.๒", "45", "–", "๙")),
                     (192, ("เกื้อกูล", "44", "12", None, "23")),
                     (226, ("น้ำนิ่ง", "19", "๒๙", "0", "12"))]:
        for x, word in zip((63, 164, 264, 364, 464), words):
            if word:
                lines.append(dict(text=word, bbox=[x, y, x+61, y+18]))
    lines.append(dict(text="ที่มา สำนักงานเขตพื้นที่การศึกษา", bbox=[116, 262, 492, 284]))
    regions = [dict(kind="chart", basis="layout:chart", bbox=[75, 6, 535, 146], line_ids=[0, 1]),
               dict(kind="body", basis="block_or_margin", bbox=[63, 158, 526, 210], line_ids=list(range(2, 9))),
               dict(kind="body", basis="block_or_margin", bbox=[63, 192, 526, 284], line_ids=list(range(9, 17)))]
    return dict(width=560, height=350, regions=regions, lines=lines,
                markdown="\n".join(l["text"] for l in lines),
                blocks=[dict(line_ids=r["line_ids"].copy()) for r in regions]), gray


def test_group_across_blocks_keep_mixed_caption_and_chart_ticks():
    page, gray = fixture_page()
    frozen = deepcopy(page)
    out = detached_tables(page, gray)
    assert page == frozen
    assert dict(out, regions=page["regions"]) == frozen
    chart, caption, table = out["regions"]
    assert chart["line_ids"] == [0, 1]
    assert caption["line_ids"] == [16]
    assert table["kind"] == "table" and table["line_ids"] == list(range(2, 16))
    assert detached_tables(out, gray) == out


@pytest.mark.parametrize("kind", ["stamp", "chart", "table", "footer", "watermark", "header", "image"])
def test_do_not_move_nonbody_lines(kind):
    page, gray = fixture_page()
    page["regions"][1]["line_ids"].remove(4)
    protected = dict(kind=kind, basis="ink", bbox=page["lines"][4]["bbox"], line_ids=[4])
    page["regions"].append(protected)
    out = detached_tables(page, gray)
    assert protected in out["regions"]
    assert 4 not in out["regions"][-1]["line_ids"]
    assert sorted(i for r in out["regions"] for i in r["line_ids"]) == list(range(17))


@pytest.mark.parametrize("case", ["distant", "no_chart", "no_rules", "no_columns", "no_labels",
                                  "one_numeric_row", "offset", "other_column"])
def test_require_independent_chart_grid_and_data_evidence(case):
    page, gray = fixture_page()
    if case == "distant":
        page["regions"][0]["bbox"][3] = 61
    elif case == "no_chart":
        page["regions"][0]["kind"] = "image"
    elif case == "no_rules":
        gray.fill(255)
    elif case == "no_columns":
        for x in (242, 342, 442):
            gray[150:254, x:x+2] = 255
    elif case == "no_labels":
        for i in (2, 7, 11):
            page["lines"][i]["text"] = "๐"
    elif case == "one_numeric_row":
        for line in page["lines"][7:]:
            line["text"] = "—"
    elif case == "other_column":
        page["regions"][0]["bbox"][2] = 216
    elif case == "offset":
        gray[150:254, 342:344] = 255
        gray[150:254, 399:401] = 78
    assert detached_tables(page, gray) == page


@pytest.mark.parametrize("case", ["rotation", "dewarped", "different_size", "duplicate", "missing"])
def test_reject_invalid_input(case):
    page, gray = fixture_page()
    if case in ("rotation", "dewarped"):
        page[case] = True
    elif case == "different_size":
        gray = gray[10:]
    elif case == "duplicate":
        page["regions"][1]["line_ids"].append(4)
    else:
        page["regions"][1]["line_ids"].remove(4)
    with pytest.raises(ValueError):
        detached_tables(page, gray)
