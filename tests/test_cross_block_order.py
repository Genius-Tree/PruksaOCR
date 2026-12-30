"""The table view can move IDs only between slots in the same physical table."""
from copy import deepcopy
import json
from random import Random

import cv2
import numpy as np
import pytest

from tools.thai_cross_block_order import cross_block_order, main
from tools.thai_detached_tables import detached_tables
from tools.thai_table_order import table_order


def sample():
    gray = np.full((420, 640), 255, dtype=np.uint8)
    for y in (168, 204, 240, 276):
        gray[y:y+2, 190:592] = 60
    for x in (190, 290, 390, 490, 590):
        gray[168:278, x:x+2] = 60
    lines = [dict(text="เขตที่ ๑", bbox=[205, 136, 250, 157]),
             dict(text="ที่มา พฤกษา", bbox=[40, 308, 350, 328])]
    for y, values in [(176, ["เกื้อกูล", "๒๕.๑", "45", "–", "10"]),
                      (212, ["สระบุรี", "99", "12", None, "23"]),
                      (248, ["น้ำหนึ่ง", "19", "๒๙", "45", "12"])]:
        for x, s in zip([112, 212, 312, 412, 512], values, strict=True):
            if s is not None:
                lines.append(dict(text=s, bbox=[x, y, x+62, y+20]))
    # The first block combines two numeric columns and unrelated source text.
    blocks = [[0], [2, 3, 7, 8, 1, 11, 12], [4, 5, 6, 9, 10, 13, 14, 15]]
    regions = [dict(kind="chart", bbox=[100, 8, 610, 158], basis="layout:chart", line_ids=[0]),
               dict(kind="body", bbox=[40, 168, 594, 330], basis="body", line_ids=list(range(1, 16)))]
    page = dict(lines=lines, width=640, height=420, regions=regions, blocks=[dict(line_ids=b) for b in blocks],
                markdown="\n".join(l["text"] for l in lines))
    return detached_tables(page, gray), gray


def test_permutation_in_mixed_blocks_retains_caption_blank_column_and_duplicate_values():
    p, g = sample()
    before = deepcopy(p)
    view = cross_block_order(p, g)
    assert p == before
    assert view["line_order"] == [0, 2, 3, 4, 5, 1, *range(6, 16)]
    table, = view["tables"]
    assert [(c["row"], c["column"]) for c in table["cells"]] == [
        (r, c) for r in range(3) for c in range(5) if (r, c) != (1, 3)]
    assert set(view) == {"line_order", "tables"}
    assert all(set(c) == {"row", "column", "line_ids"} for c in table["cells"])
    assert "เกื้อกูล" not in json.dumps(view, ensure_ascii=False)
    assert cross_block_order(p, g) == view


def test_multiple_shuffled_blocks_dont_move_caption_or_axis():
    p, g = sample()
    rng = Random(42)
    for _ in range(20):
        order = list(range(16))
        rng.shuffle(order)
        p["blocks"] = [dict(line_ids=order[i:i+3]) for i in range(0, 16, 3)]
        seq = cross_block_order(p, g)["line_order"]
        assert [seq[order.index(i)] for i in (0, 1)] == [0, 1]
        assert [i for i in seq if i > 1] == list(range(2, 16))


@pytest.mark.parametrize("case", ["no_lines", "duplicate_cell", "missing_grid_member", "one_block", "no_chart"])
def test_abstains_when_evidence_is_ambiguous(case):
    p, g = sample()
    if case == "no_lines":
        g.fill(255)
    elif case == "duplicate_cell":
        p["lines"][4]["bbox"] = p["lines"][3]["bbox"]
    elif case == "missing_grid_member":
        p["regions"][1]["line_ids"].append(p["regions"][2]["line_ids"].pop())
    elif case == "one_block":
        p["blocks"] = [dict(line_ids=[i for b in p["blocks"] for i in b["line_ids"]])]
    elif case == "no_chart":
        p["regions"][0]["kind"] = "body"
    assert cross_block_order(p, g) == table_order(p, g)


@pytest.mark.parametrize("case", ["rotation", "dewarped", "wrong_size", "duplicate", "missing", "out_of_range"])
def test_rejects_unsafe_coordinate_frame_or_partition(case):
    p, g = sample()
    if case in ("rotation", "dewarped"):
        p[case] = True
    elif case == "wrong_size":
        g = g[1:]
    elif case == "duplicate":
        p["blocks"][0]["line_ids"].append(5)
    elif case == "missing":
        p["regions"][0]["line_ids"].clear()
    else:
        p["regions"][0]["line_ids"] = [100]
    with pytest.raises(ValueError):
        cross_block_order(p, g)


def test_regular_ruled_grid_and_previous_view():
    p, g = sample()
    g[168:278, 90:92] = 60
    for y in (168, 204, 240, 276):
        g[y:y+2, 90:192] = 60
    p["regions"][2]["basis"] = "layout:table"
    view = cross_block_order(p, g)
    assert view["line_order"] == [0, 2, 3, 4, 5, 1, *range(6, 16)]
    p["regions"][2]["basis"] = "chart_grid"
    assert cross_block_order(p, g) == table_order(p, g) == view


def test_cli_emits_sidecar_only(tmp_path, capsys, monkeypatch):
    page, gray = sample()
    image = tmp_path/"page.png"
    source = tmp_path/"ocr.json"
    assert cv2.imwrite(str(image), gray)
    raw = json.dumps(dict(pages=[page]), ensure_ascii=False)
    source.write_text(raw)
    monkeypatch.setattr("sys.argv", ["cross_block_order", str(image), str(source)])
    main()
    assert json.loads(capsys.readouterr().out) == cross_block_order(page, gray)
    assert source.read_text() == raw


def test_interleaved_tables_cannot_borrow_slots_or_column_labels():
    p, g = sample()
    # Second table is below the first. Each block contains IDs from both.
    q = deepcopy(p)
    for line in q["lines"]:
        line["bbox"][1] += 420
        line["bbox"][3] += 420
    for region in q["regions"]:
        region["line_ids"] = [i+16 for i in region["line_ids"]]
        region["bbox"][1] += 420
        region["bbox"][3] += 420
    p["height"] *= 2
    p["lines"] += q["lines"]
    p["regions"] += q["regions"]
    for b in p["blocks"]:
        b["line_ids"] = [v for i in b["line_ids"] for v in (i, i+16)]
    view = cross_block_order(p, np.vstack([g, g]))
    order = [0, 2, 3, 4, 5, 1, *range(6, 16)]
    assert view["line_order"] == [v for i in order for v in (i, i+16)]
    assert [t["region_id"] for t in view["tables"]] == [2, 5]
