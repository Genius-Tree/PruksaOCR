"""The cell view only moves original IDs, never their contents or heading slots."""
from copy import deepcopy
import json

import cv2
import numpy as np
import pytest

from tools.thai_cell_groups import cell_group_order, main
from tools.thai_header_rows import header_row_order


def sample():
    image = np.full((390, 540), 255, np.uint8)
    for y in (20, 100, 180, 260, 340):
        image[y:y+2, 20:522] = 0
    image[60:62, 220:522] = 0
    for x in (20, 220, 320, 420, 520):
        image[60 if x in (320, 420) else 20:342, x:x+2] = 0
    lines = []

    def add(x, y, text, width=65):
        lines.append(dict(text=text, bbox=[x, y, x+width, y+30]))

    add(35, 40, "ชื่อสถานศึกษา", 150)
    add(250, 24, "ผลประเมิน พ.ศ. ๒๕๖๘", 218)
    for j, title in enumerate(("ดีเยี่ยม", "ดี", "พอใช้")):
        add(235+100*j, 65, title)
    for j, name in enumerate(("ศรีปทุม", "น้ำหนึ่ง", "พรหมพิริยะ")):
        y = 105+80*j
        add(35, y, name, 140)
        for k, number in enumerate(("๑๑", "45", "45")):
            add(235+100*k, y, number)
        for k, percent in enumerate(("(๑๐.๙)", "(44.55)", "(44.55)")):
            add(235+100*k, y+40, percent)
    add(35, 352, "ที่มา สำนักสถิติ", 181)
    ids = list(range(26))
    return dict(width=540, height=390, lines=lines, markdown="\n".join(l["text"] for l in lines),
                blocks=[dict(line_ids=ids + [26])],
                regions=[dict(kind="table", basis="layout:table", line_ids=ids, bbox=[20,20,520,340]),
                         dict(kind="body", basis="block", line_ids=[26], bbox=[20,350,520,389])]), image


def expected():
    return [j+k for j in (5, 12, 19) for k in (0, 1, 4, 2, 5, 3, 6)]


def test_single_block_multi_level_header_preserves_exact_unicode_and_repeated_values():
    p, im = sample()
    original = deepcopy(p)
    assert header_row_order(p, im)["line_order"] == list(range(27))
    result = cell_group_order(p, im)
    assert p == original and result == cell_group_order(p, im)
    assert result["line_order"] == [*range(5), *expected(), 26]
    table, = result["tables"]
    assert table["fixed_ids"] == list(range(5))
    assert [c["line_ids"] for c in table["cells"][:4]] == [[5], [6,9], [7,10], [8,11]]
    assert "ศรีปทุม" not in json.dumps(result, ensure_ascii=False)


def test_heading_and_body_in_the_middle_of_a_split_table():
    p, im = sample()
    left = [i for i in range(5, 26) if (i-5)%7 in (0, 1, 4)]
    p["blocks"] = [dict(line_ids=[0, 1, *left, 26]), dict(line_ids=[2, 3, 4] +
                  [i for i in range(5,26) if i not in left])]
    result = cell_group_order(p, im)
    assert result["line_order"] == [0, 1, *expected()[:9], 26, 2, 3, 4, *expected()[9:]]


@pytest.mark.parametrize("error", ["same_height", "overlap", "border", "unclear", "reverse",
                                   "partial_horizontal", "missing_vertical", "broken_vertical"])
def test_ambiguous_band_is_left_alone(error):
    p, im = sample()
    if error == "same_height":
        p["lines"][9]["bbox"] = [244, 105, 310, 135]
    elif error == "overlap":
        p["lines"][9]["bbox"] = [244, 116, 310, 146]
    elif error == "border":
        p["lines"][9]["bbox"][2] += 50
    elif error == "unclear":
        p["lines"][9]["text"] = "ทดสอบ"
    elif error == "reverse":
        ids = p["blocks"][0]["line_ids"]
        ids[6], ids[9] = ids[9], ids[6]
    elif error == "partial_horizontal":
        im[140:142, 220:520] = 0
    elif error == "missing_vertical":
        im[103:178, 320:322] = 255
    else:
        im[154:179, 320:322] = 255
    old = header_row_order(p, im)["line_order"]
    result = cell_group_order(p, im)["line_order"]
    assert result[:12] == old[:12]
    assert sorted(result) == sorted(old)


def test_empty_cell_is_not_filled():
    p, im = sample()
    # Leave a whole column empty in the first row by treating both IDs as other content.
    r, body = p["regions"]
    for i in (7, 10):
        r["line_ids"].remove(i)
        body["line_ids"].append(i)
    result = cell_group_order(p, im)
    assert sorted(result["line_order"]) == list(range(27))
    assert all(result["line_order"][i] == i for i in (7, 10, 26))
    assert [c["column"] for c in result["tables"][0]["cells"] if c["row"] == 0] == [0, 1, 3]


def test_wrapped_name_stays_in_input_order():
    p, im = sample()
    p["lines"][9] = dict(text="วิทยาคม", bbox=[35,145,170,175])
    out = cell_group_order(p, im)
    assert out["line_order"][5:12] == [5, 9, 6, 7, 10, 8, 11]


def test_no_table_no_change():
    p, im = sample()
    p["regions"][0]["kind"] = "body"
    assert cell_group_order(p, im) == dict(line_order=list(range(27)), tables=[])


@pytest.mark.parametrize("error", ["rotation", "dewarped", "duplicate", "dimensions"])
def test_reject_invalid_inputs(error):
    p, im = sample()
    if error == "duplicate":
        p["blocks"][0]["line_ids"].append(5)
    elif error == "dimensions":
        im = im[:-1]
    else:
        p[error] = 90 if error == "rotation" else True
    with pytest.raises(ValueError):
        cell_group_order(p, im)


def test_cli(tmp_path, monkeypatch, capsys):
    p, im = sample()
    image = tmp_path/"page.png"
    payload = tmp_path/"input.json"
    assert cv2.imwrite(str(image), im)
    payload.write_text(json.dumps(dict(pages=[p]), ensure_ascii=False))
    monkeypatch.setattr("sys.argv", ["cell-groups", str(image), str(payload)])
    main()
    assert json.loads(capsys.readouterr().out) == cell_group_order(p, im)
    assert json.loads(payload.read_text())["pages"] == [p]
