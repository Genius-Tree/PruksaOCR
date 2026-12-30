"""The experiment may move existing lines only between eligible regions."""
from copy import deepcopy

import cv2
import numpy as np
import pytest

from tools.thai_grid_recheck import recheck


def example(columns=4):
    image = np.full((300, 540, 3), 255, np.uint8)
    for y in (30, 90, 150, 185, 220):
        image[y:y+2, 100 if y <= 150 else 16:502] = 126
    step = 400 // columns
    for x in range(100, 501, step):
        image[150:222, x:x+2] = 126
    lines = [dict(text="จันทร์เจ้า", bbox=[75, 10, 200, 26]),
             dict(text="๐", bbox=[67, 149, 90, 165]),
             dict(text="สรุปปีนี้", bbox=[22, 192, 89, 208])]
    for y, word in [(159, "ภูมิภาค"), (193, "๔๒.๓")]:
        for i in range(columns):
            x = 100 + step*i + step//2
            lines.append(dict(text=word, bbox=[x-37, y, x+37, y+16]))
    chart = dict(kind="chart", basis="layout:chart", bbox=[15, 5, 504, 230], line_ids=list(range(len(lines))))
    page = dict(width=540, height=300, lines=lines, regions=[chart],
                blocks=[dict(line_ids=chart["line_ids"].copy())], markdown=" ".join(t["text"] for t in lines))
    return page, image


def table_ids(page):
    return {i for r in page["regions"] if r["kind"] == "table" for i in r["line_ids"]}


@pytest.mark.parametrize("columns", [2, 4])
def test_preserve_reader_and_axis(columns):
    page, image = example(columns)
    before = deepcopy(page)
    out = recheck(page, image)
    assert page == before
    assert dict(out, regions=page["regions"]) == before
    assert table_ids(out) == set(range(2, len(page["lines"])))
    assert out["regions"][0]["line_ids"] == [0, 1]
    assert recheck(out, image) == out


@pytest.mark.parametrize("case", ["blank", "no_stub", "no_values", "no_divisions"])
def test_missing_evidence(case):
    page, image = example()
    if case == "blank":
        image.fill(255)
    elif case == "no_stub":
        image[:, :100] = 255
    elif case == "no_values":
        for line in page["lines"][7:]:
            line["text"] = "–"
    else:
        for x in (200, 300, 400):
            image[150:223, x:x+2] = 255
    assert recheck(page, image) == page


@pytest.mark.parametrize("case", ["frame", "round", "native", "solid", "missing_header", "no_peers", "open"])
def test_stamp_requires_outer_frame_and_numeric_alignment(case):
    page, image = example()
    red = (0, 0, 210)
    if case == "round":
        cv2.circle(image, (450, 157), 46, red, 2)
    else:
        cv2.rectangle(image, (401, 90), (500, 221), red, -1 if case == "solid" else 2)
    if case == "open":
        image[87:98, 398:503] = 255
    chart, = page["regions"]
    ids = [10] if case == "missing_header" else [6, 10]
    peers = [] if case == "no_peers" else [3, 4, 5, 7, 8, 9]
    chart["line_ids"] = [i for i in chart["line_ids"] if i not in ids + peers]
    page["regions"] += [dict(kind="table", basis="chart_grid", bbox=[15, 150, 400, 222], line_ids=peers),
                        dict(kind="stamp", basis="layout:seal" if case == "native" else "ink",
                             bbox=[398, 88, 503, 224], line_ids=ids)]
    before = deepcopy(page)
    out = recheck(page, image)
    assert before == page
    assert table_ids(out).intersection(ids) == (set(ids) if case == "frame" else set())
    assert sorted(i for r in out["regions"] for i in r["line_ids"]) == list(range(11))


def test_dense_table_header_only():
    page, image = example()
    image.fill(255)
    chart, = page["regions"]
    chart.update(line_ids=[0, 1], bbox=[15, 5, 504, 230])
    page["lines"][0]["bbox"] = [50, 10, 141, 26]
    for j in range(10):
        x = 19 + 46*j
        page["lines"].append(dict(text="๑๐", bbox=[x, 14, x+41, 30]))
    page["regions"].append(dict(kind="table", basis="chart_grid", bbox=chart["bbox"],
                                line_ids=list(range(2, len(page["lines"])))))
    out = recheck(page, image)
    assert out["regions"][0]["line_ids"] == [1]
    assert 0 in table_ids(out)


def test_invalid_coordinate_frame_or_partition():
    page, image = example()
    for invalid in (image[:100], image[:, :, 0]):
        with pytest.raises(ValueError):
            recheck(page, invalid)
    with pytest.raises(ValueError):
        recheck(dict(page, rotation=90), image)
    page["regions"][0]["line_ids"].append(0)
    with pytest.raises(ValueError):
        recheck(page, image)
