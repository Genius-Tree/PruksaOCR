"""Unit tests for Phase 2 Table Structure (Wired Grid, SLANeXt parser, Containment Matching,
Cell-Level Ink Recovery) and Safe CTC-Lattice Suggested Fixes."""
from __future__ import annotations

import cv2
import numpy as np

from aksonocr_lite.audit import CTCAnalyzer, detect_ink_loss
from aksonocr_lite.table import (
    extract_wired_grid,
    find_empty_ink_cells,
    fuse_topology_with_cell_det,
    grid_to_html,
    linear_sum_assignment_np,
    match_lines_to_cells,
    parse_sla_structure,
)


def _post(chars: list[str], frames: list[dict[str, float]]) -> np.ndarray:
    p = np.zeros((len(frames), len(chars)), np.float32)
    for t, f in enumerate(frames):
        for c, v in f.items():
            p[t, chars.index(c)] = v
    return p


def test_extract_wired_grid_simple_and_merged_spans():
    # 3 rows x 3 cols with merged colspan=2 header at (0, 1..2) and merged rowspan=2 at (1..2, 0)
    img = np.full((260, 420, 3), 255, dtype=np.uint8)
    ys = [20, 90, 165, 240]
    xs = [20, 140, 280, 400]
    # Outer box
    cv2.rectangle(img, (xs[0], ys[0]), (xs[-1], ys[-1]), (15, 15, 15), 2)
    # Row 1 divider (full width)
    cv2.line(img, (xs[0], ys[1]), (xs[-1], ys[1]), (15, 15, 15), 2)
    # Row 2 divider ONLY on cols 1..2 (so col 0 spans rows 1..2!)
    cv2.line(img, (xs[1], ys[2]), (xs[-1], ys[2]), (15, 15, 15), 2)
    # Col 1 divider (full height)
    cv2.line(img, (xs[1], ys[0]), (xs[1], ys[-1]), (15, 15, 15), 2)
    # Col 2 divider ONLY on rows 1..2 (so row 0 spans cols 1..2!)
    cv2.line(img, (xs[2], ys[1]), (xs[2], ys[-1]), (15, 15, 15), 2)

    cells, sc = extract_wired_grid(img)
    assert sc >= 0.75
    by_rc = {(c["row"], c["col"]): c for c in cells}
    assert len(cells) == 7  # 9 slots minus 1 colspan merge minus 1 rowspan merge
    assert by_rc[(0, 1)]["colspan"] == 2 and by_rc[(0, 1)]["rowspan"] == 1
    assert by_rc[(1, 0)]["rowspan"] == 2 and by_rc[(1, 0)]["colspan"] == 1


def test_extract_wired_grid_rejects_wireless_table():
    # Only top & bottom horizontal lines (no vertical walls) -> must return empty so SLANeXt/TATR handles it
    img = np.full((240, 400, 3), 255, dtype=np.uint8)
    cv2.line(img, (20, 20), (380, 20), (15, 15, 15), 2)
    cv2.line(img, (20, 70), (380, 70), (15, 15, 15), 2)
    cv2.line(img, (20, 220), (380, 220), (15, 15, 15), 2)
    cells, sc = extract_wired_grid(img)
    assert cells == [] and sc == 0.0


def test_parse_sla_structure_with_spans_and_prune_empty_cols():
    toks = [
        "<thead>", "<tr>", "<td", ' rowspan="2"', ">", "</td>", "<td", ' colspan="2"', ">", "</td>", "</tr>",
        "<tr>", "<td></td>", "<td></td>", "</tr>", "</thead>",
        "<tbody>", "<tr>", "<td></td>", "<td></td>", "<td></td>", "</tr>", "</tbody>",
    ]
    boxes = [
        [0, 0, 100, 60], [100, 0, 300, 30],
        [100, 30, 200, 60], [200, 30, 300, 60],
        [0, 60, 100, 90], [100, 60, 200, 90], [200, 60, 300, 90],
    ]
    cells = parse_sla_structure(toks, boxes)
    assert len(cells) == 7
    assert cells[0]["rowspan"] == 2 and cells[0]["is_header"] is True
    assert cells[1]["colspan"] == 2 and cells[1]["is_header"] is True
    assert cells[4]["row"] == 2 and cells[4]["col"] == 0 and cells[4]["is_header"] is False

    # Test pruning a phantom empty middle column on a simple 2-row x 3-col table
    simple_cells = [
        {"bbox": [0, 0, 100, 30], "row": 0, "col": 0, "rowspan": 1, "colspan": 1, "is_header": True},
        {"bbox": [100, 0, 200, 30], "row": 0, "col": 1, "rowspan": 1, "colspan": 1, "is_header": True},
        {"bbox": [200, 0, 300, 30], "row": 0, "col": 2, "rowspan": 1, "colspan": 1, "is_header": True},
        {"bbox": [0, 30, 100, 60], "row": 1, "col": 0, "rowspan": 1, "colspan": 1, "is_header": False},
        {"bbox": [100, 30, 200, 60], "row": 1, "col": 1, "rowspan": 1, "colspan": 1, "is_header": False},
        {"bbox": [200, 30, 300, 60], "row": 1, "col": 2, "rowspan": 1, "colspan": 1, "is_header": False},
    ]
    lines = [
        {"text": "รายการ", "bbox": [10, 5, 80, 25]},
        {"text": "ร้อยละ", "bbox": [210, 5, 280, 25]},
        {"text": "รวม", "bbox": [10, 35, 60, 55]},
        {"text": "100.00", "bbox": [210, 35, 280, 55]},
    ]
    out_html = grid_to_html(simple_cells, lines, prune_empty_cols=True)
    assert out_html == "<table><tr><th>รายการ</th><th>ร้อยละ</th></tr><tr><td>รวม</td><td>100.00</td></tr></table>"


def test_match_lines_to_cells_containment_and_multiline_sort():
    # Wide description cell [0, 0, 300, 60] next to narrow cell [300, 0, 360, 60]
    cells = [[0, 0, 300, 60], [300, 0, 360, 60]]
    # Two lines inside the wide cell (given out of vertical order) + short line near right edge of wide cell
    lines = [
        [10, 35, 90, 55],   # line 0: lower line in wide cell
        [10, 5, 90, 25],    # line 1: upper line in wide cell
        [250, 15, 295, 35], # line 2: short line near right border of wide cell (still 100% inside cell 0!)
    ]
    matched = match_lines_to_cells(cells, lines)
    assert matched[0] == [1, 2, 0]  # all 3 stay in cell 0, sorted top-to-bottom!
    assert 1 not in matched


def test_find_empty_ink_cells_detects_dash_and_missed_digit():
    img = np.full((180, 360, 3), 255, dtype=np.uint8)
    # 2x3 bordered table
    ys, xs = [10, 90, 170], [10, 130, 240, 350]
    for y in ys: cv2.line(img, (xs[0], y), (xs[-1], y), (15, 15, 15), 2)
    for x in xs: cv2.line(img, (x, ys[0]), (x, ys[-1]), (15, 15, 15), 2)
    # Cell (0,0): covered text
    cv2.putText(img, "Item", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2)
    # Cell (0,1): missed centered dash '-'
    cv2.line(img, (175, 50), (191, 50), (15, 15, 15), 2)
    # Cell (0,2): missed digit '0'
    cv2.putText(img, "0", (285, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2)
    # Row 1: completely blank white cells

    cells, _ = extract_wired_grid(img)
    lines = [{"text": "Item", "bbox": [25.0, 35.0, 90.0, 68.0]}]
    cands = find_empty_ink_cells(img, cells, lines)
    assert len(cands) == 2
    dash_cands = [c for c in cands if c["is_dash_shape"]]
    non_dash_cands = [c for c in cands if not c["is_dash_shape"]]
    assert len(dash_cands) == 1
    assert len(non_dash_cands) == 1


def test_ctc_safe_suggested_fix_dot_comma_and_blank_drop():
    chars = ["", "4", "3", "6", "8", "7", "1", "0", "5", "9", "2", ".", ","]
    az = CTCAnalyzer(chars, risk_threshold=0.25)

    # Case 1: 687.105.61 with ',' as CTC rank #2 on first '.' -> suggests '687,105.61'
    p1 = _post(chars, [
        {"6": 0.99}, {"8": 0.99}, {"7": 0.99},
        {".": 0.79, ",": 0.20},
        {"1": 0.99}, {"0": 0.99}, {"5": 0.99},
        {".": 0.98, ",": 0.01},
        {"6": 0.99}, {"1": 0.99},
    ])
    r1 = az.analyze(p1, "687.105.61")
    assert r1["suggested_fix"] == "687,105.61"

    # Case 2: 2-position comma-as-dot: 43.122.994.44 -> suggests '43,122,994.44'
    p2 = _post(chars, [
        {"4": 0.99}, {"3": 0.99}, {".": 0.65, ",": 0.34},
        {"1": 0.99}, {"2": 0.99}, {"": 0.99}, {"2": 0.99}, {".": 0.60, ",": 0.39},
        {"9": 0.99}, {"": 0.99}, {"9": 0.99}, {"4": 0.99}, {".": 0.99},
        {"4": 0.99}, {"": 0.99}, {"4": 0.99},
    ])
    r2 = az.analyze(p2, "43.122.994.44")
    assert r2["suggested_fix"] == "43,122,994.44"

    # Case 3: Dropped decimal on blank frame: 571,98256 -> suggests '571,982.56'
    p3 = _post(chars, [
        {"5": 0.99}, {"7": 0.99}, {"1": 0.99}, {",": 0.99},
        {"9": 0.99}, {"8": 0.99}, {"2": 0.99},
        {"": 0.85, ".": 0.14},
        {"5": 0.99}, {"6": 0.99},
    ])
    r3 = az.analyze(p3, "571,98256")
    assert r3["suggested_fix"] == "571,982.56"

    # Case 4: Valid amount -> NO suggestion
    p4 = _post(chars, [
        {"1": 0.99}, {",": 0.99}, {"2": 0.99}, {"5": 0.99}, {"0": 0.99}, {".": 0.99}, {"0": 0.99}, {"": 0.99}, {"0": 0.99},
    ])
    r4 = az.analyze(p4, "1,250.00")
    assert r4["suggested_fix"] is None


def test_linear_sum_assignment_np_exact_square_and_rectangular():
    # Square 3x3
    C1 = np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]])
    r1, c1 = linear_sum_assignment_np(C1)
    assert C1[r1, c1].sum() == 5.0  # (0,1)=1 + (1,0)=2 + (2,2)=2

    # Rectangular N < M (2x4)
    C2 = np.array([[10.0, 2.0, 8.0, 1.0], [3.0, 9.0, 4.0, 2.0]])
    r2, c2 = linear_sum_assignment_np(C2)
    assert len(r2) == 2 and C2[r2, c2].sum() == 4.0  # (0,3)=1 + (1,0)=3 (or (0,1)=2+(1,3)=2)

    # Rectangular N > M (4x2)
    C3 = C2.T
    r3, c3 = linear_sum_assignment_np(C3)
    assert len(r3) == 2 and C3[r3, c3].sum() == 4.0


def test_fuse_topology_with_cell_det_wide_col0_spans_and_sparse_guard():
    # Logical 3x3 table with wide col 0 (0..300), cols 1..2 (300..400, 400..500),
    # rowspan=2 on (0..1, 0), colspan=2 on (0, 1..2).
    # Give intentionally shifted/compressed SLA boxes (like SLANeXt raw loc) while RT-DETR boxes are pixel-exact!
    true_boxes = {
        (0, 0): [5.0, 5.0, 295.0, 95.0],
        (0, 1): [300.0, 5.0, 495.0, 48.0],
        (1, 1): [300.0, 50.0, 398.0, 95.0],
        (1, 2): [400.0, 50.0, 495.0, 95.0],
        (2, 0): [5.0, 100.0, 295.0, 145.0],
        (2, 1): [300.0, 100.0, 398.0, 145.0],
        (2, 2): [400.0, 100.0, 495.0, 145.0],
    }
    sla_cells = [
        {"row": 0, "col": 0, "rowspan": 2, "colspan": 1, "is_header": True, "bbox": [10.0, 10.0, 220.0, 75.0]},
        {"row": 0, "col": 1, "rowspan": 1, "colspan": 2, "is_header": True, "bbox": [230.0, 10.0, 420.0, 40.0]},
        {"row": 1, "col": 1, "rowspan": 1, "colspan": 1, "is_header": True, "bbox": [230.0, 42.0, 320.0, 75.0]},
        {"row": 1, "col": 2, "rowspan": 1, "colspan": 1, "is_header": True, "bbox": [325.0, 42.0, 420.0, 75.0]},
        {"row": 2, "col": 0, "rowspan": 1, "colspan": 1, "is_header": False, "bbox": [10.0, 78.0, 220.0, 120.0]},
        {"row": 2, "col": 1, "rowspan": 1, "colspan": 1, "is_header": False, "bbox": [230.0, 78.0, 320.0, 120.0]},
        {"row": 2, "col": 2, "rowspan": 1, "colspan": 1, "is_header": False, "bbox": [325.0, 78.0, 420.0, 120.0]},
    ]
    det_boxes = list(true_boxes.values())
    fused = fuse_topology_with_cell_det(sla_cells, det_boxes, w=500, h=150)
    assert len(fused) == len(sla_cells)
    for c in fused:
        assert c["bbox"] == true_boxes[(c["row"], c["col"])]

    # Guard: when RT-DETR barely fires (e.g. 2 boxes on minimalist wireless table), preserve SLA boxes intact!
    kept = fuse_topology_with_cell_det(sla_cells, det_boxes[:2], w=500, h=150)
    assert kept == sla_cells


def test_dpi_invariant_empty_dash_recovery_and_ink_loss():
    # Simulate a 600-DPI scan (3x upscale -> 3600x1800) with thick borders (~6 px) and a centered dash (~30x9 px)
    img = np.full((1800, 3600, 3), 255, dtype=np.uint8)
    ys, xs = [100, 900, 1700], [100, 1300, 2400, 3500]
    for y in ys: cv2.line(img, (xs[0], y), (xs[-1], y), (15, 15, 15), 8)
    for x in xs: cv2.line(img, (x, ys[0]), (x, ys[-1]), (15, 15, 15), 8)
    # Cell (0,0): covered text
    cv2.putText(img, "Total", (240, 560), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (15, 15, 15), 8)
    # Cell (0,1): missed centered dash '-' (~28x8 px at 600 DPI -> scales down to ~11x3 px at work_max_side=1400)
    cv2.line(img, (1830, 500), (1862, 500), (15, 15, 15), 8)
    # Other cells are completely blank (only thick 8px borders around them!)

    cells, sc = extract_wired_grid(img)
    assert sc >= 0.75 and len(cells) == 6
    lines = [{"text": "Total", "bbox": [220.0, 440.0, 820.0, 620.0]}]
    cands = find_empty_ink_cells(img, cells, lines)
    assert len(cands) == 1
    assert cands[0]["is_dash_shape"] is True

    # Also verify detect_ink_loss does NOT false-flag thick 8px table borders on this 3600x1800 page
    blocks = [{"label": "table", "bbox": [80.0, 80.0, 3520.0, 1720.0]}]
    # Cover both the text and the recovered dash -> zero ink_loss!
    all_lines = lines + [{"text": "-", "bbox": cands[0]["ink_bbox"]}]
    ink_issues = detect_ink_loss(img, blocks, all_lines)
    assert ink_issues == []
