"""Post-run numeric cell and row-order audit. These annotations are never used at inference."""
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import combinations
import json
import re

import pypdfium2 as pdf

from eval.bench_detached_tables import ROOT, REPORT, base, load, validate, in_box
from eval.prepare_chart_tables import pieces


# Image-pixel bounds of the numeric area read off the 144 dpi page. Label column excluded.
# Source ruling positions verified against the PDF, indexed by page and table.
GRIDS = {
    ('p3a45', 0): ([276, 336, 396, 457, 517, 578, 638, 699, 759, 820, 881, 941, 1002, 1065], [1287, 1311, 1334, 1358]),
    ('p3a48', 0): ([225, 290, 363, 428, 493, 558, 624, 688, 752, 825, 889, 952, 1016, 1089], [436, 459, 483, 506, 530]),
    ('p3a50', 1): ([276, 335, 393, 451, 509, 568, 626, 684, 742, 798, 853, 909, 964, 1025], [1008, 1031, 1055, 1079]),
    ('p3a53', 1): ([252, 316, 379, 439, 499, 562, 626, 690, 753, 818, 881, 945, 1008, 1074], [1418, 1442, 1466, 1489]),
    ('p3a68', 0): ([222, 296, 366, 430, 493, 556, 619, 682, 745, 808, 871, 934, 997, 1069], [457, 480, 499, 519]),
    ('p3a68', 1): ([183, 246, 300, 354, 417, 480, 543, 604, 669, 732, 804, 867, 930, 993, 1065], [1122, 1145, 1167, 1188]),
    ('p3a73', 1): ([289, 350, 405, 459, 513, 567, 621, 675, 729, 783, 837, 891, 945, 999, 1062], [1233, 1256, 1280, 1303]),
    ('p3a76', 0): ([257, 322, 377, 432, 486, 541, 596, 650, 707, 770, 833, 887, 941, 987, 1051], [458, 481, 505, 528]),
    ('p3a78', 0): ([273, 327, 393, 448, 502, 557, 612, 666, 721, 776, 830, 885, 940, 993, 1056], [666, 690, 714, 737]),
    ('p3c52', 0): ([292, 350, 404, 461, 509, 566, 614, 661, 707, 757, 813, 870, 927, 984, 1040], [923, 946, 970, 994]),
    ('p3c55', 1): ([272, 332, 393, 453, 513, 570, 628, 685, 742, 799, 856, 913, 970, 1044], [1426, 1449, 1473, 1496]),
    ('p3c57', 1): ([282, 334, 388, 442, 496, 550, 604, 658, 721, 775, 829, 882, 937, 991, 1054], [1122, 1145, 1169, 1193]),
}


def audit(row, page, score, idx):
    key = row["key"]
    grid = row["targets"][idx]
    xs, ys = GRIDS[key, idx]
    nrows, ncols = len(ys)-1, len(xs)-1
    cut = row["cuts"][grid["index"]]
    path = ROOT / (row["document"] + ".pdf")
    with pdf.PdfDocument(path) as doc:
        source = pieces(path, doc, dict(row, cuts=[cut]))["full"].splitlines()
    numbers = [line.split()[-ncols:] for line in source]
    if len(numbers) != nrows or any(len(line) != ncols or any(
            not re.fullmatch(r"[0-9.,]+", v) for v in line) for line in numbers):
        raise ValueError("Invalid numeric reference " + key)
    cells = defaultdict(list)
    sequence = []
    moved = set(score["delta"]["changes"])
    for i in score["view"]["line_order"]:
        line = page["lines"][i]
        if not in_box(page, line["bbox"], grid["boxes"][0]):
            continue
        if i not in moved:
            raise ValueError("Unmoved target " + key)
        a, b, c, d = line["bbox"]
        x, y = (a+c)/2, (b+d)/2
        col = bisect_right(xs, x)-1
        j = bisect_right(ys, y)-1
        if not (0 <= j < nrows and -1 <= col < ncols):
            raise ValueError("Invalid cell " + key)
        cells[j, col].append(i)
        sequence.append((j, col))
    counts = Counter()
    mismatch = []
    for j, values in enumerate(numbers):
        for col, value in enumerate(values):
            ids = cells[j, col]
            text = "".join(page["lines"][i]["text"].strip() for i in ids)
            status = "empty" if not ids else "exact" if text == value else "different"
            counts[status] += 1
            if status != "exact":
                mismatch.append(dict(row=j+1, column=col+1, ids=ids, expected=value, actual=text))
    counts["numeric"] = nrows*ncols
    if any(len(ids) > 1 for ids in cells.values()):
        raise ValueError("Multiple lines in a numeric cell")
    counts["labels"] = sum(len(cells[j, -1]) for j in range(nrows))
    counts["pairs"] = sum(a != b for a, b in combinations(sequence, 2))
    counts["inversions"] = sum(a > b for a, b in combinations(sequence, 2))
    return dict(key=key, target=idx, counts=dict(counts), mismatches=mismatch)


def main():
    rows, _ = validate()
    pages = load(rows, "baseline")
    data = base.read(REPORT / "detached_tables_pages.jsonl")
    targets = {(s["key"], i) for s in data for i, g in enumerate(s["targets"]) if g["body_blocks"] >= 2}
    if targets != set(GRIDS):
        raise ValueError("Multi-block table set changed")
    summary, tables = Counter(), []
    for row, s in zip(rows, data, strict=True):
        key = row["key"]
        if key != s["key"]:
            raise ValueError("Wrong page order")
        for i in range(len(row["targets"])):
            if (key, i) in targets:
                table = audit(row, pages[key], s, i)
                summary.update(table["counts"])
                tables.append(table)
    print(summary)
    report = dict(counts=dict(summary), tables=tables)
    (REPORT / "detached_tables_cells.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()
