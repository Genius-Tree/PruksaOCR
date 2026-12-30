"""Synthetic ink tests on frozen OCR lines. Never add these to holdout scores."""
from collections import Counter
from copy import deepcopy
import json

import cv2
import numpy as np

from aksonocr_lite.thai_regions import _inside, _stamp_candidates
from eval.bench_grid_recheck import ROOT, REPORT, base, changes, load, validate
from tools.thai_grid_recheck import recheck
from tools.thai_body_tables import split_body
from tools.thai_sparse_tables import split_sparse


# Hand-counted data columns in each attached table. Only the diagnostic uses them.
COLUMNS = {"h3_d14": [13], "h3_d15": [13], "h3_d16": [14], "h3_d17": [14],
           "h3_a1": [14], "red2_a4": [14], "red6_c6": [9], "study_e16": [9],
           "study_e17": [6], "study_e19": [3], "study_e20": [3, 3],
           "study_e21": [3], "study_e22": [5], "study_e23": [5]}


def trial(row, source, image, grid, count, shape):
    """Force only the ink detector signal. Keep the actual OCR and existing table anchors."""
    page = deepcopy(source)
    h, w = image.shape[:2]
    left, top, right, _ = grid["boxes"][0]
    width = round(w * (right-left) / (1000*count))
    end = round(w*right/1000)
    bottom = round(h*grid["boxes"][-1][-1]/1000)
    start = min(round(h*top/1000), bottom-max(round(.075*h), round(1.8*width)))
    # Isolate the test stroke to avoid connecting it to unrelated red text or bars.
    mask = np.full_like(image, 255)
    if shape == "frame":
        cv2.rectangle(mask, (end-width, start), (end, bottom), (0, 0, 210), 2)
    else:
        cv2.ellipse(mask, (end-width//2, (bottom+start)//2), (width//2, (bottom-start)//2),
                    0, 0, 360, (0, 0, 210), 2)
    candidates = list(_stamp_candidates(mask))
    drawn = cv2.min(image, mask)
    known = base.ground_truth(row, page)
    old = base.partition(page["regions"], len(known))
    for box in candidates:
        # Same 55% area threshold and ink priority as thai_regions.assign.
        ids = {i for i, line in enumerate(page["lines"])
               if _inside(line["bbox"], box) >= .55 and old[i] != "stamp"}
        for region in page["regions"]:
            region["line_ids"] = [i for i in region["line_ids"] if i not in ids]
        page["regions"].append(dict(kind="stamp", basis="ink", bbox=box, line_ids=sorted(ids)))
    before = base.partition(page["regions"], len(known))
    delta = changes(row, page, recheck(page, drawn))
    added = {i for i, v in enumerate(before) if v == "stamp" and old[i] != "stamp"}
    repaired = added & set(delta["changes"])
    return dict(page=row["key"], cut=grid["index"], columns=count, proposals=len(candidates),
                assigned=len(added), true_table=sum(known[i] == "table" for i in added),
                recovered=sum(known[i] == "table" for i in repaired), moved=len(repaired),
                existing_table_lost=sum(old[i] == known[i] == "table" for i in added),
                existing_table_restored=sum(old[i] == known[i] == "table" for i in repaired))


def main():
    rows, _ = validate()
    cache = load(rows, "refined")
    report = {}
    for shape in ("frame", "ellipse"):
        cases = []
        for row in rows:
            if row["group"] != "embedded":
                continue
            key = row["key"]
            path = str(ROOT / (key + ".img"))
            gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            page = split_body(split_sparse(cache[key], gray), gray)
            for grid, count in zip(row["targets"], COLUMNS[key], strict=True):
                cases.append(trial(row, page, cv2.imread(path), grid, count, shape))
        total = Counter()
        for record in cases:
            total.update({k: v for k, v in record.items() if k not in ("page", "cut", "columns")})
        report[shape] = dict(cases=cases, totals=dict(total))
        print(shape, dict(total))
    (REPORT / "grid_recheck_stress.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
