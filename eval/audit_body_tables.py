"""Measure review-only dash positions in manually identified cells and document sensitivity."""
from bisect import bisect_right
import json

from eval.bench_body_tables import REPORT, base, load, summarize, validate
from tools.thai_sparse_tables import DASHES

# Edges in thousandths of page width/height, '-' = printed dash, 'x' = value, '.' = blank.
CELLS = {
    "school15": ([346, 408, 488, 550, 619, 680, 750, 810, 870],
                 [139, 163, 187, 211, 235, 259, 283, 307, 332, 356],
                 ["xxxx----"]*6 + ["--xx----"]*2 + ["xxxx----"]),
    "ubu10": ([355, 513, 675, 823, 910], [132, 159, 186, 214, 242, 269, 296, 324, 351], ["xx-x"]*8),
    "water39": ([185, 313, 378, 448, 555, 684, 789, 895], [260, 280, 299, 318, 337, 357], ["......."]*5),
}


def inspect_cells(page, proposals, grid):
    xs, ys, pattern = grid
    truth = {(r, c): v for r, row in enumerate(pattern) for c, v in enumerate(row)}

    def cells(boxes):
        for x, y, u, v in boxes:
            col = bisect_right(xs, 500*(x+u)/page["width"]) - 1
            row = bisect_right(ys, 500*(y+v)/page["height"]) - 1
            if (row, col) in truth:
                yield row, col

    found = set(cells(l["bbox"] for l in page["lines"] if l["text"].strip() and set(l["text"].strip()) <= DASHES))
    proposed = list(cells(proposals))
    expected = {p for p, value in truth.items() if value == "-"}
    added = (set(proposed) - found) & expected
    return dict(cells=len(truth), blank=list(truth.values()).count("."), dashes=len(expected),
                detected=len(found & expected), proposed=len(proposed), added=len(added),
                false=sum(truth[p] != "-" for p in proposed), duplicates=len(proposed)-len(set(proposed)-found),
                covered=len((set(proposed) | found) & expected))


def brief(scores):
    group = summarize(scores)
    return dict(pages=group["pages"], targets=group["targets"], moved=group["changed_truth"],
                **{m: dict(labels=d["label_accuracy_pct"], table=d["roles"]["table"]["routed"]["mean_accuracy_pct"],
                           body=d["roles"]["body"]["routed"]["mean_accuracy_pct"],
                           routed=d["routed"]["mean_accuracy_pct"]) for m, d in group["scores"].items()})


def main():
    rows, _ = validate()
    scores = base.read(REPORT / "body_tables_pages.jsonl")
    documents = sorted({s["document"] for s in scores})
    pages = load(rows, "refined")
    dashes = {}
    for row, s in zip(rows, scores, strict=True):
        k = row["key"]
        if s["key"] != k:
            raise ValueError("Mismatched pages")
        if k in CELLS:
            dashes[k] = inspect_cells(pages[k], s["dash_candidates"], CELLS[k])
    total = {k: sum(r[k] for r in dashes.values()) for k in next(iter(dashes.values()))}
    report = dict(dash_cells=dashes, dash_total=total,
                  by_document={k: brief([s for s in scores if s["document"] == k]) for k in documents},
                  excluding_document={k: brief([s for s in scores if s["document"] != k]) for k in documents})
    (REPORT / "body_tables_audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
