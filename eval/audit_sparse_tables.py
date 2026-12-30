"""Post-run diagnostics only. No cell annotations are supplied to the splitter."""
from collections import Counter
import json

from eval.bench_sparse_tables import MODES, REPORT, base, load, summarize, validate
from tools.thai_sparse_tables import DASHES

# Data area in thousandths of page size, excluding headers and series labels.
# '-' printed dash, '.' empty, 'x' nonempty value. Visually checked from source.
DASH_CELLS = {
    "bldg3": [((227, 785, 837, 865), ["-xxxxxxxxxxx", "-xx.........", "-xx........."])],
    "bldg5": [((179, 699, 894, 803), ["--xxxxxxxxxx", "--x.........", "--x........."])],
    "bldg7": [((187, 682, 876, 762), ["--xxxxxxxxxx", "---.........", "---........."])],
    "bldg9": [((168, 780, 895, 860), ["--x.........", "-xx.........", "--x........."])],
    "museum78": [((297, 384, 916, 418), ["xxxx", "xx--"])],
    "fiscal5": [
        ((61, 717, 493, 957), ["x-xx---x", "--------", "--------", "x------x", "xx---x-x", "--x----x", "xxx----x"]),
        ((549, 717, 981, 957), ["---xx-xx", "----x--x", "------xx", "xxx---xx", "--x---xx", "------xx", "--x--xxx"]),
    ],
}


def dash_check(page, row):
    """One hit per cell requiring an existing dash-only box centered inside it."""
    counts = Counter(cells=0, boxes=0, hits=0)
    for (box, pattern), target in zip(DASH_CELLS[row["key"]], row["targets"], strict=True):
        x, y, right, bottom = box
        h, w = len(pattern), len(pattern[0])
        mask = "".join(pattern)
        if (len(mask), mask.count("-"), mask.count(".")) != (target["cells"], target["dash"], target["blank"]):
            raise ValueError("Cell counts disagree with original annotation")
        matches = set()
        counts["cells"] += target["dash"]
        for line in page["lines"]:
            a, b, c, d = line["bbox"]
            u, v = 500*(a+c)/page["width"], 500*(b+d)/page["height"]
            if x <= u < right and y <= v < bottom:
                col, r = int(w*(u-x)/(right-x)), int(h*(v-y)/(bottom-y))
                text = line["text"].strip()
                if text and set(text) <= DASHES:
                    counts["boxes"] += 1
                    if pattern[r][col] == "-":
                        matches.add((r, col))
        counts["hits"] += len(matches)
    return counts


def summary(scores):
    data = summarize(scores)
    return dict(pages=len(scores), documents=data["documents"], targets=data["targets"],
                **{m: dict(labels=d["label_accuracy_pct"], routed=d["routed"]["mean_accuracy_pct"],
                           table=d["roles"]["table"]["routed"]["mean_accuracy_pct"],
                           chart=d["roles"]["chart"]["routed"]["mean_accuracy_pct"])
                   for m, d in data["scores"].items()})


def main():
    rows, _ = validate()
    scores = base.read(REPORT / "sparse_tables_pages.jsonl")
    pages = load(rows, "refined")
    primary = [s for s in scores if s["category"] != "related"]
    dashes = {}
    for row, s in zip(rows, scores, strict=True):
        if row["key"] != s["key"]:
            raise ValueError("Wrong page")
        if any(t["dash"] for t in row["targets"]):
            dashes[s["key"]] = dash_check(pages[s["key"]], row)
    leave_out = {doc: summary([s for s in primary if s["document"] != doc])
                 for doc in sorted({s["document"] for s in primary})}
    cohorts = {}
    for kind in ("dash", "blank_only"):
        subset = [s for s in primary if s["targets"] and (s["key"] in dashes) == (kind == "dash")]
        cohorts[kind] = summary(subset)
    report = dict(dash_cells=dashes, by_page_type=cohorts, excluding_document=leave_out)
    (REPORT / "sparse_tables_audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
