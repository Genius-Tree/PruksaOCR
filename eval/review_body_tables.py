"""Post-run boundary audit. Retain every frozen score and all original OCR text."""
from copy import deepcopy
import json

from eval import bench_body_tables as bench
from eval import stress_body_tables as stress

# Place the split between the lowest scale tick and the center of the 3-D header.
# The original horizontal line was the bottom border of the header row.
HEADERS = {"school16": (598, 585), "school19": (634, 622)}


def reviewed(rows, refs):
    rows, refs = deepcopy(rows), deepcopy(refs)
    for r in rows:
        k = r["key"]
        if k not in HEADERS:
            continue
        old, new = HEADERS[k]
        for role in ("chart", "table"):
            edge = 3 if role == "chart" else 1
            for box in r["zones"][role] + [b for kind, b in r["cuts"] if kind == role]:
                if box[edge] == old:
                    box[edge] = new
        parts = refs[k]["parts"]
        parts["chart"], header = parts["chart"].rsplit("\n", 1)
        if not header or header not in refs[k]["full"]:
            raise ValueError("Unexpected reference layout")
        # Both pages have one separate table followed by this three-row grid.
        table = parts["table"].splitlines()
        table.insert(len(table) - 3, header)
        parts["table"] = "\n".join(table)
    return rows, refs


def main():
    import cv2
    from tools.thai_sparse_tables import split_sparse

    rows, refs = bench.validate()
    corrected, changed_refs = reviewed(rows, refs)
    out = bench.ROOT / "reviewed"
    out.mkdir(exist_ok=True)
    bench.score(corrected, changed_refs, output=out)
    summary = json.loads((out / "body_tables_results.json").read_text())
    scores = bench.base.read(out / "body_tables_pages.jsonl")
    raw = bench.base.read(bench.REPORT / "body_tables_pages.jsonl")
    for old, new in zip(raw, scores, strict=True):
        for mode in bench.MODES:
            if old[mode]["full"] != new[mode]["full"] or old["delta"]["changes"] != new["delta"]["changes"]:
                raise ValueError("Annotation audit affected OCR")
    native = bench.load(rows, "refined")
    cases = json.loads((bench.REPORT / "body_tables_stress.json").read_text())
    for row in corrected:
        k = row["key"]
        if k not in HEADERS:
            continue
        gray = cv2.imread(str(bench.ROOT / (k + ".img")), cv2.IMREAD_GRAYSCALE)
        page = split_sparse(native[k], gray)
        for case, data in cases.items():
            kinds = {"table"} if case == "table" else {"chart", "table"}
            result = stress.evaluate(row, page, gray, kinds)
            if result["ids"] != data["pages"][k]["ids"]:
                raise ValueError("Stress detector used reference annotations")
            data["pages"][k] = result
    report = dict(boundary_changes=HEADERS, overall=summary["overall"],
                  stress={k: stress.total(v["pages"]) for k, v in cases.items()})
    (bench.REPORT / "body_tables_reviewed.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
