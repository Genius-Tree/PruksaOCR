"""Build a self-contained, local comparison of the locked readers and the separate order view."""
import base64
import json

from aksonocr_lite.thai_regions import native
from eval.bench_chart_confirmation import MODES, REPORT, ROOT, base, load, read, sha, validate


def main():
    rows, refs = validate()
    scores = read(REPORT / "chart_confirmation_pages.jsonl")
    pages = {m: load(rows, m) for m in MODES[:3]}
    data = []
    for row, s in zip(rows, scores, strict=True):
        k = row["key"]
        if k != s["key"]:
            raise ValueError("Page mismatch")
        src = "data:image/png;base64," + base64.b64encode((ROOT / (k+".img")).read_bytes()).decode()
        view = s["view"]
        detail = s["detail"]
        native_order = [i for b in pages["refined"][k]["blocks"] for i in b["line_ids"]]
        changed = [i for i, j in zip(native_order, view["line_order"], strict=True) if i != j]
        item = dict(id=k, source=src, reference=refs[k]["full"], extra=refs[k]["parts"],
                    changes=s["delta"]["changes"], mixed=bool(s["delta"]["mixed_regions"]),
                    confirmation=True, reordered=changed, order=view["line_order"], grids=len(row["grids"]),
                    matched=detail["matched"], exact=detail["exact"], total=detail["numeric_cells"])
        for mode in MODES:
            p = pages["refined" if mode == "ordered" else mode][k]
            if s[mode]["markdown_sha256"] != sha(p["markdown"].encode()):
                raise ValueError("Stale scores")
            regions = p.get("regions")
            if regions is None:
                regions = [dict(kind=native(b["label"], b["bbox"], p["height"]), line_ids=b["line_ids"])
                           for b in p["blocks"]]
            labels = base.partition(regions, len(p["lines"]))
            expected = base.ground_truth(row, p)
            lines = [dict(box=line["bbox"], text=line["text"], assigned=labels[i],
                          expected=expected[i], flagged=i in changed) for i, line in enumerate(p["lines"])]
            order = view["line_order"] if mode == "ordered" else [i for b in p["blocks"] for i in b["line_ids"]]
            item[mode] = dict(w=p["width"], h=p["height"], output=p["markdown"], score=s[mode]["full"]["accuracy_pct"],
                              table=s[mode]["roles"]["table"]["routed"]["accuracy_pct"], lines=lines, sequence=order)
        data.append(item)
    template = (REPORT / "modern_regions_viewer.html").read_text()
    escaped = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    output = ROOT / "review" / "index.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(template.replace("/*PAGES*/[]", escaped))
    print(output)


if __name__ == "__main__":
    main()
