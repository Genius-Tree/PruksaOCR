"""Render a local self-contained inspector for the real pages and both diagnostics."""
import base64
import json

from eval.bench_header_rows import ROOT, REPORT, INPUTS, MODES, EXTRA, base, grid, validate, sha


def main():
    rows, refs = validate()
    pages = grid.load(rows, "baseline", ROOT, plan=INPUTS)
    scores = base.read(REPORT/"header_rows_pages.jsonl")
    diagnostic = json.loads((REPORT/"header_rows_data_only.json").read_text())["pages"]
    data = []
    for row, score, test in zip(rows, scores, diagnostic, strict=True):
        k = row["key"]
        page = pages[k]
        if k != score["key"] or k != test["key"] or sha(page["markdown"].encode()) != score["ordered"]["markdown_sha256"]:
            raise ValueError("Wrong inputs or stale scores")
        image = base64.b64encode((ROOT/(k+".img")).read_bytes()).decode()
        ids = {i for i, role in enumerate(base.ground_truth(row, page)) if role == "table"}
        headings = [i for g in score["grids"] for i in g["headers"]]
        modes = {}
        for m in (*MODES, *EXTRA, "before", "after"):
            if m in test["orders"]:
                order, table = test["orders"][m], test[m]
                wrong = sum(g[m] for g in test["tables"])
            else:
                order, table = score["orders"][m], score[m]["roles"]["table"]["routed"]["accuracy_pct"]
                wrong = sum(g["inversions"][m] for g in score["grids"])
            modes[m] = dict(order=[i for i in order if i in ids], full=score["baseline"]["full"]["accuracy_pct"],
                            table=table, pairs=sum(g["pairs"] for g in score["grids"]), wrong=wrong)
        data.append(dict(key=k, group="real", w=page["width"], h=page["height"], image=image,
                         ref=refs[k]["parts"]["table"], headers=headings, modes=modes,
                         text=[l["text"] for l in page["lines"]], boxes=[l["bbox"] for l in page["lines"]]))
    dest = ROOT/"review"/"index.html"
    dest.parent.mkdir(exist_ok=True)
    template = (REPORT/"cross_block_viewer.html").read_text()
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    dest.write_text(template.replace("/*PAGES*/[]", encoded))
    print(dest)


if __name__ == "__main__":
    main()
