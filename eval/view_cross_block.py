"""Build a self-contained reading-order inspector. Source text appears only in this local file."""
import base64
import json
from eval.bench_cross_block import (validate, synthetic, ROOT, SYNTH, REPORT, grid, INPUTS, MANIFEST, base, sha,
                                    MODES, EXTRA)


def main():
    data = []
    for tag, (rows, refs), root, inputs in [("real", validate(), ROOT, INPUTS),
                                            ("synthetic", synthetic(), SYNTH, MANIFEST)]:
        pages = grid.load(rows, "baseline", root, plan=inputs)
        scores = base.read(REPORT / ("cross_block_"+tag+"_pages.jsonl"))
        for row, score in zip(rows, scores, strict=True):
            k = row["key"]
            page = pages[k]
            if k != score["key"] or sha(page["markdown"].encode()) != score["ordered"]["markdown_sha256"]:
                raise ValueError("Stale output")
            image = base64.b64encode((root / (k+".img")).read_bytes()).decode()
            ids = [i for i, role in enumerate(base.ground_truth(row, page)) if role == "table"]
            data.append(dict(key=k, group=tag, w=page["width"], h=page["height"], image=image,
                             ref=refs[k]["parts"].get("table", ""), ids=ids,
                             text=[l["text"] for l in page["lines"]], boxes=[l["bbox"] for l in page["lines"]],
                             modes={m: dict(order=[i for i in score["orders"][m] if i in ids],
                                            full=score[m]["full"]["accuracy_pct"],
                                            table=score[m]["roles"]["table"]["routed"]["accuracy_pct"],
                                            pairs=sum(g["pairs"] for g in score["grids"]),
                                            wrong=sum(g["inversions"][m] for g in score["grids"]))
                                    for m in (*MODES, *EXTRA)}))
    dest = ROOT/"review"/"index.html"
    dest.parent.mkdir(exist_ok=True)
    template = (REPORT / "cross_block_viewer.html").read_text()
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    dest.write_text(template.replace("/*PAGES*/[]", encoded))
    print(dest)


if __name__ == "__main__":
    main()
