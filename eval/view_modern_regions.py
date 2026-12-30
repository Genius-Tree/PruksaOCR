"""Create a private, self-contained visual inspection report in the ignored cache."""
import argparse
import base64
import json

from aksonocr_lite.thai_regions import native
from eval.bench_modern_regions import (LABELS, MODES, REPORT, ROOT, ground_truth, load,
                                       partition, read, sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart-tables", action="store_true")
    chart_tables = parser.parse_args().chart_tables
    if chart_tables:
        from eval import bench_chart_tables as tables
        rows = tables.validate()
        root, loader, stem = tables.ROOT, tables.load, "chart_tables"
        refs = tables.references(rows)
        extras = json.loads(tables.GRAPHICS.read_text())
    else:
        rows = read(LABELS)
        root, loader, stem = ROOT, load, "modern_regions"
        refs = json.loads((ROOT / "references.json").read_text())
    scores = {r["id"]: r for r in read(REPORT / (stem+"_pages.jsonl"))}
    modes = (*MODES, "refined") if chart_tables else MODES
    if chart_tables:
        replay = {v["id"]:v for v in read(REPORT/"chart_tables_replay_pages.jsonl")}
    pages = {m: loader(rows, m) for m in modes}
    result = []
    for r in rows:
        key = r["key"]
        data = (root / (key + ".img")).read_bytes()
        mime = "png" if data.startswith(b"\x89PNG") else "jpeg"
        img = "data:image/" + mime + ";base64," + base64.b64encode(data).decode()
        reference = refs[key]["full"] if chart_tables else refs[key]
        if not chart_tables and sha(reference.encode()) != r["reference_sha256"]:
            raise ValueError(key)
        item = dict(id=r["id"], source=img, reference=reference, extra=r.get("supplement", {}))
        if chart_tables:
            item["changes"] = scores[r["id"]]["delta"]["changes"]
            item["replayChanges"] = replay[r["id"]]["delta"]["changes"]
            item["mixed"] = bool(scores[r["id"]]["delta"]["mixed_regions"])
            if key in extras:
                item["extra"] = {"chart": extras[key]}
        for mode in modes:
            p = pages[mode][key]
            s = (replay if mode=="refined" else scores)[r["id"]][mode]
            if s["markdown_sha256"] != sha(p["markdown"].encode()):
                raise ValueError("Stale results")
            regions = p.get("regions")
            if regions is None:
                regions = [dict(kind=native(b["label"], b["bbox"], p["height"]), line_ids=b["line_ids"])
                           for b in p["blocks"]]
            predicted = partition(regions, len(p["lines"]))
            targets = ground_truth(r, p)
            review = {i for flag in s["reviews"] + s["body_review"] for i in flag["line_ids"]}
            for flag in s["reviews"]:
                if flag["reason"] == "check_repeated_values":
                    review.update(regions[flag["region_id"]]["line_ids"])
            lines = [dict(box=l["bbox"], text=l["text"], assigned=predicted[i],
                          expected=targets[i], flagged=i in review) for i, l in enumerate(p["lines"])]
            item[mode] = dict(w=p["width"], h=p["height"], output=p["markdown"],
                              score=s["full"]["accuracy_pct"], lines=lines)
        result.append(item)
    template = (REPORT / "modern_regions_viewer.html").read_text()
    escaped = json.dumps(result, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    target = root / "review" / "index.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(template.replace("/*PAGES*/[]", escaped))
    print(target)


if __name__ == "__main__":
    main()
