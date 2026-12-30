"""Build an offline viewer from the same images, frozen runs and labels as the report."""
import base64
import json

import cv2

from aksonocr_lite.thai_regions import native
from eval.bench_detached_tables import MODES, REPORT, ROOT, base, load, sha, validate, apply_rules


def main():
    rows, refs = validate()
    scores = base.read(REPORT / "detached_tables_pages.jsonl")
    baseline, latest, plain = (load(rows, m) for m in ("baseline", "refined", "plain_refined"))
    data = []
    for row, s in zip(rows, scores, strict=True):
        key = row["key"]
        if key != s["key"]:
            raise ValueError("Page mismatch")
        path = ROOT / (key + ".img")
        source = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        image = cv2.imread(str(path))
        previous, _, _ = apply_rules(latest[key], gray, image)
        _, current, _ = apply_rules(plain[key], gray, image)
        changes = s["delta"]["changes"]
        item = dict(id=key, source=source, reference=refs[key]["full"], extra=refs[key]["parts"],
                    changes=changes, legacyChanges=s["legacy_delta"]["changes"], group=row["group"], grids=len(row["targets"]))
        for mode, page in zip(MODES, (baseline[key], previous, current), strict=True):
            if s[mode]["markdown_sha256"] != sha(page["markdown"].encode()):
                raise ValueError("Stale scores")
            changes = item["legacyChanges" if mode == "latest" else "changes"]
            regions = page.get("regions")
            if regions is None:
                regions = [dict(kind=native(b["label"], b["bbox"], page["height"]), line_ids=b["line_ids"])
                           for b in page["blocks"]]
            labels = base.partition(regions, len(page["lines"]))
            expected = base.ground_truth(row, page)
            lines = [dict(box=line["bbox"], text=line["text"], assigned=labels[i], expected=expected[i],
                          flagged=i in changes) for i, line in enumerate(page["lines"])]
            order = (s["legacy_view" if mode == "latest" else "view"]["line_order"] if mode != "baseline"
                     else [i for b in page["blocks"] for i in b["line_ids"]])
            item[mode] = dict(w=page["width"], h=page["height"], output=page["markdown"],
                              score=s[mode]["full"]["accuracy_pct"], lines=lines, sequence=order,
                              table=s[mode]["roles"]["table"]["routed"]["accuracy_pct"])
        data.append(item)
    template = (REPORT / "modern_regions_viewer.html").read_text()
    escaped = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    output = ROOT / "review" / "index.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(template.replace("/*PAGES*/[]", escaped))
    print(output)


if __name__ == "__main__":
    main()
