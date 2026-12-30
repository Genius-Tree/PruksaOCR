"""An additional real red column from the development report. Excluded from the fresh panel."""
import json

import pypdfium2 as pdf

from eval import bench_grid_recheck as bench
from eval.prepare_grid_recheck import previous, prior, reference, sha, read, REPORT, ROOT


def main():
    bench.validate()
    origin = next(r for r in read(previous.PLAN) if r["key"] == "target163")
    source = previous.ROOT / "target.pdf"
    if sha(source.read_bytes()) != origin["pdf_sha256"]:
        raise ValueError("Wrong source")
    key = "target162"
    if key in {r["key"] for r in read(previous.PLAN)}:
        raise ValueError("Page already scored")
    doc = pdf.PdfDocument(source)
    image = prior.render(doc, dict(page=162))
    root = ROOT / "related" / sha(image)
    root.mkdir(exist_ok=True, parents=True)
    (root / (key + ".img")).write_bytes(image)
    header = " ".join("เขต " + str(i) for i in range(1, 14)) + " ภาพรวมประเทศ"
    table = (header + "\nThai ACS Registry 6.65 11.11 10 12.35 9.71 4.86 8.23 5.41 7.58 11.55 7.88 7.29 6.78 8.06"
             "\nข้อมูลการตรวจราชการ 8.65 13.90 8.89 6.17 7.69 5.99 5.47 6.06 7.91 11.05 6.71 7.71 7.54")
    boxes = [[243, 549, 876, 583], [134, 583, 876, 621]]
    row = dict(key=key, id="related_" + key, document="target", page=162, group="related",
               url=origin["url"], sha=sha(image), pdf_sha256=origin["pdf_sha256"],
               targets=[dict(index=3, boxes=boxes)],
               zones=dict(header=[[0, 0, 1000, 70]], chart=[[0, 352, 1000, 549], [0, 549, 243, 583]],
                          table=boxes, footer=[[0, 900, 1000, 1000]]),
               manual={"2": "15\n12\n9\nร้อยละ 6\n3\n0", "3": table}, cuts=[])
    y = 0
    for role, stop in zip(("header", "body", "chart", "table", "body", "footer"), (70, 352, 549, 621, 900, 1000)):
        row["cuts"].append([role, [0, y, 1000, stop]])
        y = stop
    refs = {key: reference(row, source, doc)}
    bench.run([row], 1, root)
    bench.score([row], refs, root, root)
    page, = read(root / "grid_recheck_pages.jsonl")
    out = dict(plan=row, reference_sha256=prior.digest(refs[key]), score=page)
    (REPORT / "grid_recheck_related.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(page["delta"])


if __name__ == "__main__":
    main()
