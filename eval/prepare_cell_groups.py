"""Restore the locked real-PDF panel and check it against previous whole documents and pages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

from eval import prepare_header_rows as old
from eval.prepare_cross_block import REPORT, prev, prior, read, sha, reference

ROOT = Path(".cache/cell_groups")
INPUTS = REPORT / "cell_groups_inputs.jsonl"
PLAN = REPORT / "cell_groups_plan.jsonl"
AUDIT = REPORT / "cell_groups_screening.json"
CODE = Path("tools/thai_cell_groups.py")
RULE = "5fe765ebff9d22c19e50a8ee77279c00a05a17947e167926fd44eaaee59e8301"
SELECTION = "47deef17af76c82e60500e56c4ec720c76d04a209455c68b756434498596793b"


def historical():
    yield from old.historical()
    rows, refs = old.validate()
    for r in rows:
        k = r["key"]
        yield r["id"], (old.ROOT / (k + ".img")).read_bytes(), refs[k]["full"]


def locked():
    old.locked()
    if sha(CODE.read_bytes()) != RULE or sha(INPUTS.read_bytes()) != SELECTION:
        raise ValueError("Changed implementation or selected inputs")
    rows = read(PLAN)
    used = {r.get("pdf_sha256") for m in (prior, prev.confirmation, prev.sparse, prev.body, prev.previous, prev, old.old, old)
            for r in read(m.PLAN)}
    used.add(json.loads((REPORT/"grid_recheck_related.json").read_text())["plan"]["pdf_sha256"])
    if len({r["document"] for r in rows}) != len({r["pdf_sha256"] for r in rows}):
        raise ValueError("Duplicate PDF")
    for r, sample in zip(rows, read(INPUTS), strict=True):
        if r["pdf_sha256"] in used or any(r[k] != v for k, v in sample.items()):
            raise ValueError("Repeated document or selection mismatch " + r["key"])
        for g in r["grids"]:
            if (g["header"][3] != g["box"][1] or g["y"][0] != g["box"][1]
                    or g["y"][-1] >= g["box"][3] or any(sorted(set(g[k])) != g[k] for k in ("x","y"))):
                raise ValueError("Invalid grid " + r["key"])
    return rows


def validate():
    rows = locked()
    audit = json.loads(AUDIT.read_text())
    refs = json.loads((ROOT/"references.json").read_text())
    if audit["plan_sha256"] != sha(PLAN.read_bytes()):
        raise ValueError("Reference plan changed")
    for r, record in zip(rows, audit["checks"], strict=True):
        k = r["key"]
        if sorted("".join(r["cell_table"].split())) != sorted("".join(refs[k]["parts"]["table"].split())):
            raise ValueError("Cell reference changed PDF characters: " + k)
        if (k != record["key"] or prior.digest(refs[k]) != record["reference_sha256"]
                or sha((ROOT/(k+".img")).read_bytes()) != r["sha"]):
            raise ValueError("Image or reference changed " + k)
    return rows, refs


def main():
    import pypdfium2 as pdf
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="requires all archived runs")
    args = parser.parse_args()
    rows, refs, docs = locked(), {}, {}
    ROOT.mkdir(exist_ok=True, parents=True)
    for r in rows:
        k, name = r["key"], r["document"]
        path = ROOT / (name+".pdf")
        if name not in docs:
            if not path.exists():
                subprocess.run(["curl","-fsSL","--max-time","90",r["url"],"-o",str(path)],check=True)
            if sha(path.read_bytes()) != r["pdf_sha256"]:
                raise ValueError("Source changed " + name)
            docs[name] = pdf.PdfDocument(path)
        data = prior.render(docs[name], r)
        if sha(data) != r["sha"]:
            raise ValueError("Changed rendering " + k)
        (ROOT/(k+".img")).write_bytes(data)
        refs[k] = reference(r, path, docs[name])
    (ROOT/"references.json").write_text(json.dumps(refs,ensure_ascii=False))
    if args.audit:
        audit = prior.screen(rows, refs, root=ROOT, plan=PLAN, additional=historical())
        AUDIT.write_text(json.dumps(audit, indent=2)+"\n")
    validate()
    print(len(rows), "pages,", len(docs), "sources,", sum(len(r["grids"]) for r in rows), "grids")


if __name__ == "__main__":
    main()
