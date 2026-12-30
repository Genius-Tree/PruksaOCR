"""Prepare an independent, pinned PDF panel of detached tables below charts and controls."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess

from eval import prepare_chart_tables as prior, prepare_body_tables as body, prepare_grid_recheck as previous
from eval import prepare_sparse_tables as sparse, prepare_chart_confirmation as confirmation
from eval.bench_modern_regions import REPORT, read, sha

ROOT = Path(".cache/detached_tables")
PLAN = REPORT / "detached_tables_plan.jsonl"
AUDIT = REPORT / "detached_tables_screening.json"
DETACHED = Path("tools/thai_detached_tables.py")
DETACHED_SHA = "002f0d48b1490e07c0fe9612a1ecaa82366d8ca624fb4f7a0a36f8af27d09d9a"


# The PDF font encodes positional variants in the private-use range.
# Normalize the source reference only. Reader output is always left untouched.
PDF_GLYPHS = {0xf701: "ิ", 0xf702: "ี", 0xf704: "ื", 0xf705: "่", 0xf706: "้",
              0xf70a: "่", 0xf70b: "้", 0xf70d: "๋", 0xf70e: "์", 0xf710: "ั",
              0xf712: "็", 0xf714: "้"}


def reference(row, pdf_path, doc):
    """Disjoint visual bands, including separately transcribed plot images."""
    parts, full = defaultdict(list), []
    for i, cut in enumerate(row["cuts"]):
        text = row["manual"].get(str(i))
        if text is None:
            text = prior.pieces(pdf_path, doc, dict(row, cuts=[cut]))["full"]
        if text:
            text = text.translate(PDF_GLYPHS)
            full.append(text)
            parts[cut[0]].append(text)
    return dict(full="\n".join(full), parts={k: "\n".join(v) for k, v in parts.items()})


def historical():
    yield from previous.historical()
    # Related-page diagnostics are kept outside the 43-page primary archive.
    item = json.loads((REPORT / "grid_recheck_related.json").read_text())
    r = item["plan"]
    path = body.ROOT / (r["document"] + ".pdf")
    import pypdfium2 as pdf
    with pdf.PdfDocument(path) as doc:
        data = prior.render(doc, r)
        ref = previous.reference(r, path, doc)
        if sha(data) != r["sha"] or prior.digest(ref) != item["reference_sha256"]:
            raise ValueError("Wrong related page")
        yield r["id"], data, ref["full"]
    rows, refs = previous.validate()
    for row in rows:
        key = row["key"]
        yield row["id"], (previous.ROOT / (key + ".img")).read_bytes(), refs[key]["full"]


def validate():
    rows = read(PLAN)
    refs = json.loads((ROOT / "references.json").read_text())
    audit = json.loads(AUDIT.read_text())
    if (audit["plan_sha256"] != sha(PLAN.read_bytes()) or sha(DETACHED.read_bytes()) != DETACHED_SHA
            or sha(previous.GRID.read_bytes()) != previous.GRID_SHA
            or sha(body.BODY.read_bytes()) != body.BODY_SHA
            or sha(sparse.SPARSE.read_bytes()) != sparse.SPARSE_SHA
            or sha(confirmation.ORDER.read_bytes()) != confirmation.ORDER_SHA):
        raise ValueError("Plan or layout implementation changed")
    for row, check in zip(rows, audit["checks"], strict=True):
        key = row["key"]
        if key != check["key"] or prior.digest(refs[key]) != check["reference_sha256"]:
            raise ValueError("Reference mismatch for " + key)
        if sha((ROOT / (key + ".img")).read_bytes()) != row["sha"]:
            raise ValueError("Image mismatch for " + key)
    return rows, refs


def main():
    import pypdfium2 as pdf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="requires all prior archives")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = read(PLAN)
    blocked = {r.get("pdf_sha256") for r in read(prior.PLAN) + read(confirmation.PLAN) + read(sparse.PLAN) + read(previous.PLAN) + read(body.PLAN)}
    docs, refs = {}, {}
    for row in rows:
        name, key = row["document"], row["key"]
        path = ROOT / (name + ".pdf")
        if name not in docs:
            if not path.exists():
                subprocess.run(["curl", "-fsSL", "--max-time", "90", row["url"], "-o", str(path)], check=True)
            if row["pdf_sha256"] in blocked or sha(path.read_bytes()) != row["pdf_sha256"]:
                raise ValueError("Reused or unexpected PDF " + name)
            docs[name] = pdf.PdfDocument(path)
        data = prior.render(docs[name], row)
        if sha(data) != row["sha"]:
            raise ValueError("Rendering mismatch " + key)
        (ROOT / (key + ".img")).write_bytes(data)
        refs[key] = reference(row, path, docs[name])
        if not refs[key]["full"].strip():
            raise ValueError("Empty reference " + key)
    (ROOT / "references.json").write_text(json.dumps(refs, ensure_ascii=False))
    if args.audit:
        result = prior.screen(rows, refs, root=ROOT, plan=PLAN, additional=historical())
        AUDIT.write_text(json.dumps(result, indent=2) + "\n")
    validate()
    print(len(rows), "pages,", len(docs), "reports,", sum(len(r["targets"]) for r in rows), "detached tables")


if __name__ == "__main__":
    main()
