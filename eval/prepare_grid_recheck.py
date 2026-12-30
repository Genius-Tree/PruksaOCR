"""Prepare an independent, pinned PDF panel of chart and stamp routing and controls."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess

from eval import prepare_chart_tables as prior, prepare_body_tables as previous
from eval import prepare_sparse_tables as sparse, prepare_chart_confirmation as confirmation
from eval.bench_modern_regions import REPORT, read, sha

ROOT = Path(".cache/grid_recheck")
PLAN = REPORT / "grid_recheck_plan.jsonl"
AUDIT = REPORT / "grid_recheck_screening.json"
GRID = Path("tools/thai_grid_recheck.py")
GRID_SHA = "fbb22e8be5a061b882bcea9611f716d790f87aed1dae2e478ee37cf2296a60ba"


def reference(row, pdf_path, doc):
    # No predicted boxes or OCR text are available during annotation.
    if row["group"] == "safety":
        # Short visible anchors only for duplicate screening, never scoring.
        return dict(full=row["screening_excerpt"], parts={})
    slices = []
    for i, cut in enumerate(row["cuts"]):
        role, _ = cut
        text = row["manual"].get(str(i))
        if text is None:
            text = prior.pieces(pdf_path, doc, dict(row, cuts=[cut]))["full"]
        if i in {g["index"] for g in row["targets"]} and str(i) not in row["manual"]:
            lines = text.splitlines()
            if lines and lines[0] in {"0", "0.00", "0%", "๐", "-"}:
                slices[-1][1] += "\n" + lines.pop(0)
            text = "\n".join(lines)
        slices.append([role, text])
    parts = defaultdict(list)
    for role, text in slices:
        if text:
            parts[role].append(text)
    return dict(full="\n".join(t for _, t in slices if t),
                parts={k: "\n".join(v) for k, v in parts.items()})


def historical():
    yield from previous.historical()
    rows, refs = previous.validate()
    for row in rows:
        key = row["key"]
        yield row["id"], (previous.ROOT / (key + ".img")).read_bytes(), refs[key]["full"]


def validate():
    rows = read(PLAN)
    refs = json.loads((ROOT / "references.json").read_text())
    audit = json.loads(AUDIT.read_text())
    if (audit["plan_sha256"] != sha(PLAN.read_bytes()) or sha(GRID.read_bytes()) != GRID_SHA
            or sha(previous.BODY.read_bytes()) != previous.BODY_SHA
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
    blocked = {r.get("pdf_sha256") for r in read(prior.PLAN) + read(confirmation.PLAN) + read(sparse.PLAN) + read(previous.PLAN)}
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
    print(len(rows), "pages,", len(docs), "reports,", sum(len(r["targets"]) for r in rows), "embedded tables")


if __name__ == "__main__":
    main()
