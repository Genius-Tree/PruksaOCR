"""Prepare an independent, pinned PDF panel of embedded Excel-style tables."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess

from eval import prepare_chart_tables as prior
from eval.bench_modern_regions import REPORT, read, sha

ROOT = Path(".cache/chart_confirmation")
PLAN = REPORT / "chart_confirmation_plan.jsonl"
AUDIT = REPORT / "chart_confirmation_screening.json"
ORDER = Path("tools/thai_table_order.py")
ORDER_SHA = "db5bbfe1e7250d5629723012d9304c8318bfbd35d65cb75ae1b802bd10bae5f5"


def reference(row, pdf_path, doc):
    # No predicted boxes or OCR text are available during annotation.
    slices = []
    for i, cut in enumerate(row["cuts"]):
        role, box = cut
        text = row["manual"].get(str(i))
        if text is None:
            text = prior.pieces(pdf_path, doc, dict(row, cuts=[cut]))["full"]
        if any(g["box"] == box for g in row["grids"]):
            lines = text.splitlines()
            # A tick on the shared plot baseline is sometimes captured by the next crop.
            if lines[0] in {"0", "0 0", "15", "0 0.00", "-"}:
                assert slices[-1][0] == "chart"
                slices[-1][1] += "\n" + lines.pop(0)
            if "header" in row:
                heading, length = row["header"]
                lines[:length] = [heading]
            text = "\n".join(lines)
        slices.append([role, text])
    parts = defaultdict(list)
    for role, text in slices:
        if text:
            parts[role].append(text)
    return dict(full="\n".join(t for _, t in slices if t),
                parts={k: "\n".join(v) for k, v in parts.items()})


def historical():
    refs = json.loads((prior.ROOT / "references.json").read_text())
    checks = json.loads((REPORT / "chart_tables_screening.json").read_text())
    if sha(prior.PLAN.read_bytes()) != checks["plan_sha256"]:
        raise ValueError("Previous plan changed")
    for row, check in zip(read(prior.PLAN), checks["checks"], strict=True):
        image = (prior.ROOT / (row["key"] + ".img")).read_bytes()
        ref = refs[row["key"]]
        if sha(image) != row["sha"] or prior.digest(ref) != check["reference_sha256"]:
            raise ValueError("Previous panel changed")
        yield row["id"], image, ref["full"]


def validate():
    rows = read(PLAN)
    refs = json.loads((ROOT / "references.json").read_text())
    audit = json.loads(AUDIT.read_text())
    if audit["plan_sha256"] != sha(PLAN.read_bytes()) or sha(ORDER.read_bytes()) != ORDER_SHA:
        raise ValueError("Plan or order implementation changed")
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
    blocked = {r.get("pdf_sha256") for r in read(prior.PLAN)}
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
    (ROOT / "references.json").write_text(json.dumps(refs, ensure_ascii=False))
    if args.audit:
        result = prior.screen(rows, refs, root=ROOT, plan=PLAN, additional=historical())
        AUDIT.write_text(json.dumps(result, indent=2) + "\n")
    validate()
    print(len(rows), "pages,", len(docs), "reports,", sum(len(r["grids"]) for r in rows), "embedded tables")


if __name__ == "__main__":
    main()
