"""Restore and screen the real-document panel. Freeze page selection separately from labels."""
import argparse
import json
from pathlib import Path
import subprocess

from eval import prepare_detached_tables as prev
from eval.prepare_detached_tables import REPORT, read, sha, prior, reference

ROOT = Path(".cache/table_order")
INPUTS = REPORT / "cross_block_inputs.jsonl"
PLAN = REPORT / "cross_block_plan.jsonl"
AUDIT = REPORT / "cross_block_screening.json"
CODE = Path("tools/thai_cross_block_order.py")
RULE = "c399ce38e07a6ca3ae748b6a6f01f43b1baa084e63d8d04d49c49fe1f0d32738"
SELECTION = "981550b782041b722f967d04857e9a25309e0d7798c31e2ca1f5d3f5f440f851"


def historical():
    yield from prev.historical()
    rows, refs = prev.validate()
    for r in rows:
        k = r["key"]
        yield r["id"], (prev.ROOT / (k + ".img")).read_bytes(), refs[k]["full"]


def check_code():
    pins = ((CODE, RULE), (INPUTS, SELECTION), (prev.DETACHED, prev.DETACHED_SHA),
            (prev.previous.GRID, prev.previous.GRID_SHA), (prev.body.BODY, prev.body.BODY_SHA),
            (prev.sparse.SPARSE, prev.sparse.SPARSE_SHA), (prev.confirmation.ORDER, prev.confirmation.ORDER_SHA))
    for path, digest in pins:
        if sha(path.read_bytes()) != digest:
            raise ValueError("Frozen input changed: " + str(path))


def validate():
    check_code()
    rows = read(PLAN)
    checks = json.loads(AUDIT.read_text())
    refs = json.loads((ROOT / "references.json").read_text())
    if checks["plan_sha256"] != sha(PLAN.read_bytes()):
        raise ValueError("Changed annotations")
    for row, selection, audit in zip(rows, read(INPUTS), checks["checks"], strict=True):
        k = row["key"]
        if any(row[f] != v for f, v in selection.items()) or k != audit["key"]:
            raise ValueError("Changed sample " + k)
        if (prior.digest(refs[k]) != audit["reference_sha256"]
                or sha((ROOT / (k + ".img")).read_bytes()) != row["sha"]):
            raise ValueError("Changed reference or scan " + k)
    return rows, refs


def main():
    import pypdfium2 as pdf
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="requires the prior archives")
    args = parser.parse_args()
    check_code()
    ROOT.mkdir(exist_ok=True, parents=True)
    rows, refs = read(PLAN), {}
    used = {r.get("pdf_sha256") for m in (prior, prev.confirmation, prev.sparse, prev.body, prev.previous, prev)
            for r in read(m.PLAN)}
    used.add(json.loads((REPORT / "grid_recheck_related.json").read_text())["plan"]["pdf_sha256"])
    docs = {}
    for row in rows:
        k, name = row["key"], row["document"]
        path = ROOT / (name + ".pdf")
        if name not in docs:
            if not path.exists():
                subprocess.run(["curl", "-fsSL", "--max-time", "90", row["url"], "-o", str(path)], check=True)
            digest = sha(path.read_bytes())
            if digest in used or digest != row["pdf_sha256"]:
                raise ValueError("Reused or changed document " + name)
            used.add(digest)
            docs[name] = pdf.PdfDocument(path)
        data = prior.render(docs[name], row)
        if sha(data) != row["sha"]:
            raise ValueError("Wrong render " + k)
        (ROOT / (k + ".img")).write_bytes(data)
        refs[k] = reference(row, path, docs[name])
        if not refs[k]["full"].strip():
            raise ValueError("No reference " + k)
    (ROOT / "references.json").write_text(json.dumps(refs, ensure_ascii=False))
    if args.audit:
        result = prior.screen(rows, refs, root=ROOT, plan=PLAN, additional=historical())
        AUDIT.write_text(json.dumps(result, indent=2) + "\n")
    validate()
    print(len(rows), "pages,", len(docs), "PDFs,", sum(len(r["grids"]) for r in rows), "annotated grids")


if __name__ == "__main__":
    main()
