"""Restore and screen the 46-page real chart/table holdout before running OCR."""
import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
import subprocess

from rapidfuzz import fuzz, process

from eval.bench_modern_regions import read, sha, REPORT, split_reference

ROOT = Path(".cache/modern_chart_tables")
PLAN = REPORT / "chart_tables_plan.jsonl"


def render(doc, row):
    page = doc[row["page"]-1]
    im = page.render(scale=2).to_pil()
    data = BytesIO()
    im.save(data, format="PNG")
    return data.getvalue()


def pieces(path, doc, row):
    """Use disjoint rectangles in source coordinates, never OCR-derived boxes."""
    page = row["page"]
    width, height = doc[page-1].get_size()
    parts = defaultdict(list)
    ordered = []
    for role, (l, t, r, b) in row["cuts"]:
        x, y = round(l*width/1000), round(t*height/1000)
        w, h = round(r*width/1000)-x, round(b*height/1000)-y
        raw = subprocess.check_output(["pdftotext", "-layout", "-r", "72", "-x", str(x), "-y", str(y),
                                       "-W", str(w), "-H", str(h), "-f", str(page), "-l", str(page),
                                       str(path), "-"]).decode("utf-8")
        text = "\n".join(" ".join(l.split()) for l in raw.splitlines() if l.strip())
        if text:
            parts[role].append(text)
            ordered.append(text)
    return dict(full="\n".join(ordered), parts={k: "\n".join(v) for k, v in parts.items()})


def inputs(rows):
    import hashlib
    import pyarrow.parquet as pq
    import pypdfium2 as pdf
    from eval.prepare_modern_thai import ROOT as V1, SHARDS
    thai = {r["key"]: r for r in rows if r["source"] == "ThaiOCRBench"}
    for i, checksum in enumerate(SHARDS):
        if not any(k.startswith(str(i)+"-") for k in thai):
            continue
        path = V1 / f"ty{i}.parquet"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                raise ValueError(path)
        for j, batch in enumerate(pq.ParquetFile(path).iter_batches(8)):
            for n, item in enumerate(batch.to_pylist()):
                k = f"{i}-{8*j+n}"
                if k not in thai:
                    continue
                row = thai[k]
                if "ty_"+item["Id"] != row["id"] or item["Task"] != row["task"]:
                    raise ValueError(k)
                if "manual" in row:
                    ref = dict(full="\n".join(row["manual"].values()), parts=row["manual"])
                else:
                    ref = dict(full=item["answer"], parts=split_reference(row, item["answer"]))
                yield k, item["image"]["bytes"], ref
    docs = {}
    for row in rows:
        if row["source"] != "PDF":
            continue
        name = row["document"]
        path = ROOT / (name+".pdf")
        if name not in docs:
            if not path.exists():
                subprocess.run(["curl", "-fsSL", "--max-time", "90", row["url"], "-o", str(path)], check=True)
            if sha(path.read_bytes()) != row["pdf_sha256"]:
                raise ValueError("Wrong PDF version " + name)
            docs[name] = pdf.PdfDocument(path)
        doc = docs[name]
        ref = (dict(full="\n".join(row["manual"].values()), parts=row["manual"])
               if "manual" in row else pieces(path, doc, row))
        yield row["key"], render(doc, row), ref


def digest(ref):
    return sha(json.dumps(ref, sort_keys=True, ensure_ascii=False).encode())


def screen(rows, refs, *, root=ROOT, plan=PLAN, additional=()):
    import ocrbench_score as sc
    from eval.prepare_modern_thai import ROOT as V1, phash, previous

    def canon(t):
        return "".join(sc.norm(t).casefold().split())

    ids, hashes, visual, texts = [], set(), [], []

    def add(pid, data, text):
        ids.append(pid.rsplit("/", 1)[-1].removeprefix("ty_"))
        hashes.add(sha(data))
        visual.append(phash(data))
        texts.append(canon(text))

    for pid, data, text in previous():
        add(pid, data, text)
    split = json.loads(Path(".cache/thai_real/split.json").read_text())
    if len(ids) != 3607 or not set(split["train"] + split["dev"]) <= set(ids):
        raise ValueError("Incomplete historical corpus")
    for r in read(V1/"inputs.jsonl"):
        add(r["id"], (V1/r["image"]).read_bytes(), r["reference"])
    old = ROOT.parent / "modern_regions"
    region_refs = json.loads((old/"references.json").read_text())
    for r in read(REPORT/"modern_regions_labels.jsonl"):
        add(r["id"], (old/(r["key"]+".img")).read_bytes(), region_refs[r["key"]])
    ty = json.loads((old/"refs.json").read_text())
    extra = {"ty_"+r["Id"]: (old/(k+".img"), r["answer"]) for k, r in ty.items()}
    extra.update({r["id"]: (old/"wiki"/r["image"], r["reference"]) for r in read(old/"wiki/pages.jsonl")})
    for r in read(REPORT/"modern_regions_unused.jsonl"):
        f, text = extra[r["id"]]
        if sha(f.read_bytes()) != r["sha"] or sha(text.encode()) != r["reference_sha256"]:
            raise ValueError("Missing archived candidate")
        add(r["id"], f.read_bytes(), text)
    if len(ids) != 3782:
        raise ValueError("Missing prior data")
    for pid, data, text in additional:
        add(pid, data, text)
    audit = dict(previous=len(ids), train=len(split["train"]), dev=len(split["dev"]),
                 plan_sha256=sha(plan.read_bytes()), checks=[])
    for row in rows:
        k = row["key"]
        data = (root/(k+".img")).read_bytes()
        text = refs[k]["full"]
        p = phash(data)
        dist, j = min(((p^v).bit_count(), j) for j, v in enumerate(visual))
        _, sim, _ = process.extractOne(canon(text), texts, scorer=fuzz.ratio)
        if row["id"].removeprefix("ty_") in ids or row["sha"] in hashes or not dist or sim >= 90:
            raise ValueError((k, dist, ids[j], sim))
        audit["checks"].append(dict(key=k, nearest=ids[j] if dist < 10 else None,
                                    phash_distance=dist, max_similarity=round(sim, 5),
                                    reference_sha256=digest(refs[k])))
        add(row["id"], data, text)
    return audit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit", action="store_true", help="requires the prior screening archives")
    args = ap.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    rows = read(PLAN)
    plan = {r["key"]: r for r in rows}
    refs = {}
    for k, data, ref in inputs(rows):
        if sha(data) != plan[k]["sha"] or k in refs or not ref["full"].strip():
            raise ValueError("Invalid image or reference " + k)
        (ROOT/(k+".img")).write_bytes(data)
        refs[k] = ref
    if len(refs) != len(plan) or len(rows) != len(plan):
        raise ValueError("Missing pages")
    output = REPORT/"chart_tables_screening.json"
    if args.audit:
        audit = screen(rows, refs)
        output.write_text(json.dumps(audit, indent=2)+"\n")
    else:
        audit = json.loads(output.read_text())
    if audit["plan_sha256"] != sha(PLAN.read_bytes()) or any(
            digest(refs[r["key"]]) != r["reference_sha256"] for r in audit["checks"]):
        raise ValueError("Transcription changed")
    (ROOT/"references.json").write_text(json.dumps(refs, ensure_ascii=False))
    print(len(refs), "verified pages")


if __name__ == "__main__":
    main()
