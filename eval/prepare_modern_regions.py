"""Rebuild the frozen region holdout from the public test shards and Wikisource."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import pyarrow.parquet as pq
from rapidfuzz import fuzz, process

from eval.bench_modern_thai import ROOT as V1, REPORT, read, sha
from eval.bench_thai_repeat import book_key
from eval.prepare_modern_thai import phash, previous, public_wiki, SHARDS

ROOT = Path(".cache/modern_regions")
LABELS = REPORT / "modern_regions_labels.jsonl"


def source(rows):
    wanted = {r["key"]: r for r in rows}
    for i, expected in enumerate(SHARDS):
        f = V1 / f"ty{i}.parquet"
        import hashlib
        digest = hashlib.sha256()
        with f.open("rb") as stream:
            for data in iter(lambda: stream.read(2**20), b""):
                digest.update(data)
        if digest.hexdigest() != expected:
            raise ValueError(f)
        for j, batch in enumerate(pq.ParquetFile(f).iter_batches(8)):
            for m, entry in enumerate(batch.to_pylist()):
                key = f"{i}-{j*8+m}"
                if key not in wanted:
                    continue
                if entry["Task"] != "Document parsing" or "ty_"+entry["Id"] != wanted[key]["id"]:
                    raise ValueError(key)
                yield key, entry["image"]["bytes"], entry["answer"]
    wiki = ROOT / "wiki/pages.jsonl"
    archive = {r["id"]: r for r in read(wiki)} if wiki.exists() else {}
    for r in rows:
        if "url" not in r:
            continue
        if r["id"] in archive:
            ws = archive[r["id"]]
            path = ROOT / "wiki" / ws["image"]
            ref = ws["reference"]
        else:
            # public_wiki uses the v1 base directory. Keep replays out of its original archive.
            name = "region_replay/" + r["id"] + ".jpg"
            ref = public_wiki(dict(r, image=name))
            path = V1 / name
        yield r["key"], path.read_bytes(), ref


def screen(rows, refs):
    import ocrbench_score as sc

    def canon(text):
        return "".join(sc.norm(text).casefold().split())

    keys, hashes, texts, visual = [], set(), [], []
    books = set()
    for f in Path(".cache").glob("*/pages.jsonl"):
        books.update(book_key(r["book"]) for r in read(f) if "book" in r)
    for pid, data, text in previous():
        keys.append(pid.rsplit("/", 1)[-1])
        hashes.add(sha(data))
        visual.append(phash(data))
        texts.append(canon(text))
    if len(keys) != 3607:
        raise ValueError("Need the original v1 screening archive")
    split = json.loads(Path(".cache/thai_real/split.json").read_text())
    if not set(split["train"] + split["dev"]) <= set(keys):
        raise ValueError("Training or development data missing")
    old = read(V1 / "inputs.jsonl")
    if len(old) != 100:
        raise ValueError("Need all 100 Modern Thai v1 pages")
    for r in old:
        keys.append(r["id"].removeprefix("ty_"))
        data = (V1 / r["image"]).read_bytes()
        if sha(data) != r["sha"] or sha(r["reference"].encode()) != r["reference_sha256"]:
            raise ValueError(r["id"])
        hashes.add(r["sha"])
        visual.append(phash(data))
        texts.append(canon(r["reference"]))
        if r["source"] == "th.wikisource":
            books.add(book_key(r["document"]))
    audit = dict(previous=len(keys), train=len(split["train"]), dev=len(split["dev"]), checks=[])
    for r in rows:
        key = r["key"]
        pid = r["id"].removeprefix("ty_")
        text = canon(refs[key])
        ph = phash((ROOT / (key + ".img")).read_bytes())
        dist, i = min(((ph ^ v).bit_count(), i) for i, v in enumerate(visual))
        _, similarity, _ = process.extractOne(text, texts, scorer=fuzz.ratio)
        if (not text or pid in keys or r["sha"] in hashes or dist == 0 or similarity >= 90
                or ("document" in r and book_key(r["document"]) in books)):
            raise ValueError((pid, dist, similarity))
        audit["checks"].append(dict(id=r["id"], phash_distance=dist,
                                    nearest=keys[i] if dist < 10 else None,
                                    max_reference_similarity=round(similarity, 4)))
        hashes.add(r["sha"])
        keys.append(pid)
        texts.append(text)
        visual.append(ph)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    rows = read(LABELS)
    refs = {}
    plan = {r["key"]: r for r in rows}
    for key, data, ref in source(rows):
        r = plan[key]
        if sha(data) != r["sha"] or sha(ref.encode()) != r["reference_sha256"]:
            raise ValueError("Archive changed: " + key)
        (ROOT / f"{key}.img").write_bytes(data)
        refs[key] = ref
    if set(refs) != set(plan) or len(rows) != len(plan):
        raise ValueError("Missing or duplicate pages")
    if args.audit:
        audit = screen(rows, refs)
        print(audit["previous"], max(x["max_reference_similarity"] for x in audit["checks"]))
        (REPORT / "modern_regions_screening.json").write_text(json.dumps(audit, indent=2)+"\n")
    (ROOT / "references.json").write_text(json.dumps(refs, ensure_ascii=False))
    print(Counter(r["group"] for r in rows))


if __name__ == "__main__":
    main()
