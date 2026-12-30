"""Assemble and screen the fixed Modern Thai OCR v1 sample, before OCR."""
import argparse
from collections import Counter
import hashlib
import html
from io import BytesIO
from itertools import zip_longest
import json
from pathlib import Path
import re
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import cv2
import numpy as np
from PIL import Image
from rapidfuzz import fuzz, process

from eval.bench_thai_quote_adaptive import BASE, PRIOR, STEM, dataset
from eval.bench_thai_repeat import read_rows

ROOT = BASE / "modern_thai_v1"
REPORT = Path(__file__).parent
OPEN = Path("../AksonOCR-Lite/.cache/openthaibench_v1/data")
REV = "ca610d1ab33059e721251137ab1f19f936b87648"
SHARDS = (
    "6040b00e591e1eaea0130236302d3a19c85c72796825b99ca01145c931576681",
    "c1af4967e17f06116704ef98d327bd1b5303761ceacba47dd995b1675860b179",
    "47ddb7981a5c3b01736e72c0b5a49c82c1e4d5c5d0a3121767a981b840e1bdd5",
    "db2d462a9d4666be97eaf0b431e7f5c4e4437918efb3df08163778129b85630c",
)
# Shard and zero-based row in ThaiOCRBench test. Only whole-document references.
SAMPLE = {
    "business": "0-245 0-322 1-48 1-251 1-615 1-617 1-626 1-640 2-56 2-529 2-546 2-547 2-591 2-593 2-594 2-606 2-607 2-617 2-640 3-143",
    "forms_tables": "0-443 0-445 0-457 1-100 2-120 2-162 2-289 2-487 2-553 2-556 2-592 2-600 2-621 2-622 2-624 2-631 2-634 2-647 2-663 3-381",
    "receipts": "2-496 2-517 2-518 2-519 2-522 2-523 2-525 2-528 2-585 2-587 2-588 2-597 2-601 2-616 2-641",
    "photos": "0-269 0-271 0-307 0-309 0-482 0-564 2-506 2-639 2-642 2-643",
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def phash(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    tiny = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
    block = cv2.dct(tiny.astype(np.float32))[:8, :8]
    return int.from_bytes(np.packbits(block > np.median(block)).tobytes(), "big")


def select_wiki():
    prior = PRIOR + [(BASE / STEM, 100), (BASE / "thai_quotes_modern", 50)]
    groups, excluded = dataset(ROOT / "wiki", additional=prior)
    print("Wikisource screening", excluded, flush=True)
    books = {b: kind for kind, b, _, _ in read_rows(REPORT / "modern_thai_v1_wiki_candidates.jsonl")}
    for kind, n in [("government", 30), ("old_books", 5)]:
        by_book = [g for g in groups if books[g[0]["book"]] == kind]
        chosen = [r for batch in zip_longest(*by_book) for r in batch if r][:n]
        for r in sorted(chosen, key=lambda p: (p["book"], p["page"])):
            yield dict(id=r["id"], category=kind, document=r["book"], page=r["page"],
                       source="th.wikisource", title=r["title"], url=r["source_url"],
                       reference=r["reference"], image="wiki/" + r["image"])


def select_thai():
    import pyarrow.parquet as pq

    keys = {key: group for group, s in SAMPLE.items() for key in s.split()}
    for i, expected in enumerate(SHARDS):
        path = ROOT / f"ty{i}.parquet"
        name = f"data/test-{i:05d}-of-00004.parquet"
        if not path.exists():
            print(f"Get https://huggingface.co/datasets/typhoon-ai/ThaiOCRBench/resolve/{REV}/{name} as {path}")
            raise FileNotFoundError(path)
        with path.open("rb") as f:
            digest = hashlib.sha256()
            for chunk in iter(lambda: f.read(1024*1024), b""):
                digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(name)
        pf = pq.ParquetFile(path)
        for j, batch in enumerate(pf.iter_batches(8)):
            for k, r in enumerate(batch.to_pylist()):
                index = j*8 + k
                key = f"{i}-{index}"
                if key not in keys:
                    continue
                if r["Task"] != "Document parsing":
                    raise ValueError(key)
                pid = "ty_" + r["Id"]
                data = r["image"]["bytes"]
                camera = bool(Image.open(BytesIO(data)).getexif().get(272))
                image = f"images/{pid}.img"
                (ROOT / image).write_bytes(data)
                yield dict(id=pid, category=keys[key], document=pid, page=1, source="ThaiOCRBench",
                           file=name, row=index, camera_model_present=camera,
                           reference=r["answer"], image=image)


def previous():
    import pyarrow.parquet as pq

    for f in sorted(OPEN.glob("*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(8, columns=["id", "image", "reference"]):
            for r in batch.to_pylist():
                yield r["id"], r["image"]["bytes"], r["reference"]
    for f in sorted(BASE.glob("*/pages.jsonl")):
        for r in read_rows(f):
            path = f.parent / r.get("image", "images/" + r["id"])
            yield r["id"], path.read_bytes(), r["reference"]


def check(pages):
    import ocrbench_score

    def canon(text):
        return "".join(ocrbench_score.norm(text).casefold().split())

    ids, hashes, visual, refs = set(), set(), [], []
    keys = []
    for pid, data, text in previous():
        keys.append(pid)
        ids.add(pid.split("/")[-1])
        hashes.add(sha(data))
        visual.append(phash(data))
        refs.append(canon(text))
    split = json.loads((BASE / "thai_real/split.json").read_text())
    if not set(sum(split.values(), [])) <= ids:
        raise ValueError("Incomplete training archive")
    audit = dict(prior_records=len(refs), split_sizes={k: len(v) for k, v in split.items()})
    if len(refs) != 3607:
        raise ValueError("Expected the complete v1 archive")
    for r in pages:
        data = (ROOT / r["image"]).read_bytes()
        text = canon(r["reference"])
        digest = sha(data)
        ph = phash(data)
        distance, nearest = min(((ph ^ v).bit_count(), i) for i, v in enumerate(visual))
        match = process.extractOne(text, refs, scorer=fuzz.ratio)
        if distance < 10:
            print("visual check", r["id"], keys[nearest], distance, round(match[1], 1), flush=True)
        if (not text or r["id"].removeprefix("ty_") in ids or digest in hashes
                or distance == 0 or match[1] >= 98):
            raise ValueError((r["id"], distance, match[1], match[2]))
        r.update(sha=digest, reference_sha256=sha(r["reference"].encode()),
                 min_phash_distance=distance, max_text_similarity=round(match[1], 4))
        keys.append(r["id"])
        ids.add(r["id"].removeprefix("ty_"))
        hashes.add(digest)
        visual.append(ph)
        refs.append(text)
    return audit


def public_wiki(row):
    """Restore a missing page. Refuse new revisions or thumbnails that don't match the plan."""
    def api(**params):
        time.sleep(1.1)
        data = urlencode(dict(params, format="json", formatversion=2)).encode()
        request = Request("https://th.wikisource.org/w/api.php", data=data, headers=headers)
        with urlopen(request, timeout=60) as response:
            return json.load(response)

    headers = {"User-Agent": "PruksaOCR-eval/1.0 (https://github.com/Genius-Tree/PruksaOCR)"}
    query = api(action="query", titles=row["title"], prop="revisions", rvprop="content", rvslots="main")
    raw = query["query"]["pages"][0]["revisions"][0]["slots"]["main"]["content"]
    parts = re.fullmatch(r"\s*<noinclude>(.*?)</noinclude>(.*)<noinclude>(.*?)</noinclude>\s*", raw, re.S)
    pieces = [piece.strip() for piece in parts.groups()] if parts else ["", raw.strip(), ""]
    pieces[0] = re.sub(r"<pagequality[^>]*/>", "", pieces[0]).strip()
    rendered = api(action="parse", text="\n\n".join(filter(None, pieces)), contentmodel="wikitext",
                   prop="text", disablelimitreport=1)["parse"]["text"]
    clean = re.sub(r"(?is)<style.*?</style>|<script.*?</script>|<sup[^>]*reference.*?</sup>", "", rendered)
    clean = re.sub(r"(?i)<br\s*/?>|</(?:p|div|li|tr|h[1-6]|dd|dt|table|caption)>", "\n", clean)
    clean = html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"(?i)</t[dh]>", " ", clean)))
    reference = "\n".join(line.strip() for line in clean.splitlines() if line.strip())
    image = api(action="query", titles="File:" + row["document"], prop="imageinfo", iiprop="url",
                iiurlwidth=1280, iiurlparam=f"page{row['page']}-1280px")
    url = image["query"]["pages"][0]["imageinfo"][0]["thumburl"].split("?")[0]
    with urlopen(Request(url, headers=headers), timeout=60) as response:
        content = response.read()
    if sha(content) != row["sha"] or sha(reference.encode()) != row["reference_sha256"]:
        raise ValueError(f"Source changed, obtain the archived page {row['id']}")
    path = ROOT / row["image"]
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(content)
    return reference


def restore(plan):
    wiki = ROOT / "wiki/pages.jsonl"
    refs = {p["id"]: p["reference"] for p in read_rows(wiki)} if wiki.exists() else {}
    refs.update({p["id"]: p["reference"] for p in select_thai()})
    pages = []
    for r in plan:
        if r["source"] == "th.wikisource" and (r["id"] not in refs or not (ROOT / r["image"]).exists()):
            refs[r["id"]] = public_wiki(r)
        ref = refs[r["id"]]
        if sha((ROOT / r["image"]).read_bytes()) != r["sha"] or sha(ref.encode()) != r["reference_sha256"]:
            raise ValueError("Source mismatch " + r["id"])
        pages.append(dict(r, reference=ref))
    return pages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true", help="Repeat screening against the v1 archive")
    args = parser.parse_args()
    (ROOT / "images").mkdir(exist_ok=True, parents=True)
    plan = read_rows(REPORT / "modern_thai_v1_plan.jsonl")
    if args.audit:
        pages = [*select_wiki(), *select_thai()]
        audit = check(pages)
        if [{k: v for k, v in p.items() if k != "reference"} for p in pages] != plan:
            raise ValueError("Frozen plan changed")
    else:
        pages = restore(plan)
        audit = json.loads((REPORT / "modern_thai_v1_results.json").read_text())["screening"]
    print(Counter(p["category"] for p in pages), audit, flush=True)
    (ROOT / "inputs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pages))
    (ROOT / "audit.json").write_text(json.dumps(audit))


if __name__ == "__main__":
    main()
