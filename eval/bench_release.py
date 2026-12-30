"""Regression check for an installed wheel against the frozen Modern Thai and table sets."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import argparse
import json
from multiprocessing import get_context
from pathlib import Path
import sys

import cv2

ROOT = Path(".cache/rc1")
MODERN = Path(".cache/modern_thai_v1")
TABLE = Path(".cache/cell_groups")


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def inputs(mode):
    docs = defaultdict(list)
    if mode != "regions":
        for r in read(MODERN/"inputs.jsonl"):
            docs["modern", r["document"]].append((r["id"], MODERN/r["image"], r["sha"]))
    for r in read("eval/cell_groups_inputs.jsonl"):
        docs["table", r["document"]].append((r["key"], TABLE/(r["key"]+".img"), r["sha"]))
    for (panel, doc), pages in docs.items():
        key = sha256(json.dumps([panel, doc, [v[2] for v in pages]]).encode()).hexdigest()
        yield panel, pages, ROOT/"runs"/mode/(key+".json")


def init(package, mode):
    global converter
    sys.path.insert(0, str(package.resolve()))
    import aksonocr_lite
    if Path(aksonocr_lite.__file__).resolve().parent != (package/"aksonocr_lite").resolve():
        raise ValueError("Wrong package")
    cv2.setNumThreads(1)
    opts = dict(thai_chart_tables=True) if mode == "regions" else {}
    converter = aksonocr_lite.Converter(device="cpu", **opts)


def run_one(task):
    panel, pages, output = task
    carry = None
    rows = []
    for i, (key, path, expected) in enumerate(pages):
        if digest(path) != expected:
            raise ValueError("Unexpected input " + key)
        image = cv2.imread(str(path))
        page = converter.page(image, index=i, _table_carry=carry)
        carry = converter._last_table_carry
        obj = page.to_dict()
        obj.pop("timings", None)
        rows.append(dict(key=key, panel=panel, page=obj))
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False))
    tmp.replace(output)
    return len(rows)


def run(mode, package, workers):
    folder = ROOT/"runs"/mode
    folder.mkdir(parents=True, exist_ok=True)
    pin = folder/"source.json"
    files = {str(p.relative_to(package)): digest(p) for p in sorted((package/"aksonocr_lite").rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts}
    if not files or (pin.exists() and json.loads(pin.read_text()) != files):
        raise ValueError("Missing or changed package")
    pin.write_text(json.dumps(files, sort_keys=True))
    tasks = [job for job in inputs(mode) if not job[2].exists()]
    if not tasks:
        return
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=init,
                             initargs=(package, mode)) as pool:
        n = 0
        for count in pool.map(run_one, tasks):
            n += count
            print(mode, n, "new pages", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("original", "main", "rc", "regions"))
    parser.add_argument("package", type=Path, help="Directory containing the wheel's aksonocr_lite package")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.mode, args.package, args.workers)
