"""Verify public document modes against the raw RC1 runs from eval.bench_release."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path

import cv2

from aksonocr_lite import Converter
from eval.bench_release import MODERN, ROOT, digest, inputs, read

REPORT = Path(__file__).parent
MODES = ("standard", "table", "historical")


def init(mode):
    global reader
    cv2.setNumThreads(1)
    # Test the implicit default, not just the explicitly named preset.
    reader = Converter(device="cpu", **({} if mode == "standard" else {"mode": mode}))


def images(rows):
    for key, path, expected in rows:
        if digest(path) != expected:
            raise ValueError("Image changed " + key)
        yield cv2.imread(str(path))


def verify(key, mode, page, reference):
    actual = page.to_dict()
    actual.pop("timings", None)
    regions = actual.pop("regions")
    ids = [i for region in regions for i in region["line_ids"]]
    if sorted(ids) != list(range(len(reference["lines"]))):
        raise ValueError("Missing or duplicate region line " + key)
    quotes = []
    if mode == "historical":
        quotes = actual.pop("audit_issues", [])
        if actual.pop("audit_summary", {}) or any(q["kind"] != "thai_quote_pair" for q in quotes):
            raise ValueError("Unexpected historical audit output " + key)
    if actual != reference:
        raise ValueError(f"{mode} changed a non-metadata field on {key}")
    return dict(page=key, lines=len(ids), regions=len(regions), quote_pairs=len(quotes),
                chart_table_lines=sum(len(r["line_ids"]) for r in regions
                                      if r["basis"] in {"chart_grid", "ruled_chart_grid"}))


def run_document(task):
    mode, rows, path = task
    baseline = json.loads(path.read_text())
    expected_table = {}
    if mode == "table":
        old_run = ROOT / "runs" / "regions" / path.name
        expected_table = {p["key"]: p["page"]["regions"] for p in json.loads(old_run.read_text())}
    results = []
    for (key, _, _), page, original in zip(rows, reader.document(images(rows)), baseline, strict=True):
        if key != original["key"]:
            raise ValueError("Wrong reference " + key)
        if mode == "table" and page.regions != expected_table[key]:
            raise ValueError("Table metadata differs from RC1 --thai-chart-tables on " + key)
        results.append(verify(key, mode, page, original["page"]))
    return results


def run(workers):
    sets = list(inputs("rc"))
    # Pin the baseline to the published page identifiers and image / Markdown hashes.
    with (REPORT / "release_rc1.csv").open() as f:
        pinned = {r["page"]: r for r in csv.DictReader(f)}
    seen = set()
    for _, rows, path in sets:
        for (key, _, img_sha), old in zip(rows, json.loads(path.read_text()), strict=True):
            md = sha256(old["page"]["markdown"].encode()).hexdigest()
            if (key in seen or key != old["key"] or pinned[key]["image_sha256"] != img_sha
                    or md != pinned[key]["markdown_sha256"]):
                raise ValueError("Wrong or duplicate baseline " + key)
            seen.add(key)
    if seen != pinned.keys():
        raise ValueError("Incomplete RC1 panel")
    old_books = {r["id"] for r in read(MODERN/"inputs.jsonl") if r["category"] == "old_books"}
    report = {}
    for mode in MODES:
        jobs = [(mode, rows, path) for panel, rows, path in sets
                if mode == "standard" or (mode == "table" and panel == "table")
                or (mode == "historical" and all(key in old_books for key, _, _ in rows))]
        totals = Counter()
        pages = []
        with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=get_context("spawn"),
                                 initializer=init, initargs=(mode,)) as pool:
            for result in pool.map(run_document, jobs):
                for row in result:
                    pages.append(row["page"])
                    totals.update({k: v for k, v in row.items() if k != "page"})
                print(mode, len(pages), "checked", flush=True)
        expected = {"standard": seen, "table": {k for k, r in pinned.items() if r["panel"] == "table"},
                    "historical": old_books}[mode]
        if set(pages) != expected:
            raise ValueError("Incomplete " + mode + " panel")
        report[mode] = dict(pages=len(pages), identical_to_rc1_except_metadata=len(pages), **totals)
    print(report)
    (REPORT / "document_modes_results.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args().workers)
