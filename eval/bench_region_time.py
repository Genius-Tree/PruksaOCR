"""Paired CPU timing of the existing region pass on frozen RC1 images."""
from collections import defaultdict
from functools import wraps
import json
import os
from pathlib import Path
import statistics
from time import perf_counter_ns
from unittest.mock import patch

import cv2
from aksonocr_lite import Converter, thai_regions
from eval.bench_release import MODERN, TABLE, digest, read


def sample():
    groups = defaultdict(list)
    for row in read(MODERN / "inputs.jsonl"):
        groups[row["category"]].append((row["id"], MODERN / row["image"], row["sha"]))
    for row in read("eval/cell_groups_inputs.jsonl"):
        groups["reports"].append((row["key"], TABLE / (row["key"] + ".img"), row["sha"]))
    for category, rows in groups.items():
        count = 4 if category == "reports" else 2
        for i in range(count):
            yield category, *sorted(rows)[(2*i + 1)*len(rows)//(2*count)]


def check(before, after):
    regions = after.pop("regions")
    ids = [i for r in regions for i in r["line_ids"]]
    if before != after or sorted(ids) != list(range(len(before["lines"]))):
        raise ValueError("Changed page or invalid region membership")


def benchmark():
    cv2.setNumThreads(1)
    reader = Converter(device="cpu", thai_regions=False)
    images = list(sample())
    warm = cv2.imread(str(images[0][2]))
    for enabled in (False, True):
        reader.cfg.thai_regions = enabled
        reader.page(warm.copy()).to_dict()

    costs = {}
    def timed(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = perf_counter_ns()
            result = func(*args, **kwargs)
            costs[func.__name__] = (perf_counter_ns() - start) / 1e6
            return result
        return wrapper

    rows = []
    with patch.object(thai_regions, "capture", timed(thai_regions.capture)), \
            patch.object(thai_regions, "assign", timed(thai_regions.assign)):
        for index, (category, key, path, expected) in enumerate(images):
            if digest(path) != expected:
                raise ValueError("Unexpected input " + key)
            image = cv2.imread(str(path))
            # Reverse the order on the second pair for every page.
            for trial in range(2):
                first = bool((trial + index) % 2)
                row = dict(category=category, page=key, enabled_first=first)
                outputs = {}
                for enabled in (first, not first):
                    reader.cfg.thai_regions = enabled
                    costs.clear()
                    pixels = image.copy()
                    start = perf_counter_ns()
                    page = reader.page(pixels)
                    obj = page.to_dict()
                    raw = json.dumps(obj, ensure_ascii=False).encode()
                    ms = (perf_counter_ns() - start) / 1e6
                    name = "on" if enabled else "off"
                    row[name + "_ms"] = ms
                    row[name + "_bytes"] = len(raw)
                    if enabled:
                        row["region_ms"] = costs["capture"] + costs["assign"]
                    elif costs:
                        raise ValueError("Regions active during control")
                    obj.pop("timings", None)
                    outputs[enabled] = obj
                check(outputs[False], outputs[True])
                rows.append(row)
            print(key, len(rows), "pairs", flush=True)

    def mean(key):
        return statistics.mean(r[key] for r in rows)
    result = dict(pages=len(images), pairs=len(rows), threads=os.getenv("AKSONOCR_THREADS"),
                  off_ms=mean("off_ms"), on_ms=mean("on_ms"),
                  total_change_pct=100*(mean("on_ms") / mean("off_ms") - 1),
                  median_change_ms=statistics.median(r["on_ms"]-r["off_ms"] for r in rows),
                  region_ms=mean("region_ms"), region_share_pct=100*mean("region_ms") / mean("on_ms"),
                  region_median_ms=statistics.median(r["region_ms"] for r in rows),
                  json_extra_bytes=mean("on_bytes")-mean("off_bytes"))
    print(result)
    Path("eval/region_time_results.json").write_text(json.dumps(dict(summary=result, rows=rows), indent=2)+"\n")


if __name__ == "__main__":
    benchmark()
