"""Compare main and RC wheel runs, keeping both table transcript conventions."""
import csv
import json
from hashlib import sha256
from pathlib import Path
import tarfile
from zipfile import ZipFile

import ocrbench_score as sc

from eval import bench_cell_groups as cells, bench_modern_thai as modern
from eval.bench_modern_regions import evaluate, metric, summarize
from eval.bench_release import MODERN, ROOT, digest, inputs, read

REPORT = Path(__file__).parent
DEFAULTS = ("original", "main", "rc")


def wheel_files(mode):
    folder = Path("dist") if mode == "rc" else ROOT/"wheels"/mode
    wheel, = folder.glob("*.whl")
    with ZipFile(wheel) as archive:
        files = {k: sha256(archive.read(k)).hexdigest() for k in archive.namelist()
                 if k.startswith("aksonocr_lite/") and not k.endswith("/")}
    return wheel, files


def check_release(files):
    sdist, = Path("dist").glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        packed = {m.name.split("/", 1)[1]: sha256(archive.extractfile(m).read()).hexdigest()
                  for m in archive if m.isfile() and "/aksonocr_lite/" in m.name}
    if packed != files or any(digest(Path(k)) != v for k, v in files.items()):
        raise ValueError("Package in wheel, sdist and source checkout must agree")
    return dict(file=sdist.name, sha256=digest(sdist), matched_runtime_files=len(files))


def load(mode, files):
    if not files or json.loads((ROOT/"runs"/mode/"source.json").read_text()) != files:
        raise ValueError("Wheel contents disagree with benchmark cache")
    out = {}
    for panel, pages, path in inputs(mode):
        for (key, image, expected), row in zip(pages, json.loads(path.read_text()), strict=True):
            if (row["key"] != key or row["panel"] != panel or key in out or digest(image) != expected):
                raise ValueError("Inconsistent input " + key)
            out[key] = row["page"]
    return out


def table_scores(rows, refs, pages):
    # page_score also verifies that enabling regions leaves original line IDs,
    # names, marks, blocks and Markdown intact, and checks header slots.
    samples = []
    for row in rows:
        k = row["key"]
        ref = refs[k]
        raw = pages["regions"][k]
        sample = cells.page_score(row, ref, pages["rc"][k], raw)
        for name in ("pdf", "cells"):
            parts = dict(ref["parts"])
            if name == "cells":
                parts["table"] = row["cell_table"]
            sample[name]["original"] = evaluate(row, pages["original"][k], ref["full"], parts)
            sample[name]["chart_tables"] = evaluate(row, raw, ref["full"], parts)
        samples.append(sample)
    result = dict(audit=cells.summary(samples))
    for name in ("cells", "pdf"):
        scores = [dict(document=s["document"], category=s["category"], omission=None, **s[name])
                  for s in samples]
        result[name] = {m: cells.prior.summarize(scores, m) for m in ("original", *cells.MODES, "chart_tables")}
    return result, {s["key"]: s for s in samples}


def main():
    items = read(MODERN/"inputs.jsonl")
    modern.check_inputs(items)
    tables, refs = cells.validate()
    wheels = {m: wheel_files(m) for m in DEFAULTS}
    pages = {m: load(m, files) for m, (_, files) in wheels.items()}
    pages["regions"] = load("regions", wheels["rc"][1])
    rows = []
    metrics = {}
    for r in items + tables:
        panel = "modern_v1" if "cell_table" not in r else "table"
        if panel == "modern_v1":
            key, category, ref = r["id"], r["category"], r["reference"]
        else:
            key, category = r["key"], r["group"]
            ref = refs[key]["full"]
        a, b = pages["main"][key], pages["rc"][key]
        changes = sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k])
        if changes:
            raise ValueError(f"Default output changed on {key} in {changes}")
        metrics[key] = {m: metric(sc.norm(ref), sc.norm(pages[m][key]["markdown"])) for m in DEFAULTS}
        rows.append(dict(panel=panel, page=key, category=category, image_sha256=r["sha"],
                         lines=len(a["lines"]), main_rc_identical=a == b,
                         markdown_sha256=sha256(a["markdown"].encode()).hexdigest(),
                         **{m+"_pct": metrics[key][m]["accuracy_pct"] for m in DEFAULTS}))
    if len({r["image_sha256"] for r in rows}) != len(rows) or len(metrics) != len(rows):
        raise ValueError("Duplicate image or page ID across sets")

    def summary(subset):
        scores = {m: summarize(metrics[k][m] for k in subset) for m in DEFAULTS}
        delta = {k: metrics[k]["rc"]["accuracy_pct"] - metrics[k]["original"]["accuracy_pct"]
                 for k in subset}
        scores["rc_vs_original"] = dict(
            mean_delta_pp=scores["rc"]["mean_accuracy_pct"] - scores["original"]["mean_accuracy_pct"],
            better=sum(d > 0 for d in delta.values()), worse=sum(d < 0 for d in delta.values()),
            tied=sum(d == 0 for d in delta.values()))
        return scores

    details, table_data = table_scores(tables, refs, pages)
    for row in rows:
        if row["panel"] == "table":
            sample = table_data[row["page"]]
            for name in ("cells", "pdf"):
                for mode, score in sample[name].items():
                    row[f"table_{name}_{mode}_pct"] = score["roles"]["table"]["routed"]["accuracy_pct"]
    report = dict(
        wheels={m: dict(file=w.name, sha256=digest(w)) for m, (w, _) in wheels.items()},
        sdist=check_release(wheels["rc"][1]),
        scorer_sha256=digest(Path(sc.__file__)), identical_pages=len(rows),
        identical_lines=sum(r["lines"] for r in rows),
        modern_v1=summary([r["id"] for r in items]),
        modern_excluding_old_books=summary([r["id"] for r in items if r["category"] != "old_books"]),
        by_category={g: summary([r["id"] for r in items if r["category"] == g]) for g in modern.SIZES},
        table=summary([r["key"] for r in tables]), regions=details)
    (REPORT/"release_rc1_results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    with (REPORT/"release_rc1.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(report["identical_pages"], "identical default pages,", report["identical_lines"], "lines")
    print(details["audit"])


if __name__ == "__main__":
    main()
