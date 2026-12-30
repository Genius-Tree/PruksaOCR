"""Frozen, image-only runs of PruksaOCR and the chart/table split."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from multiprocessing import get_context
from pathlib import Path

from eval import bench_modern_regions as base
from eval.bench_modern_thai import ORIGINAL, REPORT, OPTIONS, BASE, fingerprint, read, sha
from eval.prepare_chart_tables import PLAN, ROOT, digest

MODES = ("baseline", "latest", "regions")
LATEST = ROOT/"latest"
FIRST = ROOT/"first"
AUDIT = REPORT/"chart_tables_screening.json"


def settings(mode):
    if mode == "baseline":
        return ORIGINAL, {}, fingerprint("baseline")
    if mode in ("latest", "regions", "plain_regions"):
        directory = LATEST if mode == "latest" else FIRST
        files = {str(p.relative_to(directory)): sha(p.read_bytes())
                 for p in (directory/"aksonocr_lite").rglob("*") if p.is_file()
                 and "__pycache__" not in p.parts and not p.name.startswith(".")}
        files["verifier"] = sha((REPORT/"thai_visual_real.npz").read_bytes())
        files["options"] = OPTIONS
        value = sha(json.dumps(files, sort_keys=True).encode())
        frozen = json.loads((REPORT/"modern_regions_results.json").read_text())["fingerprints"]["regions"]
        expected = frozen if mode=="latest" else "ad4bdcc7858c9109db6db064160a8af960ae6d371109c3a21cc4788fc0dd2152"
        if value != expected:
            raise ValueError(f"Need matching reader snapshot in {directory}")
        options = dict(thai_regions=True) if mode=="latest" else dict(thai_chart_tables=True)
        return directory, options, value
    return Path("."), dict(thai_chart_tables=True), fingerprint("latest")


def snapshots():
    """Rebuild exact pre-change readers in a new cache directory, never touching the worktree."""
    import shutil
    import subprocess
    from tempfile import TemporaryDirectory

    for mode, target in (("latest", LATEST), ("regions", FIRST)):
        if target.exists():
            settings(mode)
            continue
        if fingerprint("latest") != "3886bfd2dc2b37f2c7dee17a00be893c8ed7bdc793f44da266e2352fcd3a7c8b":
            raise ValueError("Use the chart-table experiment checkout to rebuild frozen readers")
        previous = mode == "latest"
        patch = REPORT/("chart_tables_previous.patch" if previous else "chart_tables_first.patch")
        with TemporaryDirectory(dir=ROOT) as folder:
            work = Path(folder)
            ignore = ["__pycache__"] + (["thai_chart_tables.py"] if previous else [])
            shutil.copytree("aksonocr_lite", work/"aksonocr_lite", ignore=shutil.ignore_patterns(*ignore))
            subprocess.run(["patch", "-s", "-f", "-p1", "-i", str(patch.resolve())], cwd=work, check=True)
            work.rename(target)
        settings(mode)


def validate():
    rows = read(PLAN)
    audit = json.loads(AUDIT.read_text())
    if sha(PLAN.read_bytes()) != audit["plan_sha256"]:
        raise ValueError("Changed page plan")
    for row, check in zip(rows, audit["checks"], strict=True):
        if row["key"] != check["key"] or sha((ROOT/(row["key"]+".img")).read_bytes()) != row["sha"]:
            raise ValueError("Image mismatch")
    return rows


def jobs(rows, mode):
    _, _, version = settings(mode)
    dest = ROOT/"runs"/mode/version/sha(PLAN.read_bytes())
    dest.mkdir(exist_ok=True, parents=True)
    by_doc = defaultdict(list)
    for row in rows:
        by_doc[row["document"]].append(ROOT/(row["key"]+".img"))
    return [(paths, dest/(paths[0].stem+".json")) for paths in by_doc.values()]


def load(rows, mode):
    outputs = {}
    for paths, dest in jobs(rows, mode):
        for f, p in zip(paths, json.loads(dest.read_text()), strict=True):
            if f.stem != p["key"] or f.stem in outputs:
                raise ValueError("Wrong document order")
            outputs[f.stem] = p["page"]
    return outputs


def run(rows, mode, workers):
    tasks = [job for job in jobs(rows, mode) if not job[1].exists()]
    if not tasks:
        return
    root, opts, _ = settings(mode)
    policy = {"refined": "regions", "plain_refined": "plain_regions"}.get(mode, mode)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=base.init,
                             initargs=(policy, root, opts)) as pool:
        total = 0
        for n in pool.map(base.run_document, tasks):
            total += n
            print(mode, total, flush=True)


GRAPHICS = REPORT/"chart_tables_graphics.json"


def references(rows):
    refs = json.loads((ROOT/"references.json").read_text())
    audit = json.loads(AUDIT.read_text())
    extra = json.loads(GRAPHICS.read_text())
    for r, a in zip(rows, audit["checks"], strict=True):
        k = r["key"]
        if digest(refs[k]) != a["reference_sha256"]:
            raise ValueError("Changed reference " + k)
        if k in extra:
            ref = refs[k]["parts"]
            ref["chart"] = (ref["chart"]+" "+extra[k] if k == "fpo10" else extra[k]+" "+ref["chart"])
    return refs


def compare(row, before, after):
    """Check every public field except timings (removed at inference) and region metadata."""
    base.verify({k: v for k, v in before.items() if k != "regions"}, after)
    actual = base.ground_truth(row, before)
    old = base.partition(before["regions"], len(actual))
    new = base.partition(after["regions"], len(actual))
    changes = [i for i in range(len(old)) if old[i] != new[i]]
    if any((old[i], new[i]) != ("chart", "table") for i in changes):
        raise ValueError("Unexpected change to a non-chart region")
    parents = [r["line_ids"] for r in before["regions"] if r["kind"] == "chart"]
    merged = [ids for ids in parents if {"table", "chart"} <= {actual[i] for i in ids}]
    return dict(changes=changes, changed_truth=dict(Counter(actual[i] for i in changes)),
                chart_regions=len(parents), mixed_regions=len(merged),
                mixed_table_lines=sum(actual[i]=="table" for ids in merged for i in ids),
                mixed_recovered=sum(actual[i]=="table" and new[i]=="table" for ids in merged for i in ids))


def combined_frame(row, p, splitter):
    """Separate diagnostic only. Force one frame using manual zones, not used in primary scores."""
    from types import SimpleNamespace
    import cv2

    targets = base.ground_truth(row, p)
    ids = [i for i, kind in enumerate(targets) if kind in ("chart", "table")]
    x, y, r, b = zip(*(row["zones"]["table"]+row["zones"]["chart"]))
    box = [min(x)*p["width"]/1000, min(y)*p["height"]/1000,
           max(r)*p["width"]/1000, max(b)*p["height"]/1000]
    gray = cv2.cvtColor(cv2.imread(str(ROOT/(row["key"]+".img"))), cv2.COLOR_BGR2GRAY)
    fake = dict(kind="chart", bbox=box, line_ids=ids)
    page = SimpleNamespace(lines=[SimpleNamespace(**l) for l in p["lines"]])
    result = splitter.split(page, [fake], [dict(fake, rules=splitter.rulings(gray, box))])
    if sorted(i for region in result for i in region["line_ids"]) != ids:
        raise ValueError("Frame lost lines")
    moved = [i for region in result if region["kind"]=="table" for i in region["line_ids"]]
    return dict(table=targets.count("table"), chart=targets.count("chart"),
                correct=sum(targets[i]=="table" for i in moved), false=len([i for i in moved if targets[i]!="table"]))


def summarize(scores, m):
    results = base.aggregate(scores, m)
    for unused in ("coverage", "unknown_pages", "reviewed_pages"):
        results.pop(unused)
    return results


def score(rows):
    import ocrbench_score as sc

    refs = references(rows)
    pages = {m: load(rows, m) for m in (*MODES, "plain_regions")}
    scores = []
    for row in rows:
        k = row["key"]
        # Switching on only the new metadata must also preserve the historical baseline.
        base.verify(pages["baseline"][k], pages["plain_regions"][k])
        delta = compare(row, pages["latest"][k], pages["regions"][k])
        record = dict(key=k, id=row["id"], category=row["group"], document=row["document"],
                      omission=None, delta=delta)
        for m in MODES:
            record[m] = base.evaluate(row, pages[m][k], refs[k]["full"], refs[k]["parts"])
        scores.append(record)
    results = {m: summarize(scores, m) for m in MODES}
    groups = {}
    for cat in sorted({s["category"] for s in scores}):
        group = [s for s in scores if s["category"]==cat]
        groups[cat] = {}
        for m in MODES:
            v = summarize(group, m)
            groups[cat][m] = {k:v[k] for k in ("full", "routed", "fixed", "label_accuracy_pct")}
    delta = {key:sum(v["delta"][key] for v in scores)
             for key in ("chart_regions","mixed_regions","mixed_table_lines","mixed_recovered")}
    delta.update(pages_changed=sum(bool(v["delta"]["changes"]) for v in scores),
                 pages_merged=sum(bool(v["delta"]["mixed_regions"]) for v in scores),
                 moved_truth=dict(sum((Counter(s["delta"]["changed_truth"]) for s in scores), Counter())))
    # Each document is drawn once across all categories. A report may contain both controls and mixed pages.
    paired = base.paired_regions([dict(s, category="all") for s in scores])
    comparisons = {}
    for m in MODES[:2]:
        d = [s["regions"]["full"]["accuracy_pct"]-s[m]["full"]["accuracy_pct"] for s in scores]
        comparisons[m] = dict(better=sum(v>0 for v in d), worse=sum(v<0 for v in d), tied=d.count(0),
                              raw_markdown_changed=sum(s[m]["markdown_sha256"]!=s["regions"]["markdown_sha256"]
                                                       for s in scores))
    stages = {}
    for name, group in [("initial", scores[:40]), ("additional", scores[40:]),
                        ("without_fpo", [s for s in scores if s["document"] != "fpo"])]:
        stages[name] = {}
        for mode in MODES:
            sub = summarize(group, mode)
            stages[name][mode] = {k:sub[k] for k in ("full", "routed", "fixed", "label_accuracy_pct")}
    report = dict(stages=stages, pages=len(scores), documents=len({s["document"] for s in scores}), baseline=BASE,
                  plan_sha256=sha(PLAN.read_bytes()), graphics_sha256=sha(GRAPHICS.read_bytes()),
                  scorer_sha256=sha(Path(sc.__file__).read_bytes()), options=OPTIONS,
                  versions={m:dict(reader=settings(m)[2], overrides=settings(m)[1]) for m in MODES},
                  invariant_pages=dict(baseline=len(scores), latest=len(scores)),
                  overall=results, groups=groups, transition=delta, full_vs=comparisons, paired=paired)
    if len(scores) == 46 and sha(b"".join(PLAN.read_bytes().splitlines(keepends=True)[:40])) != (
            "6b944cac6d4a3a0ca7802ae43085fe426b3da58e4d536e14e4864dba4cd70b0f"):
        raise ValueError("First panel changed")
    (REPORT/"chart_tables_results.json").write_text(json.dumps(report, indent=2)+"\n")
    (REPORT/"chart_tables_pages.jsonl").write_text("".join(json.dumps(s,ensure_ascii=False)+"\n" for s in scores))
    with (REPORT/"chart_tables.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["mode","kind","lines","assigned","correct","precision_pct","recall_pct","f1_pct",
                      "samples","fixed_accuracy_pct","routed_accuracy_pct","routed_cer_pct","extra_chars"])
        for m,t in results.items():
            print(m,t["full"],t["label_accuracy_pct"],t["routed"]["mean_accuracy_pct"])
            for kind,v in t["roles"].items():
                lab, fix, rt = v["labels"], v["fixed"], v["routed"]
                out.writerow([m,kind,lab["actual"],lab["predicted"],lab["hits"],lab["precision_pct"],
                              lab["recall_pct"],lab["f1_pct"],fix["samples"],fix["mean_accuracy_pct"],
                              rt["mean_accuracy_pct"],rt["pooled_cer_pct"],rt["extras_without_reference"]])
    print(delta,paired)
    # The diagnostic uses manual locations. Its output deliberately lives outside the real benchmark.
    # Load the exact verified first revision, even when running the post-review checkout.
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("frozen_split", FIRST/"aksonocr_lite/thai_chart_tables.py")
    splitter = module_from_spec(spec)
    spec.loader.exec_module(splitter)
    stress = {r["key"]: combined_frame(r, pages["latest"][r["key"]], splitter)
              for r in rows if r["group"]=="mixed"}
    total = dict(sum((Counter(x) for x in stress.values()), Counter()))
    (REPORT/"chart_tables_forced.json").write_text(json.dumps(dict(totals=total, pages=stress), indent=2)+"\n")
    print("Forced frames only",total)


def review(rows):
    """Post-hoc replay after examining the missed low-row grids. Not held-out evidence."""
    refs = references(rows)
    scores = read(REPORT/"chart_tables_pages.jsonl")
    pages = {m: load(rows, m) for m in ("baseline", "latest", "refined", "plain_refined")}
    replay = []
    for row, s in zip(rows, scores, strict=True):
        k = row["key"]
        if s["key"] != k:
            raise ValueError("Stale scores")
        base.verify(pages["baseline"][k], pages["plain_refined"][k])
        delta = compare(row, pages["latest"][k], pages["refined"][k])
        result = base.evaluate(row, pages["refined"][k], refs[k]["full"], refs[k]["parts"])
        if result["full"] != s["latest"]["full"] or result["markdown_sha256"] != s["latest"]["markdown_sha256"]:
            raise ValueError("Text changed")
        replay.append(dict(key=k, id=row["id"], omission=None, delta=delta, refined=result))
    report = dict(description="Post-hoc replay only, overlaps all 46 pages", pages=len(rows),
                  reader=settings("refined")[2], plan_sha256=sha(PLAN.read_bytes()),
                  invariant_pages=dict(baseline=len(rows), latest=len(rows)), overall=summarize(replay,"refined"),
                  moved_truth=dict(sum((Counter(s["delta"]["changed_truth"]) for s in replay),Counter())),
                  mixed_table_lines=sum(s["delta"]["mixed_table_lines"] for s in replay),
                  mixed_recovered=sum(s["delta"]["mixed_recovered"] for s in replay))
    (REPORT/"chart_tables_replay.json").write_text(json.dumps(report, indent=2)+"\n")
    (REPORT/"chart_tables_replay_pages.jsonl").write_text("".join(json.dumps(s,ensure_ascii=False)+"\n" for s in replay))
    print("Post-review", report["moved_truth"], report["mixed_recovered"], report["mixed_table_lines"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=[*MODES, "plain_regions", "refined", "plain_refined", "replay", "run", "score", "review"])
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    rows = validate()
    snapshots()
    if args.mode == "score":
        score(rows)
    elif args.mode == "review":
        review(rows)
    elif args.mode in ("run", "replay"):
        for m in ((*MODES, "plain_regions") if args.mode == "run" else ("refined", "plain_refined")):
            run(rows, m, args.workers)
    else:
        run(rows, args.mode, args.workers)


if __name__ == "__main__":
    main()
