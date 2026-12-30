"""Post-score sensitivity checks only. Never replace the frozen primary measurements."""
from __future__ import annotations

from collections import Counter
import json

from eval.bench_chart_confirmation import (MODES, REPORT, base, details, grid_locations,
                                            load, prior, read, total_details, validate, CELLS)


def audit():
    rows, _ = validate()
    scores = read(REPORT / "chart_confirmation_pages.jsonl")
    versions = {m: load(rows, m) for m in ("latest", "refined")}
    gold = json.loads(CELLS.read_text())
    result = dict(axis_candidates=[], proposals=Counter(), leave_one_out={})
    for row, s in zip(rows, scores, strict=True):
        k = row["key"]
        if s["key"] != k:
            raise ValueError("Keys out of sequence")
        p = versions["refined"][k]
        old = versions["latest"][k]
        labels = base.partition(p["regions"], len(p["lines"]))
        was = base.partition(old["regions"], len(old["lines"]))
        cells = list(grid_locations(row, p))
        ids = {i for g in cells for i in g}
        for g, pos in enumerate(cells):
            for i, rc in pos.items():
                if rc == (0, -1):
                    result["axis_candidates"].append(dict(page=k, grid=g, line=i, before=was[i], after=labels[i]))
        for table in s["view"]["tables"]:
            cols = {c["column"] for c in table["cells"] if not c["row"]}
            for cell in table["cells"]:
                if not cell["row"] or cell["column"] not in cols:
                    continue
                group = cell["line_ids"]
                if any(ch.isdigit() for i in group for ch in p["lines"][i]["text"]):
                    where = "embedded" if set(group) <= ids else "outside"
                    result["proposals"][where] += 1
        if details(row, old, p, gold.get(k, []), s["view"]) != s["detail"]:
            raise ValueError("Recomputed geometry mismatch")
    for doc in sorted({r["document"] for r in rows}):
        subset = [s for s in scores if s["document"] != doc]
        item = dict(detail=total_details(subset))
        for mode in MODES:
            metrics = prior.summarize(subset, mode)
            item[mode] = dict(label_pct=metrics["label_accuracy_pct"],
                              routed_pct=metrics["routed"]["mean_accuracy_pct"],
                              table_pct=metrics["roles"]["table"]["routed"]["mean_accuracy_pct"])
        result["leave_one_out"][doc] = item
    if sum(result["proposals"].values()) != total_details(scores)["proposed"]:
        raise ValueError("Unaccounted links")
    print(result["axis_candidates"], result["proposals"])
    (REPORT/"chart_confirmation_sensitivity.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    audit()
