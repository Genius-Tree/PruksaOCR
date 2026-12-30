"""Score a full-page stream of the original OCR strings separately from native Markdown."""
from collections import defaultdict
import json
from random import Random
from statistics import mean

from eval.bench_cell_groups import (INPUTS, MODES, REPORT, ROOT, base, grid, grid_locations,
                                    sha, validate)
from eval.prepare_cell_groups import reference


def plain(s):
    return "".join(s.split())


def full_reference(row, ref, pdf):
    """Substitute the table reference only at the original table positions, ignoring spaces."""
    path = ROOT / (row["document"] + ".pdf")
    cuts = []
    for j, cut in enumerate(row["cuts"]):
        manual = {"0": row["manual"][str(j)]} if str(j) in row["manual"] else {}
        part = reference(dict(row, cuts=[cut], manual=manual), path, pdf)["full"]
        cuts.append((cut[0], plain(part)))
    assert "".join(text for _, text in cuts) == plain(ref["full"])
    table = plain(row["cell_table"])
    parts = []
    for kind, text in cuts:
        if kind == "table":
            value, table = table[:len(text)], table[len(text):]
            if sorted(text) != sorted(value):
                raise ValueError("Reference crossing table boundary")
            parts.append(value)
        else:
            parts.append(text)
    assert not table
    return "".join(parts)


def intervals(rows, key):
    docs = defaultdict(list)
    for row in rows:
        docs[row["document"]].append(row[key]["grouped"] - row[key]["latest"])
    rng = Random(2901)
    gains = sorted(mean(g for v in rng.choices(list(docs.values()), k=len(docs)) for g in v)
                   for _ in range(5000))
    return dict(delta_pp=mean(g for v in docs.values() for g in v), ci95_pp=[gains[125], gains[4875]],
                by_document_pp={k: mean(v) for k, v in docs.items()})


def main():
    import ocrbench_score as sc
    import pypdfium2 as pdf

    rows, refs = validate()
    pages = grid.load(rows, "baseline", ROOT, plan=INPUTS)
    scores = base.read(REPORT/"cell_groups_pages.jsonl")
    detail = []
    for r, s in zip(rows, scores, strict=True):
        k = r["key"]
        page = pages[k]
        if k != s["key"] or sha(page["markdown"].encode()) != s["cells"]["baseline"]["markdown_sha256"]:
            raise ValueError("Scores from another run")
        for loc in grid_locations(r, page):
            def groups(mode):
                cells = defaultdict(list)
                for i in s["orders"][mode]:
                    if i in loc:
                        cells[loc[i]].append(i)
                return cells
            if groups("latest") != groups("grouped"):
                raise ValueError("Within-cell order changed")
        with pdf.PdfDocument(ROOT / (r["document"] + ".pdf")) as doc:
            target = plain(sc.norm(full_reference(r, refs[k], doc)))
        lines = [plain(sc.norm(l["text"])) for l in page["lines"]]
        stream = {}
        for mode, ids in s["orders"].items():
            if sorted(ids) != list(range(len(lines))):
                raise ValueError("Invalid ID permutation")
            stream[mode] = base.metric(target, "".join(lines[i] for i in ids))["accuracy_pct"]
        detail.append(dict(key=k, document=r["document"], stream=stream,
                           **{ref: {m: s[ref][m]["roles"]["table"]["routed"]["accuracy_pct"]
                                    for m in MODES} for ref in ("cells", "pdf")}))
    result = dict(summary={key: dict(mean_pct={m: mean(p[key][m] for p in detail) for m in MODES},
                                    **intervals(detail, key)) for key in ("stream", "cells", "pdf")},
                  pages=detail)
    (REPORT/"cell_groups_readout.json").write_text(json.dumps(result, indent=2)+"\n")
    for key, r in result["summary"].items():
        print(key, r["mean_pct"], r["ci95_pp"])


if __name__ == "__main__":
    main()
