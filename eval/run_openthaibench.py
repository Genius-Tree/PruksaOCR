"""Evaluate AksonOCR-Lite (+ AksonNum-H64 v4) on official `iapp/OpenThaiOCR-Bench-v1` (415 Thai pages, 5 sets)
and compare apples-to-apples against all 36 published Thai AI Leaderboard engines using the official
`ocrbench_score.py` scorer + bonus Strict Numeric Accuracy comparison.

Strictly read-only external benchmark (dataset lives in `.cache/openthaibench_v1/`, never trained on or committed).
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

from aksonocr_lite.mdtext import join_blocks
from aksonocr_lite.pipeline import Converter, block_markdown, row_major, sort_block_lines


def _revert_rescued_line(line) -> str:
    """Recover exact pre-rescue primary H48 text if AksonNum-H64 rescued this line."""
    a = line.audit
    if a is not None:
        for sp in a.spans:
            if sp.kind == "numeric_rescued" and sp.candidates and len(sp.candidates) >= 2:
                return str(sp.candidates[1][0])
    return line.text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run AksonOCR-Lite on OpenThaiOCR-Bench-v1 (415 pages)")
    ap.add_argument("--bench-dir", default=".cache/openthaibench_v1")
    ap.add_argument("--out-dir", default=".cache/openthaibench_v1/akson_preds")
    ap.add_argument("--limit", type=int, default=0, help="optional max pages for quick smoke test")
    ap.add_argument("--verifier", default="akson_num_h64", help="none = the published weights alone, as in a fresh installation")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--layout-model", choices=["v3", "v4"], default="v4")
    ap.add_argument("--reading-order", choices=["rows", "layout", "xycut"], default="layout")
    ap.add_argument("--tag", default="akson_v4")
    a = ap.parse_args(argv)
    import pyarrow.parquet as pq  # only a real run needs it

    bench = Path(a.bench_dir)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in sorted((bench / "data").glob("*.parquet")):
        tbl = pq.read_table(f, columns=["id", "set", "subset", "image"])
        rows.extend(tbl.to_pylist())
    if a.limit > 0:
        rows = rows[:a.limit]
    print(f"Loaded {len(rows)} pages from {bench}", flush=True)

    conv = Converter(
        device=a.device,
        layout_model=a.layout_model,
        reading_order=a.reading_order,
        verifier=None if a.verifier == "none" else a.verifier,
        numeric_rescue=a.verifier != "none",
        audit=a.verifier != "none",  # an audited line can be read again, so the plain run goes without
    )

    p_resc_md = out_dir / f"{a.tag}_rescue_md.jsonl"
    p_rows_md = out_dir / f"{a.tag}_rows_md.jsonl"
    p_resc_ln = out_dir / f"{a.tag}_rescue_lines.jsonl"
    p_strict_ln = out_dir / f"{a.tag}_strict_lines.jsonl"
    p_meta = out_dir / f"{a.tag}_telemetry.json"

    resc_md_rows: list[str] = []
    rows_md_rows: list[str] = []
    resc_ln_rows: list[str] = []
    strict_ln_rows: list[str] = []
    per_set_stats: dict[str, dict] = {}
    t_start = time.perf_counter()

    def _render_rows_md(pg) -> str:
        blks = [dict(label=b.label, score=b.score, bbox=list(b.bbox), order=b.order, html=b.html, _lines=list(b.line_ids)) for b in pg.blocks]
        lns = [dict(text=l.text, bbox=list(l.bbox)) for l in pg.lines]
        parts = []
        for b in row_major(blks, conv.cfg.row_overlap):
            idx = sort_block_lines(b["_lines"], lns, split_columns=(b["label"] != "table"))
            txt = "\n".join(lns[i]["text"] for i in idx if lns[i]["text"])
            part = block_markdown(b, txt, len(idx), conv.cfg.keep_short_captions)
            if part:
                parts.append(part)
        return join_blocks(parts)

    for idx, r in enumerate(rows, 1):
        pid = r["id"]
        pset = r["set"]
        raw = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        if bgr is None or bgr.size == 0:
            md = md_rows = ln_resc = ln_strict = ""
            dt = 0.0
            n_lines = n_flag = n_resc = n_dis = 0
        else:
            pg = conv.page(bgr, index=idx - 1)
            dt = time.perf_counter() - t0
            md = pg.markdown or ""
            md_rows = _render_rows_md(pg)
            ln_resc = "\n".join(l.text for l in pg.lines)
            ln_strict = "\n".join(_revert_rescued_line(l) for l in pg.lines)
            s = pg.audit_summary or {}
            n_lines = int(s.get("total_lines", len(pg.lines)))
            n_flag = int(s.get("flagged_lines", 0))
            ibk = s.get("issues_by_kind") or {}
            n_resc = int(ibk.get("numeric_rescued", 0))
            n_dis = int(ibk.get("dual_disagree", 0))

        resc_md_rows.append(json.dumps({"id": pid, "output": md}, ensure_ascii=False))
        rows_md_rows.append(json.dumps({"id": pid, "output": md_rows}, ensure_ascii=False))
        resc_ln_rows.append(json.dumps({"id": pid, "output": ln_resc}, ensure_ascii=False))
        strict_ln_rows.append(json.dumps({"id": pid, "output": ln_strict}, ensure_ascii=False))

        st = per_set_stats.setdefault(pset, {"pages": 0, "sec": 0.0, "lines": 0, "flagged": 0, "rescued": 0, "disagree": 0})
        st["pages"] += 1
        st["sec"] += dt
        st["lines"] += n_lines
        st["flagged"] += n_flag
        st["rescued"] += n_resc
        st["disagree"] += n_dis

        if idx % 25 == 0 or idx == len(rows):
            el = time.perf_counter() - t_start
            eta = (el / idx) * (len(rows) - idx)
            print(
                f"[{idx:3d}/{len(rows)}] set={pset:13s} | last={dt:.2f}s | avg={el/idx:.2f}s/pg | "
                f"elapsed={el/60:.1f}m | ETA={eta/60:.1f}m",
                flush=True,
            )
            p_resc_md.write_text("\n".join(resc_md_rows) + "\n", encoding="utf-8")
            p_rows_md.write_text("\n".join(rows_md_rows) + "\n", encoding="utf-8")
            p_resc_ln.write_text("\n".join(resc_ln_rows) + "\n", encoding="utf-8")
            p_strict_ln.write_text("\n".join(strict_ln_rows) + "\n", encoding="utf-8")

    total_s = time.perf_counter() - t_start
    tele = {
        "n_pages": len(rows),
        "total_sec": round(total_s, 2),
        "sec_per_page": round(total_s / max(len(rows), 1), 3),
        "per_set": {
            k: {**v, "sec": round(v["sec"], 2), "sec_per_page": round(v["sec"] / max(v["pages"], 1), 3)}
            for k, v in per_set_stats.items()
        },
    }
    p_meta.write_text(json.dumps(tele, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done! {len(rows)} pages in {total_s/60:.1f}m ({tele['sec_per_page']:.2f}s/page) -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
