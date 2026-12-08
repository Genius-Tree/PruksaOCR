"""Visual side-by-side HTML & PNG audit preview generator for AksonOCR-Lite Phase 1.

Runs AksonOCR-Lite with `audit=True` (and optional `verifier="openthai22"`), draws color-coded
bounding boxes on each rendered page (RED=high, ORANGE=medium, BLUE=ink_loss), saves zoomed
crops of every flagged issue, and generates an interactive self-contained `index.html` review page.

Usage:
    python tools/audit_preview.py input.pdf --pages 1,2,40 --out /tmp/audit_preview --verifier openthai22
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import aksonocr_lite
from aksonocr_lite.inputs import load_pages
from aksonocr_lite.orient import rotate


SEV_BGR = {
    "high": (38, 38, 220),     # red
    "medium": (0, 140, 255),   # orange
    "low": (180, 140, 20),     # teal/blue
}


def _to_b64_png(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img_bgr)
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def _crop_with_pad(img: np.ndarray, bbox: list[float], pad_x: int = 24, pad_y: int = 12) -> np.ndarray:
    H, W = img.shape[:2]
    x0 = max(0, int(bbox[0]) - pad_x)
    y0 = max(0, int(bbox[1]) - pad_y)
    x1 = min(W, int(bbox[2]) + pad_x)
    y1 = min(H, int(bbox[3]) + pad_y)
    if x1 <= x0 or y1 <= y0:
        return np.full((32, 64, 3), 255, dtype=np.uint8)
    crop = img[y0:y1, x0:x1]
    # Upscale tiny crops so dots/commas are super legible to human reviewers
    if crop.shape[0] < 48:
        scale = min(3.0, 56.0 / max(crop.shape[0], 1))
        crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
    return crop


def _draw_overlay(img_bgr: np.ndarray, page) -> np.ndarray:
    vis = img_bgr.copy()
    # Draw subtle light-green boxes for clean auto-accepted numeric lines
    for l in page.lines:
        if l.audit and l.audit.has_numeric and not l.audit.needs_review:
            x0, y0, x1, y1 = [int(round(v)) for v in l.bbox]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (80, 180, 80), 1)

    # Draw bold numbered boxes for every audit issue
    for idx, sp in enumerate(page.audit_issues, 1):
        x0, y0, x1, y1 = [int(round(v)) for v in sp.bbox]
        color = (220, 110, 0) if sp.kind == "ink_loss" else SEV_BGR.get(sp.severity, (0, 140, 255))
        # Expand tiny single-character spans slightly so they are easy to spot on full A4
        if x1 - x0 < 10:
            x0, x1 = max(0, x0 - 4), min(vis.shape[1] - 1, x1 + 4)
        if y1 - y0 < 10:
            y0, y1 = max(0, y0 - 4), min(vis.shape[0] - 1, y1 + 4)
        thick = 3 if sp.severity == "high" else 2
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, thick)
        tag = f"#{idx}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 4, y0 - 3)
        cv2.rectangle(vis, (x0, ty - th - 4), (x0 + tw + 6, ty + 2), color, -1)
        cv2.putText(vis, tag, (x0 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def _parse_pages(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a) - 1, int(b)))
        else:
            out.append(int(part) - 1)
    return out


def render_html(records: list[dict], title: str) -> str:
    sections = []
    for rec in records:
        s = rec["summary"]
        issue_rows = []
        for idx, it in enumerate(rec["issues"], 1):
            sev_cls = f"sev-{it['severity']}"
            cands_html = ""
            if it["candidates"]:
                parts = [f"<code>{html.escape(str(c[0]))}</code> ({c[1]})" for c in it["candidates"]]
                cands_html = "<div class='cands'>ตัวเลือก: " + " · ".join(parts) + "</div>"
            fix_html = (
                f"<div class='sfix'>แนะนำแก้ (1-click): <code>{html.escape(it['suggested_fix'])}</code></div>"
                if it.get("suggested_fix") else ""
            )
            line_ctx = f"<div class='linectx'>บรรทัด: <code>{html.escape(it['line_text'])}</code></div>" if it["line_text"] else ""
            ver_ctx = f"<div class='verctx'>OpenThai2.2: <code>{html.escape(it['verifier_text'])}</code></div>" if it["verifier_text"] else ""
            crop_html = f"<img class='crop' src='data:image/png;base64,{it['crop_b64']}'/>" if it["crop_b64"] else ""
            issue_rows.append(
                f"<div class='issue {sev_cls}'>"
                f"  <div class='issue-head'><span class='badge {sev_cls}'>#{idx} {html.escape(it['severity'].upper())}</span> "
                f"  <strong>{html.escape(it['kind'])}</strong> <span class='bbox'>bbox={it['bbox']}</span></div>"
                f"  <div class='msg'>{html.escape(it['message'])}</div>"
                f"  {line_ctx}{ver_ctx}{fix_html}{cands_html}{crop_html}"
                f"</div>"
            )
        issues_html = "\n".join(issue_rows) if issue_rows else "<div class='ok'>ไม่พบจุดผิดปกติ (0 issues)</div>"
        sections.append(f"""
        <section class="page-card">
          <div class="page-head">
            <h2>{html.escape(rec['label'])}</h2>
            <div class="stats">
              <span>เวลา: <b>{rec['sec']:.2f}s</b></span>
              <span>บรรทัดทั้งหมด: <b>{s.get('total_lines', 0)}</b></span>
              <span>บรรทัดตัวเลข: <b>{s.get('numeric_lines', 0)}</b></span>
              <span>Flagged: <b>{s.get('flagged_lines', 0)}</b> ({s.get('review_rate_pct', 0)}%)</span>
              <span>Numeric Flagged: <b>{s.get('flagged_numeric_lines', 0)}/{s.get('numeric_lines', 0)}</b></span>
              <span>High Issues: <b class="hi">{s.get('high_severity_issues', 0)}</b></span>
              <span>Dual Disagree: <b>{s.get('dual_disagreements', 0)}/{s.get('dual_verified_lines', 0)}</b></span>
            </div>
          </div>
          <div class="grid">
            <div class="col-img">
              <div class="legend">
                <span class="leg hi-b">■ High (Math / Dual / Format / Dot-Comma)</span>
                <span class="leg md-b">■ Medium (Blank Drop / Low Conf)</span>
                <span class="leg ink-b">■ Ink-Loss</span>
                <span class="leg ok-b">□ Auto-Accepted Numeric</span>
              </div>
              <img class="overlay" src="{html.escape(rec['overlay_rel'])}"/>
            </div>
            <div class="col-side">
              <h3>รายการจุดที่ระบบสงสัย ({len(rec['issues'])})</h3>
              <div class="issue-list">{issues_html}</div>
              <details>
                <summary>ดู Markdown + ตาราง HTML ที่ถอดได้ ({len(rec['markdown'])} ตัวอักษร)</summary>
                <pre class="md">{html.escape(rec['markdown'])}</pre>
              </details>
            </div>
          </div>
        </section>
        """)

    return f"""<!doctype html>
<html lang="th"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Sarabun", sans-serif; margin: 0; padding: 20px; background: #f4f6f9; color: #1e293b; }}
  h1 {{ margin: 0 0 16px; font-size: 22px; }}
  .page-card {{ background: #fff; border-radius: 12px; padding: 18px; margin-bottom: 24px; box-shadow: 0 2px 10px rgba(0,0,0,.06); }}
  .page-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 12px; border-bottom: 1px solid #e2e8f0; padding-bottom: 10px; margin-bottom: 14px; }}
  .page-head h2 {{ margin: 0; font-size: 18px; }}
  .stats {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 13px; color: #475569; }}
  .stats b.hi {{ color: #dc2626; }}
  .grid {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 18px; align-items: start; }}
  @media (max-width: 1100px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .overlay {{ width: 100%; border: 1px solid #cbd5e1; border-radius: 6px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; margin-bottom: 8px; }}
  .hi-b {{ color: #dc2626; }} .md-b {{ color: #ea580c; }} .ink-b {{ color: #0284c7; }} .ok-b {{ color: #16a34a; }}
  .issue-list {{ max-height: 760px; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; }}
  .issue {{ border: 1px solid #e2e8f0; border-left: 4px solid #94a3b8; border-radius: 6px; padding: 10px; background: #f8fafc; font-size: 13px; }}
  .issue.sev-high {{ border-left-color: #dc2626; background: #fef2f2; }}
  .issue.sev-medium {{ border-left-color: #f97316; background: #fff7ed; }}
  .badge {{ display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 700; color: #fff; background: #64748b; }}
  .badge.sev-high {{ background: #dc2626; }} .badge.sev-medium {{ background: #ea580c; }}
  .bbox {{ font-size: 11px; color: #64748b; margin-left: 6px; }}
  .msg {{ margin: 4px 0; }}
  .linectx, .verctx, .cands {{ font-size: 12px; color: #334155; margin-top: 3px; }}
  .sfix {{ font-size: 12px; color: #15803d; font-weight: 600; margin-top: 3px; }}
  .sfix code {{ background: #dcfce7; color: #166534; }}
  code {{ background: #e2e8f0; padding: 1px 4px; border-radius: 3px; font-size: 12px; }}
  img.crop {{ margin-top: 6px; max-width: 100%; max-height: 90px; border: 1px solid #cbd5e1; background: #fff; border-radius: 4px; display: block; }}
  .ok {{ color: #16a34a; font-weight: 600; padding: 12px; background: #f0fdf4; border-radius: 6px; }}
  details {{ margin-top: 14px; }}
  pre.md {{ background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 12px; max-height: 400px; white-space: pre-wrap; }}
</style></head><body>
<h1>AksonOCR-Lite Phase 1 — Verifiable Audit Preview ({html.escape(title)})</h1>
{''.join(sections)}
</body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Generate visual HTML/PNG audit overlay for AksonOCR-Lite Phase 1")
    ap.add_argument("inputs", nargs="+", help="PDF or image path(s)")
    ap.add_argument("--pages", default=None, help="1-based page list/ranges, e.g. '1,2,40-41'")
    ap.add_argument("--max-pages", type=int, default=5)
    ap.add_argument("--out", required=True, help="Output directory for index.html, overlays, and JSON")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--dewarp", action="store_true")
    ap.add_argument("--mobile-preprocess", action="store_true")
    ap.add_argument("--table-model", choices=["tatr", "wired", "slanet_plus", "slanet_det", "slanext", "slanext_wireless"], default="wired")
    ap.add_argument("--no-table-cell-det", action="store_true")
    ap.add_argument("--cell-recovery", action="store_true", default=True)
    ap.add_argument("--no-cell-recovery", dest="cell_recovery", action="store_false")
    ap.add_argument("--layout-model", choices=["v3", "v4"], default="v4")
    ap.add_argument("--reading-order", choices=["layout", "rows", "xycut"], default="layout")
    ap.add_argument("--line-flip", choices=["on", "off", "auto"], default="auto")
    ap.add_argument("--audit-threshold", type=float, default=0.25)
    ap.add_argument("--verifier", choices=["none", "openthai22", "akson_num_h64", "triple"], default="openthai22")
    ap.add_argument("--verifier-dir", default=None)
    ap.add_argument("--numeric-rescue", action="store_true")
    a = ap.parse_args(argv)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    page_idx = _parse_pages(a.pages)

    conv = aksonocr_lite.load(
        device="cpu", dpi=a.dpi, dewarp=a.dewarp, mobile_preprocess=a.mobile_preprocess,
        table_model=a.table_model, table_cell_det=not a.no_table_cell_det, table_cell_recovery=a.cell_recovery,
        layout_model=a.layout_model, reading_order=a.reading_order,
        line_flip={"on": True, "off": False, "auto": "auto"}[a.line_flip],
        audit=True, audit_threshold=a.audit_threshold,
        verifier=None if a.verifier == "none" else a.verifier,
        verifier_dir=a.verifier_dir,
        numeric_rescue=a.numeric_rescue,
    )

    records = []
    json_pages = []
    for raw_src in a.inputs:
        if ":" in raw_src and not Path(raw_src).exists():
            src_part, pg_part = raw_src.rsplit(":", 1)
            src_p = Path(src_part)
            cur_pages = _parse_pages(pg_part)
        else:
            src_p = Path(raw_src)
            cur_pages = page_idx
        imgs = list(load_pages(str(src_p), dpi=a.dpi, max_pages=None if cur_pages else a.max_pages, pages=cur_pages))
        for k, raw_img in enumerate(imgs):
            pnum = (cur_pages[k] + 1) if cur_pages else (k + 1)
            t0 = time.perf_counter()
            pg = conv.page(raw_img, index=pnum - 1)
            dt = time.perf_counter() - t0
            # Match page coordinate space (apply same mobile/dewarp/rotation if needed for overlay)
            vis_base = raw_img
            if a.mobile_preprocess:
                from aksonocr_lite.mobile import flatten_illumination_lab, rectify_card_or_doc
                vis_base, _ = rectify_card_or_doc(vis_base)
                vis_base, _ = flatten_illumination_lab(vis_base)
            if pg.dewarped and conv.dewarper is not None:
                vis_base, _ = conv.dewarper(vis_base)
            if pg.rotation:
                vis_base = rotate(vis_base, pg.rotation)

            overlay = _draw_overlay(vis_base, pg)
            stem = f"{src_p.stem}_p{pnum:03d}"
            ov_name = f"{stem}_overlay.png"
            cv2.imwrite(str(out_dir / ov_name), overlay)

            issue_dicts = []
            for sp in pg.audit_issues:
                line_text = pg.lines[sp.line_id].text if (sp.line_id is not None and sp.line_id < len(pg.lines)) else ""
                ver_text = (
                    pg.lines[sp.line_id].audit.verifier_text
                    if (sp.line_id is not None and sp.line_id < len(pg.lines) and pg.lines[sp.line_id].audit)
                    else None
                )
                crop_bbox = pg.lines[sp.line_id].bbox if (sp.line_id is not None and sp.line_id < len(pg.lines)) else sp.bbox
                crop = _crop_with_pad(vis_base, crop_bbox)
                issue_dicts.append({
                    "kind": sp.kind,
                    "severity": sp.severity,
                    "bbox": sp.bbox,
                    "text": sp.text,
                    "message": sp.message,
                    "candidates": sp.candidates,
                    "suggested_fix": sp.suggested_fix,
                    "line_text": line_text,
                    "verifier_text": ver_text,
                    "crop_b64": _to_b64_png(crop),
                })

            records.append({
                "label": f"{src_p.name} — หน้า {pnum}",
                "sec": dt,
                "summary": pg.audit_summary,
                "issues": issue_dicts,
                "markdown": pg.markdown,
                "overlay_rel": ov_name,
            })
            json_pages.append({"source": src_p.name, "page_num": pnum, **pg.to_dict()})
            s = pg.audit_summary
            print(
                f"{src_p.name} p.{pnum}: {dt:.2f}s | lines={s['total_lines']} num={s['numeric_lines']} "
                f"flagged={s['flagged_lines']} ({s['review_rate_pct']}%) high={s['high_severity_issues']} "
                f"issues={s['issues_by_kind']}",
                file=sys.stderr,
            )

    (out_dir / "index.html").write_text(render_html(records, title=f"{len(records)} page(s)"), encoding="utf-8")
    (out_dir / "audit_results.json").write_text(json.dumps(json_pages, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Preview written to: {out_dir / 'index.html'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
