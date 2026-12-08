"""PruksaOCR — Full Python CPU ONNX Interactive Demo for Hugging Face Spaces.

Runs the exact production Python engine (`aksonocr_lite.Converter`):
  - PP-DocLayoutV4 (D2RO dual-relation reading order) & snowball-proof Rows / XY-Cut
  - Hybrid Wired + TATR table extraction with cell recovery
  - 5-Layer Zero-Halu Audit (CTC margins, Thai ID Mod-11, BE/CE dates, 2D table math,
    specular glare occlusion, BOT Slip Mini-QR & PromptPay EMVCo CRC-16 via zxing-cpp)
  - Optional mobile card/slip 4-pt rectification + chroma-safe CIE L*a*b* shadow flattening
  - Optional Layer 5 Dual-Engine Verifier (iapp/OpenThai2.2-OCR-Text, Apache-2.0)
"""
from __future__ import annotations

import html
import inspect
import json
import os
import re
import sys
import threading
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from PIL import Image

# Allow running directly inside the PruksaOCR repo or container /app without reinstalling
for _cand in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    if (_cand / "aksonocr_lite").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from aksonocr_lite import Config, Converter
from aksonocr_lite.audit import OpenThai22Verifier
from aksonocr_lite.inputs import load_pages
from aksonocr_lite.lm import CharLM, Rescorer, default_latin_document_words, load_words
from aksonocr_lite.models import session as ort_session
from aksonocr_lite.orient import rotate
from aksonocr_lite.pipeline import _sort_lines_rows_only
from aksonocr_lite.router import DocumentClassification, PreRouteResult, classify_document_post, route_document_pre
from aksonocr_lite.slip_audit import audit_slip_and_qr
from aksonocr_lite.vlm import VLMConfig, VLMConverter

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
THERMAL_REC_PATH = os.getenv("PRUKSAOCR_THERMAL_REC", "/cache/rec_thermal.onnx")
VLM_URL = os.getenv("PRUKSAOCR_VLM_URL", "").strip()
VLM_MODEL = os.getenv("PRUKSAOCR_VLM_MODEL", "typhoon-ocr2-2b").strip()
VLM_API_KEY = os.getenv("PRUKSAOCR_VLM_API_KEY", "local").strip()
VLM_MODEL_LABEL = VLM_MODEL.split("/")[-1].split(":")[0] if VLM_MODEL else "typhoon-ocr2-2b"
REC_MODEL_THERMAL = "🔥 Thermal-Tuned rec.onnx (ข้อ 1: ปรับจูนฟอนต์สลิป/POS 4.5MB)"
REC_MODEL_STOCK = "📦 Stock rec.onnx (AksonOCR-Lite เดิม 4.5MB)"
REC_MODEL_VLM = f"🚀 PruksaOCR-VLM ({VLM_MODEL_LABEL} Apache-2.0 + Zero-Halu Audit)"

PRESET_AUTO = "✨ อัตโนมัติ — ตรวจจับประเภทเอกสารและ Layout เอง (Auto-Detect)"
PRESET_GENERAL = "เอกสารทั่วไป / หลายคอลัมน์ (PP-DocLayoutV4 D²RO)"
PRESET_TABLE = "งบประมาณ / ตารางบัญชี (Rows + Wired Table + 2D Math)"
PRESET_SLIP = "สลิปโอนเงิน / ใบเสร็จ (Rows + BOT Mini-QR CRC16)"
PRESET_MOBILE = "ภาพถ่ายมือถือ / บัตร (Mobile Rectify + Glare + Mod-11)"

PRESETS = {
    PRESET_AUTO: dict(
        auto=True, reading_order="auto", tables=True, mobile_preprocess=False, cell_recovery=False,
    ),
    PRESET_GENERAL: dict(
        auto=False, reading_order="layout", tables=True, mobile_preprocess=False, cell_recovery=False,
    ),
    PRESET_TABLE: dict(
        auto=False, reading_order="rows", tables=True, mobile_preprocess=False, cell_recovery=True,
    ),
    PRESET_SLIP: dict(
        auto=False, reading_order="rows", tables=False, mobile_preprocess=False, cell_recovery=False,
    ),
    PRESET_MOBILE: dict(
        auto=False, reading_order="rows", tables=False, mobile_preprocess=True, cell_recovery=False,
    ),
}

_PRESET_KEY_TO_LABEL = {
    "slip_receipt": PRESET_SLIP,
    "mobile_card": PRESET_MOBILE,
    "table": PRESET_TABLE,
    "auto_layout": PRESET_GENERAL,
}

_LOCK = threading.Lock()
_CONVERTER: Converter | None = None
_BASE_TATR = None
_BASE_PAGE_ORI = None
_STOCK_REC_SESS = None
_THERMAL_REC_SESS = None
_VLM_CONVERTER: VLMConverter | None = None
_DUAL_VERIFIER: OpenThai22Verifier | None = None
_THAI_RESCORER: Rescorer | None = None


def _has_thermal_rec() -> bool:
    return bool(THERMAL_REC_PATH) and Path(THERMAL_REC_PATH).is_file()


def _has_vlm() -> bool:
    return bool(VLM_URL)


def get_vlm_converter() -> VLMConverter:
    global _VLM_CONVERTER
    if _VLM_CONVERTER is None:
        _VLM_CONVERTER = VLMConverter(
            VLMConfig(base_url=VLM_URL, model=VLM_MODEL, api_key=VLM_API_KEY),
            page_ori=_BASE_PAGE_ORI,
        )
    return _VLM_CONVERTER


def get_thermal_rec_session():
    global _THERMAL_REC_SESS
    if _THERMAL_REC_SESS is None and _has_thermal_rec():
        _THERMAL_REC_SESS = ort_session(THERMAL_REC_PATH, "cpu")
    return _THERMAL_REC_SESS


def get_thai_rescorer(chars: list[str]) -> Rescorer | None:
    """Build lightweight Apache-2.0 Thai + CTC-grounded document Latin rescorer (never touches digits/dots/commas)."""
    global _THAI_RESCORER
    if _THAI_RESCORER is None:
        try:
            words = load_words(None)
            lm = CharLM(n=5)
            for w in words:
                lm.train(w)
            _THAI_RESCORER = Rescorer(
                lm,
                words,
                chars,
                alpha=0.25,
                gate=0.98,
                margin=2.0,
                min_thai=4,
                latin_words=default_latin_document_words(),
            )
        except Exception:
            return None
    return _THAI_RESCORER


def get_converter() -> Converter:
    """Initialize a single shared CPU ONNX Converter (saves RAM on HF Free 16GB CPU Spaces)."""
    global _CONVERTER, _BASE_TATR, _BASE_PAGE_ORI
    if _CONVERTER is None:
        cfg = Config(
            device="cpu",
            small_device="cpu",
            layout_model="v4",
            reading_order="layout",
            tables=True,
            table_model="wired",
            table_cell_recovery=True,
            rotate=True,
            line_flip="auto",
            audit=True,
            audit_ink_loss=True,
            audit_table_math=True,
            audit_glare=True,
            audit_slip_qr=True,
            timings=True,
        )
        _CONVERTER = Converter(cfg)
        _BASE_TATR = _CONVERTER.tatr
        _BASE_PAGE_ORI = _CONVERTER.page_ori
        global _STOCK_REC_SESS
        _STOCK_REC_SESS = _CONVERTER.rec.sess
    return _CONVERTER


def get_dual_verifier() -> OpenThai22Verifier:
    global _DUAL_VERIFIER
    if _DUAL_VERIFIER is None:
        _DUAL_VERIFIER = OpenThai22Verifier()
    return _DUAL_VERIFIER


def _load_bgr_page(image_path: str | None, pdf_file: str | None, pdf_page_num: int) -> tuple[np.ndarray, str]:
    """Load BGR numpy image from either uploaded image or selected page of an uploaded PDF."""
    src = pdf_file or image_path
    if not src:
        raise gr.Error("กรุณาอัปโหลดรูปภาพหรือไฟล์ PDF หรือเลือกเอกสารตัวอย่างด้านล่างครับ")
    p = Path(src)
    if p.suffix.lower() == ".pdf":
        page_idx = max(0, int(pdf_page_num) - 1)
        pages = list(load_pages(str(p), dpi=150, pages=[page_idx]))
        if not pages:
            raise gr.Error(f"ไม่พบหน้า {pdf_page_num} ในไฟล์ PDF นี้")
        return pages[0], f"{p.name} (หน้า {pdf_page_num})"
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        pil = Image.open(str(p)).convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return img, p.name


def _draw_overlay(
    img_bgr: np.ndarray,
    page,
    decoded_qrs: list[dict],
    show_blocks: bool = False,
) -> np.ndarray:
    """Draw color-coded grounded polygons, optional layout blocks, and decoded Thai QR overlays."""
    vis = img_bgr.copy()
    h, w = vis.shape[:2]
    thick = max(2, min(5, int(round(max(w, h) / 480))))
    overlay = vis.copy()

    if show_blocks:
        for b in page.blocks:
            x0, y0, x1, y1 = [int(round(v)) for v in b.bbox]
            cv2.rectangle(overlay, (x0, y0), (x1, y1), (229, 70, 79), -1)
            cv2.rectangle(vis, (x0, y0), (x1, y1), (229, 70, 79), thick)
            tag = f"#{int(b.order) if b.order is not None else b.id + 1} {b.label}"
            cv2.putText(
                vis, tag, (x0 + 4, max(18, y0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (229, 70, 79), 2, cv2.LINE_AA,
            )

    for ln in page.lines:
        aud = ln.audit
        color = (129, 185, 16)  # BGR emerald (#10b981)
        if aud and aud.needs_review:
            is_high = aud.risk_score >= 0.65 or any(s.severity == "high" for s in aud.spans)
            color = (68, 68, 239) if is_high else (11, 158, 245)  # BGR red / amber
        pts = np.asarray(ln.poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(vis, [pts], True, color, thick, cv2.LINE_AA)

    # Blend subtle translucent fill over original image
    vis = cv2.addWeighted(overlay, 0.16, vis, 0.84, 0)

    # Draw crisp borders & QR badges on top
    for ln in page.lines:
        aud = ln.audit
        color = (129, 185, 16)
        if aud and aud.needs_review:
            is_high = aud.risk_score >= 0.65 or any(s.severity == "high" for s in aud.spans)
            color = (68, 68, 239) if is_high else (11, 158, 245)
        pts = np.asarray(ln.poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], True, color, thick, cv2.LINE_AA)

    for qr in decoded_qrs:
        x0, y0, x1, y1 = [int(round(v)) for v in qr["bbox"]]
        valid = bool(qr.get("parsed") and qr["parsed"].get("crc_valid"))
        qcol = (212, 182, 6) if valid else (68, 68, 239)  # cyan / red
        cv2.rectangle(vis, (x0, y0), (x1, y1), qcol, thick + 1)
        lbl = "BOT QR OK (CRC16)" if (valid and qr["parsed"].get("standard") == "bot_slip_verify") else (
            "PromptPay QR OK (CRC16)" if valid else "QR"
        )
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = max(th + 8, y0)
        cv2.rectangle(vis, (x0, ty - th - 8), (x0 + tw + 12, ty), qcol, -1)
        cv2.putText(vis, lbl, (x0 + 6, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


def _render_status_and_audit_html(
    page,
    decoded_qrs: list[dict],
    source_name: str,
    preset_name: str,
    doc_cls: DocumentClassification | None = None,
    is_vlm: bool = False,
) -> tuple[str, str]:
    """Build (banner_html, full_audit_html) cleanly escaped against XSS."""
    s = page.audit_summary or {}
    timings = page.timings or {}
    total_s = (
        float(timings["total"]) + float(timings.get("route", 0.0))
        if "total" in timings
        else sum(timings.values())
    )
    t_parts = [f"Total {total_s:.2f}s {'VLM' if is_vlm else 'CPU'}"]
    for key in ("route", "mobile", "rotate", "orient", "layout", "det", "ocr", "vlm", "tables", "verify", "audit"):
        if key in timings:
            t_parts.append(f"{key} {timings[key]*1000:.0f}ms")
    if page.rotation:
        t_parts.append(f"หมุน {page.rotation}°")
    if page.dewarped:
        t_parts.append("Mobile Rectified")

    timing_line = " • ".join(t_parts)
    n_lines = s.get("total_lines", len(page.lines))
    n_num = s.get("numeric_lines", 0)
    n_flag = s.get("flagged_lines", 0)
    rev_pct = s.get("review_rate_pct", 0.0)
    n_high = s.get("high_severity_issues", 0)
    n_issues = s.get("total_issues", len(page.audit_issues))
    n_qr = s.get("qr_codes_decoded", len(decoded_qrs))
    n_qr_ok = s.get("qr_codes_crc_verified", 0)
    n_fix = s.get("suggested_fixes", 0)

    if n_issues == 0 and n_flag == 0:
        b_cls = "pk-banner pk-ok"
        b_msg = (
            f"✓ Zero-Halu Audit ผ่านครบทั้ง {n_lines} บรรทัด"
            + (f" • Thai QR CRC-16 ยืนยันแล้ว ({n_qr_ok}/{n_qr})" if n_qr else "")
        )
    else:
        b_cls = "pk-banner pk-warn" if n_high == 0 else "pk-banner pk-high"
        b_msg = (
            f"⚠ Zero-Halu Audit พบ {n_flag}/{n_lines} บรรทัดที่ต้องตรวจทาน ({rev_pct:.1f}%) "
            f"• ความเสี่ยงสูง {n_high} จุด (ดูรายละเอียดที่แท็บ Zero-Halu Audit)"
        )

    doc_badge_html = ""
    if doc_cls is not None:
        sig_txt = " • ".join(doc_cls.signals) if doc_cls.signals else doc_cls.label_en
        mode_tag = f"โหมด: {doc_cls.resolved_preset}" if doc_cls.resolved_preset else preset_name
        doc_badge_html = (
            '<div class="pk-doc-bar">'
            f'<span class="pk-doc-pill">🧭 ตรวจพบ: {html.escape(doc_cls.label_th)}</span>'
            f'<span class="pk-doc-sig">{html.escape(sig_txt)}</span>'
            f'<span class="pk-doc-mode">{html.escape(mode_tag)}</span>'
            '</div>'
        )

    banner_html = f"""
    <div class="pk-meta-bar">
      <span><strong>{html.escape(source_name)}</strong> ({page.width}×{page.height}px)</span>
      <span class="pk-mono">{html.escape(timing_line)}</span>
    </div>
    {doc_badge_html}
    <div class="{b_cls}">{html.escape(b_msg)}</div>
    """

    # Full Audit tab HTML
    kpis = [
        ("บรรทัดทั้งหมด", str(n_lines), ""),
        ("บรรทัดตัวเลข", str(n_num), ""),
        ("ต้องตรวจทาน", f"{n_flag} ({rev_pct:.1f}%)", "ok" if n_flag == 0 else "warn"),
        ("ความเสี่ยงสูง", str(n_high), "ok" if n_high == 0 else "high"),
    ]
    if n_qr > 0:
        kpis.append(("Thai QR CRC16", f"{n_qr_ok}/{n_qr} ✓", "ok" if n_qr_ok == n_qr else "high"))
    if n_fix > 0:
        kpis.append(("คำแนะนำปลอดภัย", str(n_fix), "ok"))

    kpi_html = "".join(
        f'<div class="pk-kpi"><div class="pk-kpi-v {cls}">{html.escape(val)}</div>'
        f'<div class="pk-kpi-l">{html.escape(lbl)}</div></div>'
        for lbl, val, cls in kpis
    )

    qr_cards = []
    for qr in decoded_qrs:
        p = qr.get("parsed")
        if p:
            std = "BOT Slip-Verify Mini-QR" if p.get("standard") == "bot_slip_verify" else "PromptPay EMVCo QR"
            bank = f" ({p['bank_name']})" if p.get("bank_name") else ""
            ok = bool(p.get("crc_valid"))
            badge = '<span class="pk-badge ok">CRC-16 VERIFIED ✓</span>' if ok else '<span class="pk-badge high">CRC-16 INVALID</span>'
            details = []
            if p.get("trans_ref"):
                details.append(f"transRef: <code>{html.escape(str(p['trans_ref']))}</code>")
            if p.get("amount") is not None:
                details.append(f"Amount: <code>{p['amount']:,.2f} {html.escape(str(p.get('currency') or 'THB'))}</code>")
            qr_cards.append(
                f'<div class="pk-card qr"><div class="pk-card-top"><strong>{html.escape(std + bank)}</strong>{badge}</div>'
                f'<div class="pk-card-msg">{" • ".join(details)}</div></div>'
            )

    qr_section = (
        f'<h4 class="pk-sub">การตรวจรหัส Thai QR (CRC-16/CCITT-FALSE via zxing-cpp)</h4>{"".join(qr_cards)}'
        if qr_cards
        else ""
    )

    if not page.audit_issues:
        issues_html = (
            '<div class="pk-card ok"><strong>✓ ไม่พบความผิดปกติหรือจุดเสี่ยงในหน้านี้</strong>'
            '<div class="pk-card-msg">ทุกตัวเลข จุดทศนิยม/ลูกน้ำ รูปแบบ Mod-11 และผลรวมผ่านเกณฑ์ Zero-Halu Audit</div></div>'
        )
    else:
        cards = []
        for sp in page.audit_issues:
            sev = sp.severity
            bbox_s = ", ".join(str(int(round(v))) for v in sp.bbox)
            cands_s = ""
            if sp.candidates:
                top_c = ", ".join(f"'{c[0]}' ({c[1]:.2f})" for c in sp.candidates[:3])
                cands_s = f'<div class="pk-card-sub">Candidates: <code>{html.escape(top_c)}</code></div>'
            fix_s = (
                f'<div class="pk-fix">คำแนะนำปลอดภัย (Advisory): <code>{html.escape(str(sp.suggested_fix))}</code></div>'
                if sp.suggested_fix
                else ""
            )
            cards.append(
                f'<div class="pk-card {html.escape(sev)}">'
                f'<div class="pk-card-top">'
                f'<span class="pk-badge {html.escape(sev)}">{html.escape(sev.upper())} • {html.escape(sp.kind)}</span>'
                f'<span class="pk-mono">bbox [{bbox_s}]</span>'
                f'</div>'
                f'<div class="pk-card-msg">{html.escape(sp.message)}</div>'
                f'{cands_s}{fix_s}'
                f'</div>'
            )
        issues_html = "".join(cards)

    audit_html = f"""
    <div class="pk-audit-wrap">
      <div class="pk-kpi-grid">{kpi_html}</div>
      {qr_section}
      <h4 class="pk-sub">รายการจุดแจ้งเตือน Zero-Halu Audit ({len(page.audit_issues)} จุด • {html.escape(preset_name)})</h4>
      <div class="pk-stack">{issues_html}</div>
    </div>
    """
    return banner_html, audit_html


_RECEIPT_QTY_RE = re.compile(r"^\d{1,3}$")
_RECEIPT_QTY_LOOSE_RE = re.compile(r"^(?:\d{1,3}|[lI|])$")
_RECEIPT_AMT_RE = re.compile(r"^-?\d[\d,]*\.\d{2}[A-Za-z]?$")
_VLM_RECEIPT_ITEM_RE = re.compile(r"^(\d{1,3})\s+(.+?)\s+(-?\d[\d,]*\.\d{2}[A-Za-z]?)$")


def _format_vlm_receipt_markdown(md: str) -> tuple[str, str]:
    """Turn >=2 consecutive VLM receipt item lines ('1 item 17.00') into an aligned 3-column table
    without inventing headers or modifying any text. Returns (markdown_preview, raw_markdown)."""
    lines = [ln.strip() for ln in (md or "").splitlines() if ln.strip()]
    if not lines:
        return "(ไม่พบข้อความในหน้านี้)", ""

    def _esc_md(row: str) -> str:
        esc = row.replace("\\", "\\\\").replace("*", "\\*").replace("_", "\\_").replace("`", "\\`")
        return esc

    parsed = [_VLM_RECEIPT_ITEM_RE.match(ln) for ln in lines]
    md_blocks: list[str] = []
    raw_blocks: list[str] = []
    i, n = 0, len(lines)
    while i < n:
        if parsed[i]:
            j = i
            while j < n and parsed[j]:
                j += 1
            if j - i >= 2:
                trs, md_tbl = [], []
                for k in range(i, j):
                    c0, c1, c2 = parsed[k].group(1), parsed[k].group(2).strip(), parsed[k].group(3)
                    trs.append(
                        f"<tr><td style='width:42px'>{html.escape(c0)}</td>"
                        f"<td>{html.escape(c1)}</td>"
                        f"<td style='text-align:right;font-family:ui-monospace,monospace'>{html.escape(c2)}</td></tr>"
                    )
                    md_tbl.append(f"| {c0} | {c1} | {c2} |")
                md_blocks.append("<table><tbody>" + "".join(trs) + "</tbody></table>")
                raw_blocks.append("\n".join(md_tbl))
                i = j
                continue
        ln = lines[i]
        if ln.startswith("#"):
            md_blocks.append(ln)
        else:
            md_blocks.append(_esc_md(ln) + "  ")
        raw_blocks.append(ln)
        i += 1

    md_out: list[str] = []
    for idx, blk in enumerate(md_blocks):
        if blk.startswith("<table>") or blk.startswith("#"):
            if md_out and md_out[-1] != "":
                md_out.append("")
            md_out.append(blk)
            if idx + 1 < len(md_blocks):
                md_out.append("")
        else:
            md_out.append(blk)
    return "\n".join(md_out), "\n".join(raw_blocks)


def _is_receipt_item_row(cells: list[str], allow_loose_qty: bool = False) -> bool:
    """Detect structured 3-column receipt item rows like ['1', 'กล้วยหอมทอง', '9.00N'] without inventing headers."""
    qty_re = _RECEIPT_QTY_LOOSE_RE if allow_loose_qty else _RECEIPT_QTY_RE
    return (
        len(cells) == 3
        and bool(qty_re.match(cells[0].strip()))
        and len(cells[1].strip()) >= 2
        and bool(_RECEIPT_AMT_RE.match(cells[2].strip()))
    )


_THAI_ID_SERIAL_RE = re.compile(r"^\d{4}-\d{2}-\d{8}$")
_HEIGHT_RULER_RE = re.compile(r"^(?:1[3-9]\d\.?|00|50|55|60|70|80|90|ส[0-9]{2}|สุ[0-9]{2}|J[0-9]{2})$")


def _filter_thai_id_portrait_noise(lines, page_width: int, page_height: int):
    """When a Thai National ID Card is detected, exclude height-scale ruler ticks (170/160/150/140)
    printed inside the bottom-right portrait photo box (above the xxxx-xx-xxxxxxxx serial number).
    Never touches real ID fields, dates, address, or serial number."""
    if not lines:
        return lines
    full = " ".join(l.text for l in lines)
    is_thai_id = ("บัตรประจำตัวประชาชน" in full) or ("Thai National ID Card" in full)
    if not is_thai_id:
        return lines

    # Locate bottom-right serial number (e.g. 1297-03-03311242) to anchor the exact portrait photo box
    serial_line = next((l for l in lines if _THAI_ID_SERIAL_RE.match(l.text.strip())), None)
    if serial_line is None:
        return lines
    sx1, sy1, sx2, _ = serial_line.bbox
    # Portrait photo occupies directly above the serial number on the right side of the card
    photo_x0 = sx1 - 0.04 * page_width
    photo_x1 = max(sx2 + 0.06 * page_width, page_width)
    # Top of portrait sits below the header/name band (~40% of card height above serial)
    card_top = min(l.bbox[1] for l in lines)
    card_h = max(1.0, sy1 - card_top)
    photo_y0 = card_top + 0.38 * card_h
    photo_y1 = sy1 - 2.0

    kept = []
    for l in lines:
        if l is serial_line:
            kept.append(l)
            continue
        cx = 0.5 * (l.bbox[0] + l.bbox[2])
        cy = 0.5 * (l.bbox[1] + l.bbox[3])
        txt = l.text.strip()
        in_photo = (photo_x0 <= cx <= photo_x1) and (photo_y0 <= cy <= photo_y1)
        if in_photo and len(txt) <= 5 and (_HEIGHT_RULER_RE.match(txt) or l.char_confidence < 0.85):
            continue
        kept.append(l)
    return kept


def _format_receipt_rows(lines, page_width: int, page_height: int = 0) -> tuple[str, str]:
    """Group full-page lines directly into visual horizontal rows (immune to layout-block splitting
    on tilted thermal receipts/slips/IDs). Consecutive 3-column item rows render as a clean aligned
    table (zero invented headers). Returns (markdown_preview, plain_markdown)."""
    if not lines:
        return "(ไม่พบข้อความในหน้านี้)", ""
    if page_height > 0:
        lines = _filter_thai_id_portrait_noise(lines, page_width, page_height)
        if not lines:
            return "(ไม่พบข้อความในหน้านี้)", ""
    ldicts = [{"bbox": l.bbox, "text": l.text} for l in lines]
    ordered_idxs = _sort_lines_rows_only(list(range(len(lines))), ldicts)
    rows: list[list[int]] = [[ordered_idxs[0]]]
    for idx in ordered_idxs[1:]:
        prev_idx = rows[-1][-1]
        b = lines[idx].bbox
        pb = lines[prev_idx].bbox
        bh = max(1.0, b[3] - b[1])
        ph = max(1.0, pb[3] - pb[1])
        ov = min(b[3], pb[3]) - max(b[1], pb[1])
        same_row = ov >= 0.40 * min(bh, ph) and b[0] >= pb[2] - 0.30 * min(bh, ph)
        if same_row:
            rows[-1].append(idx)
        else:
            rows.append([idx])

    row_cells: list[list[str]] = []
    row_plain: list[str] = []
    for r in rows:
        cells = [lines[r[0]].text]
        parts = [lines[r[0]].text]
        for k in range(1, len(r)):
            gap = lines[r[k]].bbox[0] - lines[r[k - 1]].bbox[2]
            sep = "   " if gap > max(24.0, page_width * 0.04) else "  "
            parts.append(sep + lines[r[k]].text)
            cells.append(lines[r[k]].text)
        row_cells.append(cells)
        row_plain.append("".join(parts))

    def _esc_md(row: str) -> str:
        esc = row.replace("\\", "\\\\").replace("*", "\\*").replace("_", "\\_").replace("`", "\\`")
        return ("\\" + esc) if esc.startswith("#") else esc

    # Emit consecutive 3-col item runs (>=2 rows) as an aligned HTML/Markdown table; keep other rows verbatim
    md_blocks: list[str] = []
    raw_blocks: list[str] = []
    i, n = 0, len(rows)
    while i < n:
        if _is_receipt_item_row(row_cells[i], allow_loose_qty=True):
            j = i
            while j < n and _is_receipt_item_row(row_cells[j], allow_loose_qty=True):
                j += 1
            # Require at least one genuine numeric-qty row so we don't table-ize non-receipt text
            has_num_qty = any(_is_receipt_item_row(row_cells[k], allow_loose_qty=False) for k in range(i, j))
            if j - i >= 2 and has_num_qty:
                trs = []
                md_tbl = []
                for k in range(i, j):
                    c0, c1, c2 = row_cells[k]
                    trs.append(
                        f"<tr><td style='width:42px'>{html.escape(c0)}</td>"
                        f"<td>{html.escape(c1)}</td>"
                        f"<td style='text-align:right;font-family:ui-monospace,monospace'>{html.escape(c2)}</td></tr>"
                    )
                    md_tbl.append(f"| {c0} | {c1} | {c2} |")
                md_blocks.append("<table><tbody>" + "".join(trs) + "</tbody></table>")
                raw_blocks.append("\n".join(md_tbl))
                i = j
                continue
        md_blocks.append(_esc_md(row_plain[i]) + "  ")
        raw_blocks.append(row_plain[i])
        i += 1

    # Add blank lines around <table> blocks so Markdown parsers render HTML tables cleanly
    md_out: list[str] = []
    for idx, blk in enumerate(md_blocks):
        if blk.startswith("<table>"):
            if md_out and md_out[-1] != "":
                md_out.append("")
            md_out.append(blk)
            if idx + 1 < len(md_blocks):
                md_out.append("")
        else:
            md_out.append(blk)

    return "\n".join(md_out), "\n".join(raw_blocks)


def _format_markdown_preview(md: str) -> str:
    """Preserve single line breaks inside non-HTML Markdown blocks so Gradio Markdown renders every line cleanly."""
    if not md:
        return "(ไม่พบข้อความในหน้านี้)"
    out_lines: list[str] = []
    in_table = False
    for line in md.splitlines():
        low = line.strip().lower()
        if "<table" in low:
            in_table = True
        if in_table:
            out_lines.append(line)
        elif not low or low.startswith("#") or low.startswith("<figure") or low.startswith("</figure"):
            out_lines.append(line)
        else:
            out_lines.append(line + "  ")
        if "</table>" in low:
            in_table = False
    return "\n".join(out_lines)


def run_ocr(
    image_path: str | None,
    pdf_file: str | None,
    pdf_page_num: int,
    preset_name: str,
    rec_model_choice: str,
    enable_audit: bool,
    enable_rotate: bool,
    enable_thai_lm: bool,
    enable_dual_verifier: bool,
    show_blocks: bool,
):
    img_bgr, src_name = _load_bgr_page(image_path, pdf_file, pdf_page_num)
    base_preset = PRESETS.get(preset_name, next(iter(PRESETS.values())))
    is_auto = bool(base_preset.get("auto"))
    pre_route: PreRouteResult | None = None
    if is_auto:
        pre_route = route_document_pre(img_bgr, check_qr=True)
        preset = dict(
            reading_order=pre_route.reading_order,
            tables=pre_route.tables,
            mobile_preprocess=pre_route.mobile_preprocess,
            cell_recovery=pre_route.cell_recovery,
        )
        effective_preset_label = _PRESET_KEY_TO_LABEL.get(pre_route.preset_key, PRESET_GENERAL)
    else:
        preset = base_preset
        effective_preset_label = preset_name

    use_vlm = rec_model_choice == REC_MODEL_VLM and _has_vlm()
    with _LOCK:
        if use_vlm:
            vlm_conv = get_vlm_converter()
            vlm_conv.cfg.rotate = bool(enable_rotate)
            vlm_conv.cfg.mobile_preprocess = bool(preset["mobile_preprocess"])
            vlm_conv.cfg.audit = bool(enable_audit)
            vlm_conv.cfg.audit_table_math = bool(enable_audit)
            vlm_conv.cfg.audit_glare = bool(enable_audit)
            vlm_conv.cfg.audit_slip_qr = bool(enable_audit)
            cpu_ref = None
            if enable_dual_verifier:
                c_cpu = get_converter()
                c_cpu.cfg.rotate = bool(enable_rotate)
                c_cpu.cfg.mobile_preprocess = bool(preset["mobile_preprocess"])
                c_cpu.cfg.tables = False
                c_cpu.cfg.audit = False
                c_cpu.tatr = None
                c_cpu.page_ori = _BASE_PAGE_ORI if enable_rotate else None
                cpu_ref = c_cpu.page(img_bgr, index=max(0, int(pdf_page_num) - 1))
            try:
                page = vlm_conv.convert_image(img_bgr, page_num=max(1, int(pdf_page_num)), cpu_ref_page=cpu_ref)
            except RuntimeError as exc:
                raise gr.Error(
                    f"เซิร์ฟเวอร์ VLM ไม่พร้อมใช้งานชั่วคราว ({exc}) — "
                    "สามารถสลับไปใช้โหมด 🔥 Thermal-Tuned rec.onnx (CPU 4.5MB) แทนได้ทันทีครับ"
                ) from exc

            disp_bgr = img_bgr
            if preset["mobile_preprocess"]:
                from aksonocr_lite.mobile import rectify_card_or_doc
                disp_bgr, _ = rectify_card_or_doc(disp_bgr)
            if page.rotation:
                disp_bgr = rotate(disp_bgr, page.rotation)

            decoded_qrs = []
            if enable_audit and page.audit_summary.get("qr_codes_decoded", 0) > 0:
                _, decoded_qrs = audit_slip_and_qr(
                    disp_bgr,
                    [dict(text=l.text, bbox=l.bbox, char_confidence=l.char_confidence) for l in page.lines],
                )
        else:
            conv = get_converter()
            # Switch 4.5MB recognizer ONNX weights seamlessly for live A/B testing (Track 1)
            if rec_model_choice == REC_MODEL_THERMAL and _has_thermal_rec():
                conv.rec.sess = get_thermal_rec_session()
            else:
                conv.rec.sess = _STOCK_REC_SESS
            conv.cfg.reading_order = preset["reading_order"]
            conv.cfg.tables = preset["tables"]
            conv.cfg.table_cell_recovery = preset["cell_recovery"]
            conv.cfg.mobile_preprocess = preset["mobile_preprocess"]
            conv.cfg.audit = bool(enable_audit or enable_dual_verifier)
            conv.tatr = _BASE_TATR if preset["tables"] else None
            conv.page_ori = _BASE_PAGE_ORI if enable_rotate else None
            conv.rec.rescorer = get_thai_rescorer(conv.rec.chars) if enable_thai_lm else None
            if enable_dual_verifier:
                conv.verifier = get_dual_verifier()
                conv._verifier_label = "OpenThai2.2"
            else:
                conv.verifier = None
                conv._verifier_label = ""

            page = conv.page(img_bgr, index=max(0, int(pdf_page_num) - 1))

            # Reconstruct upright display image matching page coordinates (for overlay & QR highlight)
            disp_bgr = img_bgr
            if preset["mobile_preprocess"]:
                from aksonocr_lite.mobile import flatten_illumination_lab, rectify_card_or_doc
                disp_bgr, _ = rectify_card_or_doc(disp_bgr)
                disp_bgr, _ = flatten_illumination_lab(disp_bgr)
            if page.rotation:
                disp_bgr = rotate(disp_bgr, page.rotation)

            decoded_qrs: list[dict] = []
            if enable_audit and page.audit_summary.get("qr_codes_decoded", 0) > 0:
                _, decoded_qrs = audit_slip_and_qr(
                    disp_bgr,
                    [dict(text=l.text, bbox=l.bbox, char_confidence=l.char_confidence) for l in page.lines],
                )

    if pre_route is not None:
        page.timings["route"] = round(pre_route.elapsed_ms / 1000.0, 4)

    has_formal_table = "<table" in (page.markdown or "").lower()
    if is_auto and pre_route and pre_route.preset_key == "auto_layout" and has_formal_table:
        effective_preset_label = PRESET_TABLE
    doc_cls = classify_document_post(
        page,
        pre_route=pre_route,
        decoded_qrs=decoded_qrs,
        resolved_preset=effective_preset_label.split(" (")[0],
    )

    overlay_rgb = _draw_overlay(disp_bgr, page, decoded_qrs, show_blocks=show_blocks)
    banner_html, audit_html = _render_status_and_audit_html(
        page, decoded_qrs, src_name, effective_preset_label, doc_cls=doc_cls, is_vlm=use_vlm,
    )
    want_receipt_fmt = (
        not has_formal_table
        and (preset["reading_order"] == "rows" or (is_auto and doc_cls.use_receipt_formatter))
    )
    if use_vlm:
        if want_receipt_fmt:
            md_preview, raw_text = _format_vlm_receipt_markdown(page.markdown or "")
        else:
            raw_text = page.markdown or "(ไม่พบข้อความในหน้านี้)"
            md_preview = _format_markdown_preview(raw_text)
    elif want_receipt_fmt:
        md_preview, raw_text = _format_receipt_rows(page.lines, page.width, page.height)
    else:
        raw_text = page.markdown or "(ไม่พบข้อความในหน้านี้)"
        md_preview = _format_markdown_preview(raw_text)
    out_dict = page.to_dict()
    out_dict["document_classification"] = doc_cls.to_dict()
    json_text = json.dumps(out_dict, ensure_ascii=False, indent=2)
    return overlay_rgb, banner_html, md_preview, audit_html, raw_text, json_text


CUSTOM_CSS = """
.pk-hero {
  background: linear-gradient(135deg, #064e3b 0%, #059669 60%, #0d9488 100%);
  color: #ffffff;
  border-radius: 14px;
  padding: 20px 24px;
  margin-bottom: 12px;
}
.pk-hero h1 { margin: 0 0 6px 0; font-size: 1.6rem; color: #ffffff; }
.pk-hero p { margin: 0; font-size: 0.94rem; opacity: 0.94; color: #ecfdf5; }
.pk-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
.pk-pill {
  background: rgba(255,255,255,0.16);
  border: 1px solid rgba(255,255,255,0.28);
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.8rem;
  font-weight: 600;
  color: #ffffff;
}
.pk-meta-bar {
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
  font-size: 0.82rem; padding: 8px 12px; border-radius: 8px;
  background: var(--background-fill-secondary); margin-bottom: 8px;
}
.pk-doc-bar {
  display: flex; align-items: center; flex-wrap: wrap; gap: 8px;
  font-size: 0.82rem; padding: 7px 12px; border-radius: 8px;
  background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary); margin-bottom: 8px;
}
.pk-doc-pill {
  display: inline-block; padding: 2px 10px; border-radius: 999px; font-weight: 700;
  background: #e0f2fe; color: #075985; border: 1px solid #bae6fd;
}
.dark .pk-doc-pill { background: #0c4a6e; color: #bae6fd; border-color: #0284c7; }
.pk-doc-sig { opacity: 0.9; font-size: 0.8rem; }
.pk-doc-mode { margin-left: auto; opacity: 0.72; font-size: 0.76rem; }
.pk-mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.79rem; }
.pk-banner {
  padding: 10px 14px; border-radius: 8px; font-weight: 600; font-size: 0.88rem; margin-bottom: 10px;
}
.pk-banner.pk-ok { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
.pk-banner.pk-warn { background: #fffbeb; color: #92400e; border: 1px solid #fcd34d; }
.pk-banner.pk-high { background: #fef2f2; color: #991b1b; border: 1px solid #fca5a5; }
.dark .pk-banner.pk-ok { background: #064e3b; color: #a7f3d0; border-color: #059669; }
.dark .pk-banner.pk-warn { background: #451a03; color: #fde68a; border-color: #d97706; }
.dark .pk-banner.pk-high { background: #450a0a; color: #fecaca; border-color: #dc2626; }
.pk-kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(125px, 1fr)); gap: 10px; margin-bottom: 14px;
}
.pk-kpi {
  padding: 10px 12px; border-radius: 8px; background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary);
}
.pk-kpi-v { font-family: ui-monospace, monospace; font-size: 1.2rem; font-weight: 700; }
.pk-kpi-v.ok { color: #059669; }
.pk-kpi-v.warn { color: #d97706; }
.pk-kpi-v.high { color: #dc2626; }
.pk-kpi-l { font-size: 0.78rem; opacity: 0.8; }
.pk-sub { margin: 12px 0 8px; font-size: 0.92rem; font-weight: 700; }
.pk-stack { display: flex; flex-direction: column; gap: 8px; }
.pk-card {
  padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border-color-primary);
  border-left: 4px solid #64748b; background: var(--background-fill-primary);
}
.pk-card.high { border-left-color: #ef4444; }
.pk-card.medium { border-left-color: #f59e0b; }
.pk-card.low { border-left-color: #94a3b8; }
.pk-card.ok { border-left-color: #10b981; }
.pk-card.qr { border-left-color: #06b6d4; }
.pk-card-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 4px; }
.pk-badge {
  display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 700;
  font-family: ui-monospace, monospace;
}
.pk-badge.high { background: #fee2e2; color: #b91c1c; }
.pk-badge.medium { background: #fef3c7; color: #b45309; }
.pk-badge.low { background: #f1f5f9; color: #475569; }
.pk-badge.ok { background: #d1fae5; color: #065f46; }
.pk-card-msg { font-size: 0.88rem; }
.pk-card-sub { font-size: 0.8rem; opacity: 0.85; margin-top: 3px; }
.pk-fix {
  display: inline-block; margin-top: 6px; padding: 3px 8px; border-radius: 6px;
  background: #ecfdf5; color: #065f46; font-size: 0.82rem; font-weight: 600;
}
.pk-md-box table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 0.9rem; }
.pk-md-box th, .pk-md-box td { border: 1px solid var(--border-color-primary); padding: 6px 10px; }
.pk-md-box th { background: var(--background-fill-secondary); font-weight: 700; }
"""


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="PruksaOCR — Verifiable, Zero-Hallucination Thai OCR (CPU ONNX)") as demo:
        gr.HTML(
            """
            <div class="pk-hero">
              <h1>🌿 PruksaOCR — Verifiable, Zero-Hallucination Thai Document OCR</h1>
              <p>
                เอนจิน Python CPU ONNX ตัวจริงจาก <strong>Genius-Tree</strong> (ต่อยอดจาก AksonOCR-Lite + PP-DocLayoutV4, Apache-2.0)
                — อ่านเอกสารไทย ตารางบัญชี สลิปโอนเงิน และบัตรอย่างแม่นยำ <strong>ไม่หลอนตัวเลข (Zero Hallucination)</strong> พร้อมตรวจ 5 ชั้น
              </p>
              <div class="pk-pills">
                <span class="pk-pill">🏆 87.45% OpenThaiOCR-Bench (#1 CPU OCR)</span>
                <span class="pk-pill">📊 #1 Budget PDFs (78.31%)</span>
                <span class="pk-pill">⚡ 1.24 s/page บน CPU</span>
                <span class="pk-pill">🛡️ 5-Layer Zero-Halu Audit + BOT Mini-QR CRC16</span>
                <span class="pk-pill">Apache-2.0 Open Source</span>
              </div>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(scale=5):
                with gr.Tabs():
                    with gr.Tab("🖼️ รูปภาพ"):
                        img_in = gr.Image(
                            type="filepath",
                            label="วางรูปภาพ ลากมาวาง หรือถ่ายภาพเอกสาร",
                            height=320,
                        )
                    with gr.Tab("📄 ไฟล์ PDF"):
                        pdf_in = gr.File(
                            file_types=[".pdf"],
                            type="filepath",
                            label="เลือกไฟล์ PDF",
                        )
                        pdf_page = gr.Number(
                            value=1,
                            minimum=1,
                            precision=0,
                            label="เลือกหมายเลขหน้า PDF (เริ่มจาก 1)",
                        )

                preset_in = gr.Radio(
                    choices=list(PRESETS.keys()),
                    value=PRESET_AUTO,
                    label="เลือกโหมดให้เหมาะกับประเภทเอกสาร (ค่าเริ่มต้น: ตรวจจับอัตโนมัติ)",
                )

                rec_choices = []
                if _has_vlm():
                    rec_choices.append(REC_MODEL_VLM)
                if _has_thermal_rec():
                    rec_choices.append(REC_MODEL_THERMAL)
                rec_choices.append(REC_MODEL_STOCK)
                rec_model_in = gr.Radio(
                    choices=rec_choices,
                    value=rec_choices[0],
                    label="เลือกเอนจิน OCR (เทียบ A/B ได้ทันที: VLM vs Thermal CPU vs Stock)",
                )

                with gr.Row():
                    audit_in = gr.Checkbox(value=True, label="Zero-Halu Audit (5 Layers)")
                    rotate_in = gr.Checkbox(value=True, label="หมุนหน้าอัตโนมัติ (0/90/180/270°)")
                with gr.Row():
                    thai_lm_in = gr.Checkbox(
                        value=True,
                        label="ข้อ 2: แก้คำไทย/อังกฤษจาก CTC Top-K (ไม่แตะตัวเลข)",
                    )
                    blocks_in = gr.Checkbox(value=False, label="แสดงกรอบลำดับ Layout (#1, #2...)")
                with gr.Row():
                    dual_in = gr.Checkbox(
                        value=False,
                        label="Dual-Verifier (OpenThai2.2 ตรวจซ้ำตัวเลข)",
                    )

                run_btn = gr.Button("🌿 อ่านเอกสาร (Run PruksaOCR)", variant="primary", size="lg")

                # 3 clean, zero-PII synthetic Thai examples (all run through Auto-Detect by default)
                examples_data = [
                    [
                        str(SAMPLES_DIR / "invoice.png"),
                        None,
                        1,
                        PRESET_AUTO,
                        rec_choices[0],
                        True,
                        True,
                        True,
                        False,
                        False,
                    ],
                    [
                        str(SAMPLES_DIR / "slip_qr.png"),
                        None,
                        1,
                        PRESET_AUTO,
                        rec_choices[0],
                        True,
                        True,
                        True,
                        False,
                        False,
                    ],
                    [
                        str(SAMPLES_DIR / "multicolumn.png"),
                        None,
                        1,
                        PRESET_AUTO,
                        rec_choices[0],
                        True,
                        True,
                        True,
                        False,
                        True,
                    ],
                ]
                gr.Examples(
                    examples=examples_data,
                    inputs=[img_in, pdf_in, pdf_page, preset_in, rec_model_in, audit_in, rotate_in, thai_lm_in, dual_in, blocks_in],
                    label="ลองกดทดสอบทันที (เอกสารสังเคราะห์ ไม่มีข้อมูลส่วนบุคคล)",
                    cache_examples=False,
                )

            with gr.Column(scale=7):
                banner_out = gr.HTML()
                with gr.Tabs():
                    with gr.Tab("🖼️ กรอบพิกัด"):
                        overlay_out = gr.Image(
                            type="numpy",
                            label="เขียว = มั่นใจสูง • ส้ม = ควรตรวจทาน • แดง = เสี่ยงสูง • ฟ้า = Thai QR (CRC-16)",
                            height=520,
                        )
                    with gr.Tab("📝 ข้อความ & ตาราง"):
                        md_preview_out = gr.Markdown(elem_classes=["pk-md-box"])
                    with gr.Tab("🛡️ Zero-Halu Audit"):
                        audit_out = gr.HTML()
                    with gr.Tab("📋 Markdown"):
                        raw_md_out = gr.Code(language="markdown", label="คัดลอก Markdown")
                    with gr.Tab("{ } JSON"):
                        json_out = gr.Code(language="json", label="โครงสร้าง JSON (bbox + audit_issues)")

        run_btn.click(
            fn=run_ocr,
            inputs=[img_in, pdf_in, pdf_page, preset_in, rec_model_in, audit_in, rotate_in, thai_lm_in, dual_in, blocks_in],
            outputs=[overlay_out, banner_out, md_preview_out, audit_out, raw_md_out, json_out],
        )

        gr.Markdown(
            """
            ---
            **PruksaOCR (Apache-2.0)** โดย [Genius-Tree](https://github.com/Genius-Tree/PruksaOCR) •
            [Benchmarks (87.45%)](https://github.com/Genius-Tree/PruksaOCR/blob/main/BENCHMARKS.md) •
            [โหมด Offline WebAssembly (ไม่ส่งไฟล์ออกจากเครื่อง)](https://genius-tree.github.io/PruksaOCR/wasm.html)
            """
        )
    return demo


demo = build_demo()

if __name__ == "__main__":
    # Pre-warm ONNX Runtime sessions + Thai CharLM into cache in background so first visitor is instant
    if os.getenv("PRUKSAOCR_PREWARM", "1") == "1":
        def _prewarm() -> None:
            with _LOCK:
                conv = get_converter()
                get_thai_rescorer(conv.rec.chars)
                get_thermal_rec_session()

        threading.Thread(target=_prewarm, daemon=True).start()
    launch_sig = inspect.signature(demo.launch).parameters
    default_host = "0.0.0.0" if (os.getenv("SPACE_ID") or os.getenv("GRADIO_SERVER_NAME") == "0.0.0.0") else "127.0.0.1"
    kw = dict(
        server_name=os.getenv("GRADIO_SERVER_NAME", default_host),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", os.getenv("PORT", "7860"))),
        ssr_mode=False,
    )
    if "theme" in launch_sig:
        kw["theme"] = gr.themes.Soft(
            primary_hue="emerald",
            neutral_hue="slate",
            font=[gr.themes.GoogleFont("Noto Sans Thai"), "system-ui", "-apple-system", "sans-serif"],
            font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "SFMono-Regular", "monospace"],
        )
    if "css" in launch_sig:
        kw["css"] = CUSTOM_CSS
    demo.launch(**kw)
