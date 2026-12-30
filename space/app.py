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

import hashlib
import html
import inspect
import json
import os
import re
import sys
import threading
import time
from dataclasses import replace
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
from aksonocr_lite.highlight import (
    FlagIndex,
    build_flag_index,
    render_blocks_html,
    render_receipt_rows_html,
    render_vlm_receipt_html,
)
from aksonocr_lite.inputs import load_pages
from aksonocr_lite.models import session as ort_session
from aksonocr_lite.orient import rotate
from aksonocr_lite.mdtext import pipe_tables
from aksonocr_lite.pipeline import _sort_lines_rows_only
from aksonocr_lite.rec import Recognizer
from aksonocr_lite.router import (
    DocumentClassification,
    PreRouteResult,
    classify_document_post,
    route_document_pre,
    should_escalate_to_vlm,
)
from aksonocr_lite.slip_audit import audit_slip_and_qr
from aksonocr_lite.vlm import VLMConfig, VLMConverter, check_vlm_server
import site_data

try:
    from aksonocr_lite.orient import upright
except ImportError:      # the Space may start with an older library than this file: it turned pages in quarters only
    def upright(img, page):
        return rotate(img, page.rotation) if page.rotation else img

_ROUTER_LOOKS = "look" in inspect.signature(route_document_pre).parameters      # not in an older library either

STARTED = time.time()
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
gr.set_static_paths([SAMPLES_DIR])     # served from here: a copy among the temporary files would be deleted with them
THERMAL_REC_PATH = os.getenv("PRUKSAOCR_THERMAL_REC", "/cache/rec_thermal.onnx")
# The page recognizer trained again and the second one that reads beside it. Their weights are not published: a server
# uses them when the files are there, and reads as before when they are not.
PAGE_REC_PATH = os.getenv("PRUKSAOCR_PAGE_REC", "/cache/rec_page.onnx")
SECOND_REC_PATH = os.getenv("PRUKSAOCR_SECOND_REC", "/cache/rec_second.onnx")
VLM_URL = os.getenv("PRUKSAOCR_VLM_URL", "").strip()
VLM_MODEL = os.getenv("PRUKSAOCR_VLM_MODEL", "typhoon-ocr2-2b").strip()
VLM_API_KEY = os.getenv("PRUKSAOCR_VLM_API_KEY", "local").strip()
REC_MODEL_HYBRID = "Hybrid Auto"
REC_MODEL_VLM = "VLM ตรง"
REC_MODEL_PAGE = "CPU ใหม่"
REC_MODEL_THERMAL = "CPU สลิป"
REC_MODEL_STOCK = "CPU เดิม"

PRESET_AUTO = "อัตโนมัติ (แยกสลิป / บัตร / ตาราง / หลายคอลัมน์เอง)"
PRESET_GENERAL = "เอกสารทั่วไป / หลายคอลัมน์"
PRESET_TABLE = "ตารางบัญชี / งบประมาณ"
PRESET_TABLE_REVIEW = "ตรวจตารางในกราฟ (table)"
PRESET_HISTORICAL = "ตรวจอัญประกาศในเอกสารเก่า (historical)"
PRESET_SLIP = "สลิปโอนเงิน / ใบเสร็จ"
PRESET_MOBILE = "ภาพถ่ายมือถือ / บัตร"

_GENERAL = dict(auto=False, reading_order="layout", tables=True, mobile_preprocess=False, cell_recovery=False)
PRESETS = {
    PRESET_AUTO: dict(
        auto=True, reading_order="auto", tables=True, mobile_preprocess=False, cell_recovery=False,
    ),
    PRESET_GENERAL: _GENERAL,
    PRESET_TABLE_REVIEW: dict(_GENERAL, mode="table"),
    PRESET_HISTORICAL: dict(_GENERAL, mode="historical"),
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
_PAGE_REC = None           # (session of the page recognizer, second recognizer)
_VLM_CONVERTER: VLMConverter | None = None
_VLM_SEEN = float("-inf"), False      # when the VLM was last asked whether it is there, and its answer
_DUAL_VERIFIER: OpenThai22Verifier | None = None
_BASE_RESCORER = None      # the language model that comes with the library


def _has_thermal_rec() -> bool:
    return bool(THERMAL_REC_PATH) and Path(THERMAL_REC_PATH).is_file()


def _has_page_rec() -> bool:
    return all(p and Path(p).is_file() for p in (PAGE_REC_PATH, SECOND_REC_PATH))


def _has_vlm() -> bool:
    return bool(VLM_URL)


def _vlm_answers() -> bool:
    """Is the VLM there now? It may run on a computer that is not always on. Asked again after 20 seconds."""
    global _VLM_SEEN
    if not _has_vlm():
        return False
    at, answers = _VLM_SEEN
    if time.monotonic() - at > 20:
        answers, _ = check_vlm_server(VLM_URL, api_key=VLM_API_KEY)
        _VLM_SEEN = time.monotonic(), answers
    return answers


def _cpu_engines() -> list[str]:
    """The engines that need no VLM, the best one this server has first."""
    return [REC_MODEL_PAGE] * _has_page_rec() + [REC_MODEL_THERMAL] * _has_thermal_rec() + [REC_MODEL_STOCK]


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


def get_page_rec(conv: Converter):
    global _PAGE_REC
    if _PAGE_REC is None and _has_page_rec():
        second = Recognizer(conv.cfg.small_device, budget=conv.cfg.rec_budget, flip=False, model_name=SECOND_REC_PATH)
        second.analyzer = conv.rec.analyzer
        _PAGE_REC = ort_session(PAGE_REC_PATH, "cpu"), second
    return _PAGE_REC


def use_recognizer(conv: Converter, choice: str, thai_lm: bool) -> None:
    """Set the shared converter to the recognizers of an engine. Hybrid Auto takes the best ones this server has."""
    second = None
    if choice in (REC_MODEL_HYBRID, REC_MODEL_PAGE) and _has_page_rec():
        conv.rec.sess, second = get_page_rec(conv)
    elif choice in (REC_MODEL_HYBRID, REC_MODEL_THERMAL) and _has_thermal_rec():
        conv.rec.sess = get_thermal_rec_session()
    else:
        conv.rec.sess = _STOCK_REC_SESS
    conv.rec.rescorer = _BASE_RESCORER if thai_lm else None
    conv.rec.second = second
    conv.cfg.second_rec_path = SECOND_REC_PATH if second is not None else None
    if second is not None:
        second.rescorer = conv.rec.rescorer


def get_converter() -> Converter:
    """Initialize a single shared CPU ONNX Converter (saves RAM on HF Free 16GB CPU Spaces)."""
    global _CONVERTER, _BASE_TATR, _BASE_PAGE_ORI, _BASE_RESCORER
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
        _BASE_RESCORER = _CONVERTER.rec.rescorer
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
    flag_index: FlagIndex | None = None,
    show_blocks: bool = False,
) -> np.ndarray:
    """Draw color-coded grounded polygons, synchronized #N audit pills, layout blocks, and Thai QR overlays."""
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

    def _line_color(lid: int, ln) -> tuple[int, int, int]:
        if flag_index is not None:
            entry = flag_index.by_line_id.get(lid)
            if entry is None:
                return (129, 185, 16)  # BGR emerald (#10b981)
            return (68, 68, 239) if entry.severity == "high" else (11, 158, 245)  # BGR red / amber
        aud = ln.audit
        if aud and aud.needs_review:
            is_high = any(s.severity == "high" for s in aud.spans) if aud.spans else (aud.risk_score >= 0.65)
            return (68, 68, 239) if is_high else (11, 158, 245)
        return (129, 185, 16)

    for lid, ln in enumerate(page.lines):
        color = _line_color(lid, ln)
        pts = np.asarray(ln.poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(vis, [pts], True, color, thick, cv2.LINE_AA)

    # Blend subtle translucent fill over original image
    vis = cv2.addWeighted(overlay, 0.16, vis, 0.84, 0)

    # Draw crisp borders on top
    for lid, ln in enumerate(page.lines):
        color = _line_color(lid, ln)
        pts = np.asarray(ln.poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], True, color, thick, cv2.LINE_AA)

    # Draw synchronized #1, #2, #3... badges matching inline highlights & Audit tab
    if flag_index and flag_index.entries:
        fscale = max(0.45, min(0.75, max(w, h) / 1700.0))
        fthick = max(1, int(round(fscale * 2.5)))
        for e in flag_index.entries:
            if len(e.bbox) < 4:
                continue
            bx0, by0, bx1, by1 = [int(round(v)) for v in e.bbox]
            if bx1 <= bx0 or by1 <= by0:
                continue
            pcol = (38, 38, 220) if e.severity == "high" else (6, 119, 217)  # BGR crimson / amber
            if e.line_id is None:
                cv2.rectangle(vis, (bx0, by0), (bx1, by1), pcol, thick)
            lbl = f"#{e.num}"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, fscale, fthick)
            pad_x, pad_y = 5, 4
            rx0 = max(0, min(w - tw - 2 * pad_x, bx0))
            ry1 = by0 - 2 if by0 >= th + 2 * pad_y + 2 else min(h - 1, by0 + th + 2 * pad_y)
            ry0 = max(0, ry1 - th - 2 * pad_y)
            cv2.rectangle(vis, (rx0, ry0), (rx0 + tw + 2 * pad_x, ry1), pcol, -1)
            cv2.putText(
                vis, lbl, (rx0 + pad_x, ry1 - pad_y),
                cv2.FONT_HERSHEY_SIMPLEX, fscale, (255, 255, 255), fthick, cv2.LINE_AA,
            )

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
    flag_index: FlagIndex | None = None,
    is_vlm: bool = False,
    hybrid_info: dict | None = None,
) -> tuple[str, str]:
    """Build (banner_html, full_audit_html) cleanly escaped against XSS."""
    s = page.audit_summary or {}
    timings = page.timings or {}
    total_s = (
        float(timings["total"]) + float(timings.get("route", 0.0))
        if "total" in timings
        else sum(timings.values())
    )
    t_parts = []
    for key in ("route", "cpu", "mobile", "rotate", "orient", "dewarp", "layout", "det", "ocr", "vlm", "tables", "verify", "audit"):
        if key in timings:
            t_parts.append(f"{key} {timings[key]*1000:.0f}ms")
    if page.rotation:
        t_parts.append(f"หมุน {page.rotation}°")
    if getattr(page, "deskew", 0.0):
        t_parts.append(f"ปรับเอียง {abs(page.deskew):.0f}°")
    if getattr(page, "flattened", False):
        t_parts.append("คลี่ภาพถ่ายให้แบน")
    if getattr(page, "rectified", page.dewarped):
        t_parts.append("Mobile Rectified")

    n_lines = s.get("total_lines", len(page.lines))
    n_num = s.get("numeric_lines", 0)
    n_flag = s.get("flagged_lines", 0)
    n_high = s.get("high_severity_issues", 0)
    n_issues = s.get("total_issues", len(page.audit_issues))
    n_qr = s.get("qr_codes_decoded", len(decoded_qrs))
    n_qr_ok = s.get("qr_codes_crc_verified", 0)
    n_fix = s.get("suggested_fixes", 0)
    n_mark = n_flag
    if flag_index is not None:                 # the numbers on the picture, in the text and in the list below
        n_mark = len(flag_index.entries)
        n_high = sum(e.severity == "high" for e in flag_index.entries)

    if not s:
        level, icon, verdict = "off", "–", f"อ่านแล้ว {n_lines} บรรทัด"
        note = "ปิดการตรวจ Zero-Halu Audit ไว้ จึงยังไม่ได้ตรวจตัวเลขซ้ำ"
    elif n_issues == 0 and n_flag == 0:
        level, icon, verdict = "ok", "✓", f"ผ่านการตรวจทั้ง {n_lines} บรรทัด"
        note = "ไม่พบจุดที่ควรเทียบกับต้นฉบับ"
    else:
        level, icon = ("high", "◆") if n_high else ("warn", "▲")
        verdict = f"ควรตรวจ {n_mark} จุด ใน {n_lines} บรรทัด" if n_mark else f"มีข้อสังเกต {n_issues} จุดในหน้านี้"
        note = f"เสี่ยงสูง {n_high} จุด ดูเหตุผลได้ที่แท็บ Audit" if n_high else "ไม่มีจุดเสี่ยงสูง ดูเหตุผลได้ที่แท็บ Audit"
    if n_qr:
        note += f" และยืนยัน Thai QR (CRC-16) แล้ว {n_qr_ok} จาก {n_qr}"

    engine, hybrid_note = ("VLM" if is_vlm else "CPU"), ""
    if hybrid_info:
        used = hybrid_info.get("engine_used")
        reasons = hybrid_info.get("decision", {}).get("reasons") or []
        if used == "vlm":
            engine, hybrid_note = "VLM (ส่งต่ออัตโนมัติ)", " • ".join([*reasons[:2], "เทียบตัวเลขกับ CPU แล้ว"])
        elif used == "cpu_fallback":
            engine, hybrid_note = "CPU (VLM ออฟไลน์)", "VLM ไม่พร้อมใช้งานชั่วคราว จึงใช้ผลจาก CPU แทน"
        else:
            engine, hybrid_note = "CPU", "ความเสี่ยงต่ำ จึงไม่ต้องส่งต่อ VLM"

    facts = [("อ่านด้วย", engine), ("ใช้เวลา", f"{total_s:.2f} วินาที")]
    more = [("ไฟล์", f"{source_name} ({page.width}×{page.height} พิกเซล)"), ("ขั้นตอน", " • ".join(t_parts))]
    if doc_cls is not None:
        facts.insert(0, ("เอกสาร", doc_cls.label_th))
        more.insert(0, ("จำแนกจาก", " • ".join(doc_cls.signals) if doc_cls.signals else doc_cls.label_en))
        more.insert(1, ("โหมด", doc_cls.resolved_preset or preset_name))
    if hybrid_note:
        more.insert(-1, ("Hybrid", hybrid_note))
    pairs = lambda rows: "".join(f"<div><dt>{html.escape(k)}</dt><dd>{html.escape(v)}</dd></div>" for k, v in rows if v)
    banner_html = f"""
    <section class="pk-result" aria-label="สรุปผลการอ่าน">
      <div class="pk-verdict {level}">
        <span class="pk-verdict-icon" aria-hidden="true">{icon}</span>
        <div><strong>{html.escape(verdict)}</strong><p>{html.escape(note)}</p></div>
      </div>
      <dl class="pk-facts">{pairs(facts)}</dl>
      <details class="pk-more"><summary>รายละเอียดการอ่าน</summary><dl>{pairs(more)}</dl></details>
    </section>
    """

    # Full Audit tab HTML
    kpis = [
        ("บรรทัดทั้งหมด", str(n_lines), ""),
        ("บรรทัดตัวเลข", str(n_num), ""),
        ("จุดที่ควรตรวจ", str(n_mark), "ok" if n_mark == 0 else "warn"),
        ("ในนั้นเสี่ยงสูง", str(n_high), "ok" if n_high == 0 else "high"),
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

    entries = flag_index.entries if flag_index is not None else []
    if not entries and not page.audit_issues:
        issues_html = (
            '<div class="pk-card ok"><strong>✓ ไม่พบความผิดปกติหรือจุดเสี่ยงในหน้านี้</strong>'
            '<div class="pk-card-msg">ทุกตัวเลข จุดทศนิยม/ลูกน้ำ รูปแบบ Mod-11 และผลรวมผ่านเกณฑ์ Zero-Halu Audit</div></div>'
        )
        issue_count = 0
    elif entries:
        cards = []
        for e in entries:
            sev = "high" if e.severity == "high" else "medium"
            icon = "◆" if sev == "high" else "▲"
            bbox_s = ", ".join(str(int(round(v))) for v in e.bbox)
            kind_s = " • ".join(e.reasons[:2]) if e.reasons else "review"
            text_s = (
                f'<div class="pk-card-quote">ข้อความ: <code>{html.escape(e.text)}</code></div>'
                if e.text
                else ""
            )
            msg_s = " • ".join(e.messages[:2]) if e.messages else "ควรตรวจทาน"
            cands_s = ""
            if e.candidates:
                top_c = ", ".join(f"'{c[0]}' ({float(c[1]):.2f})" for c in e.candidates[:3])
                cands_s = f'<div class="pk-card-sub">ตัวเลือกอื่น: <code>{html.escape(top_c)}</code></div>'
            fix_s = (
                f'<div class="pk-fix">คำแนะนำปลอดภัย (Advisory): <code>{html.escape(str(e.suggested_fix))}</code></div>'
                if e.suggested_fix
                else ""
            )
            cards.append(
                f'<div class="pk-card {sev}">'
                f'<div class="pk-card-top">'
                f'<span class="pk-badge {sev}">#{e.num} {icon} {sev.upper()} • {html.escape(kind_s)}</span>'
                f'<span class="pk-mono">risk {e.risk_score:.2f} • bbox [{bbox_s}]</span>'
                f'</div>'
                f'{text_s}'
                f'<div class="pk-card-msg">{html.escape(msg_s)}</div>'
                f'{cands_s}{fix_s}'
                f'</div>'
            )
        issues_html = "".join(cards)
        issue_count = len(entries)
    else:
        issues_html = (
            '<div class="pk-card ok"><strong>✓ ไม่พบความผิดปกติหรือจุดเสี่ยงในหน้านี้</strong>'
            '<div class="pk-card-msg">ทุกตัวเลข จุดทศนิยม/ลูกน้ำ รูปแบบ Mod-11 และผลรวมผ่านเกณฑ์ Zero-Halu Audit</div></div>'
        )
        issue_count = 0

    audit_html = f"""
    <div class="pk-audit-wrap">
      <div class="pk-kpi-grid">{kpi_html}</div>
      {qr_section}
      <h4 class="pk-sub">รายการจุดแจ้งเตือน Zero-Halu Audit ({issue_count} จุด • {html.escape(preset_name)})</h4>
      <div class="pk-stack">{issues_html}</div>
    </div>
    """
    return banner_html, audit_html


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

    def _look(img, outline):
        """What the text says of the outline of a card (`Converter.look_at_outline`), as this engine reads it."""
        with _LOCK:
            conv = get_converter()
            use_recognizer(conv, rec_model_choice, enable_thai_lm)
            return conv.look_at_outline(img, outline)

    if is_auto:
        pre_route = route_document_pre(img_bgr, check_qr=True, **({"look": _look} if _ROUTER_LOOKS else {}))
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

    want_hybrid = rec_model_choice == REC_MODEL_HYBRID and _has_vlm()
    want_vlm_direct = rec_model_choice == REC_MODEL_VLM and _has_vlm()
    actual_is_vlm = False
    hybrid_info: dict | None = None

    def _run_cpu_once(*, force_audit: bool):
        conv = get_converter()
        use_recognizer(conv, rec_model_choice, enable_thai_lm)
        conv.cfg.reading_order = preset["reading_order"]
        conv.cfg.tables = preset["tables"]
        conv.cfg.table_cell_recovery = preset["cell_recovery"]
        conv.cfg.mobile_preprocess = preset["mobile_preprocess"]
        conv.cfg.audit = bool(force_audit or enable_audit or enable_dual_verifier)
        conv.tatr = _BASE_TATR if preset["tables"] else None
        conv.page_ori = _BASE_PAGE_ORI if enable_rotate else None
        if enable_dual_verifier:
            conv.verifier = get_dual_verifier()
            conv._verifier_label = "OpenThai2.2"
        else:
            conv.verifier = None
            conv._verifier_label = ""
        # The locked CPU converter is shared. Keep the review flags local to this request.
        previous = conv.cfg
        try:
            if "mode" in preset:
                conv.cfg = replace(previous, mode=preset["mode"])
            return conv.page(img_bgr, index=max(0, int(pdf_page_num) - 1))
        finally:
            conv.cfg = previous

    flat_bgr: np.ndarray | None = None      # the picture the CPU pass read, where that pass flattened a photo

    def _build_disp_bgr(page_obj, *, apply_lab_flatten: bool) -> np.ndarray:
        if flat_bgr is not None and getattr(page_obj, "flattened", False):
            return flat_bgr
        disp = img_bgr
        if preset["mobile_preprocess"]:
            from aksonocr_lite.mobile import flatten_illumination_lab, rectify_card_or_doc
            if getattr(page_obj, "rectified", page_obj.dewarped):
                disp, _ = rectify_card_or_doc(disp)
            if apply_lab_flatten:
                disp, _ = flatten_illumination_lab(disp)
        return upright(disp, page_obj)

    def _run_vlm_once(cpu_ref_page=None):
        if not _vlm_answers():       # a computer that sleeps would keep the visitor waiting for two minutes
            raise ConnectionError("the VLM does not answer")
        vlm_conv = get_vlm_converter()
        vlm_conv.cfg.rotate = bool(enable_rotate)
        vlm_conv.cfg.mobile_preprocess = bool(preset["mobile_preprocess"])
        vlm_conv.cfg.audit = bool(enable_audit)
        vlm_conv.cfg.audit_table_math = bool(enable_audit)
        vlm_conv.cfg.audit_glare = bool(enable_audit)
        vlm_conv.cfg.audit_slip_qr = bool(enable_audit)
        flat = {"cpu_ref_image": flat_bgr} if flat_bgr is not None else {}
        return vlm_conv.convert_image(img_bgr, page_num=max(1, int(pdf_page_num)), cpu_ref_page=cpu_ref_page, **flat)

    with _LOCK:
        if want_hybrid:
            # Stage 1: Fast CPU pass with Zero-Halu Audit telemetry
            cpu_page = _run_cpu_once(force_audit=True)
            flat_bgr = get_converter().picture(img_bgr, cpu_page) if getattr(cpu_page, "flattened", False) else None
            cpu_total_s = sum(float(v) for v in (cpu_page.timings or {}).values())
            esc = should_escalate_to_vlm(cpu_page)
            if esc.escalate:
                try:
                    # Stage 2: Escalate high-risk page to VLM + FREE numeric cross-check against cpu_page!
                    page = _run_vlm_once(cpu_ref_page=cpu_page)
                    page.timings["cpu"] = round(cpu_total_s, 4)
                    page.timings["total"] = round(float(page.timings.get("total", 0.0)) + cpu_total_s, 4)
                    actual_is_vlm = True
                    hybrid_info = {
                        "mode": "hybrid_auto",
                        "escalated": True,
                        "engine_used": "vlm",
                        "cpu_s": round(cpu_total_s, 3),
                        "decision": esc.to_dict(),
                    }
                except Exception as exc:  # noqa: BLE001
                    # Graceful fallback: never fail the request if VLM server is sleeping/offline/times out
                    page = cpu_page
                    actual_is_vlm = False
                    hybrid_info = {
                        "mode": "hybrid_auto",
                        "escalated": True,
                        "engine_used": "cpu_fallback",
                        "cpu_s": round(cpu_total_s, 3),
                        "fallback_reason": type(exc).__name__,
                        "decision": esc.to_dict(),
                    }
            else:
                page = cpu_page
                actual_is_vlm = False
                hybrid_info = {
                    "mode": "hybrid_auto",
                    "escalated": False,
                    "engine_used": "cpu",
                    "cpu_s": round(cpu_total_s, 3),
                    "decision": esc.to_dict(),
                }
            disp_bgr = _build_disp_bgr(page, apply_lab_flatten=not actual_is_vlm)
        elif want_vlm_direct:
            cpu_ref = None
            if enable_dual_verifier:
                c_cpu = get_converter()
                c_cpu.cfg.rotate = bool(enable_rotate)
                c_cpu.cfg.mobile_preprocess = bool(preset["mobile_preprocess"])
                c_cpu.cfg.tables = False
                c_cpu.cfg.audit = False
                c_cpu.tatr = None
                c_cpu.page_ori = _BASE_PAGE_ORI if enable_rotate else None
                use_recognizer(c_cpu, REC_MODEL_STOCK, enable_thai_lm)
                cpu_ref = c_cpu.page(img_bgr, index=max(0, int(pdf_page_num) - 1))
                flat_bgr = c_cpu.picture(img_bgr, cpu_ref) if getattr(cpu_ref, "flattened", False) else None
            try:
                page = _run_vlm_once(cpu_ref_page=cpu_ref)
            except Exception as exc:  # noqa: BLE001
                raise gr.Error(
                    f"ตอนนี้ใช้ VLM ไม่ได้ เลือก {_cpu_engines()[0]} แล้วกดอ่านอีกครั้ง"
                ) from exc
            actual_is_vlm = True
            disp_bgr = _build_disp_bgr(page, apply_lab_flatten=False)
        else:
            page = _run_cpu_once(force_audit=False)
            flat_bgr = get_converter().picture(img_bgr, page) if getattr(page, "flattened", False) else None
            actual_is_vlm = False
            disp_bgr = _build_disp_bgr(page, apply_lab_flatten=True)

        decoded_qrs: list[dict] = []
        if enable_audit and page.audit_summary.get("qr_codes_decoded", 0) > 0:
            _, decoded_qrs = audit_slip_and_qr(
                disp_bgr,
                [dict(text=l.text, bbox=l.bbox, char_confidence=l.char_confidence) for l in page.lines],
            )

    if pre_route is not None:
        page.timings["route"] = round(pre_route.elapsed_ms / 1000.0, 4)

    has_formal_table = "<table" in (page.markdown or "").lower()
    doc_cls = classify_document_post(page, pre_route=pre_route, decoded_qrs=decoded_qrs)
    if is_auto and pre_route and pre_route.reading_order == "auto":       # what is on the page decided, not the route
        effective_preset_label = PRESET_TABLE if has_formal_table else PRESET_SLIP if doc_cls.use_receipt_formatter else PRESET_GENERAL
    doc_cls.resolved_preset = effective_preset_label.split(" (")[0]

    flag_index = build_flag_index(page)
    overlay_rgb = _draw_overlay(disp_bgr, page, decoded_qrs, flag_index=flag_index, show_blocks=show_blocks)
    banner_html, audit_html = _render_status_and_audit_html(
        page,
        decoded_qrs,
        src_name,
        effective_preset_label,
        doc_cls=doc_cls,
        flag_index=flag_index,
        is_vlm=actual_is_vlm,
        hybrid_info=hybrid_info,
    )
    want_receipt_fmt = not has_formal_table and (doc_cls.use_receipt_formatter if is_auto else preset["reading_order"] == "rows")
    if actual_is_vlm:
        if want_receipt_fmt:
            doc_preview_html, raw_text = render_vlm_receipt_html(page, flag_index)
        else:
            raw_text = pipe_tables(page.markdown) or "(ไม่พบข้อความในหน้านี้)"
            doc_preview_html = render_blocks_html(page, flag_index)
    elif want_receipt_fmt:
        doc_preview_html, raw_text = render_receipt_rows_html(
            page,
            flag_index,
            sort_rows_fn=_sort_lines_rows_only,
            filter_lines_fn=_filter_thai_id_portrait_noise,
        )
    else:
        raw_text = pipe_tables(page.markdown) or "(ไม่พบข้อความในหน้านี้)"
        doc_preview_html = render_blocks_html(page, flag_index)
    out_dict = page.to_dict()
    out_dict["document_classification"] = doc_cls.to_dict()
    if hybrid_info is not None:
        out_dict["hybrid_routing"] = hybrid_info
    json_text = json.dumps(out_dict, ensure_ascii=False, indent=2)
    return overlay_rgb, banner_html, doc_preview_html, audit_html, raw_text, json_text


def _is_sample(image_path: str | None) -> bool:
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).digest()
    return bool(image_path) and digest(image_path) in {digest(p) for p in SAMPLES_DIR.glob("*.png")}


def _reader(source: str):
    """`run_ocr` for the site's button ("web") or for its samples and API ("api"), with the reading counted.

    Only the button passes `contribute`: who calls the API has not seen the box, so nothing of theirs is kept.
    """
    def read(image_path, pdf_file, pdf_page_num, preset_name, rec_model_choice, enable_audit, enable_rotate, enable_thai_lm,
             enable_dual_verifier, show_blocks, contribute=False):
        args = (image_path, pdf_file, pdf_page_num, preset_name, rec_model_choice, enable_audit, enable_rotate, enable_thai_lm,
                enable_dual_verifier, show_blocks)
        if not site_data.enabled() or not (image_path or pdf_file):
            return run_ocr(*args)
        sample = not pdf_file and _is_sample(image_path)
        count = dict(source="sample" if sample else f"{source}_{'pdf' if pdf_file else 'image'}", engine=rec_model_choice)
        start = time.perf_counter()
        try:
            result = run_ocr(*args)
        except Exception as exc:
            site_data.count_read(seconds=time.perf_counter() - start, error=type(exc.__cause__ or exc).__name__, **count)
            raise
        seconds = time.perf_counter() - start
        reading = json.loads(result[-1])
        kept = False
        if contribute and not sample:
            # Written anew from the pixels: the visitor's file can hold a place, a name and the other pages of a PDF
            ok, jpeg = cv2.imencode(".jpg", _load_bgr_page(image_path, pdf_file, pdf_page_num)[0], [cv2.IMWRITE_JPEG_QUALITY, 95])
            kept = ok and site_data.keep_page(jpeg.tobytes(), reading)
        site_data.count_read(seconds=seconds, reading=reading, contributed=kept, **count)
        if kept:
            gr.Info("เก็บหน้านี้ไว้ปรับปรุงการอ่านแล้ว ขอบคุณครับ", duration=4)
        return result
    return read


def _count_visit(request: gr.Request) -> None:
    address = request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (request.client.host if request.client else "")
    site_data.count_visit(address, request.headers.get("user-agent", ""))


EMPTY_BANNER_HTML = """
<section class="pk-empty-state">
  <div class="pk-slip" aria-hidden="true">
    <p><span class="ok">รวมเป็นเงิน</span><span class="ok">18,200.50</span></p>
    <p><span class="ok">ภาษีมูลค่าเพิ่ม 7%</span><span class="warn">1,274.04<b>#1</b></span></p>
    <p><span class="ok">รวมทั้งสิ้น</span><span class="ok">19,474.54</span></p>
  </div>
  <div class="pk-empty-text">
    <h2>วางเอกสาร<br>แล้วดูว่าตรงไหนควรตรวจ</h2>
    <p>ระบบแยกประเภทเอกสาร อ่านข้อความกับตาราง และตรวจตัวเลขซ้ำ 5 ชั้น จุดที่ไม่มั่นใจจะมีหมายเลขเดียวกันทั้งบนภาพและในข้อความ</p>
  </div>
</section>
"""

EMPTY_DOC_HTML = '<div class="pk-empty-audit">ยังไม่มีข้อความ เลือกเอกสารแล้วกด “อ่านเอกสาร”</div>'

EMPTY_AUDIT_HTML = '<div class="pk-empty-audit">ยังไม่มีผลตรวจ เลือกเอกสารแล้วกด “อ่านเอกสาร”</div>'

OVERLAY_LEGEND_HTML = """
<div class="pk-legend" role="note" aria-label="คำอธิบายสีกรอบพิกัด">
  <span><i class="pk-dot ok" aria-hidden="true">●</i>มั่นใจสูง</span>
  <span><i class="pk-dot warn" aria-hidden="true">▲</i>ควรตรวจ</span>
  <span><i class="pk-dot high" aria-hidden="true">◆</i>เสี่ยงสูง</span>
  <span><i class="pk-dot qr" aria-hidden="true">■</i>Thai QR</span>
</div>
"""

# Outside the stylesheet, as Gradio limits that one to what stands inside its own frame.
# The site opens light whatever the computer is set to; "Settings" at the foot of the page still offers dark.
HEAD_HTML = """
<style>
  .gradio-container { max-width: 1440px !important; padding: 0 !important; overflow: clip !important; }
  .gradio-container .main.app { padding: 4px clamp(12px, 3vw, 32px) 24px !important; }
  .gradio-container .html-container { padding: 0 !important; }
  /* Gradio's own colours for code are about 2:1 on white; darkened they are all above 4.5:1 */
  body:not(.dark) .gradio-container .cm-content { filter: brightness(0.6); }
  .gradio-container :is(a, button, summary, input, [tabindex]):focus-visible { outline: 3px solid var(--pk-leaf); outline-offset: 2px; }
</style>
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Thai+Looped:wght@400;600&display=swap">
<script>
(() => {
  const url = new URL(window.location.href);
  if (url.searchParams.has("__theme")) return;          // chosen under "Settings" at the foot of the page
  url.searchParams.set("__theme", "light");
  // Gradio has gone by the computer's setting before this runs: on a dark one it must start over to be light throughout
  if (window.matchMedia("(prefers-color-scheme: dark)").matches) window.location.replace(url);
  else window.history.replaceState(window.history.state, "", url);
})();
</script>
"""

CUSTOM_CSS = """
:root {
  --pk-paper: #ffffff; --pk-pane: #eef5f0; --pk-desk: #e3ece6;
  --pk-ink: #12241b; --pk-soft: #4b5f54; --pk-line: #d5e0d9; --pk-edge: #768b80;
  --pk-leaf: #0a6b47; --pk-leaf-deep: #07513a; --pk-on-leaf: #ffffff; --pk-sprout: #dcf3e4;
  --pk-warn: #8a5200; --pk-warn-line: #c97f00; --pk-warn-fill: #fff0c7;
  --pk-high: #a3201a; --pk-high-line: #d93a2b; --pk-high-fill: #ffe3df;
  --pk-qr: #0e7490; --pk-low: #56665d;
  --pk-read: "IBM Plex Sans Thai Looped", "Noto Sans Thai Looped", "Thonburi", "Leelawadee UI", sans-serif;
  color-scheme: light; accent-color: var(--pk-leaf);
}
.dark {
  --pk-paper: #101a15; --pk-pane: #17241d; --pk-desk: #0b130f;
  --pk-ink: #e6f0ea; --pk-soft: #a3b5ab; --pk-line: #2b3b32; --pk-edge: #6d8277;
  --pk-leaf: #3fbf87; --pk-leaf-deep: #7fdcb2; --pk-on-leaf: #06281a; --pk-sprout: #163a2a;
  --pk-warn: #ffd37a; --pk-warn-fill: #3f2f0c; --pk-high: #ffb3aa; --pk-high-fill: #47201c; --pk-qr: #67d3ea; --pk-low: #a3b5ab;
  color-scheme: dark;
}

/* Head of the page */
.pk-header { display: flex; align-items: center; gap: 12px; padding: 18px 0 14px; }
.pk-logo { width: 42px; height: 42px; flex: none; }
.pk-logo .page { fill: var(--pk-leaf); }
.pk-logo .leaf { fill: #c9f0b4; stroke: var(--pk-leaf); stroke-width: 1.6; stroke-linecap: round; }
.pk-title { margin: 0; font-size: 1.32rem; font-weight: 700; line-height: 1.2; color: var(--pk-ink); }
.pk-tagline { margin: 2px 0 0; font-size: 0.9rem; color: var(--pk-soft); }
.pk-links { margin-left: auto; display: flex; gap: 20px; font-size: 0.9rem; }
.pk-links a, .pk-footer a { padding: 0; color: var(--pk-leaf); font-weight: 600; text-decoration: none; }
.pk-links a:hover, .pk-footer a:hover { text-decoration: underline; text-underline-offset: 4px; }

/* Left: what to read. It stays in view beside a long result */
.pk-side { background: var(--pk-pane); border-radius: 20px; padding: 16px !important; gap: 14px !important; }
.pk-side .block { border-radius: 12px; }
.pk-side:has(.block.fullscreen) { z-index: 1000; }           /* staying in view makes it a layer of its own, under the result: an enlarged picture has to lift it */
@media (min-width: 900px) { .pk-side { align-self: flex-start; } }
@media (min-width: 900px) and (min-height: 880px) {          /* not with the settings open: they would reach below the window */
  .pk-side:not(:has(.pk-adv [data-testid="accordion-content"]:not([style*="none"]))) { position: sticky; top: 16px; }
}
.pk-contribute { background: transparent !important; border: 0 !important; padding: 0 2px !important; overflow: visible !important; }
.pk-contribute label span { font-size: 0.92rem; font-weight: 600; color: var(--pk-ink); }
.pk-contribute label + * { margin-top: 4px; font-size: 0.84rem; line-height: 1.55; color: var(--pk-soft); }
.pk-run-btn { min-height: 52px !important; font-size: 1.05rem !important; font-weight: 600 !important; }
.pk-engine-radio { background: transparent !important; border: 0 !important; padding: 0 !important; }
.pk-engine-radio .wrap {
  display: grid !important; grid-template-columns: repeat(auto-fit, minmax(118px, 1fr)) !important; gap: 4px !important;
  padding: 4px; border-radius: 12px; background: var(--pk-desk);
}
.pk-engine-radio label { justify-content: center; white-space: nowrap; border-radius: 9px !important; }
.pk-engine-radio label span { margin: 0 !important; }
.pk-engine-radio label input { position: absolute; opacity: 0; pointer-events: none; }
.pk-engine-radio label:has(input:focus-visible) { outline: 3px solid var(--pk-leaf); outline-offset: 2px; }
.pk-engine-radio label:has(input:disabled) { opacity: 0.45; cursor: not-allowed; }
.pk-engine-radio label:has(input:disabled):hover { background: transparent !important; }
.pk-auto-hint { font-size: 0.84rem; line-height: 1.55; color: var(--pk-soft); margin: -4px 2px 0; }
.pk-section-label { font-size: 0.9rem; font-weight: 600; color: var(--pk-ink); margin: 4px 2px -6px; }
.pk-sample-row { gap: 10px !important; flex-wrap: nowrap !important; }
.pk-sample-row button {
  flex-direction: column; gap: 8px !important; min-width: 0 !important; padding: 8px 8px 10px !important;
  font-size: 0.86rem !important; font-weight: 600 !important; white-space: nowrap;
}
.pk-sample-row button img { width: 100% !important; height: 74px !important; margin: 0 !important; object-fit: cover; object-position: top; border-radius: 4px; border: 1px solid var(--pk-line); }
.pk-adv { overflow: visible !important; background: transparent !important; border: 0 !important; border-top: 1px solid var(--pk-line) !important; border-radius: 0 !important; padding: 0 !important; }
.pk-adv > button.label-wrap { padding: 12px 2px 4px !important; font-size: 0.92rem !important; font-weight: 600 !important; color: var(--pk-ink) !important; }

/* Before the first page: a slip of paper with the marks the reader puts on it */
.pk-main:has(.pk-empty-state) > .tabs { display: none; }
.pk-empty-state { display: grid; grid-template-columns: minmax(300px, 1.1fr) 1fr; gap: 40px; align-items: center; min-height: min(560px, 70vh); padding: 32px; border-radius: 20px; background: var(--pk-desk); }
.pk-slip { padding: 34px 30px 38px; background: #ffffff; color: #12241b; border-radius: 3px; box-shadow: 0 1px 1px rgb(18 36 27 / 0.12), 0 18px 36px -14px rgb(18 36 27 / 0.32); rotate: -1.6deg; font-family: var(--pk-read); font-size: 1.08rem; }
.pk-empty-state .pk-slip :is(p, span) { color: #12241b; }
.pk-slip p { display: flex; justify-content: space-between; gap: 18px; margin: 0; padding: 9px 0; }
.pk-slip p + p { border-top: 1px dotted #a9b8af; }
.pk-slip span { position: relative; white-space: nowrap; padding: 1px 7px; border-radius: 3px; font-variant-numeric: tabular-nums; box-shadow: inset 0 0 0 1.5px #23a06d; background: rgb(35 160 109 / 0.08); }
.pk-slip .warn { box-shadow: inset 0 0 0 2px #c97f00; background: #fff0c7; }
.pk-slip b { position: absolute; right: -12px; top: -15px; padding: 0 7px; border-radius: 999px; background: #c97f00; color: #241600; font-size: 0.78rem; line-height: 1.6; }
.pk-empty-text h2 { margin: 0 0 12px; font-size: clamp(1.45rem, 2.1vw, 2rem); font-weight: 700; line-height: 1.35; text-wrap: balance; color: var(--pk-ink); }
.pk-empty-text p { margin: 0; max-width: 44ch; line-height: 1.75; color: var(--pk-soft); }
.pk-empty-audit, .pk-empty-doc { padding: 32px 16px; text-align: center; color: var(--pk-soft); }

/* What came out: the verdict first */
.pk-result { display: grid; grid-template-columns: auto 1fr; gap: 14px 32px; align-items: center; padding: 4px 0 8px; }
.pk-verdict { display: flex; align-items: center; gap: 14px; }
.pk-verdict strong { display: block; font-size: 1.32rem; font-weight: 700; line-height: 1.3; color: var(--pk-ink); }
.pk-verdict p { margin: 2px 0 0; font-size: 0.9rem; color: var(--pk-soft); }
.pk-verdict-icon { flex: none; display: grid; place-items: center; width: 46px; height: 46px; border-radius: 50%; font-size: 1.25rem; font-weight: 700; background: var(--pk-pane); color: var(--pk-soft); }
.pk-verdict.ok .pk-verdict-icon { background: var(--pk-sprout); color: var(--pk-leaf); }
.pk-verdict.warn .pk-verdict-icon { background: var(--pk-warn-fill); color: var(--pk-warn); }
.pk-verdict.high .pk-verdict-icon { background: var(--pk-high-fill); color: var(--pk-high); }
.pk-facts { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 10px 26px; margin: 0; }
.pk-facts dt, .pk-more dt { font-size: 0.8rem; color: var(--pk-soft); }
.pk-facts dd { margin: 0; font-size: 0.94rem; font-weight: 600; color: var(--pk-ink); overflow-wrap: anywhere; }
.pk-more { grid-column: 1 / -1; font-size: 0.88rem; }
.pk-more summary { width: fit-content; cursor: pointer; color: var(--pk-leaf); font-weight: 600; }
.pk-more dl { display: grid; gap: 8px; margin: 10px 0 2px; padding: 14px 16px; border-radius: 12px; background: var(--pk-pane); }
.pk-more dl > div { display: grid; grid-template-columns: 90px 1fr; gap: 12px; }
.pk-more dd { margin: 0; color: var(--pk-ink); }

/* Tabs */
.pk-main .tabs button[role="tab"], .pk-side .tabs button[role="tab"] { font-size: 0.96rem; font-weight: 600; color: var(--pk-soft); }
.pk-main .tabs button[role="tab"][aria-selected="true"], .pk-side .tabs button[role="tab"][aria-selected="true"] { color: var(--pk-leaf-deep) !important; }
.pk-page, .pk-page .image-container, .pk-page .image-frame { background: var(--pk-desk) !important; }
.pk-page { border: 0 !important; }
.pk-legend { display: flex; flex-wrap: wrap; gap: 6px 20px; padding: 8px 2px 0; font-size: 0.86rem; color: var(--pk-soft); }
.pk-dot { font-style: normal; margin-right: 6px; }
.pk-dot.ok { color: #15915f; } .pk-dot.warn { color: #c47a00; } .pk-dot.high { color: var(--pk-high-line); } .pk-dot.qr { color: var(--pk-qr); }

/* The text as read. Looped letters: a reader has to tell ค from ด and ถ from ก */
.pk-md-box { padding: 4px 2px; }
.pk-doc-view { font-family: var(--pk-read); font-size: 1rem; line-height: 1.85; color: var(--pk-ink); padding: 10px 4px; }
.pk-doc-view > :not(.pk-tbl-wrap) { max-width: 78ch; }
.pk-doc-h { margin: 18px 0 6px; font-weight: 600; line-height: 1.5; color: var(--pk-ink); }
.pk-doc-para { margin: 0 0 12px; }
.pk-doc-meta { margin: 4px 0; font-size: 0.9rem; color: var(--pk-soft); }
.pk-line { margin: 2px 0; }
.pk-gap { padding-right: 0.9em; }
.pk-tbl-wrap { overflow-x: auto; margin: 16px 0; }
.pk-md-box table { width: 100%; margin: 0; border-collapse: collapse; font-size: 0.96rem; line-height: 1.6; }
.pk-md-box th, .pk-md-box td { padding: 10px 14px; border: 1px solid var(--pk-line); vertical-align: top; }
.pk-md-box th { background: var(--pk-pane); color: var(--pk-ink); font-weight: 600; text-align: center; vertical-align: middle; }
.pk-md-box tr:hover > td { background: color-mix(in oklab, var(--pk-pane) 55%, var(--pk-paper)); }
.pk-md-box td.pk-num { text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }
.pk-md-box td.pk-td-med, .pk-md-box th.pk-td-med { background: color-mix(in oklab, var(--pk-warn-fill) 45%, var(--pk-paper)); }
.pk-md-box td.pk-td-high, .pk-md-box th.pk-td-high { background: color-mix(in oklab, var(--pk-high-fill) 45%, var(--pk-paper)); }
.pk-tbl-notes { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; font-size: 0.88rem; }

/* Marks in the text. The number is the one on the picture; it is left out when the text is copied */
.pk-hl-bar { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 4px 16px; padding: 10px 14px; border-radius: 10px; font-size: 0.88rem; background: var(--pk-pane); color: var(--pk-ink); }
.pk-hl-bar-tip { color: var(--pk-soft); }
.pk-sum-high { color: var(--pk-high); font-weight: 600; } .pk-sum-med { color: var(--pk-warn); font-weight: 600; }
.pk-hl { position: relative; display: inline; }
.pk-hl-txt { padding: 1px 3px; border-radius: 3px 3px 0 0; }
.pk-hl-med .pk-hl-txt { background: var(--pk-warn-fill); border-bottom: 2px solid var(--pk-warn-line); }
.pk-hl-high .pk-hl-txt { background: var(--pk-high-fill); border-bottom: 2px solid var(--pk-high-line); }
.pk-hl-tag {
  user-select: none; -webkit-user-select: none; display: inline-flex; align-items: center; gap: 3px; margin-left: 5px; padding: 0 8px;
  height: 22px; border: 1px solid transparent; border-radius: 999px; font: 600 0.76rem/1 var(--font); white-space: nowrap; vertical-align: middle; cursor: pointer;
}
.pk-hl-med .pk-hl-tag { background: var(--pk-warn-fill); color: var(--pk-warn); border-color: var(--pk-warn-line); }
.pk-hl-high .pk-hl-tag { background: var(--pk-high-fill); color: var(--pk-high); border-color: var(--pk-high-line); }
.pk-hl-tag:hover { filter: brightness(0.95); }
.pk-tip[popover] {
  user-select: none; -webkit-user-select: none; position: fixed; inset: auto 0 20px 0; margin: 0 auto; width: min(420px, calc(100vw - 32px));
  padding: 16px 18px; border: 1px solid var(--pk-line); border-top: 4px solid var(--pk-warn-line); border-radius: 12px;
  background: var(--pk-paper); color: var(--pk-ink); box-shadow: 0 20px 44px -12px rgb(18 36 27 / 0.38); font: 400 0.9rem/1.6 var(--font); text-align: left;
}
.pk-tip.pk-tip-high[popover] { border-top-color: var(--pk-high-line); }
.pk-tip-head { display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 6px; }
.pk-tip-kinds { display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 6px; }
.pk-tip-kind { padding: 1px 8px; border-radius: 6px; font-size: 0.8rem; background: var(--pk-pane); }
.pk-tip-msg { margin-bottom: 4px; }
.pk-tip-risk, .pk-tip-sub { font-size: 0.82rem; color: var(--pk-soft); }
.pk-fix, .pk-tip-fix { display: inline-block; margin-top: 6px; padding: 3px 10px; border-radius: 6px; background: var(--pk-sprout); color: var(--pk-leaf-deep); font-size: 0.88rem; font-weight: 600; }

/* Audit tab */
.pk-kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); margin: 10px 0 18px; border-block: 1px solid var(--pk-line); }
.pk-kpi { padding: 14px 16px; }
.pk-kpi + .pk-kpi { border-left: 1px solid var(--pk-line); }
.pk-kpi-v { font-size: 1.5rem; font-weight: 700; line-height: 1.2; font-variant-numeric: tabular-nums; color: var(--pk-ink); }
.pk-kpi-v.ok { color: var(--pk-leaf); } .pk-kpi-v.warn { color: var(--pk-warn); } .pk-kpi-v.high { color: var(--pk-high); }
.pk-kpi-l { margin-top: 2px; font-size: 0.86rem; color: var(--pk-soft); }
.pk-sub { margin: 18px 0 8px; font-size: 1rem; font-weight: 600; color: var(--pk-ink); }
.pk-stack { display: flex; flex-direction: column; }
.pk-card { padding: 14px 2px; border-top: 1px solid var(--pk-line); }
.pk-card-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }
.pk-badge { padding: 2px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; background: var(--pk-pane); color: var(--pk-low); }
.pk-badge.ok { background: var(--pk-sprout); color: var(--pk-leaf-deep); }
.pk-badge.medium { background: var(--pk-warn-fill); color: var(--pk-warn); }
.pk-badge.high { background: var(--pk-high-fill); color: var(--pk-high); }
.pk-card-quote { font-family: var(--pk-read); }
.pk-card-sub, .pk-mono { font-size: 0.82rem; color: var(--pk-soft); }

.pk-footer { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 6px 24px; margin-top: 28px; padding-top: 14px; border-top: 1px solid var(--pk-line); font-size: 0.88rem; color: var(--pk-soft); }

@media (max-width: 900px) {
  .pk-empty-state { grid-template-columns: minmax(0, 1fr); gap: 28px; min-height: 0; padding: 28px 20px; }
  .pk-result { grid-template-columns: 1fr; }
  .pk-facts { justify-content: flex-start; }
}
@media (max-width: 520px) {
  .pk-links { flex-direction: column; gap: 2px; text-align: right; font-size: 0.84rem; }
  .pk-tagline { font-size: 0.84rem; text-wrap: balance; }
  .pk-links a { white-space: nowrap; }
  .pk-page:not(.fullscreen) { height: 440px !important; }
  .pk-side { padding: 12px !important; border-radius: 16px; }
  .pk-engine-radio .wrap { grid-template-columns: repeat(auto-fit, minmax(84px, 1fr)) !important; }
  .pk-engine-radio label { padding: 9px 4px !important; }
  .pk-slip { padding: 24px 18px 26px; font-size: 0.98rem; }
  .pk-kpi-grid { grid-template-columns: 1fr 1fr; }
  .pk-kpi:nth-child(odd) { border-left: 0; }
  .pk-md-box th, .pk-md-box td { padding: 8px 10px; }
  .pk-md-box td:not(.pk-num, :empty) { min-width: 8em; }          /* the table scrolls sideways; its words stay whole */
}
@media (forced-colors: active) {
  .pk-side, .pk-slip, .pk-hl-tag, .pk-badge, .pk-verdict-icon, .pk-tip[popover] { border: 1px solid CanvasText; }
  .pk-slip span { outline: 1px solid CanvasText; }
  .pk-hl-txt { text-decoration: underline; }
}
"""


def build_theme() -> gr.themes.ThemeClass:
    """Light and quiet: white paper, dark green ink, one green button. The colours are the tokens at the top of CUSTOM_CSS."""
    both = lambda **kw: {k + dark: v for k, v in kw.items() for dark in ("", "_dark")}
    return gr.themes.Base(
        primary_hue=gr.themes.colors.emerald,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Anuphan"), "system-ui", "-apple-system", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "IBM Plex Sans Thai Looped", "ui-monospace", "monospace"],
    ).set(
        **both(
            body_background_fill="var(--pk-paper)", body_text_color="var(--pk-ink)", body_text_color_subdued="var(--pk-soft)",
            background_fill_primary="var(--pk-paper)", background_fill_secondary="var(--pk-pane)",
            border_color_primary="var(--pk-line)", border_color_accent="var(--pk-leaf)", color_accent_soft="var(--pk-sprout)",
            block_background_fill="var(--pk-paper)", block_border_color="var(--pk-line)", block_border_width="1px", block_shadow="none",
            block_label_background_fill="transparent", block_label_border_width="0px", block_label_text_color="var(--pk-soft)",
            block_title_text_color="var(--pk-ink)", input_background_fill="var(--pk-paper)", input_border_color="var(--pk-edge)",
            input_border_color_focus="var(--pk-leaf)", checkbox_background_color="var(--pk-paper)", checkbox_border_color="var(--pk-edge)",
            checkbox_background_color_selected="var(--pk-leaf)", checkbox_border_color_selected="var(--pk-leaf)",
            checkbox_label_background_fill="transparent", checkbox_label_background_fill_hover="var(--pk-paper)",
            checkbox_label_background_fill_selected="var(--pk-paper)", checkbox_label_border_color="transparent",
            checkbox_label_border_color_selected="var(--pk-leaf)", checkbox_label_border_width="1px", checkbox_label_shadow="none",
            checkbox_label_text_color="var(--pk-ink)", checkbox_label_text_color_selected="var(--pk-leaf-deep)",
            button_primary_background_fill="var(--pk-leaf)", button_primary_background_fill_hover="var(--pk-leaf-deep)",
            button_primary_border_color="transparent", button_primary_text_color="var(--pk-on-leaf)",
            button_secondary_background_fill="var(--pk-paper)", button_secondary_background_fill_hover="var(--pk-sprout)",
            button_secondary_border_color="var(--pk-line)", button_secondary_text_color="var(--pk-ink)",
            link_text_color="var(--pk-leaf)", link_text_color_hover="var(--pk-leaf-deep)", code_background_fill="var(--pk-pane)",
        ),
        block_radius="12px", container_radius="12px", input_radius="8px", button_large_radius="12px", button_medium_radius="10px",
        button_small_radius="10px", block_title_text_size="0.86rem", block_title_text_weight="600", block_title_padding="0 0 6px 0",
        checkbox_label_padding="9px 11px", checkbox_label_text_size="0.86rem", checkbox_label_text_weight="600",
    )


VLM_ENGINES = [REC_MODEL_HYBRID, REC_MODEL_VLM]
# Gradio can switch off a whole row of radio buttons, not single ones
SET_VLM_BUTTONS_JS = f"""on => {{
    for (const input of document.querySelectorAll(".pk-engine-radio input")) {{
        const label = input.closest("label");
        if (!{json.dumps(VLM_ENGINES, ensure_ascii=False)}.includes(label.textContent.trim())) continue;
        input.disabled = !on;
        label.title = on ? "" : "ตอนนี้ VLM ปิดอยู่";
    }}
}}"""


def _engine_hint(vlm: bool) -> str:
    text = "แยกสลิป บัตร ตาราง และเอกสารหลายคอลัมน์ให้เอง พร้อมตรวจตัวเลขซ้ำ"
    if vlm:
        text = "Hybrid Auto อ่านด้วย CPU ก่อน แล้วส่งเฉพาะหน้าที่เสี่ยงสูงให้ VLM อ่านซ้ำพร้อมเทียบตัวเลข"
    elif _has_vlm():
        text = "ตอนนี้ VLM ปิดอยู่ เว็บจึงอ่านด้วย CPU"
    return f'<div class="pk-auto-hint">{text}</div>'


def _offer_vlm():
    """For a visitor who opens the page: the engines that need the VLM can be picked, and Hybrid Auto is, only while it answers."""
    on = _vlm_answers()
    return on, gr.update(value=REC_MODEL_HYBRID) if on else gr.skip(), _engine_hint(on)


def build_demo() -> gr.Blocks:
    # Uploads and results go an hour after they were made; without this Gradio keeps them until the server is set up anew
    with gr.Blocks(title="PruksaOCR — Verifiable, Zero-Hallucination Thai OCR", delete_cache=(600, 3600)) as demo:
        gr.HTML(
            """
            <header class="pk-header">
              <svg class="pk-logo" viewBox="0 0 40 40" aria-hidden="true">
                <path d="M8 4h16l8 8v16a8 8 0 0 1-8 8H16a8 8 0 0 1-8-8z" class="page"/>
                <path d="M14 29c0-9 4-14 13-15 0 9-4 14-13 15zm0 0 6-7" class="leaf"/>
              </svg>
              <div>
                <h1 class="pk-title">PruksaOCR</h1>
                <p class="pk-tagline">อ่านเอกสารไทย พร้อมชี้จุดที่ควรตรวจ</p>
              </div>
              <nav class="pk-links" aria-label="ลิงก์โครงการ">
                <a href="https://github.com/Genius-Tree/PruksaOCR/blob/main/BENCHMARKS.md" target="_blank" rel="noopener">ผลทดสอบ 90.0%</a>
                <a href="https://github.com/Genius-Tree/PruksaOCR" target="_blank" rel="noopener">GitHub</a>
              </nav>
            </header>
            """
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=330, elem_classes=["pk-side"]):
                with gr.Tabs():
                    with gr.Tab("รูปภาพ"):
                        img_in = gr.Image(
                            type="filepath",
                            show_label=False,
                            height=250,
                            placeholder="วางรูปที่นี่ หรือคลิกเพื่อเลือกไฟล์",
                        )
                    with gr.Tab("ไฟล์ PDF"):
                        pdf_in = gr.File(
                            file_types=[".pdf"],
                            type="filepath",
                            label="เลือกไฟล์ PDF",
                        )
                        pdf_page = gr.Number(
                            value=1,
                            minimum=1,
                            precision=0,
                            label="หน้า PDF (เริ่มจาก 1)",
                        )

                contribute_in = None
                if site_data.enabled():
                    contribute_in = gr.Checkbox(
                        value=True,
                        label="ร่วมพัฒนา: ให้เก็บหน้านี้ไว้ปรับปรุงการอ่าน",
                        info="เก็บภาพหน้าที่อ่านกับข้อความที่ได้ ถ้าเป็นเอกสารส่วนตัว ให้เอาเครื่องหมายออกก่อนกดอ่าน",
                        container=False,
                        elem_classes=["pk-contribute"],
                    )

                run_btn = gr.Button(
                    "อ่านเอกสาร",
                    variant="primary",
                    size="lg",
                    elem_classes=["pk-run-btn"],
                )

                rec_model_in = gr.Radio(
                    choices=VLM_ENGINES * _has_vlm() + _cpu_engines(),
                    value=_cpu_engines()[0],       # until the VLM has answered: see `_offer_vlm`
                    label="เอนจิน OCR",
                    container=False,
                    elem_classes=["pk-engine-radio"],
                )
                hint = gr.HTML(_engine_hint(False))
                vlm_on = gr.Checkbox(value=False, visible=False)

                gr.HTML('<div class="pk-section-label">หรือลองด้วยเอกสารตัวอย่าง</div>')
                with gr.Row(elem_classes=["pk-sample-row"]):
                    ex_inv_btn = gr.Button("ใบแจ้งหนี้", icon=SAMPLES_DIR / "invoice.png", variant="secondary", size="sm")
                    ex_slip_btn = gr.Button("สลิป QR", icon=SAMPLES_DIR / "slip_qr.png", variant="secondary", size="sm")
                    ex_mc_btn = gr.Button("2 คอลัมน์", icon=SAMPLES_DIR / "multicolumn.png", variant="secondary", size="sm")

                with gr.Accordion("ตั้งค่าขั้นสูง", open=False, elem_classes=["pk-adv"]):
                    preset_in = gr.Dropdown(
                        choices=list(PRESETS.keys()),
                        value=PRESET_AUTO,
                        label="ประเภทเอกสาร (ค่าเริ่มต้น: อัตโนมัติ)",
                        info="เมื่อใช้ CPU โหมดเอกสารทั่วไป (standard) จะแสดงบริเวณใน JSON "
                             "เลือก table หรือ historical เพื่อเพิ่มข้อมูลตรวจสอบโดยคงข้อความเดิม",
                    )
                    with gr.Row():
                        audit_in = gr.Checkbox(value=True, label="Zero-Halu Audit (5 ชั้น)")
                        rotate_in = gr.Checkbox(value=True, label="หมุนภาพอัตโนมัติ")
                    with gr.Row():
                        thai_lm_in = gr.Checkbox(value=True, label="แก้คำไทย/อังกฤษ (CTC)")
                        blocks_in = gr.Checkbox(value=False, label="แสดงกรอบ Layout")
                    dual_in = gr.Checkbox(value=False, label="ตรวจซ้ำตัวเลข (Dual-Verifier)")

            with gr.Column(scale=8, min_width=420, elem_classes=["pk-main"]):
                banner_out = gr.HTML(value=EMPTY_BANNER_HTML)
                with gr.Tabs():
                    with gr.Tab("กรอบพิกัด"):
                        overlay_out = gr.Image(
                            type="numpy",
                            show_label=False,
                            height=560,
                            elem_classes=["pk-page"],
                        )
                        gr.HTML(OVERLAY_LEGEND_HTML)
                    with gr.Tab("ข้อความ & ตาราง"):
                        md_preview_out = gr.HTML(value=EMPTY_DOC_HTML, elem_classes=["pk-md-box"])
                    with gr.Tab("Audit"):
                        audit_out = gr.HTML(value=EMPTY_AUDIT_HTML)
                    with gr.Tab("Markdown"):
                        raw_md_out = gr.Code(language="markdown", show_label=False)
                    with gr.Tab("JSON"):
                        json_out = gr.Code(language="json", show_label=False)

        ocr_inputs = [img_in, pdf_in, pdf_page, preset_in, rec_model_in, audit_in, rotate_in, thai_lm_in, dual_in, blocks_in]
        ocr_outputs = [overlay_out, banner_out, md_preview_out, audit_out, raw_md_out, json_out]

        to_result = """() => {
            const result = document.querySelector(".pk-main");
            if (result && result.getBoundingClientRect().top > window.innerHeight / 2)
                result.scrollIntoView({behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"});
        }"""
        for btn in (run_btn, ex_inv_btn, ex_slip_btn, ex_mc_btn):
            btn.click(fn=None, js=to_result)
        # The button's own endpoint is private: the public one is `run_ocr` below, which keeps no page
        run_btn.click(
            fn=_reader("web"), inputs=ocr_inputs + ([contribute_in] if contribute_in else []), outputs=ocr_outputs,
            api_visibility="private",
        )
        if contribute_in:
            # A visitor who said no once is not asked to say it again on the next visit
            demo.load(fn=None, js="() => localStorage.getItem('pk-contribute') !== 'no'", outputs=contribute_in)
            contribute_in.input(fn=None, js="v => { localStorage.setItem('pk-contribute', v ? 'yes' : 'no'); }", inputs=contribute_in)
            demo.load(fn=_count_visit, api_visibility="private", show_progress="hidden")

        if _has_vlm():
            demo.load(fn=None, js=f"() => ({SET_VLM_BUTTONS_JS})(false)")
            demo.load(fn=_offer_vlm, outputs=[vlm_on, rec_model_in, hint], api_visibility="private", show_progress="hidden").then(
                fn=None, js=SET_VLM_BUTTONS_JS, inputs=vlm_on)

        # One-click sample chips: load image & immediately run Auto-Detect OCR
        def _load_sample(fname: str):
            return str(SAMPLES_DIR / fname), None, 1, PRESET_AUTO

        for btn, fname, visibility in (
            (ex_inv_btn, "invoice.png", "public"),
            (ex_slip_btn, "slip_qr.png", "private"),
            (ex_mc_btn, "multicolumn.png", "private"),
        ):
            btn.click(
                fn=lambda f=fname: _load_sample(f),
                inputs=[],
                outputs=[img_in, pdf_in, pdf_page, preset_in],
                api_visibility="private",
            ).then(
                fn=_reader("api"), inputs=ocr_inputs, outputs=ocr_outputs, api_visibility=visibility,
                api_name="run_ocr" if visibility == "public" else None,
            )

        counted = "<span>เว็บนี้นับจำนวนการใช้งาน โดยไม่เก็บชื่อไฟล์หรือที่อยู่ IP</span>" if site_data.enabled() else ""
        gr.HTML(
            f"""
            <footer class="pk-footer">
              <span>โอเพนซอร์ส (Apache-2.0) โดย <a href="https://github.com/Genius-Tree/PruksaOCR" target="_blank" rel="noopener">Genius-Tree</a></span>
              {counted}
              <a href="https://genius-tree.github.io/PruksaOCR/wasm.html" target="_blank" rel="noopener">ใช้แบบออฟไลน์ในเบราว์เซอร์</a>
            </footer>
            """
        )
    return demo


demo = build_demo()

if __name__ == "__main__":
    if site_data.enabled():       # a server of the site's own; elsewhere the folder may hold files of other Gradio programs
        site_data.clear_old_uploads(demo.GRADIO_CACHE, before=STARTED)
    # Pre-warm ONNX Runtime sessions + the language model in background so first visitor is instant
    if os.getenv("PRUKSAOCR_PREWARM", "1") == "1":
        def _prewarm() -> None:
            with _LOCK:
                get_page_rec(get_converter())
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
        kw["theme"] = build_theme()
    if "css" in launch_sig:
        kw["css"] = CUSTOM_CSS
    if "head" in launch_sig:
        kw["head"] = HEAD_HTML
    demo.launch(**kw)
