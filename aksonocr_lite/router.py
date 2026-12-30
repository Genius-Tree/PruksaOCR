"""Automatic Document-Type & Layout Router (Pre-OCR Visual + Post-OCR Semantic).

100% Commercial-Open (OpenCV Apache-2.0 + NumPy BSD + Python stdlib):
  Stage 1 (`route_document_pre`, ~5-20 ms):
    Fast visual/cryptographic routing before running heavy OCR:
      1. BOT Slip-Verify Mini-QR -> `bank_slip` (rows, tables=False, mobile_preprocess=False)
      2. Card / tilted document 4-pt quad (`card_outline`) -> `id_card` / `mobile_photo`
         (mobile_preprocess=True, rows; enables tables if a wired grid is present inside the rectified doc, and on
         `mobile_photo` also without one where the rows come out as printed: tables="sure").
         Not where cutting it out would lose text; and a sheet with small print is no card -> `sheet_photo`, read whole
      3. PromptPay QR (non-table) or narrow mobile screenshot -> `slip_receipt` (rows, tables=False); camera surround
         -> `slip_receipt` (auto, tables="sure"), which is as often a photographed page as a receipt: what is on it decides
      4. Strong wired table grid -> `table` (rows, tables=True, cell_recovery=True)
      5. Clean flat document -> `auto_layout` (lets PP-DocLayoutV4 decide table-rows vs multi-column D2RO
         in a single pass with zero extra neural inference)

  Stage 2 (`classify_document_post`, <1 ms):
    Deterministic, explainable document classification across both CPU and VLM `Page` outputs:
      `thai_id_card` | `bank_slip` | `receipt` | `invoice_table` | `multicolumn_doc` | `mobile_card` | `general_doc`
    Also tells the presentation layer whether borderless receipt/slip/ID row+3col formatting should be applied.
"""
from __future__ import annotations

import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

from . import schema
from .audit import _THAI_TO_ARABIC, validate_thai_13digit_id
from .mobile import card_outline, cut_out
from .slip_audit import detect_and_decode_qrs

DOC_TYPE_LABELS: dict[str, tuple[str, str]] = {
    "thai_id_card": ("บัตรประจำตัวประชาชน", "Thai National ID Card"),
    "bank_slip": ("สลิปโอนเงิน", "Bank Transfer Slip"),
    "receipt": ("ใบเสร็จรับเงิน / POS", "POS Receipt"),
    "invoice_table": ("ตารางบัญชี / ใบแจ้งหนี้", "Invoice / Accounting Table"),
    "multicolumn_doc": ("เอกสารหลายคอลัมน์", "Multi-Column Document"),
    "mobile_card": ("ภาพถ่ายบัตร / เอกสารมือถือ", "Mobile Card / Photo"),
    "general_doc": ("เอกสารทั่วไป", "General Document"),
}

_TEXT_COL_LABELS = {"text", "paragraph_title", "doc_title", "list"}
_VLM_RECEIPT_ITEM_RE = re.compile(r"^(\d{1,3})\s+(.+?)\s+(-?\d[\d,]*\.\d{2}[A-Za-z]?)$")
_RECEIPT_QTY_RE = re.compile(r"^\d{1,3}$")
_RECEIPT_AMT_RE = re.compile(r"^-?\d[\d,]*\.\d{2}[A-Za-z]?$")
_SUM_RE = re.compile(r"(?:^|\s)[-฿]?\d[\d,]*(?:\.\d{2}\s*[A-Za-z]{0,2}|\s*(?:บาท|฿|บ\.|\.-|,-))$")
_BARE_NUMBER_RE = re.compile(r"^[-฿]?\d[\d,]{0,8}$")
_CARD_PRINT = 0.052            # height of the print by the short side of the paper: see `Converter.look_at_outline`
_MASKED_ACCT_RE = re.compile(r"(?:[xX*]{1,4}[- ]){1,4}[0-9xX*-]{3,10}")
_ID13_GROUPED_RE = re.compile(r"(?<![0-9๐-๙])([0-9๐-๙]\s*[0-9๐-๙]{4}\s*[0-9๐-๙]{5}\s*[0-9๐-๙]{2}\s*[0-9๐-๙])(?![0-9๐-๙])")

_SLIP_MARKERS = (
    "โอนเงินสำเร็จ",
    "ชำระเงินสำเร็จ",
    "จ่ายบิลสำเร็จ",
    "รายการสำเร็จ",
    "รหัสอ้างอิง",
    "เลขที่รายการ",
    "เลขที่อ้างอิง",
    "รหัสรายการ",
    "ค่าธรรมเนียม",
    "พร้อมเพย์",
    "promptpay",
    "transfer successful",
    "e-slip",
    "ผู้รับเงิน",
    "จากบัญชี",
    "ไปยังบัญชี",
)

_RECEIPT_STRONG_MARKERS = (
    "ใบกำกับภาษีอย่างย่อ",
    "vat included",
    "pos#",
    "tax#",
    "7-eleven",
    "cp all",
    "เงินทอน",
    "ใบเสร็จรับเงิน/ใบกำกับภาษีอย่างย่อ",
    "receipt",
)

_RECEIPT_WEAK_MARKERS = (
    "ใบเสร็จรับเงิน",
    "ใบเสร็จ",
    "ยอดสุทธิ",
    "เงินสด",
    "vat code",
    "cash",
    "change",
)

_INVOICE_TABLE_MARKERS = (
    "ใบแจ้งหนี้",
    "ใบกำกับภาษี",
    "ใบเสนอราคา",
    "ใบสั่งซื้อ",
    "งบประมาณ",
    "งบแสดงฐานะการเงิน",
    "งบกำไรขาดทุน",
    "ราคาต่อหน่วย",
    "ภาษีมูลค่าเพิ่ม",
    "invoice",
    "quotation",
    "purchase order",
)

_THAI_ID_STRONG_MARKERS = (
    "บัตรประจำตัวประชาชน",
    "thai national id card",
)

_THAI_ID_SUPPORT_MARKERS = (
    "เลขประจำตัวประชาชน",
    "identification number",
    "วันออกบัตร",
    "วันบัตรหมดอายุ",
    "date of issue",
    "date of expiry",
    "ชื่อตัวและชื่อสกุล",
    "date of birth",
)


@dataclass
class PreRouteResult:
    """Fast pre-OCR visual + QR + rectification routing decision."""
    preset_key: str               # slip_receipt | mobile_card | table | auto_layout
    reading_order: str            # rows | auto | layout
    tables: bool | str            # "sure": only when the rows of every table on the page stand as printed (Config.tables)
    mobile_preprocess: bool
    cell_recovery: bool
    pre_doc_hint: str
    signals: list[str] = field(default_factory=list)
    elapsed_ms: float = 0.0
    decoded_qrs: list[dict] = field(default_factory=list)
    rectified_ar: float | None = None


@dataclass
class DocumentClassification:
    """Explainable post-OCR document classification result."""
    doc_type: str                 # thai_id_card | bank_slip | receipt | invoice_table | multicolumn_doc | mobile_card | general_doc
    label_th: str
    label_en: str
    confidence: str               # high | medium
    resolved_preset: str
    signals: list[str] = field(default_factory=list)
    use_receipt_formatter: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def has_wired_table_grid(img_bgr: np.ndarray) -> tuple[bool, int, int, int]:
    """Fast (~2 ms) morphological detector for formal bordered (wired) table grids."""
    if img_bgr is None or img_bgr.size == 0:
        return False, 0, 0, 0
    H, W = img_bgr.shape[:2]
    if min(H, W) < 120:
        return False, 0, 0, 0

    gw = min(400, W)
    gh = max(1, int(round(H * gw / float(W))))
    small = cv2.resize(img_bgr, (gw, gh), interpolation=cv2.INTER_AREA) if W > gw else img_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

    bin_inv = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )
    h_len = max(36, gw // 4)
    v_len = max(32, gh // 6)
    h_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    v_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))
    h_lines = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, h_ker)
    v_lines = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, v_ker)

    n_h = max(0, int(cv2.connectedComponents(h_lines)[0]) - 1)
    n_v = max(0, int(cv2.connectedComponents(v_lines)[0]) - 1)
    if n_h < 3 or n_v < 2:
        return False, n_h, n_v, 0

    d3 = np.ones((3, 3), dtype=np.uint8)
    inter = cv2.bitwise_and(cv2.dilate(h_lines, d3), cv2.dilate(v_lines, d3))
    n_inter = max(0, int(cv2.connectedComponents(inter)[0]) - 1)
    return (n_h >= 3 and n_v >= 2 and n_inter >= 6), n_h, n_v, n_inter


def _blk_label_bbox(b: Any) -> tuple[str, list[float]]:
    if isinstance(b, dict):
        return str(b.get("label", "")), list(b.get("bbox", [0.0, 0.0, 0.0, 0.0]))
    return str(getattr(b, "label", "")), list(getattr(b, "bbox", [0.0, 0.0, 0.0, 0.0]))


def is_multicolumn_blocks(blocks: list[Any], page_w: int, page_h: int) -> bool:
    """True when substantial body-text columns occupy both left and right halves of the page."""
    if not blocks or page_w <= 0 or page_h <= 0:
        return False
    left: list[list[float]] = []
    right: list[list[float]] = []
    for b in blocks:
        lbl, bb = _blk_label_bbox(b)
        if lbl not in _TEXT_COL_LABELS or len(bb) < 4:
            continue
        bw = bb[2] - bb[0]
        bh = bb[3] - bb[1]
        if bh < 12.0 or bw >= 0.56 * page_w:
            continue
        if bb[2] <= 0.55 * page_w:
            left.append(bb)
        elif bb[0] >= 0.45 * page_w:
            right.append(bb)
    if not left or not right:
        return False

    left_h = sum(bb[3] - bb[1] for bb in left)
    right_h = sum(bb[3] - bb[1] for bb in right)
    if left_h < 0.20 * page_h or right_h < 0.20 * page_h:
        return False

    ly0, ly1 = min(bb[1] for bb in left), max(bb[3] for bb in left)
    ry0, ry1 = min(bb[1] for bb in right), max(bb[3] for bb in right)
    ov = min(ly1, ry1) - max(ly0, ry0)
    min_span = max(1.0, min(ly1 - ly0, ry1 - ry0))
    return ov >= 0.25 * min_span


def _table_area_ratio(blocks: list[Any], page_w: int, page_h: int) -> float:
    if not blocks or page_w <= 0 or page_h <= 0:
        return 0.0
    area = float(page_w * page_h)
    tbl = 0.0
    for b in blocks:
        lbl, bb = _blk_label_bbox(b)
        if lbl == "table" and len(bb) >= 4:
            tbl += max(0.0, bb[2] - bb[0]) * max(0.0, bb[3] - bb[1])
    return min(1.0, tbl / area)


def decide_layout_order_from_blocks(blocks: list[Any], page_w: int, page_h: int) -> tuple[str, bool]:
    """Single-pass auto layout decision inside `Converter.page()` when `reading_order == 'auto'`.

    Returns `(effective_reading_order, enable_cell_recovery)`:
      - Dominant table page (budget/invoice) -> `('rows', True)`
      - Multi-column or general document -> `('layout', False)` (PP-DocLayoutV4 D2RO)
    """
    tbl_ratio = _table_area_ratio(blocks, page_w, page_h)
    is_multi = is_multicolumn_blocks(blocks, page_w, page_h)
    if tbl_ratio >= 0.12 and not (is_multi and tbl_ratio < 0.25):
        return "rows", True
    return "layout", False


def _surround_brightness_stats(img_bgr: np.ndarray) -> tuple[float, float, float]:
    """Return `(border_median, left_right_median, center_median)` on a fast 400px grayscale copy."""
    H, W = img_bgr.shape[:2]
    gw = min(400, W)
    gh = max(1, int(round(H * gw / float(max(W, 1)))))
    small = cv2.resize(img_bgr, (gw, gh), interpolation=cv2.INTER_AREA) if W > gw else img_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

    bw = max(4, int(gw * 0.04))
    bh = max(4, int(gh * 0.04))
    bdr = np.concatenate([
        gray[:bh, :].ravel(),
        gray[-bh:, :].ravel(),
        gray[:, :bw].ravel(),
        gray[:, -bw:].ravel(),
    ])
    lr_w = max(6, int(gw * 0.08))
    lr = np.concatenate([gray[:, :lr_w].ravel(), gray[:, -lr_w:].ravel()])
    ctr = gray[int(gh * 0.20):max(int(gh * 0.20) + 1, int(gh * 0.80)),
               int(gw * 0.25):max(int(gw * 0.25) + 1, int(gw * 0.75))]
    return float(np.median(bdr)), float(np.median(lr)), float(np.median(ctr))


def route_document_pre(
    img_bgr: np.ndarray,
    *,
    check_qr: bool = True,
    look: Callable[[np.ndarray, np.ndarray], tuple[bool, float]] | None = None,
) -> PreRouteResult:
    """Fast (~5-20 ms) pre-OCR visual + QR + rectification router.

    look: `Converter.look_at_outline`, asked where the picture has the outline of a card. It takes one more pass of the text
    detector. Without it every such outline is taken for a card, and what lies beside it is cut away."""
    t0 = time.perf_counter()
    if img_bgr is None or img_bgr.size == 0:
        return PreRouteResult(
            preset_key="auto_layout", reading_order="auto", tables=True,
            mobile_preprocess=False, cell_recovery=False, pre_doc_hint="auto_layout",
            signals=["Empty image fallback"], elapsed_ms=0.0,
        )

    H, W = img_bgr.shape[:2]
    qrs = detect_and_decode_qrs(img_bgr, work_max_side=1200) if check_qr else []

    # 1. Cryptographic BOT Slip-Verify Mini-QR -> 100% deterministic bank transfer slip
    for q in qrs:
        parsed = q.get("parsed") or {}
        if parsed.get("standard") == "bot_slip_verify":
            bank = parsed.get("bank_name") or parsed.get("bank_code") or "BOT"
            crc_tag = "CRC-16 ✓" if parsed.get("crc_valid") else "QR"
            return PreRouteResult(
                preset_key="slip_receipt",
                reading_order="rows",
                tables=False,
                mobile_preprocess=False,
                cell_recovery=False,
                pre_doc_hint="bank_slip",
                signals=[f"BOT Mini-QR ({bank}, {crc_tag})"],
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                decoded_qrs=qrs,
            )

    # 2. Photographed card / tilted sheet on contrasting surface (safety-gated against full-frame docs)
    outline = card_outline(img_bgr)
    loses_text, print_height = look(img_bgr, outline) if outline is not None and look is not None else (False, 1.0)
    if outline is not None and not loses_text:
        rect_img = cut_out(img_bgr, outline)
        rh, rw = rect_img.shape[:2]
        ar = max(rw, rh) / max(1.0, float(min(rw, rh)))
        rect_grid, _, _, n_inter = has_wired_table_grid(rect_img)
        if print_height < _CARD_PRINT and not rect_grid:
            return PreRouteResult(
                preset_key="auto_layout",
                reading_order="auto",
                tables="sure",
                mobile_preprocess=False,     # the flattening of photographed pages does better by a large sheet
                cell_recovery=False,
                pre_doc_hint="sheet_photo",
                signals=["Photographed sheet (small print)"],
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                decoded_qrs=qrs,
            )
        if 1.35 <= ar <= 1.85 and not rect_grid:
            return PreRouteResult(
                preset_key="mobile_card",
                reading_order="rows",
                tables=False,
                mobile_preprocess=True,
                cell_recovery=False,
                pre_doc_hint="id_card",
                signals=[f"Card quad detected (CR80 {ar:.2f}:1)"],
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                decoded_qrs=qrs,
                rectified_ar=round(ar, 2),
            )
        if rect_grid:
            return PreRouteResult(
                preset_key="table",
                reading_order="rows",
                tables=True,
                mobile_preprocess=True,
                cell_recovery=True,
                pre_doc_hint="invoice_table",
                signals=[f"Rectified photo + wired grid ({n_inter} pts)"],
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                decoded_qrs=qrs,
                rectified_ar=round(ar, 2),
            )
        return PreRouteResult(
            preset_key="mobile_card",
            reading_order="rows",
            tables="sure",
            mobile_preprocess=True,
            cell_recovery=False,
            pre_doc_hint="mobile_photo",
            signals=[f"Rectified mobile photo ({ar:.2f}:1)"],
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            decoded_qrs=qrs,
            rectified_ar=round(ar, 2),
        )

    # 3. Fast wired grid & camera surround / mobile aspect heuristics
    has_grid, _, _, n_inter = has_wired_table_grid(img_bgr)
    b_med, lr_med, c_med = _surround_brightness_stats(img_bgr)
    is_camera_surround = (
        min(b_med, lr_med) < 185.0
        and max(c_med - b_med, c_med - lr_med) >= 40.0
        and c_med >= 120.0
    )
    aspect_wh = W / max(1.0, float(H))
    is_narrow_mobile = aspect_wh <= 0.60

    # PromptPay QR without a formal wired table grid -> slip / payment screen (leaves A4 QR invoices alone)
    has_promptpay = any(
        (q.get("parsed") or {}).get("standard") in ("promptpay", "promptpay_payment")
        for q in qrs
    )
    if has_promptpay and not has_grid and (is_camera_surround or is_narrow_mobile or aspect_wh <= 0.85):
        return PreRouteResult(
            preset_key="slip_receipt",
            reading_order="rows",
            tables=False,
            mobile_preprocess=False,
            cell_recovery=False,
            pre_doc_hint="bank_slip",
            signals=["PromptPay EMVCo QR"],
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            decoded_qrs=qrs,
        )

    if not has_grid and is_camera_surround:
        return PreRouteResult(
            preset_key="slip_receipt",
            reading_order="auto",
            tables="sure",
            mobile_preprocess=False,
            cell_recovery=False,
            pre_doc_hint="receipt_photo",
            signals=["Hand-held / camera photo surround"],
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            decoded_qrs=qrs,
        )

    if not has_grid and is_narrow_mobile:
        return PreRouteResult(
            preset_key="slip_receipt",
            reading_order="rows",
            tables=False,
            mobile_preprocess=False,
            cell_recovery=False,
            pre_doc_hint="slip_receipt",
            signals=[f"Mobile portrait strip ({aspect_wh:.2f})"],
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            decoded_qrs=qrs,
        )

    if has_grid:
        return PreRouteResult(
            preset_key="table",
            reading_order="rows",
            tables=True,
            mobile_preprocess=False,
            cell_recovery=True,
            pre_doc_hint="invoice_table",
            signals=[f"Wired table grid ({n_inter} intersections)"],
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            decoded_qrs=qrs,
        )

    # 4. Clean flat page -> let PP-DocLayoutV4 (CPU) or VLM analyze tables vs multi-column in one pass
    return PreRouteResult(
        preset_key="auto_layout",
        reading_order="auto",
        tables=True,
        mobile_preprocess=False,
        cell_recovery=False,
        pre_doc_hint="auto_layout",
        signals=["Clean page -> Layout analysis"],
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        decoded_qrs=qrs,
    )


def _count_borderless_receipt_rows(page: schema.Page) -> int:
    """Count 3-column POS receipt item rows (`qty item price`) across both VLM markdown and CPU lines."""
    md_hits = sum(
        1 for ln in (page.markdown or "").splitlines()
        if _VLM_RECEIPT_ITEM_RE.match(ln.strip())
    )
    if md_hits >= 2:
        return md_hits

    # Visual row-grouping fallback for CPU lines (separate bbox per column)
    if not page.lines:
        return md_hits
    ordered = sorted(page.lines, key=lambda l: (0.5 * (l.bbox[1] + l.bbox[3]), l.bbox[0]))
    rows: list[list[schema.Line]] = [[ordered[0]]]
    for ln in ordered[1:]:
        prev = rows[-1][-1]
        bh = max(1.0, ln.bbox[3] - ln.bbox[1])
        ph = max(1.0, prev.bbox[3] - prev.bbox[1])
        ov = min(ln.bbox[3], prev.bbox[3]) - max(ln.bbox[1], prev.bbox[1])
        if ov >= 0.40 * min(bh, ph) and ln.bbox[0] >= prev.bbox[2] - 0.30 * min(bh, ph):
            rows[-1].append(ln)
        else:
            rows.append([ln])

    row_hits = 0
    for r in rows:
        if len(r) == 3:
            c0, c1, c2 = r[0].text.strip(), r[1].text.strip(), r[2].text.strip()
            if _RECEIPT_QTY_RE.match(c0) and len(c1) >= 2 and _RECEIPT_AMT_RE.match(c2):
                row_hits += 1
        else:
            joined = " ".join(x.text.strip() for x in r if x.text.strip())
            if _VLM_RECEIPT_ITEM_RE.match(joined):
                row_hits += 1
    return max(md_hits, row_hits)


def _has_priced_rows(lines: list[schema.Line]) -> bool:
    """Two rows or more that end in a sum: "25.00", "25 บาท", or a bare number at the right of words. All of 86 photographed
    receipts have 4 or more. Of 44 photographed pages without running text 5 have, photos of two pages with a table of figures."""
    n = 0
    for l in lines:
        text, (x0, y0, _, y1) = l.text.strip(), l.bbox
        if _SUM_RE.search(text):
            n += 1
        elif _BARE_NUMBER_RE.match(text):
            row = [o for o in lines if o is not l and min(o.bbox[3], y1) - max(o.bbox[1], y0) > 0.5 * min(y1 - y0, o.bbox[3] - o.bbox[1])]
            n += bool(row) and all(o.bbox[0] < x0 for o in row) and any(re.search("[ก-ฮA-Za-z]{2}", o.text) for o in row)
    return n >= 2


def _has_valid_thai_id13(text: str) -> bool:
    for m in _ID13_GROUPED_RE.finditer(text):
        raw = re.sub(r"\s+", "", m.group(1)).translate(_THAI_TO_ARABIC)
        if len(raw) == 13 and validate_thai_13digit_id(raw):
            return True
    return False


def is_prose(lines: list[str]) -> bool:
    """A page of running text: five lines or more of 40+ letters, and 45% of the page's letters in them.

    A law, memo or report names receipts, transfer fees and ID cards without being one. Of 116 photographed receipts none
    has more than 3 such lines or 22% in them, two receipts on A4 paper have 41%; the pages wrongly taken for one have 49%+.
    """
    n = [len("".join(t.split())) for t in lines]
    long = [k for k in n if k >= 40]
    return len(long) >= 5 and sum(long) >= 0.45 * sum(n)


def classify_document_post(
    page: schema.Page,
    *,
    pre_route: PreRouteResult | None = None,
    decoded_qrs: list[dict] | None = None,
    resolved_preset: str = "",
) -> DocumentClassification:
    """Deterministic, zero-hallucination semantic document classifier (<1 ms)."""
    qrs = list(decoded_qrs or (pre_route.decoded_qrs if pre_route else []) or [])
    md = page.markdown or ""
    full_text = "\n".join(l.text for l in page.lines if l.text) or md
    low = full_text.lower()
    has_formal_table = "<table" in md.lower()
    tbl_ratio = _table_area_ratio(page.blocks, page.width, page.height)
    is_multi = is_multicolumn_blocks(page.blocks, page.width, page.height)
    receipt_rows = 0 if has_formal_table else _count_borderless_receipt_rows(page)
    prose = is_prose(full_text.splitlines())            # what its words say then tells nothing about the kind of paper it is
    # The route took the page for a slip or card, and nothing on it says otherwise: it is shown row by row.
    as_rows = (pre_route is not None and pre_route.preset_key in ("slip_receipt", "mobile_card") and pre_route.reading_order == "rows"
               and not prose and not has_formal_table)
    priced_photo = (pre_route is not None and pre_route.pre_doc_hint in ("receipt_photo", "sheet_photo")
                    and not prose and not has_formal_table and _has_priced_rows(page.lines))

    def _make(doc_type: str, conf: str, signals: list[str], *, use_rcpt: bool = False) -> DocumentClassification:
        l_th, l_en = DOC_TYPE_LABELS[doc_type]
        return DocumentClassification(
            doc_type=doc_type,
            label_th=l_th,
            label_en=l_en,
            confidence=conf,
            resolved_preset=resolved_preset,
            signals=signals[:4],
            use_receipt_formatter=use_rcpt,
        )

    # 1. Thai National ID Card
    id_strong = [k for k in _THAI_ID_STRONG_MARKERS if k in low]
    id_sup = [k for k in _THAI_ID_SUPPORT_MARKERS if k in low]
    has_id13 = _has_valid_thai_id13(full_text)
    if not prose and (id_strong or (len(id_sup) >= 2 and has_id13)):
        sigs: list[str] = []
        if id_strong:
            sigs.append("บัตรประจำตัวประชาชน")
        if has_id13:
            sigs.append("เลข 13 หลัก Mod-11 ผ่าน")
        if pre_route and pre_route.rectified_ar and 1.35 <= pre_route.rectified_ar <= 1.85:
            sigs.append(f"สัดส่วนบัตร CR80 ({pre_route.rectified_ar:.2f}:1)")
        elif id_sup:
            sigs.append(id_sup[0])
        return _make("thai_id_card", "high", sigs, use_rcpt=not has_formal_table)

    # 2. Thai Bank Transfer Slip
    bot_qr = next((q for q in qrs if (q.get("parsed") or {}).get("standard") == "bot_slip_verify"), None)
    pp_qr = next(
        (q for q in qrs if (q.get("parsed") or {}).get("standard") in ("promptpay", "promptpay_payment")),
        None,
    )
    slip_hits = [k for k in _SLIP_MARKERS if k in low]
    has_masked_acct = bool(_MASKED_ACCT_RE.search(full_text))
    if bot_qr is not None:
        p = bot_qr["parsed"]
        sigs = [f"BOT Mini-QR ({p.get('bank_name') or p.get('bank_code')})"]
        if p.get("crc_valid"):
            sigs.append("CRC-16 ผ่าน")
        if slip_hits:
            sigs.append(slip_hits[0])
        return _make("bank_slip", "high", sigs, use_rcpt=not has_formal_table)

    if not has_formal_table and not prose and (
        len(slip_hits) >= 2
        or (len(slip_hits) >= 1 and (has_masked_acct or pp_qr is not None))
    ):
        sigs = list(slip_hits[:2])
        if pp_qr is not None:
            sigs.append("PromptPay QR")
        if has_masked_acct:
            sigs.append("เลขบัญชีแบบปิดบัง")
        return _make("bank_slip", "high" if (len(slip_hits) >= 2 or pp_qr) else "medium", sigs, use_rcpt=True)

    # 3. Borderless POS / Thermal Receipt (only when NOT a formal full-page HTML tax-invoice table)
    rcpt_strong = [k for k in _RECEIPT_STRONG_MARKERS if k in low]
    rcpt_weak = [k for k in _RECEIPT_WEAK_MARKERS if k in low]
    if not has_formal_table and not prose and (
        rcpt_strong
        or receipt_rows >= 2
        or len(rcpt_weak) >= 2
    ):
        sigs = []
        if receipt_rows >= 2:
            sigs.append(f"รายการสินค้า 3 คอลัมน์ ({receipt_rows} แถว)")
        sigs.extend(rcpt_strong[:2] or rcpt_weak[:2])
        conf = "high" if (receipt_rows >= 2 or rcpt_strong) else "medium"
        return _make("receipt", conf, sigs, use_rcpt=True)

    # 4. Formal Table / Invoice / Accounting Statement
    inv_hits = [k for k in _INVOICE_TABLE_MARKERS if k in low]
    if has_formal_table or tbl_ratio >= 0.12 or (len(inv_hits) >= 2 and not is_multi and not prose):
        sigs = []
        if has_formal_table:
            sigs.append("พบโครงสร้าง <table>")
        if tbl_ratio >= 0.12:
            sigs.append(f"พื้นที่ตาราง {tbl_ratio * 100:.0f}% ของหน้า")
        if inv_hits:
            sigs.append(inv_hits[0])
        if pp_qr is not None:
            sigs.append("PromptPay QR")
        # Its table was missed, or refused as unsure: shown row by row, every price stands beside its item.
        table_missed = not has_formal_table and pre_route is not None and pre_route.preset_key == "table"
        return _make("invoice_table", "high" if (has_formal_table or tbl_ratio >= 0.12) else "medium", sigs,
                     use_rcpt=as_rows or table_missed or priced_photo)

    # 5. Multi-column document / article
    if is_multi:
        return _make("multicolumn_doc", "high", ["พบข้อความหลายคอลัมน์ (PP-DocLayoutV4 D²RO)"], use_rcpt=as_rows)

    # 6. Rectified mobile card / photo (e.g. driver's license, passport, business card)
    if not prose and (page.rectified or (pre_route is not None and pre_route.preset_key == "mobile_card")):
        sigs = list(pre_route.signals[:2]) if pre_route else ["Mobile Rectified"]
        return _make("mobile_card", "medium", sigs, use_rcpt=not has_formal_table)

    # 7. Fallback: General document (a photo with prices on it is a receipt)
    if priced_photo:
        return _make("receipt", "medium", ["ภาพถ่ายสลิป/ใบเสร็จ"], use_rcpt=True)
    return _make("general_doc", "medium", ["เอกสารทั่วไป"], use_rcpt=as_rows)


_CRITICAL_ESCALATION_KINDS: tuple[str, ...] = (
    "invalid_thai_id_checksum",
    "invalid_promptpay_id",
    "qr_crc_invalid",
    "table_math_mismatch",
    "table_row_sum_mismatch",
    "table_row_math_mismatch",
    "table_cell_math_triangulated",
    "table_vat_mismatch",
    "table_pct_mismatch",
    "slip_qr_ref_mismatch",
    "slip_qr_bank_mismatch",
    "slip_qr_date_mismatch",
    "qr_amount_mismatch",
    "qr_id_mismatch",
    "slip_amount_fee_mismatch",
    "date_be_ce_mismatch",
)


@dataclass
class HybridPolicy:
    """Zero-Halu Audit thresholds deciding when CPU-First Hybrid Auto escalates a page to VLM."""
    min_high_issues: int = 2
    max_review_rate_pct: float = 30.0
    min_flagged_for_rate: int = 4
    min_median_char_conf: float = 0.94
    min_glare_hits: int = 2
    min_lines_expected: int = 2
    critical_kinds: tuple[str, ...] = _CRITICAL_ESCALATION_KINDS


@dataclass
class EscalationDecision:
    """Transparent, explainable Hybrid Auto routing decision from CPU Zero-Halu telemetry."""
    escalate: bool
    reasons: list[str] = field(default_factory=list)
    cpu_high_issues: int = 0
    cpu_flagged_lines: int = 0
    cpu_total_lines: int = 0
    cpu_review_rate_pct: float = 0.0
    cpu_median_char_conf: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def should_escalate_to_vlm(
    cpu_page: schema.Page,
    policy: HybridPolicy | None = None,
) -> EscalationDecision:
    """Evaluate a CPU `Page`'s Zero-Halu Audit telemetry and decide whether to escalate to VLM.

    Fast clean pages stay on CPU (~0.6-1.2s, $0 GPU); high-risk pages (checksum/math/QR failures,
    specular glare, >=2 high-severity issues, >=30% review rate, low median confidence, or near-empty
    extraction) automatically escalate to VLM with `cpu_ref_page` numeric cross-verification.
    """
    pol = policy or HybridPolicy()
    s = cpu_page.audit_summary or {}
    total_lines = int(s.get("total_lines", len(cpu_page.lines)))
    flagged_lines = int(s.get("flagged_lines", sum(1 for l in cpu_page.lines if l.audit and l.audit.needs_review)))
    review_rate = float(s.get("review_rate_pct", round(100.0 * flagged_lines / max(total_lines, 1), 2)))
    high_issues = int(
        s.get("high_severity_issues", sum(1 for sp in cpu_page.audit_issues if sp.severity == "high"))
    )
    cconfs = [float(l.char_confidence) for l in cpu_page.lines if (l.text or "").strip() and l.char_confidence > 0]
    med_cc = round(statistics.median(cconfs), 4) if cconfs else 0.0

    kinds_count: dict[str, int] = dict(s.get("issues_by_kind") or {})
    if not kinds_count and cpu_page.audit_issues:
        for sp in cpu_page.audit_issues:
            kinds_count[sp.kind] = kinds_count.get(sp.kind, 0) + 1

    reasons: list[str] = []

    # 1. Near-empty CPU extraction on a substantial page (e.g. stylized/low-contrast/handwritten)
    if total_lines < pol.min_lines_expected and min(cpu_page.width, cpu_page.height) >= 200:
        reasons.append(f"CPU อ่านพบเพียง {total_lines} บรรทัด")

    # 2. Deterministic critical contradiction (Mod-11 ID / 2D table math / BOT QR / BE-CE date)
    crit_hits = [k for k in pol.critical_kinds if kinds_count.get(k, 0) > 0]
    if crit_hits:
        reasons.append(f"พบข้อขัดแย้งสำคัญ ({', '.join(crit_hits[:2])})")

    # 3. Specular glare occlusion on glossy cards / photos
    glare_n = kinds_count.get("glare_occlusion", 0)
    if glare_n >= pol.min_glare_hits:
        reasons.append(f"แสงสะท้อนทับตัวอักษร {glare_n} จุด")

    # 4. Multiple high-severity audit findings
    if high_issues >= pol.min_high_issues:
        reasons.append(f"ความเสี่ยงสูง {high_issues} จุด")

    # 5. High fraction of lines flagged for review
    if flagged_lines >= pol.min_flagged_for_rate and review_rate >= pol.max_review_rate_pct:
        reasons.append(f"ต้องตรวจทาน {review_rate:.1f}% ({flagged_lines}/{total_lines} บรรทัด)")

    # 6. Low overall median character confidence (blur / faded ink / degraded scan)
    if len(cconfs) >= 4 and med_cc < pol.min_median_char_conf:
        reasons.append(f"ความมั่นใจเฉลี่ยต่ำ ({med_cc:.2f})")

    return EscalationDecision(
        escalate=bool(reasons),
        reasons=reasons,
        cpu_high_issues=high_issues,
        cpu_flagged_lines=flagged_lines,
        cpu_total_lines=total_lines,
        cpu_review_rate_pct=review_rate,
        cpu_median_char_conf=med_cc,
    )
