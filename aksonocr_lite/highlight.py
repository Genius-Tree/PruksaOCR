"""Map Zero-Halu Audit uncertainty flags onto rendered text & HTML tables with synchronized #N markers.

100% Python stdlib (zero extra dependencies, XSS-safe allowlisted HTML):
  - `build_flag_index(page)` assigns consistent visual reading-order numbers (`#1, #2, #3...`) shared
    across the Image Overlay (`กรอบพิกัด`), inline highlighted text/tables (`ข้อความ & ตาราง`), and
    the detailed Audit tab (`Audit`).
  - Highlighted spans render `<span class="pk-hl-txt">` text with an adjacent `user-select: none` `#N ▲/◆`
    toggletip button (`popover="auto"` + `popovertarget`) so users can:
      1. Drag-select and copy clean text without copying indicator symbols or tooltip content.
      2. Click/tap `#N` (or hover `<mark>` for quick summary) to inspect reasons, CTC candidates,
         and advisory fixes without switching tabs.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Callable

from . import schema
from .mdtext import _FIGURE_CELL_RE, CLOSE, OPEN, hard_breaks, join_blocks, pipe_table, plain_text, text_block

_HEADING_LABELS = {"doc_title", "paragraph_title", "title"}
_SAFE_TABLE_TAGS = {"table", "thead", "tbody", "tfoot", "tr", "th", "td", "br"}
_SAFE_CELL_ATTRS = {"colspan", "rowspan"}
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")
_VLM_RECEIPT_ITEM_RE = re.compile(r"^(\d{1,3})\s+(.+?)\s+(-?\d[\d,]*\.\d{2}[A-Za-z]?)$")
_RECEIPT_QTY_RE = re.compile(r"^\d{1,3}$")
_RECEIPT_QTY_LOOSE_RE = re.compile(r"^(?:\d{1,3}|[lI|])$")
_RECEIPT_AMT_RE = re.compile(r"^-?\d[\d,]*\.\d{2}[A-Za-z]?$")
_WS_RE = re.compile(r"\s+")

_KIND_LABELS_TH: dict[str, str] = {
    "low_num_margin": "ตัวเลขความมั่นใจต่ำ",
    "blank_dotcomma_drop": "จุดทศนิยม/ลูกน้ำอาจตกหล่น",
    "format_anomaly": "รูปแบบตัวเลขผิดปกติ",
    "thai_id_checksum": "เลข 13 หลัก Mod-11 ไม่ผ่าน",
    "invalid_thai_id_checksum": "เลข 13 หลัก Mod-11 ไม่ผ่าน",
    "date_mismatch": "วันที่ พ.ศ./ค.ศ. ไม่สอดคล้อง",
    "date_be_ce_mismatch": "วันที่ พ.ศ./ค.ศ. ไม่สอดคล้อง",
    "glare_occlusion": "แสงสะท้อนทับตัวอักษร",
    "table_math_mismatch": "ผลรวมในตารางไม่ลงตัว",
    "table_row_sum_mismatch": "ผลรวมแถวในตารางไม่ลงตัว",
    "table_row_math_mismatch": "การคำนวณแถวในตารางไม่ลงตัว",
    "table_cell_math_triangulated": "ค่าในช่องตารางไม่ตรงผลรวม 2 มิติ",
    "ink_loss": "พบหมึกที่อาจอ่านตกหล่น",
    "dual_disagree": "เอนจินตรวจซ้ำอ่านไม่ตรงกัน",
    "lm_rescored": "โมเดลภาษาเลือกคำอ่านต่างจากตัวอ่านหลัก",
    "stray_mark": "เครื่องหมายหลุดจากบรรทัด",
    "raised_number": "เลขยก (เลขเชิงอรรถหรือเลขยกกำลัง) แยกจากข้อความข้างหน้า",
    "stamp": "ตราประทับวงกลม ไม่แปลงตัวหนังสือในตรา",
    "watermark": "ลายน้ำสีจางหลังข้อความ ไม่แปลงเป็นตัวหนังสือ",
    "tax_letter": "ตัวท้ายราคาอ่านใหม่เป็นรหัสภาษี",
    "read_again": "อ่านซ้ำจากภาพที่ตัดกว้างขึ้นแล้วได้คำอ่านใหม่",
    "second_reader": "ใช้คำอ่านจากตัวอ่านที่สองแทนหรือร่วมกับตัวอ่านหลัก",
    "second_reader_differs": "ตัวอ่านที่สองอ่านตัวเลขได้ต่างออกไป",
    "vlm_cpu_numeric_mismatch": "ตัวเลข VLM ต่างจาก CPU OCR",
    "vlm_omitted_numeric": "ตัวเลขที่ CPU OCR อ่านได้ แต่ไม่มีในผล VLM",
    "vlm_numeric_elsewhere": "ตัวเลขนี้ในผล VLM ไม่ได้อยู่ตรงตำแหน่งที่ CPU OCR อ่านพบ",
    "slip_qr_mismatch": "ข้อมูลไม่ตรงกับ Thai QR",
    "slip_qr_ref_mismatch": "รหัสอ้างอิงไม่ตรงกับ BOT QR",
    "slip_qr_bank_mismatch": "ธนาคารไม่ตรงกับ BOT QR",
    "slip_qr_date_mismatch": "วันที่ไม่ตรงกับ BOT QR",
    "qr_amount_mismatch": "ยอดเงินไม่ตรงกับ PromptPay QR",
    "qr_id_mismatch": "เลขผู้รับไม่ตรงกับ PromptPay QR",
    "slip_amount_fee_mismatch": "ยอดรวมและค่าธรรมเนียมไม่ลงตัว",
    "cell_unreadable": "ช่องตารางอ่านไม่ชัดเจน",
}


@dataclass
class FlagEntry:
    """Single synchronized audit marker (`#1, #2, ...`) mapped across image, text/table, and audit tab."""
    num: int
    severity: str                         # "high" | "medium"
    line_id: int | None
    block_id: int | None
    bbox: list[float]
    text: str
    risk_score: float = 0.0
    reasons: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    candidates: list[list] = field(default_factory=list)
    suggested_fix: str | None = None


@dataclass
class FlagIndex:
    """Lookup tables for synchronized `#N` flags on a single `Page`."""
    entries: list[FlagEntry] = field(default_factory=list)
    by_line_id: dict[int, FlagEntry] = field(default_factory=dict)
    by_block_id: dict[int, list[FlagEntry]] = field(default_factory=dict)
    line_less: list[FlagEntry] = field(default_factory=list)


def _norm_match(text: str) -> str:
    return _WS_RE.sub(" ", (text or "").strip())


def _is_high_audit(aud: schema.LineAudit | None, spans: list[schema.AuditSpan]) -> bool:
    if spans:
        return any(s.severity == "high" for s in spans)
    if aud is not None:
        if aud.spans:
            return any(s.severity == "high" for s in aud.spans)
        return aud.risk_score >= 0.65
    return False


def build_flag_index(page: schema.Page) -> FlagIndex:
    """Build deterministic reading-order `#1, #2, ...` flag markers from `page.lines` & `page.audit_issues`."""
    line_to_block = {lid: b.id for b in page.blocks for lid in b.line_ids}
    # Exclude lines belonging exclusively to muted empty-text picture blocks (consistent with audit_summary)
    active_lids = {lid for b in page.blocks if (b.html or (b.text or "").strip()) for lid in b.line_ids}
    muted_lids = {
        lid for b in page.blocks
        if not b.html and not (b.text or "").strip()
        for lid in b.line_ids
        if lid not in active_lids
    }
    spans_by_lid: dict[int, list[schema.AuditSpan]] = {}
    orphan_spans: list[schema.AuditSpan] = []

    for sp in page.audit_issues:
        if sp.line_id is not None and 0 <= sp.line_id < len(page.lines):
            if sp.line_id not in muted_lids:
                spans_by_lid.setdefault(sp.line_id, []).append(sp)
        else:
            orphan_spans.append(sp)

    raw_entries: list[FlagEntry] = []
    seen_lids: set[int] = set()

    for lid, ln in enumerate(page.lines):
        if lid in muted_lids:
            continue
        aud = ln.audit
        extra_sp = spans_by_lid.get(lid, [])
        if not ((aud and aud.needs_review) or extra_sp):
            continue
        seen_lids.add(lid)
        all_sp = list(aud.spans if aud else [])
        existing_keys = {(s.kind, s.message) for s in all_sp}
        for sp in extra_sp:
            if (sp.kind, sp.message) not in existing_keys:
                all_sp.append(sp)
                existing_keys.add((sp.kind, sp.message))

        sev = "high" if _is_high_audit(aud, all_sp) else "medium"
        reasons = list(dict.fromkeys((aud.reasons if aud else []) + [s.kind for s in all_sp]))
        messages = [s.message for s in all_sp if s.message]
        if not messages and reasons:
            messages = [_KIND_LABELS_TH.get(r, r) for r in reasons]
        elif not messages:
            messages = [f"ความมั่นใจต่ำกว่าเกณฑ์ (risk {aud.risk_score:.2f})" if aud else "ควรตรวจทาน"]

        cands: list[list] = []
        fix: str | None = aud.suggested_fix if aud else None
        for sp in all_sp:
            if sp.candidates and not cands:
                cands = list(sp.candidates[:3])
            if sp.suggested_fix and not fix:
                fix = sp.suggested_fix

        raw_entries.append(FlagEntry(
            num=0,
            severity=sev,
            line_id=lid,
            block_id=line_to_block.get(lid),
            bbox=list(ln.bbox),
            text=ln.text,
            risk_score=float(aud.risk_score) if aud else (0.80 if sev == "high" else 0.45),
            reasons=reasons,
            messages=messages,
            candidates=cands,
            suggested_fix=fix,
        ))

    for sp in orphan_spans:
        sev = "high" if sp.severity == "high" else "medium"
        raw_entries.append(FlagEntry(
            num=0,
            severity=sev,
            line_id=None,
            block_id=sp.block_id,
            bbox=list(sp.bbox),
            text=sp.text or "",
            risk_score=0.80 if sev == "high" else 0.45,
            reasons=[sp.kind] if sp.kind else [],
            messages=[sp.message] if sp.message else [_KIND_LABELS_TH.get(sp.kind, sp.kind)],
            candidates=list(sp.candidates[:3]) if sp.candidates else [],
            suggested_fix=sp.suggested_fix,
        ))

    # Sort visually top-to-bottom (with 12px row banding), left-to-right so #1..#N reads naturally
    raw_entries.sort(key=lambda e: (
        int(round(e.bbox[1] / 12.0)) if len(e.bbox) >= 2 else 0,
        e.bbox[0] if len(e.bbox) >= 1 else 0.0,
        0 if e.severity == "high" else 1,
    ))

    idx = FlagIndex()
    for i, e in enumerate(raw_entries, 1):
        e.num = i
        idx.entries.append(e)
        if e.line_id is not None:
            idx.by_line_id[e.line_id] = e
        else:
            idx.line_less.append(e)
        if e.block_id is not None:
            idx.by_block_id.setdefault(e.block_id, []).append(e)
    return idx


class _TipIdGen:
    """Guarantees globally unique popover IDs within a single HTML render."""
    def __init__(self, prefix: str = "pk-tip") -> None:
        self._prefix = prefix
        self._count = 0

    def next(self, flag_num: int) -> str:
        self._count += 1
        return f"{self._prefix}-{flag_num}-{self._count}"


def _short_reason_summary(entry: FlagEntry) -> str:
    head = "เสี่ยงสูง" if entry.severity == "high" else "ควรตรวจทาน"
    first_msg = entry.messages[0] if entry.messages else ""
    parts = [f"#{entry.num} {head}"]
    if first_msg:
        parts.append(first_msg)
    if entry.suggested_fix:
        parts.append(f"แนะนำ: {entry.suggested_fix}")
    parts.append(f"(คลิก #{entry.num} เพื่อดูรายละเอียด)")
    return " • ".join(parts)


def render_highlighted_span(text: str, entry: FlagEntry, tip_ids: _TipIdGen) -> str:
    """Wrap `text` in an accessible inline highlight with a copy-safe `#N ▲/◆` toggletip popover."""
    sev_cls = "high" if entry.severity == "high" else "med"
    sev_badge = "high" if entry.severity == "high" else "medium"
    sev_th = "เสี่ยงสูง" if entry.severity == "high" else "ควรตรวจทาน"
    icon = "◆" if entry.severity == "high" else "▲"
    tip_id = tip_ids.next(entry.num)
    title_attr = html.escape(_short_reason_summary(entry), quote=True)
    aria_lbl = html.escape(f"ดูรายละเอียดจุดแจ้งเตือน #{entry.num} ({sev_th})", quote=True)

    reason_tags = " ".join(
        f'<span class="pk-tip-kind">{html.escape(_KIND_LABELS_TH.get(r, r))}</span>'
        for r in entry.reasons[:3]
    )
    msgs_html = "".join(
        f'<div class="pk-tip-msg">{html.escape(m)}</div>'
        for m in entry.messages[:2]
    )
    cands_html = ""
    if entry.candidates:
        c_str = ", ".join(f"'{c[0]}' ({float(c[1]):.2f})" for c in entry.candidates[:3])
        cands_html = f'<div class="pk-tip-sub">ตัวเลือกอื่น: <code>{html.escape(c_str)}</code></div>'
    fix_html = (
        f'<div class="pk-tip-fix">คำแนะนำปลอดภัย: <code>{html.escape(entry.suggested_fix)}</code></div>'
        if entry.suggested_fix
        else ""
    )

    kinds_html = f'<div class="pk-tip-kinds">{reason_tags}</div>' if reason_tags else ""
    return (
        f'<span class="pk-hl pk-hl-{sev_cls}">'
        f'<span class="pk-hl-txt" title="{title_attr}">{html.escape(text)}</span>'
        f'<button type="button" class="pk-hl-tag" popovertarget="{tip_id}" '
        f'aria-label="{aria_lbl}">#{entry.num} {icon}</button>'
        f'<div id="{tip_id}" popover="auto" role="tooltip" class="pk-tip pk-tip-{sev_cls}">'
        f'<div class="pk-tip-head">'
        f'<span class="pk-badge {sev_badge}">#{entry.num} • {sev_th}</span>'
        f'<span class="pk-tip-risk">risk {entry.risk_score:.2f}</span>'
        f'</div>'
        f'{kinds_html}'
        f'{msgs_html}{cands_html}{fix_html}'
        f'</div>'
        f'</span>'
    )


def render_flag_summary_strip(flag_index: FlagIndex) -> str:
    """Compact 1-line guide shown above highlighted output ONLY when >=1 uncertain spots exist."""
    if not flag_index.entries:
        return ""
    total = len(flag_index.entries)
    n_high = sum(1 for e in flag_index.entries if e.severity == "high")
    n_med = total - n_high
    parts = []
    if n_high:
        parts.append(f'<span class="pk-sum-high">◆ เสี่ยงสูง {n_high}</span>')
    if n_med:
        parts.append(f'<span class="pk-sum-med">▲ ควรตรวจทาน {n_med}</span>')
    counts_html = " • ".join(parts)
    return (
        '<div class="pk-hl-bar" role="note">'
        f'<span>ไฮไลต์จุดไม่มั่นใจ <strong>{total} จุด</strong> ({counts_html}) ตรงกับเลข <code>#1–#{total}</code> บนภาพ</span>'
        '<span class="pk-hl-bar-tip">คลิกป้าย <code>#</code> เพื่อดูเหตุผล • ลากคลุม Copy ข้อความได้สะอาดตามปกติ</span>'
        '</div>'
    )


class _TableCellHighlighter(HTMLParser):
    """Sanitizing HTML table parser that maps table `FlagEntry` objects onto matching `<td>`/`<th>` cells."""

    def __init__(self, table_flags: list[FlagEntry], tip_ids: _TipIdGen) -> None:
        super().__init__(convert_charrefs=True)
        self._flags = list(table_flags)
        self._used_nums: set[int] = set()
        self._tip_ids = tip_ids
        self._out: list[str] = []
        self._in_cell = False
        self._cell_tag = "td"
        self._cell_attrs: list[tuple[str, str | None]] = []
        self._cell_chunks: list[str] = []
        self._tables: list[int] = []        # where in `_out` each open table starts

    def _match_cell_flag(self, cell_text: str) -> FlagEntry | None:
        norm = _norm_match(cell_text)
        if not norm:
            return None
        # Pass 1: exact text match (prefer unused line-level entries)
        for e in self._flags:
            if e.num in self._used_nums or not e.text:
                continue
            if _norm_match(e.text) == norm:
                self._used_nums.add(e.num)
                return e
        # Pass 2: multi-line cell containing a flagged line (or vice versa)
        for e in self._flags:
            if e.num in self._used_nums or not e.text:
                continue
            en = _norm_match(e.text)
            if len(en) >= 2 and (en in norm or (len(norm) >= 2 and norm in en)):
                self._used_nums.add(e.num)
                return e
        return None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "sup" and self._in_cell:
            self._cell_chunks.append(OPEN)
        if t not in _SAFE_TABLE_TAGS:
            return
        if t in ("td", "th", "tr"):
            self._end_cell()                # HTML lets a cell end where the next one starts
        if t in ("td", "th"):
            self._in_cell = True
            self._cell_tag = t
            self._cell_attrs = [
                (k.lower(), v) for k, v in attrs
                if k.lower() in _SAFE_CELL_ATTRS and v and v.isdigit()
            ]
            self._cell_chunks = []
            return
        if t == "br":
            if self._in_cell:
                self._cell_chunks.append("\n")
            else:
                self._out.append("<br>")
            return
        if t == "table":
            self._tables.append(len(self._out))
        self._out.append(f"<{t}>")

    def _end_cell(self) -> None:
        if self._in_cell:
            self.handle_endtag(self._cell_tag)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "sup" and self._in_cell:
            self._cell_chunks.append(CLOSE)
        if t not in _SAFE_TABLE_TAGS or t == "br":
            return
        if t in ("td", "th") and self._in_cell:
            raw_txt = plain_text("".join(self._cell_chunks)).replace(OPEN, "").replace(CLOSE, "")     # one without its other half
            matched = self._match_cell_flag(raw_txt)
            attr_s = "".join(f' {k}="{html.escape(v or "", quote=True)}"' for k, v in self._cell_attrs)
            figure = " pk-num" if self._cell_tag == "td" and _FIGURE_CELL_RE.fullmatch(raw_txt.strip()) else ""
            if matched is not None:
                cls = ("pk-td-high" if matched.severity == "high" else "pk-td-med") + figure
                inner = render_highlighted_span(raw_txt.strip() or raw_txt, matched, self._tip_ids)
                self._out.append(f'<{self._cell_tag}{attr_s} class="{cls}">{inner}</{self._cell_tag}>')
            else:
                escaped = html.escape(raw_txt).replace("\n", "<br>")
                attr_s += f' class="{figure.strip()}"' if figure else ""
                self._out.append(f"<{self._cell_tag}{attr_s}>{escaped}</{self._cell_tag}>")
            self._in_cell = False
            self._cell_chunks = []
            return
        if t in ("tr", "table"):
            self._end_cell()
        if t == "table" and self._tables:
            self._tables.pop()
        self._out.append(f"</{t}>")

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_chunks.append(data)
        elif data.strip() and not self.cdata_elem:          # a caption or a note; one inside the table is shown above it
            note = "<br>".join(html.escape(l.strip()) for l in data.splitlines() if l.strip())
            self._out.insert(self._tables[0] if self._tables else len(self._out), f'<div class="pk-doc-para">{note}</div>')
            self._tables = [i + 1 for i in self._tables]

    def result(self) -> tuple[str, list[FlagEntry]]:
        unmatched = [e for e in self._flags if e.num not in self._used_nums]
        return "".join(self._out), unmatched


def highlight_html_table(table_html: str, table_flags: list[FlagEntry], tip_ids: _TipIdGen) -> str:
    """Highlight flagged cells inside an HTML `<table>` and append a compact footer note for table-level issues."""
    parser = _TableCellHighlighter(table_flags, tip_ids)
    parser.feed(table_html or "")
    parser.close()
    parser._end_cell()
    rendered, unmatched = parser.result()
    if not unmatched:
        return f'<div class="pk-tbl-wrap">{rendered}</div>'

    notes = []
    for e in unmatched:
        label = e.messages[0] if e.messages else "ตรวจพบข้อสังเกตในตาราง"
        notes.append(render_highlighted_span(label, e, tip_ids))
    footer = f'<div class="pk-tbl-notes">{" ".join(notes)}</div>'
    return f'<div class="pk-tbl-wrap">{rendered}{footer}</div>'


def _receipt_markdown(rows: list, show: Callable[[str], str]) -> str:
    """Printed rows (text) and item tables (lists of cells) as Markdown: a table is one only with a blank line around it."""
    parts: list[str] = []
    lines: list[str] = []
    for r in [*rows, []]:
        if isinstance(r, str):
            lines.append(r)
            continue
        if lines:
            parts.append(show("\n".join(lines).strip("\n")))
            lines = []
        if r:
            parts.append(pipe_table(r, header=False))
    return join_blocks(parts)


def _rows_of_block(b: schema.Block, lines: list[schema.Line]) -> list[list[int]]:
    """The lines of a block, grouped as they stand on its printed rows. `b.text` holds one row per line, its pieces joined
    by a space; where the two do not match, each line is a row."""
    ids = [i for i in b.line_ids if 0 <= i < len(lines) and (lines[i].text or "").strip()]
    rows, k = [], 0
    for row in (b.text or "").split("\n"):
        first, text = k, None
        while k < len(ids) and (text is None or len(text) < len(row)):
            text = lines[ids[k]].text if text is None else text + " " + lines[ids[k]].text
            k += 1
        if text != row:
            return [[i] for i in ids]
        rows.append(ids[first:k])
    return rows if k == len(ids) else [[i] for i in ids]


def _empty_page(flag_index: FlagIndex) -> str:
    empty = '<div class="pk-empty-doc">(ไม่พบข้อความในหน้านี้)</div>'
    if not flag_index.entries:
        return empty
    tip_ids = _TipIdGen()
    notes = [render_highlighted_span(e.messages[0] if e.messages else e.text or "จุดตรวจทาน", e, tip_ids) for e in flag_index.entries]
    return f'{render_flag_summary_strip(flag_index)}<div class="pk-doc-view">{empty}<div class="pk-tbl-notes">{" ".join(notes)}</div></div>'


def _is_receipt_item_cells(cells: list[str], allow_loose_qty: bool = False) -> bool:
    qty_re = _RECEIPT_QTY_LOOSE_RE if allow_loose_qty else _RECEIPT_QTY_RE
    return (
        len(cells) == 3
        and bool(qty_re.match(cells[0].strip()))
        and len(cells[1].strip()) >= 2
        and bool(_RECEIPT_AMT_RE.match(cells[2].strip()))
    )


def render_receipt_rows_html(
    page: schema.Page,
    flag_index: FlagIndex,
    *,
    sort_rows_fn: Callable[[list[int], list[dict]], list[int]],
    filter_lines_fn: Callable[[list[schema.Line], int, int], list[schema.Line]] | None = None,
) -> tuple[str, str]:
    """Render CPU borderless receipt/slip/ID rows with cell-level uncertainty highlights.

    Returns `(highlighted_html, clean_raw_markdown)`.
    """
    if not page.lines:
        return _empty_page(flag_index), ""

    # Track original line indices so every surviving line maps 1:1 into `flag_index.by_line_id`
    orig_id_map = {id(ln): i for i, ln in enumerate(page.lines)}
    lines = filter_lines_fn(page.lines, page.width, page.height) if (filter_lines_fn and page.height > 0) else list(page.lines)
    if not lines:
        return _empty_page(flag_index), ""

    ldicts = [{"bbox": l.bbox, "text": l.text} for l in lines]
    ordered_idxs = sort_rows_fn(list(range(len(lines))), ldicts)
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

    tip_ids = _TipIdGen()
    row_cells: list[list[str]] = []
    row_plain: list[str] = []
    row_html_lines: list[str] = []

    def _fmt_ln(local_idx: int) -> str:
        ln = lines[local_idx]
        orig_lid = orig_id_map.get(id(ln))
        entry = flag_index.by_line_id.get(orig_lid) if orig_lid is not None else None
        return render_highlighted_span(ln.text, entry, tip_ids) if entry is not None else html.escape(ln.text)

    for r in rows:
        cells = [lines[r[0]].text]
        parts_txt = [lines[r[0]].text]
        parts_html = [_fmt_ln(r[0])]
        for k in range(1, len(r)):
            gap = lines[r[k]].bbox[0] - lines[r[k - 1]].bbox[2]
            sep_txt = "   " if gap > max(24.0, page.width * 0.04) else "  "
            sep_html = "&nbsp;&nbsp;&nbsp;" if gap > max(24.0, page.width * 0.04) else "&nbsp;&nbsp;"
            parts_txt.append(sep_txt + lines[r[k]].text)
            parts_html.append(sep_html + _fmt_ln(r[k]))
            cells.append(lines[r[k]].text)
        row_cells.append(cells)
        row_plain.append("".join(parts_txt))
        row_html_lines.append("".join(parts_html))

    html_blocks: list[str] = []
    raw_blocks: list[str | list[list[str]]] = []
    i, n = 0, len(rows)
    while i < n:
        if _is_receipt_item_cells(row_cells[i], allow_loose_qty=True):
            j = i
            while j < n and _is_receipt_item_cells(row_cells[j], allow_loose_qty=True):
                j += 1
            has_num_qty = any(_is_receipt_item_cells(row_cells[k], allow_loose_qty=False) for k in range(i, j))
            if j - i >= 2 and has_num_qty:
                trs, md_tbl = [], []
                for k in range(i, j):
                    r = rows[k]
                    c_styles = [
                        "width:44px",
                        "",
                        "text-align:right;font-family:ui-monospace,SFMono-Regular,Menlo,monospace",
                    ]
                    tds = []
                    for col_i in range(3):
                        ln = lines[r[col_i]]
                        orig_lid = orig_id_map.get(id(ln))
                        entry = flag_index.by_line_id.get(orig_lid) if orig_lid is not None else None
                        cls = ""
                        if entry is not None:
                            cls = ' class="pk-td-high"' if entry.severity == "high" else ' class="pk-td-med"'
                            inner = render_highlighted_span(ln.text, entry, tip_ids)
                        else:
                            inner = html.escape(ln.text)
                        st_attr = f' style="{c_styles[col_i]}"' if c_styles[col_i] else ""
                        tds.append(f"<td{st_attr}{cls}>{inner}</td>")
                    trs.append("<tr>" + "".join(tds) + "</tr>")
                    md_tbl.append(row_cells[k])
                html_blocks.append('<div class="pk-tbl-wrap"><table><tbody>' + "".join(trs) + "</tbody></table></div>")
                raw_blocks.append(md_tbl)
                i = j
                continue
        html_blocks.append(f'<div class="pk-line">{row_html_lines[i]}</div>')
        raw_blocks.append(row_plain[i])
        i += 1

    # Surface page/QR-level orphan spans (line_id=None) so every #N on image/Audit is visible here too
    if flag_index.line_less:
        notes = [
            render_highlighted_span(e.messages[0] if e.messages else e.text or "จุดตรวจทาน", e, tip_ids)
            for e in flag_index.line_less
        ]
        html_blocks.append(f'<div class="pk-tbl-notes">{" ".join(notes)}</div>')

    bar = render_flag_summary_strip(flag_index)
    out_html = f'{bar}<div class="pk-doc-view">{"".join(html_blocks)}</div>'
    return out_html, _receipt_markdown(raw_blocks, text_block)


def render_vlm_receipt_html(page: schema.Page, flag_index: FlagIndex) -> tuple[str, str]:
    """Render VLM borderless receipt lines with aligned 3-column tables & inline uncertainty highlights."""
    lines_txt: list[str] = []
    after_blank: set[int] = set()           # lines with a blank line above them
    for ln in (page.markdown or "").splitlines():
        if ln.strip():
            lines_txt.append(ln.strip())
        else:
            after_blank.add(len(lines_txt))
    if not lines_txt:
        return _empty_page(flag_index), ""

    # Two-pass sequential matching: exact line matches first, then bounded token/containment matches
    used_nums: set[int] = set()
    line_flags: list[FlagEntry | None] = [None] * len(lines_txt)
    norms = [_norm_match(t) for t in lines_txt]

    for idx, norm in enumerate(norms):
        for e in flag_index.entries:
            if e.num in used_nums or e.line_id is None or not e.text:
                continue
            if _norm_match(e.text) == norm:
                line_flags[idx] = e
                used_nums.add(e.num)
                break

    for idx, norm in enumerate(norms):
        if line_flags[idx] is not None:
            continue
        toks = set(norm.split())
        for e in flag_index.entries:
            if e.num in used_nums or e.line_id is None or not e.text:
                continue
            en = _norm_match(e.text)
            if (len(en) >= 6 and en in norm) or (len(en) >= 4 and en in toks):
                line_flags[idx] = e
                used_nums.add(e.num)
                break

    tip_ids = _TipIdGen()
    parsed = [_VLM_RECEIPT_ITEM_RE.match(ln) for ln in lines_txt]
    html_blocks: list[str] = []
    raw_blocks: list[str | list[list[str]]] = []
    i, n = 0, len(lines_txt)
    while i < n:
        if parsed[i]:
            j = i
            while j < n and parsed[j]:
                j += 1
            if j - i >= 2:
                trs, md_tbl = [], []
                for k in range(i, j):
                    c0, c1, c2 = parsed[k].group(1), parsed[k].group(2).strip(), parsed[k].group(3)
                    entry = line_flags[k]
                    if entry is not None:
                        cls = ' class="pk-td-high"' if entry.severity == "high" else ' class="pk-td-med"'
                        on_price = (
                            _norm_match(entry.text) == _norm_match(c2)
                            or any(r in ("low_num_margin", "blank_dotcomma_drop", "format_anomaly", "vlm_cpu_numeric_mismatch") for r in entry.reasons)
                        )
                        c1_html = html.escape(c1) if on_price else render_highlighted_span(c1, entry, tip_ids)
                        c2_html = render_highlighted_span(c2, entry, tip_ids) if on_price else html.escape(c2)
                        trs.append(
                            f'<tr><td style="width:44px"{cls}>{html.escape(c0)}</td>'
                            f'<td{cls}>{c1_html}</td>'
                            f'<td style="text-align:right;font-family:ui-monospace,SFMono-Regular,Menlo,monospace"{cls}>{c2_html}</td></tr>'
                        )
                    else:
                        trs.append(
                            f'<tr><td style="width:44px">{html.escape(c0)}</td>'
                            f'<td>{html.escape(c1)}</td>'
                            f'<td style="text-align:right;font-family:ui-monospace,SFMono-Regular,Menlo,monospace">{html.escape(c2)}</td></tr>'
                        )
                    md_tbl.append([c0, c1, c2])
                html_blocks.append('<div class="pk-tbl-wrap"><table><tbody>' + "".join(trs) + "</tbody></table></div>")
                raw_blocks.append(md_tbl)
                i = j
                continue

        ln = lines_txt[i]
        entry = line_flags[i]
        m_hdr = _MD_HEADING_RE.match(ln)
        if m_hdr:
            lvl = min(4, max(2, len(m_hdr.group(1)) + 1))
            body = m_hdr.group(2)
            inner = render_highlighted_span(body, entry, tip_ids) if entry else html.escape(body)
            html_blocks.append(f"<h{lvl} class=\"pk-doc-h\">{inner}</h{lvl}>")
        else:
            inner = render_highlighted_span(ln, entry, tip_ids) if entry else html.escape(ln)
            html_blocks.append(f'<div class="pk-line">{inner}</div>')
        if i in after_blank and raw_blocks:
            raw_blocks.append("")
        raw_blocks.append(ln)
        i += 1

    leftover = [e for e in flag_index.entries if e.num not in used_nums]
    if leftover:
        notes = [
            render_highlighted_span(e.messages[0] if e.messages else e.text or "จุดตรวจทาน", e, tip_ids)
            for e in leftover
        ]
        html_blocks.append(f'<div class="pk-tbl-notes">{" ".join(notes)}</div>')

    bar = render_flag_summary_strip(flag_index)
    return f'{bar}<div class="pk-doc-view">{"".join(html_blocks)}</div>', _receipt_markdown(raw_blocks, hard_breaks)


def render_blocks_html(page: schema.Page, flag_index: FlagIndex) -> str:
    """Render structured CPU or VLM `page.blocks` into crisp HTML with exact inline & table-cell highlights."""
    if not page.blocks and not (page.markdown or "").strip():
        return _empty_page(flag_index)

    tip_ids = _TipIdGen()
    parts: list[str] = []
    used_nums: set[int] = set()
    headings = {ln.strip() for ln in (page.markdown or "").splitlines() if ln.startswith("#")}       # "# 5" as printed is none

    for b in page.blocks:
        if b.html and "<table" in b.html.lower():
            tflags: list[FlagEntry] = []
            seen_n: set[int] = set()
            for lid in b.line_ids:
                e = flag_index.by_line_id.get(lid)
                if e and e.num not in seen_n:
                    tflags.append(e)
                    seen_n.add(e.num)
                    used_nums.add(e.num)
            for e in flag_index.by_block_id.get(b.id, []):
                if e.num not in seen_n:
                    tflags.append(e)
                    seen_n.add(e.num)
                    used_nums.add(e.num)
            parts.append(highlight_html_table(b.html, tflags, tip_ids))
            continue

        txt = (b.text or "").strip()
        if not txt:
            continue

        # Render line-by-line via exact `block.line_ids` when available
        line_htmls: list[str] = []
        if b.line_ids:
            for row in _rows_of_block(b, page.lines):
                cells: list[str] = []
                for lid in row:
                    ln_txt = page.lines[lid].text.strip()
                    m_hdr = _MD_HEADING_RE.match(ln_txt) if ln_txt in headings else None
                    clean_txt = m_hdr.group(2) if m_hdr else ln_txt
                    entry = flag_index.by_line_id.get(lid)
                    if entry is not None:
                        used_nums.add(entry.num)
                        cells.append(render_highlighted_span(clean_txt, entry, tip_ids))
                    else:
                        cells.append(html.escape(clean_txt))
                line_htmls.append('<span class="pk-gap"> </span>'.join(cells))
        else:
            for ln_txt in txt.splitlines():
                s = ln_txt.strip()
                if s:
                    m_hdr = _MD_HEADING_RE.match(s)
                    line_htmls.append(html.escape(m_hdr.group(2) if m_hdr else s))

        if not line_htmls:
            continue

        if b.label in _HEADING_LABELS:
            tag = "h2" if b.label == "doc_title" else "h3"
            parts.append(f'<{tag} class="pk-doc-h">{"<br>".join(line_htmls)}</{tag}>')
        elif b.label in ("header", "footer", "page_footnote", "figure_caption", "table_caption"):
            parts.append(f'<div class="pk-doc-meta">{"<br>".join(line_htmls)}</div>')
        else:
            parts.append(f'<div class="pk-doc-para">{"<br>".join(line_htmls)}</div>')

    # Fallback if blocks were empty but markdown exists
    if not parts and (page.markdown or "").strip():
        for ln in page.markdown.splitlines():
            s = ln.strip()
            if s:
                parts.append(f'<div class="pk-line">{html.escape(s)}</div>')

    # Surface any page-level orphan flags (e.g., ink_loss / slip_qr_mismatch not tied to a single line)
    leftover = [e for e in flag_index.line_less if e.num not in used_nums]
    if leftover:
        notes = [render_highlighted_span(e.messages[0] if e.messages else e.text or "จุดตรวจทาน", e, tip_ids) for e in leftover]
        parts.append(f'<div class="pk-tbl-notes">{" ".join(notes)}</div>')

    bar = render_flag_summary_strip(flag_index)
    return f'{bar}<div class="pk-doc-view">{"".join(parts)}</div>'
