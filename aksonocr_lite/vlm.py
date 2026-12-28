"""Optional Apache-2.0 Vision-Language Model (VLM) Backend + PruksaOCR Zero-Halu Cross-Audit.

Designed for open-weight Apache-2.0 Thai/English document VLMs (e.g. `typhoon-ai/typhoon-ocr2-2b`
via `llama-server`, `mlx_vlm.server`, `vLLM`, or `Ollama`) speaking the standard OpenAI-compatible
`/v1/chat/completions` vision API using Python stdlib only (zero extra dependencies).

Key differentiator vs standalone VLM OCR:
  Every VLM output is converted into PruksaOCR's standard `Page` schema with pixel-mapped bboxes
  and verified by PruksaOCR's deterministic Zero-Halu Audit layers:
    - Numeric syntax checks (malformed commas/decimals, mixed Thai/Arabic digits)
    - 13-digit Thai National ID / Tax ID Mod-11 checksum & BE/CE bilingual date cross-check
    - 2D accounting table arithmetic cross-check on VLM-generated HTML tables
    - BOT Slip Mini-QR & PromptPay EMVCo CRC-16 cryptographic cross-verification
    - Specular glare occlusion detection (flags VLM guesses over flash/hologram glare)
    - Optional CPU CTC numeric cross-check, both ways: a VLM number that disagrees with pure-vision OCR, and
      a number pure-vision OCR read with confidence that the VLM output lacks or has only somewhere else
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from . import schema
from .audit import (
    audit_table_arithmetic,
    audit_thai_id_and_dates,
    check_numeric_syntax,
    has_digits,
    strict_num_stream,
)
from .mdtext import hard_breaks, table_rows
from .inputs import load_pages
from .mobile import detect_glare_occlusion, rectify_card_or_doc
from .orient import PageOrientation, rotate, upright
from .slip_audit import audit_slip_and_qr

# Official Typhoon OCR V2 (Apache-2.0) doc2json prompt (from typhoon-ai/typhoon-ocr2-2b model card)
TYPHOON_OCR2_PROMPT = """- Extract layout information from the provided PDF image.
- For each layout element, output its bbox, category, and the text content within the bbox.
- Bbox format: [x1, y1, x2, y2].
- Allowed layout categories: ['header', 'title', 'text', 'figure', 'table', 'formula', 'figure_caption', 'table_caption', 'formula_caption', 'figure_footnote', 'table_footnote', 'page_footnote', 'footer'].
- Text extraction and formatting:
  1) For 'figure', the text field must be an empty string.
  2) For 'formula', format text as LaTeX.
  3) For 'table', format text as HTML.
  4) For all other categories (e.g., text, title), format text as Markdown.
- The output text must be exactly the original text from the image, with no translation or rewriting.
- Sort all layout elements in human reading order.
- Final output must be a single JSON object."""

_SEV_RANK = {"high": 0, "medium": 1, "low": 2}

_THAI_DIGITS_TO_ARABIC = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_NUM_RUN_RE = re.compile(r"[0-9][0-9,./-]*")                      # one number as written, no space inside
_NUM_GROUP_RE = re.compile(r"[0-9](?:[0-9,./-]|\s+(?=[0-9]))*")   # runs joined across spaces: 1 2345 67890 12 1
_MIN_OMIT_DIGITS = 4   # the forward check's floor: page numbers and list markers are no evidence of an omission


def _only_digits(s: str) -> str:
    return "".join(ch for ch in s if "0" <= ch <= "9")


def _number_groups(text: str) -> list[tuple[str, str, list[tuple[str, str]]]]:
    """Numbers of a line as (written, digits, runs).

    A run is one number with no space inside; a group is one or more runs joined across spaces. `digits` has
    Thai digits as Arabic and every separator dropped, so `1,234.50`, `1234.50` and `๑,๒๓๔.๕๐` compare equal.
    """
    text = text or ""
    t = text.translate(_THAI_DIGITS_TO_ARABIC)          # one character for one: offsets still fit `text`
    out = []
    for m in _NUM_GROUP_RE.finditer(t):
        runs = [
            (text[m.start() + r.start():m.start() + r.end()].rstrip(",./-"), _only_digits(r.group(0)))
            for r in _NUM_RUN_RE.finditer(m.group(0))
        ]
        out.append((text[m.start():m.end()].strip().rstrip(",./-"), _only_digits(m.group(0)), runs))
    return out


def _omitted_cpu_numbers(
    cpu_lines: list[schema.Line],
    vlm_lines: list[dict[str, Any]],
    figure_boxes: list[list[float]],
) -> list[schema.AuditSpan]:
    """Numbers the CPU read with confidence that the VLM output lacks, reported where the CPU saw them.

    The forward cross-check asks whether each VLM number exists on the CPU side, so a VLM that leaves out an
    amount column passes it with no finding at all. This is the other direction. Three outcomes:

    - the number is nowhere in the VLM output, because the VLM left it out or read other digits there:
      `vlm_omitted_numeric`, high;
    - it is in the VLM output, but not near where the CPU read it (a total kept in a sentence and dropped
      from its table cell): `vlm_numeric_elsewhere`, medium;
    - either of the two inside a region the VLM returned as a figure, whose text it leaves out by design: low.

    Numbers are compared as digit strings, so separators, Thai or Arabic digits and grouping do not count as a
    difference, and cells that one engine put on one line and the other on two are matched run by run.
    """
    where: dict[str, list[list[float]]] = {}
    for ld in vlm_lines:
        for _written, digits, runs in _number_groups(ld["text"]):
            for key in {digits, *(d for _w, d in runs)}:
                where.setdefault(key, []).append(ld["bbox"])

    def status(digits: str, box: list[float]) -> str:
        boxes = where.get(digits)
        if not boxes:
            return "absent"
        x1, y1, x2, y2 = box
        m = max(8.0, y2 - y1)   # VLM boxes are whole blocks or even slices of one: allow a line height of slack
        for ox1, oy1, ox2, oy2 in boxes:
            if min(x2 + m, ox2) > max(x1 - m, ox1) and min(y2 + m, oy2) > max(y1 - m, oy1):
                return "here"
        return "elsewhere"

    spans: list[schema.AuditSpan] = []
    for cl in cpu_lines:
        box = [float(v) for v in cl.bbox]
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        in_figure = any(fx1 <= cx <= fx2 and fy1 <= cy <= fy2 for fx1, fy1, fx2, fy2 in figure_boxes)
        for written, digits, runs in _number_groups(cl.text):
            if len(digits) < _MIN_OMIT_DIGITS:
                continue
            units = [(written, digits, status(digits, box))]
            if units[0][2] == "absent" and len(runs) > 1:
                # the CPU put two cells on one line: judge each number on its own, unless none is found either
                parts = [(w, d, status(d, box)) for w, d in runs if len(d) >= _MIN_OMIT_DIGITS]
                if parts and any(st != "absent" for _w, _d, st in parts):
                    units = parts
            for w, _d, st in units:
                if st == "here":
                    continue
                conf = f"{cl.char_confidence:.2f}" if cl.char_confidence else "n/a"
                if st == "absent":
                    kind, sev = "vlm_omitted_numeric", "high"
                    msg = f"pure-vision CPU OCR read '{w}' here (confidence {conf}) but the VLM output has no such number"
                    tail = "dropped here or read as something else; verify pixels"
                else:
                    kind, sev = "vlm_numeric_elsewhere", "medium"
                    msg = (f"pure-vision CPU OCR read '{w}' here (confidence {conf}); the VLM output has this number "
                           "only in another place")
                    tail = "it may have been dropped here; verify pixels"
                if in_figure:
                    sev = "low"
                    tail = "inside a region the VLM returned as a figure, whose text it does not transcribe"
                msg += " — " + tail
                spans.append(schema.AuditSpan(
                    kind=kind, severity=sev, bbox=list(cl.bbox), text=w, message=msg,
                    candidates=[[cl.text, round(float(cl.char_confidence), 4)]],
                ))
    return spans


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)(?:\n```|$)", re.DOTALL | re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass
class VLMConfig:
    base_url: str = "http://127.0.0.1:8089/v1"
    model: str = "typhoon-ocr2-2b"
    api_key: str = "local"
    timeout: float = 120.0
    max_tokens: int = 8192
    temperature: float = 0.0
    min_long_side: int = 1600      # Required by Typhoon OCR V2 for crisp small/receipt text
    max_long_side: int = 2400      # Cap giant 12MP photos for fast vision encoding
    jpeg_quality: int = 92
    rotate: bool = True            # Auto-rotate 0/90/180/270° using lightweight doc_ori.onnx
    mobile_preprocess: bool = False
    keep_header_footer: bool = True
    audit: bool = True
    audit_table_math: bool = True
    audit_glare: bool = True
    audit_slip_qr: bool = True


def check_vlm_server(base_url: str, timeout: float = 2.0, api_key: str = "") -> tuple[bool, list[str]]:
    """Probe an OpenAI-compatible VLM server (`/models` or `/health`). Returns (ok, model_ids)."""
    base = base_url.rstrip("/")
    for url in (f"{base}/models", base.replace("/v1", "") + "/health"):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    raw = resp.read().decode("utf-8", errors="ignore")
                    try:
                        data = json.loads(raw)
                        models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict)]
                        if models or data.get("status") == "ok":
                            return True, models
                    except json.JSONDecodeError:
                        return True, []
        except Exception:
            continue
    return False, []


def prepare_vlm_image(img_bgr: np.ndarray, min_long_side: int = 1600, max_long_side: int = 2400) -> np.ndarray:
    """Enlarge small pages to >= min_long_side (required by Typhoon OCR V2) and cap huge camera photos."""
    h, w = img_bgr.shape[:2]
    long_side = max(h, w)
    if long_side < min_long_side:
        s = min_long_side / float(long_side)
        return cv2.resize(img_bgr, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_CUBIC)
    if long_side > max_long_side:
        s = max_long_side / float(long_side)
        return cv2.resize(img_bgr, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    return img_bgr


def parse_vlm_elements(raw: str) -> list[dict[str, Any]]:
    """Parse Typhoon OCR V2 JSON list output (handles code fences, <think> tags, and truncated tails)."""
    cleaned = _THINK_RE.sub("", raw or "").strip()
    m = _JSON_FENCE_RE.search(cleaned)
    text = (m.group(1) if m else cleaned).strip()
    # Locate outer JSON array if wrapped in prose
    if not text.startswith("["):
        idx = text.find("[")
        if idx != -1:
            text = text[idx:]

    data: Any = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Handle output truncated at token limit by trimming the last incomplete object
        cut = text.rfind('{"bbox"')
        if cut > 1:
            try:
                data = json.loads(text[:cut].rstrip().rstrip(",") + "]")
            except json.JSONDecodeError:
                data = None

    if isinstance(data, dict):
        for key in ("elements", "layout", "blocks", "items"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            data = [data] if "text" in data or "bbox" in data else []

    if not isinstance(data, list):
        # Fallback: treat raw text as a single full-page text block
        return [{"bbox": [0, 0, 1000, 1000], "category": "text", "text": cleaned}] if cleaned else []

    out: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        bb = item.get("bbox", [0, 0, 1000, 1000])
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            bb = [0, 0, 1000, 1000]
        try:
            coords = [float(v) for v in bb]
        except (TypeError, ValueError):
            coords = [0.0, 0.0, 1000.0, 1000.0]
        out.append({
            "bbox": coords,
            "category": str(item.get("category", "text") or "text").strip().lower(),
            "text": str(item.get("text", "") or ""),
        })
    return out


def bbox_1000_to_pixels(bbox: list[float], width: int, height: int) -> list[float]:
    """Map Typhoon OCR V2's 0–1000 normalized grid bbox into pixel coordinates [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = bbox
    px1 = max(0.0, min(float(width), x1 * width / 1000.0))
    py1 = max(0.0, min(float(height), y1 * height / 1000.0))
    px2 = max(px1, min(float(width), x2 * width / 1000.0))
    py2 = max(py1, min(float(height), y2 * height / 1000.0))
    return [round(px1, 1), round(py1, 1), round(px2, 1), round(py2, 1)]


def elements_to_markdown(elements: list[dict[str, Any]], keep_header_footer: bool = True) -> str:
    skip = set() if keep_header_footer else {"header", "footer", "page_footnote"}
    parts: list[str] = []
    for e in elements:
        cat = e.get("category", "text")
        txt = (e.get("text") or "").strip()
        if not txt or cat in skip:
            continue
        if cat == "title" and not txt.startswith("#") and "<table" not in txt.lower():
            parts.append("\n".join(f"## {l.strip()}" for l in txt.splitlines() if l.strip()))
        else:
            parts.append(table_rows(hard_breaks(txt)))
    return "\n\n".join(parts)


def _strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", s)).strip()


def _extract_table_cell_texts(html_str: str) -> list[str]:
    return [
        _strip_html(m.group(1))
        for m in re.finditer(r"<t[dh][^>]*>(.*?)</t[dh]>", html_str, flags=re.IGNORECASE | re.DOTALL)
        if _strip_html(m.group(1))
    ]


class VLMConverter:
    """OpenAI-compatible Apache-2.0 VLM document parser wrapped with PruksaOCR Zero-Halu Audit."""

    def __init__(self, config: VLMConfig | None = None, page_ori: PageOrientation | None = None, **kw):
        self.cfg = config or VLMConfig(**kw)
        self._page_ori = page_ori

    def _get_page_ori(self) -> PageOrientation | None:
        if not self.cfg.rotate:
            return None
        if self._page_ori is None:
            self._page_ori = PageOrientation("cpu")
        return self._page_ori

    def _call_vlm(self, img_bgr: np.ndarray, prompt: str = TYPHOON_OCR2_PROMPT) -> str:
        prepped = prepare_vlm_image(img_bgr, self.cfg.min_long_side, self.cfg.max_long_side)
        ok, buf = cv2.imencode(".jpg", prepped, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.cfg.jpeg_quality)])
        if not ok:
            raise RuntimeError("Failed to encode image as JPEG for VLM request")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        payload = {
            "model": self.cfg.model,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.cfg.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"VLM server returned HTTP {e.code}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Cannot reach VLM server ({type(e.reason).__name__})") from e
        except (TimeoutError, OSError, json.JSONDecodeError, ValueError) as e:
            raise RuntimeError(f"VLM server communication failed ({type(e).__name__})") from e

        if not isinstance(body, dict):
            raise RuntimeError("VLM server returned malformed response")
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError("VLM server returned no choices")
        msg = choices[0].get("message", {})
        return str(msg.get("content") or "")

    def convert_image(
        self,
        img_bgr: np.ndarray,
        page_num: int = 1,
        cpu_ref_page: schema.Page | None = None,
        cpu_ref_image: np.ndarray | None = None,
    ) -> schema.Page:
        """Parse a single BGR page with the VLM and run PruksaOCR Zero-Halu verification layers.

        cpu_ref_page: the same page read by a `Converter`, whose numbers are compared with the VLM's. cpu_ref_image:
        `converter.picture(img_bgr, cpu_ref_page)`, needed where that page was flattened (`cpu_ref_page.flattened`)."""
        timings: dict[str, float] = {}
        t0 = time.perf_counter()

        work = img_bgr
        did_rect = False
        if self.cfg.mobile_preprocess and (cpu_ref_page is None or cpu_ref_page.rectified):    # that pass saw whether text is lost
            work, did_rect = rectify_card_or_doc(work)
            timings["mobile"] = round(time.perf_counter() - t0, 4)

        rot, deskew = 0, 0.0
        photo_area = float(work.shape[0] * work.shape[1])
        t_ori = time.perf_counter()
        seen = cpu_ref_image
        if seen is None and cpu_ref_page is not None and not cpu_ref_page.flattened:
            seen = upright(work, cpu_ref_page)
        same_frame = seen is not None and cpu_ref_page is not None and seen.shape[1::-1] == (cpu_ref_page.width, cpu_ref_page.height)
        if same_frame:          # read the picture the CPU pass read, so that the numbers can be compared line by line
            work, rot, deskew = seen, cpu_ref_page.rotation, cpu_ref_page.deskew
        else:
            ori = self._get_page_ori()
            if ori is not None:
                rot = ori(work)
                if rot:
                    work = rotate(work, rot)
        flattened = same_frame and cpu_ref_page.flattened
        timings["orient"] = round(time.perf_counter() - t_ori, 4)

        h, w = work.shape[:2]
        t_vlm = time.perf_counter()
        raw_out = self._call_vlm(work)
        timings["vlm"] = round(time.perf_counter() - t_vlm, 4)

        elements = parse_vlm_elements(raw_out)
        md = elements_to_markdown(elements, keep_header_footer=self.cfg.keep_header_footer)

        # Convert VLM elements into PruksaOCR standard Block + Line objects (with pixel bboxes)
        out_blocks: list[schema.Block] = []
        out_lines: list[schema.Line] = []
        line_dicts: list[dict[str, Any]] = []
        block_dicts: list[dict[str, Any]] = []

        for bi, e in enumerate(elements):
            cat = e["category"]
            txt = e["text"].strip()
            bb = bbox_1000_to_pixels(e["bbox"], w, h)
            x1, y1, x2, y2 = bb
            is_table = cat == "table" and "<table" in txt.lower()
            html_str = txt if is_table else None
            block_lids: list[int] = []

            # Split multi-line text elements vertically across their bbox so audit overlays pinpoint rows
            if is_table:
                sub_texts = _extract_table_cell_texts(txt)
            else:
                sub_texts = [ln.strip() for ln in txt.splitlines() if ln.strip()]

            n_sub = max(1, len(sub_texts))
            for si, st in enumerate(sub_texts):
                lid = len(out_lines)
                if is_table or n_sub == 1:
                    lbb = list(bb)
                else:
                    row_h = (y2 - y1) / float(n_sub)
                    lbb = [round(x1, 1), round(y1 + si * row_h, 1), round(x2, 1), round(y1 + (si + 1) * row_h, 1)]
                lx1, ly1, lx2, ly2 = lbb
                poly = [[lx1, ly1], [lx2, ly1], [lx2, ly2], [lx1, ly2]]
                out_lines.append(schema.Line(
                    text=st,
                    confidence=0.95,
                    char_confidence=0.95,
                    bbox=lbb,
                    poly=poly,
                ))
                line_dicts.append({
                    "text": st,
                    "bbox": lbb,
                    "poly": poly,
                    "char_confidence": 0.95,
                    "_line_id": lid,
                })
                block_lids.append(lid)

            out_blocks.append(schema.Block(
                id=bi,
                label=cat,
                bbox=bb,
                score=0.95,
                order=bi,
                text=_strip_html(txt) if is_table else txt,
                html=html_str,
                line_ids=block_lids,
            ))
            block_dicts.append({
                "id": bi,
                "label": cat,
                "bbox": bb,
                "html": html_str,
                "_lines": block_lids,
            })

        # Run PruksaOCR Deterministic Zero-Halu Audit Layers on VLM output!
        audit_issues: list[schema.AuditSpan] = []
        audit_summary: dict[str, Any] = {}
        if self.cfg.audit:
            t_aud = time.perf_counter()
            line_to_block = {li: b.id for b in out_blocks for li in b.line_ids}
            flagged_lids: set[int] = set()

            # Layer 3: Deterministic numeric syntax audit
            for ld in line_dicts:
                lid = ld["_line_id"]
                findings = check_numeric_syntax(ld["text"])
                for kind, sev, msg in findings:
                    audit_issues.append(schema.AuditSpan(
                        kind=kind,
                        severity=sev,
                        bbox=list(ld["bbox"]),
                        text=ld["text"],
                        message=msg,
                        line_id=lid,
                        block_id=line_to_block.get(lid),
                    ))
                    flagged_lids.add(lid)

            # Layer 4A: 2D Accounting Table Arithmetic Cross-Check on VLM HTML tables
            if self.cfg.audit_table_math:
                for b in out_blocks:
                    if b.html:
                        blines = [line_dicts[i] for i in b.line_ids]
                        for sp in audit_table_arithmetic(b.html, b.bbox, block_id=b.id, block_lines=blines):
                            audit_issues.append(sp)
                            if sp.line_id is not None:
                                flagged_lids.add(sp.line_id)

            # Layer 4B: Thai National ID / Tax ID Mod-11 Checksum & Bilingual BE/CE Date Cross-Check
            for sp in audit_thai_id_and_dates(line_dicts):
                audit_issues.append(sp)
                if sp.line_id is not None:
                    flagged_lids.add(sp.line_id)

            # Layer 4C: Specular Glare Occlusion Detector (catches VLM guessing over flash/hologram glare!)
            if self.cfg.audit_glare:
                for gsp in detect_glare_occlusion(work, line_dicts, photo_area=photo_area):
                    if gsp.line_id is not None:
                        gsp.block_id = line_to_block.get(gsp.line_id)
                        flagged_lids.add(gsp.line_id)
                    gsp.message = f"[VLM Glare Guard] {gsp.message}"
                    audit_issues.append(gsp)

            # Layer 4D: BOT Slip Mini-QR & PromptPay EMVCo CRC-16 Cryptographic Verification
            decoded_qrs: list[dict] = []
            if self.cfg.audit_slip_qr:
                slip_issues, decoded_qrs = audit_slip_and_qr(work, line_dicts, blocks=block_dicts)
                for sp in slip_issues:
                    audit_issues.append(sp)
                    if sp.line_id is not None:
                        flagged_lids.add(sp.line_id)

            # Layer 5 (Optional): Cross-check VLM numeric lines against confident pure-vision CPU OCR!
            if same_frame:
                _num_tok_re = re.compile(r"[0-9๐-๙](?:[0-9๐-๙,./-]|\s+(?=[0-9๐-๙]))*")

                def _num_tokens(txt: str) -> set[str]:
                    return {
                        strict_num_stream(m.group(0))
                        for m in _num_tok_re.finditer(txt or "")
                        if len(strict_num_stream(m.group(0))) >= 4
                    }

                # Exclude CPU lines flagged as high-severity or glare-occluded in EITHER cl.audit OR page.audit_issues
                bad_cpu_lids = {
                    sp.line_id for sp in (cpu_ref_page.audit_issues or [])
                    if sp.line_id is not None and (sp.severity == "high" or sp.kind == "glare_occlusion")
                }
                confident_cpu_lines = [
                    cl for ci, cl in enumerate(cpu_ref_page.lines)
                    if ci not in bad_cpu_lids
                    and (cl.char_confidence == 0.0 or cl.char_confidence >= 0.85)
                    and not (
                        cl.audit
                        and (
                            any(s.severity == "high" for s in cl.audit.spans)
                            or "glare_occlusion" in (cl.audit.reasons or [])
                        )
                    )
                ]
                cpu_nums = {
                    strict_num_stream(l.text)
                    for l in confident_cpu_lines
                    if len(strict_num_stream(l.text)) >= 3
                }
                for ld in line_dicts:
                    v_num = strict_num_stream(ld["text"])
                    if len(v_num) >= 4 and v_num not in cpu_nums:
                        v_toks = _num_tokens(ld["text"])
                        lx1, ly1, lx2, ly2 = ld["bbox"]
                        for cl in confident_cpu_lines:
                            cx1, cy1, cx2, cy2 = cl.bbox
                            ix = max(0.0, min(lx2, cx2) - max(lx1, cx1))
                            iy = max(0.0, min(ly2, cy2) - max(ly1, cy1))
                            if ix > 0 and iy > 0:
                                c_num = strict_num_stream(cl.text)
                                c_toks = _num_tokens(cl.text)
                                # Allow merged multi-date lines ONLY when every discrete >=4-char numeric token matches verbatim
                                merged_match = bool(c_toks and v_toks and (c_toks <= v_toks or v_toks <= c_toks))
                                if len(c_num) >= 4 and c_num != v_num and not merged_match:
                                    audit_issues.append(schema.AuditSpan(
                                        kind="vlm_cpu_numeric_mismatch",
                                        severity="high",
                                        bbox=list(ld["bbox"]),
                                        text=ld["text"],
                                        message=f"VLM numeric '{v_num}' disagrees with pure-vision CPU OCR '{c_num}' — verify pixels",
                                        candidates=[[ld["text"], 0.5], [cl.text, 0.5]],
                                        line_id=ld["_line_id"],
                                        block_id=line_to_block.get(ld["_line_id"]),
                                    ))
                                    flagged_lids.add(ld["_line_id"])
                                    break

                # ...and the other direction: confident CPU numbers the VLM output lacks (no VLM line to attach to)
                audit_issues.extend(_omitted_cpu_numbers(
                    confident_cpu_lines, line_dicts, [b.bbox for b in out_blocks if b.label == "figure"]
                ))

            # Attach LineAudit objects to out_lines so UI overlays highlight flagged VLM boxes
            spans_by_lid: dict[int, list[schema.AuditSpan]] = {}
            for sp in audit_issues:
                if sp.line_id is not None:
                    spans_by_lid.setdefault(sp.line_id, []).append(sp)
            for idx, ln in enumerate(out_lines):
                lsp = spans_by_lid.get(idx, [])
                needs_rev = idx in flagged_lids
                ln.audit = schema.LineAudit(
                    risk_score=0.80 if any(s.severity == "high" for s in lsp) else (0.45 if needs_rev else 0.02),
                    needs_review=needs_rev,
                    has_numeric=has_digits(ln.text),
                    min_char_conf=0.95,
                    min_margin=0.95,
                    min_num_conf=0.95 if has_digits(ln.text) else 1.0,
                    min_num_margin=0.95 if has_digits(ln.text) else 1.0,
                    min_dotcomma_margin=1.0,
                    max_blank_num_alt=0.0,
                    max_blank_dotcomma_alt=0.0,
                    reasons=[s.kind for s in lsp],
                    spans=lsp,
                )

            audit_issues.sort(key=lambda s: (_SEV_RANK.get(s.severity, 9), s.bbox[1], s.bbox[0]))
            n_lines = len(out_lines)
            n_num = sum(1 for l in out_lines if l.audit and l.audit.has_numeric)
            n_flag = len(flagged_lids)
            n_flag_num = sum(1 for i in flagged_lids if i < n_lines and out_lines[i].audit and out_lines[i].audit.has_numeric)
            audit_summary = {
                "engine": f"vlm:{self.cfg.model}",
                "total_lines": n_lines,
                "numeric_lines": n_num,
                "flagged_lines": n_flag,
                "flagged_numeric_lines": n_flag_num,
                "review_rate_pct": round(100.0 * n_flag / max(n_lines, 1), 2),
                "numeric_review_rate_pct": round(100.0 * n_flag_num / max(n_num, 1), 2) if n_num else 0.0,
                "total_issues": len(audit_issues),
                "high_severity_issues": sum(1 for s in audit_issues if s.severity == "high"),
                "issues_by_kind": dict(Counter(s.kind for s in audit_issues)),
                **({} if cpu_ref_page is None else {"numbers_checked_against_cpu": same_frame}),
                "qr_codes_decoded": len(decoded_qrs),
                "qr_codes_crc_verified": sum(1 for q in decoded_qrs if q.get("parsed") and q["parsed"].get("crc_valid")),
            }
            timings["audit"] = round(time.perf_counter() - t_aud, 4)

        timings["total"] = round(time.perf_counter() - t0, 4)
        return schema.Page(
            index=page_num - 1,
            width=w,
            height=h,
            rotation=rot,
            deskew=deskew,
            dewarped=bool(did_rect or (same_frame and cpu_ref_page.dewarped)),
            flattened=flattened,
            rectified=bool(did_rect or (same_frame and cpu_ref_page.rectified)),
            markdown=md,
            blocks=out_blocks,
            lines=out_lines,
            timings=timings,
            audit_issues=audit_issues,
            audit_summary=audit_summary,
        )

    def convert(self, source, dpi: int = 150, pages: list[int] | None = None):
        for idx, img in enumerate(load_pages(source, dpi=dpi, pages=pages), 1):
            yield self.convert_image(img, page_num=idx)
