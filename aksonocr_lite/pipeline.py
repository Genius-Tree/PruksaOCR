"""Page pipeline: page rotation -> (dewarp) -> layout + text lines -> tables -> reading-order merge -> (audit) -> Markdown."""
from __future__ import annotations

import math
import re
import statistics
import time
import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Iterator

import cv2
import numpy as np

from . import schema
from .audit import (
    AFTER_PRICE,
    CTCAnalyzer,
    OpenThai22Verifier,
    audit_table_arithmetic,
    audit_thai_id_and_dates,
    detect_ink_loss,
    extract_table_continuation_state,
    materialize_line_audit,
)
from .blanks import add_dotted_blanks
from .cleanup import drop_background, drop_scraps, split_at_gutters
from .det import TextDetector, crop_quad
from .frames import find_frames, order_in_frames
from .inputs import load_pages
from .layout import LayoutDetector, _row_major_generic, fill_missing_order_dicts
from .mdtext import heading_block, join_blocks, plain_text, table_rows, text_block
from .mobile import card_outline, cut_out, detect_glare_occlusion, flatten_illumination_lab, outline_size, rectify_card_or_doc
from .order import settle_order
from .orient import LineOrientation, PageOrientation, _levelling, level, level_quads, rotate, rotate_quads, text_direction, upright
from .raised import mark_raised
from .rec import Recognizer
from .router import decide_layout_order_from_blocks, is_prose
from .slip_audit import audit_slip_and_qr, detect_and_decode_qrs
from .stamp import Stamp, crosses, cut_round, drop_stamp_lines, find_stamps, is_stamp, lift_stamps, shares_ink, touches
from .table import HybridTableStructure, TableStructure, find_empty_ink_cells, find_lone_dashes, grid_to_html, is_dash_ink, is_likely_chart_crop, rows_as_printed
from .watermark import drop_copies, lift_watermark, put_back

HEADING_LABELS = {"doc_title", "paragraph_title"}
TABLE_LABELS = {"table"}
FIGURE_LABELS = {"image", "chart", "seal"}
FORMULA_LABELS = {"display_formula", "inline_formula", "algorithm"}  # read as OCR text (no formula model)
_SEV_RANK = {"high": 0, "medium": 1, "low": 2}


# Config.det_model -> detector weights (see models.MODEL_FILES)
DET_MODELS = {"medium": "det.onnx", "small": "det_small.onnx", "tiny": "det_tiny.onnx"}
DOCUMENT_MODES = ("standard", "table", "historical")


@dataclass
class Config:
    device: str = "auto"                 # auto | cpu | cuda: layout, detection, tables, dewarp
    small_device: str = "cpu"            # recognizer + orientation classifiers. These are tiny and see a new input
                                         # shape for almost every crop width; on CUDA each new shape costs ~50 ms of
                                         # setup, so CPU is several times faster even on a GPU machine.
    dpi: int = 150                       # PDF render resolution
    rotate: bool = True                  # page orientation correction (0/90/180/270), checked against the text lines
    level_min_deg: float = 5.0           # with `rotate`: also turn a page whose lines lean this much, by the exact angle
    dewarp: bool | str = "auto"          # flatten curled/photographed pages. "auto": only pages whose text lines lean
                                         # or fan out; ~290 MB of weights are fetched at the first one, and where they
                                         # cannot be had such a page is read unflattened, with a warning.
                                         # True: every page. False: none (`--no-dewarp`)
    mobile_preprocess: bool = False      # Phase 4B: 4-pt card/slip rectification + chroma-safe CIE L*a*b* shadow flatten (Apache-2.0 OpenCV)
    tables: bool | str = True            # table structure. False: tables are emitted as plain OCR text. "sure" (photos): only
                                         # when the rows of every table on the page stand as they are printed, or the page
                                         # is running text, which no receipt or bill is
    table_model: str = "tatr"            # tatr (default 1.0.0) | wired (OpenCV wired -> TATR) | slanet_plus (7.8MB) | slanet_det (137MB) | slanext (PP-TableMagic) | slanext_wireless
    table_wired_grid: bool = True        # use pixel-exact OpenCV wired-line grid on fully bordered tables (non-tatr modes)
    table_cell_det: bool = True          # fuse SLANeXt/slanet_det topology with RT-DETR-L physical cell bboxes (Apache-2.0)
    table_prune_empty_cols: bool = True  # prune phantom 100%-empty spacer columns in non-tatr modes
    table_cell_recovery: bool = False    # crop & re-read empty table cells that contain dark ink (recovers missed '-' / '0' / short numbers)
    skip_stamps: bool = True             # leave out the words of a round ink stamp. A coloured stamp is taken out of the
                                         # picture before the page is read, so print under it is read clean (see stamp.py)
    skip_watermark: bool = True          # leave out a phrase printed in pale ink all over the page behind the text. It
                                         # is taken out of the picture and the page read again (see watermark.py)
    raised_numbers: bool = True          # keep a small raised number (footnote mark, power) apart from what it follows:
                                         # "ข้อ ๙๓<sup>๑๖</sup>", not "ข้อ ๙๓๑๖" (see raised.py)
    table_dashes: bool = True            # put back the lone '-' marks of a table that the detector passed over
    dotted_blanks: bool = True           # put back the dotted blanks of a form ("วันที่ ........ เดือน ........") that the
                                         # detector and the recognizer leave out or shorten
    table_min_score: float = 0.9         # layout confidence a table region needs to be parsed as a table
    table_ocr: bool = True               # re-detect text inside table/chart crops (tighter boxes per cell)
    det_model: str = "medium"            # medium | small | tiny: PP-OCRv6 detector tier for the full-page pass.
                                         # The page pass is the slowest stage; small and tiny run it in about 30% and
                                         # 20% of the time and cost about one point on OpenThaiOCR-Bench-v1 (small on
                                         # old books, tiny on the other sets). They do not box a lone '-' in a table
                                         # cell, so table and chart crops keep the medium model (see table_ocr).
    det_limit_side_len: int = 1280
    det_thresh: float = 0.3
    det_box_thresh: float = 0.3
    det_unclip_ratio: float = 2.0
    table_det_unclip_ratio: float = 1.2
    layout_model: str = "v4"             # v4 (PP-DocLayoutV4 quad + D2RO reading order, 1.5x faster) | v3 (PP-DocLayoutV3)
    layout_threshold: float = 0.1
    line_flip: bool | str = "auto"       # "auto": read a line 180 deg too only when its upright reading is unsure;
                                         # True: always read both ways (1.0.0, twice the recognition work);
                                         # False: upright only
    rec_budget: int = 3_000_000          # recognizer batch size in pixels
    rec_model_path: str | None = None    # optional local drop-in ONNX weights (e.g. thermal-tuned rec.onnx)
    second_rec_path: str | None = None   # ONNX weights of a second recognizer with the same classes as rec.onnx. It
                                         # reads the lines the first is unsure of and every line with a digit. Where
                                         # the two differ in up to six places, both score every mix of their readings on
                                         # the picture (see Recognizer._choose; audited as `second_reader`)
    second_rec_gate: float = 0.98        # a line below this char_confidence is read a second time
    second_rec_margin: float = 0.0       # how much better another text must score to replace the first reading
    second_rec_min: float = 0.6          # how sure the second reading must be at least: where both guess it is no help
    second_rec_lm: float = 0.1           # weight of the language model in that score; it has no say about numbers,
                                         # abbreviations and codes. 0: only what the recognizers see counts
    timings: bool = True
    reading_order: str = "layout"        # layout | rows | xycut | auto.
                                         # layout: PP-DocLayoutV4 D2RO (or V3 + column-aware row-major fill_missing_order).
                                         # rows: snowball-proof horizontal row-major (best for row-aligned tables/forms).
                                         # xycut: recursive XY-Cut (handles multi-column pages + full-width headers).
                                         # auto: single-pass PP-DocLayoutV4 decision (table-dominant -> rows+cell_recovery, else layout).
    line_fallback: bool = True           # when the layout model leaves at least half of a page's text lines outside
                                         # every region it found (receipts and slips photographed in the hand), its
                                         # regions do not describe the page: the lines are read as one block, row
                                         # by row. Pages with a table keep the layout model's regions.
                                         # (`--no-line-fallback`)
    order_guard: bool = True             # reading_order="layout" only: when the layout model's order reads most
                                         # stacked block pairs bottom block first, the prediction has failed and
                                         # that page falls back to `rows` order (see layout_order_inverted)
    settle_order: bool = True            # reading_order="layout" only: repair the three mistakes of the layout model's
                                         # order that the printed lines settle by themselves (see order.py)
    frame_order: bool = True             # a page that draws boxes around groups of lines (flow chart, form, poster) is
                                         # read box by box instead of joining rows across boxes (see frames.py)
    row_amounts: bool = True             # sums of money that the layout model boxed on their own go back to the row of
                                         # the item they belong to (see attach_row_amounts; not with xycut)
    row_overlap: float = 0.3             # y-overlap (fraction of the shorter block) to count as the same row
    keep_short_captions: bool = False    # emit a figure's text even when it is a single short line. Off keeps
                                         # 1.0.0 behaviour, which discards it silently.
    figure_text: str = "keep"            # keep | confident | drop: text the detector finds inside a picture.
                                         # keep: emit it (a picture holding 3+ lines is treated as a text block);
                                         #   right for slides, screenshots and infographics, but a product photo
                                         #   contributes whatever could be made of its packaging.
                                         # confident: emit it only when it reads like print (median line confidence
                                         #   >= figure_text_min_conf); otherwise the picture is just <figure>.
                                         # drop: pictures never contribute text; captions outside them still do.
    figure_text_min_conf: float = 0.90   # per-line char_confidence a picture's text must reach under "confident"
    line_image: bool = True              # an input that is itself one text line (a small strip in which the detector
                                         # found at most one line) is also read whole, and the more confident of the
                                         # two readings is kept. The recognizer is sensitive to how a line is
                                         # cropped, and on a line crop the detector's box is a second, worse crop.
    lm: bool = True                      # re-read uncertain Thai clusters against a character n-gram model and a
                                         # word list (see lm.py). Digits and punctuation are never changed, and
                                         # with `audit` every line the model changed is reported (`lm_rescored`).
                                         # False: plain greedy decode (1.0.0).
    lm_path: str | None = None           # your own model (`python -m aksonocr_lite.lm build`). None: the bundled one
    lm_latin: bool = True                # also settle uncertain letters of common document English words
                                         # (VAT, Name, Total): I/l, U/V, m/n look alike to the recognizer
    lexicon_path: str | None = None      # word list, one per line, for the rescoring guard (None: the bundled one)
    lm_alpha: float = 0.2                # weight of the language model against the recognizer's own probability
    lm_gate: float = 0.98                # clusters the recognizer is at least this sure of are left alone
    lm_margin: float = 2.0               # score gain required to swap one dictionary word for another
    lm_min_thai: int = 4                 # lines with fewer Thai characters than this are not rescored (no context)
    # Phase 1: Verifiable Zero-Halu Audit Engine (all off by default for 1.0.0 backward compatibility)
    audit: bool = False                  # enable 5-layer audit telemetry & localized review flags
    audit_threshold: float = 0.25        # composite risk_score threshold for needs_review
    audit_ink_loss: bool = True          # detect un-boxed dark ink clusters inside text/table blocks
    audit_table_math: bool = True        # cross-check column/row totals, 2D triangulation, % share, 7% VAT, qty*price
    audit_glare: bool = True             # Phase 4B: detect specular glare occlusion on glossy IDs/photos (0 FP on white paper)
    audit_slip_qr: bool = True           # Phase 4B: BOT Mini-QR & PromptPay EMVCo QR cross-verifier + slip arithmetic rules
    verifier: str | None = None          # optional secondary verifier: None | "openthai22" | "akson_num_h64" | "triple" (Apache-2.0)
    verifier_risk_gate: float = 0.0      # 0.0 = verify all numeric lines; >0 = verify only risk >= gate
    verifier_dir: str | None = None      # optional directory for verifier weights (e.g. .cache/akson_num_h64)
    numeric_rescue: bool = False         # opt-in conservative H64 rescue on syntax-error / low-margin numeric cells (audited)
    extra: dict = field(default_factory=dict)
    thai_visual_path: str | None = None  # experimental Thai cluster verifier, disabled unless weights are supplied
    thai_consonants_only: bool = False   # keep every vowel and tone identical to the original OCR output
    thai_repeat: bool = False            # require corroboration from another line in this document
    thai_repeat_bonus: bool = False      # reward repeated words but allow strong uncorroborated readings
    thai_context_names: bool = False     # repeat bonus with context-sensitive name protection
    thai_overlap: bool = False           # verify short, nested noise rows against full Thai lines
    thai_ornaments: bool = False         # include Latin fragments and decorative rules
    thai_recovery: bool = False          # recover unboxed printed text, insertions only
    thai_reading_order: bool = False     # permute intact Thai boxes after all text decisions
    thai_line_segmentation: bool = False  # regroup existing OCR boxes by physical baseline
    thai_small_boxes: bool = False        # place raised right-edge markers after their hosts
    thai_quote_pairs: bool = False        # report printed opening/closing quotes from image evidence
    thai_quote_order: bool = False        # also place detached closing boxes after their quoted text
    thai_quote_adaptive: bool = False     # additional multiscale matches are report-only
    thai_regions: bool = True             # attach region metadata without changing the page
    thai_chart_tables: bool = False       # split table cells out of chart metadata
    mode: str = "standard"               # document analysis only, never rewrite or reorder OCR text

    def __post_init__(self) -> None:
        if self.mode not in DOCUMENT_MODES:
            raise ValueError(f"unsupported document mode: {self.mode!r} (expected one of {DOCUMENT_MODES})")
        if self.mode == "table":
            self.thai_chart_tables = True
        elif self.mode == "historical":
            self.thai_quote_adaptive = True
        if self.thai_chart_tables and not self.thai_regions:
            raise ValueError("table mode and thai_chart_tables require thai_regions")
        if self.thai_quote_order or self.thai_quote_adaptive:
            self.thai_quote_pairs = True
        if self.thai_ornaments:
            self.thai_overlap = True
        if self.thai_context_names:
            self.thai_repeat_bonus = True
        if self.thai_repeat and self.thai_repeat_bonus:
            raise ValueError("Select only one Thai repeat policy")
        if self.thai_repeat or self.thai_repeat_bonus:
            if not self.lm or not self.thai_visual_path:
                raise ValueError("Thai repeat policies require thai_visual_path and the language model")
            self.thai_consonants_only = True
        if self.thai_consonants_only and not self.thai_visual_path:
            raise ValueError("thai_consonants_only requires thai_visual_path")
        if self.figure_text not in ("keep", "confident", "drop"):
            raise ValueError(f"unsupported figure_text: {self.figure_text!r} (expected 'keep', 'confident' or 'drop')")
        if self.tables not in (True, False, "sure"):
            raise ValueError(f"unsupported tables: {self.tables!r} (expected True, False or 'sure')")
        if not (isinstance(self.line_flip, bool) or self.line_flip == "auto"):
            # any other string is truthy and would silently mean "always"
            raise ValueError(f"unsupported line_flip: {self.line_flip!r} (expected True, False or 'auto')")
        if self.det_model not in DET_MODELS:
            raise ValueError(f"unsupported det_model: {self.det_model!r} (expected 'medium', 'small' or 'tiny')")


# Options the CLI spells differently from the Config field (`--cell-recovery`)
_CONFIG_ALIASES = {"cell_recovery": "table_cell_recovery"}


def config_from_kwargs(**kw) -> Config:
    """Config(**kw) that accepts the CLI's spelling of an option and, for a name it does not know, says which
    field was probably meant instead of the dataclass's bare "unexpected keyword argument"."""
    normalized: dict = {}
    for k, v in kw.items():
        canon = _CONFIG_ALIASES.get(k, k)
        if canon in normalized:
            raise TypeError(f"got multiple values for Config option {canon!r} (via {k!r})")
        normalized[canon] = v
    fields = Config.__dataclass_fields__
    unknown = [k for k in normalized if k not in fields]
    if unknown:
        import difflib

        named = []
        for k in unknown:
            near = difflib.get_close_matches(k, fields, n=1, cutoff=0.6)
            named.append(repr(k) + (f" (did you mean {near[0]!r}?)" if near else ""))
        raise TypeError("unknown Config option: " + ", ".join(named))
    return Config(**normalized)


class Converter:
    _repeat_words = None
    _repeat_bonus = False

    def __init__(self, config: Config | None = None, **kw):
        self.cfg = config or config_from_kwargs(**kw)
        c = self.cfg
        self.layout = LayoutDetector(c.device, threshold=c.layout_threshold, model=c.layout_model)
        det_kw = dict(limit_side_len=c.det_limit_side_len, thresh=c.det_thresh, box_thresh=c.det_box_thresh,
                      unclip_ratio=c.det_unclip_ratio)
        self.det = TextDetector(c.device, model=DET_MODELS[c.det_model], **det_kw)   # full-page pass
        # Table and chart crops are re-detected for tighter per-cell boxes (table_ocr). A cell there can hold a
        # single '-', which only the medium detector boxes, so the crops keep it whatever the page pass uses.
        self.table_det = self.det if (c.det_model == "medium" or not c.table_ocr) else TextDetector(c.device, **det_kw)
        self.line_ori = LineOrientation(c.small_device)
        self.rec = Recognizer(
            c.small_device,
            budget=c.rec_budget,
            flip=c.line_flip,
            model_name=c.rec_model_path or "rec.onnx",
            second_gate=c.second_rec_gate,
            second_margin=c.second_rec_margin,
            second_min=c.second_rec_min,
            second_lm=c.second_rec_lm,
        )
        # How surely marks are read as writing depends on the recognizer: the bars in `det._is_writing` are the first one's.
        self.det.reader = self.table_det.reader = self.rec.read_alone
        if c.second_rec_path:
            self.rec.second = Recognizer(c.small_device, budget=c.rec_budget, flip=False, model_name=c.second_rec_path)
        if c.audit or c.verifier:
            self.rec.analyzer = CTCAnalyzer(self.rec.chars, risk_threshold=c.audit_threshold)
        if c.lm:
            from .lm import BUNDLED_LM, Rescorer, default_latin_document_words, load_lm, load_words
            if c.lm_path or BUNDLED_LM.is_file():   # an install stripped of its data files decodes greedily
                self.rec.rescorer = Rescorer(load_lm(c.lm_path), load_words(c.lexicon_path), self.rec.chars,
                                             alpha=c.lm_alpha, gate=c.lm_gate, margin=c.lm_margin,
                                             min_thai=c.lm_min_thai,
                                             latin_words=default_latin_document_words() if c.lm_latin else None)
        if self.rec.second is not None:
            self.rec.second.analyzer, self.rec.second.rescorer = self.rec.analyzer, self.rec.rescorer
        if c.thai_visual_path:
            from .thai_visual import ThaiVisual
            self.rec.visual = ThaiVisual(c.thai_visual_path, self.rec.rescorer,
                                         consonants_only=c.thai_consonants_only)
            if c.thai_repeat or c.thai_repeat_bonus:
                from .thai_repeat import ThaiWords
                if not self.rec.visual.require_lm:
                    raise ValueError("Thai repeat policies require visual weights with language confirmation")
                if c.thai_context_names:
                    from .thai_names import ThaiNameGuard
                    self._repeat_words = ThaiNameGuard()
                else:
                    self._repeat_words = ThaiWords()
                self._repeat_bonus = c.thai_repeat_bonus
        if c.verifier == "openthai22":
            self.verifier = OpenThai22Verifier(local_dir=c.verifier_dir)
            self._verifier_label = "OpenThai2.2"
        elif c.verifier == "akson_num_h64":
            from .num_h64 import AksonNumH64Verifier
            self.verifier = AksonNumH64Verifier(local_dir=c.verifier_dir, device=c.small_device)
            self._verifier_label = "AksonNum-H64"
        elif c.verifier == "triple":
            from .num_h64 import TripleVerifier
            self.verifier = TripleVerifier(h64_dir=c.verifier_dir, device=c.small_device)
            self._verifier_label = "AksonNum-H64+OT2.2"
        elif c.verifier is None:
            self.verifier = None
            self._verifier_label = ""
        else:
            raise ValueError(f"unsupported verifier: {c.verifier!r} (expected None, 'openthai22', 'akson_num_h64', or 'triple')")
        self.page_ori = PageOrientation(c.small_device) if c.rotate else None
        if c.tables:
            self.tatr = TableStructure(c.device) if c.table_model == "tatr" else HybridTableStructure(
                mode=c.table_model, device=c.device, use_wired_grid=c.table_wired_grid, use_cell_det=c.table_cell_det,
            )
        else:
            self.tatr = None
        self.dewarper = None
        if c.dewarp not in (True, False, None, "auto"):
            raise ValueError(f"dewarp must be True, False or 'auto', not {c.dewarp!r}")
        if c.dewarp and c.dewarp != "auto":
            self._flattener()
        self._last_table_carry: dict | None = None

    _dewarp_retry = 0.0                      # when to ask for the flattening weights again after a failure
    _last_read: tuple | None = None          # the last page and the picture it was read from
    _last_look: tuple | None = None          # the last photo with a card on it, and what `look_at_outline` said of it

    def _flattener(self):
        """The page flattener. Its weights are loaded, and fetched where they are missing, the first time."""
        if self.dewarper is None:
            from .dewarp import Dewarper
            self.dewarper = Dewarper(self.cfg.device)
        return self.dewarper

    def _fetch_dewarper(self):
        """The page flattener, loaded at the first photo, or None while its weights cannot be had: a machine without
        network access still reads the page. They are asked for again after ten minutes."""
        if self.dewarper is None and time.monotonic() >= self._dewarp_retry:
            try:
                self._flattener()
            except Exception as e:  # noqa: BLE001 (no network, no such file, disk full, damaged file)
                self._dewarp_retry = time.monotonic() + 600
                warnings.warn(f"photographed pages are read without flattening, which is less accurate: its weights could "
                              f"not be loaded ({type(e).__name__}: {e}). dewarp=False (--no-dewarp) stops the attempt.",
                              stacklevel=2)
        return self.dewarper

    # ---------------------------------------------------------------- public API
    def convert(self, src, max_pages: int | None = None, pages: list[int] | None = None) -> Iterator[schema.Page]:
        """Yield one Page per input page (path, bytes, PIL image or BGR numpy array)."""
        yield from self.document(load_pages(src, dpi=self.cfg.dpi, max_pages=max_pages, pages=pages))

    def document(self, images: Iterable[np.ndarray]) -> Iterator[schema.Page]:
        """Process BGR pages, buffering results for document-level confirmation or recovery."""
        self._last_table_carry = None
        prev_carry: dict | None = None
        pending = []
        recoveries = []
        quote_pages = []
        recovering = getattr(getattr(self, "cfg", None), "thai_recovery", False)
        for i, img in enumerate(images):
            if self._repeat_words is None and not recovering:
                pg = self.page(img, index=i, _table_carry=prev_carry)
            else:
                kwargs = {"_recoveries": recoveries} if recovering else {}
                if getattr(getattr(self, "cfg", None), "thai_quote_pairs", False):
                    kwargs["_quote_pages"] = quote_pages
                if self._repeat_words is None:
                    pg, records = self._page(img, index=i, _table_carry=prev_carry, **kwargs), {}
                else:
                    pg, records = self._capture(self._page, img, index=i, _table_carry=prev_carry, **kwargs)
                pending.append((pg, records))
            prev_carry = self._last_table_carry
            if self._repeat_words is None and not recovering:
                yield pg
        if pending:
            if self._repeat_words is not None:
                from .thai_repeat import confirm
                confirm(pending, self._repeat_words, bonus=self._repeat_bonus)
            if recovering:
                from .thai_recovery import recover
                recover([pg for pg, _ in pending], recoveries)
            for index, (pg, _) in enumerate(pending):
                yield self._final_order(pg, quote_pages[index] if quote_pages else ())

    def _final_order(self, page: schema.Page, quote_pairs=()) -> schema.Page:
        cfg = getattr(self, "cfg", None)
        if getattr(cfg, "thai_reading_order", False):
            from .thai_order import reorder
            reorder(page)
        if getattr(cfg, "thai_line_segmentation", False):
            from .thai_segmentation import segment
            segment(page)
        if getattr(cfg, "thai_small_boxes", False):
            from .thai_small_boxes import place_small_boxes
            place_small_boxes(page)
        if quote_pairs:
            from .thai_quotes import apply_pairs
            apply_pairs(page, quote_pairs, reorder=cfg.thai_quote_order)
        if getattr(cfg, "thai_regions", False):
            from .thai_regions import assign
            hints = page.regions or []
            page.regions = assign(page, hints)
            if getattr(cfg, "thai_chart_tables", False):
                from .thai_chart_tables import split
                page.regions = split(page, page.regions, hints)
        return page

    def _capture(self, read, *args, **kwargs):
        from .thai_repeat import Capture
        verifier = self.rec.visual
        recorder = Capture(verifier)
        try:
            self.rec.visual = recorder
            return read(*args, **kwargs), recorder.observations
        finally:
            self.rec.visual = verifier

    def picture(self, img: np.ndarray, page: schema.Page) -> np.ndarray:
        """The picture that the coordinates of `page` refer to: `img`, the image it was read from, turned and flattened
        in the same way."""
        if self._last_read is not None and self._last_read[0] is page:
            return self._last_read[1]
        if self.cfg.mobile_preprocess:
            img = flatten_illumination_lab(rectify_card_or_doc(img)[0] if page.rectified else img)[0]
        img = upright(img, page)
        return self._flattener()(img)[0] if page.flattened else img

    def ocr(self, img: np.ndarray) -> list[schema.Line]:
        """Text lines only (no layout), in top-to-bottom order."""
        if self._repeat_words is None:
            return self._ocr(img)
        from .thai_repeat import confirm
        lines, records = self._capture(self._ocr, img)
        text = "\n".join(line.text for line in lines)
        block = schema.Block(0, "text", [], 1., 0., text, line_ids=list(range(len(lines))))
        shell = schema.Page(0, img.shape[1], img.shape[0], 0, False, text, lines, [block], {})
        confirm([(shell, records)], self._repeat_words, bonus=self._repeat_bonus)
        return lines

    def _ocr(self, img: np.ndarray) -> list[schema.Line]:
        audit_on = self.cfg.audit or self.verifier is not None
        raw_lines = self._lines(img, self.cfg.det_unclip_ratio, keep_crops=self.verifier is not None)
        if audit_on:
            audits = [
                materialize_line_audit(l["_raw_audit"], l["poly"], i, l.get("_flipped", False), self.cfg.audit_threshold)
                if l.get("_raw_audit") else None
                for i, l in enumerate(raw_lines)
            ]
            if self.verifier is not None:
                valid_crops = [l["_crop"] for l in raw_lines]
                valid_audits = [a for a in audits if a is not None]
                if len(valid_audits) == len(raw_lines):
                    vkw = dict(risk_gate=self.cfg.verifier_risk_gate, risk_threshold=self.cfg.audit_threshold)
                    if self.cfg.verifier in ("akson_num_h64", "triple"):
                        vkw["numeric_rescue"] = self.cfg.numeric_rescue
                    self.verifier.verify_lines(valid_crops, raw_lines, valid_audits, **vkw)
            for l, a in zip(raw_lines, audits):
                l["audit"] = a
        if self.cfg.raised_numbers:
            raw_lines = mark_raised(img, raw_lines, self.rec)
            for l in raw_lines:
                l["text"] = plain_text(l["text"])
        return [schema.Line(**{k: v for k, v in l.items() if not k.startswith("_")}) for l in raw_lines]

    def page(self, img: np.ndarray, index: int = 0, _table_carry: dict | None = None) -> schema.Page:
        recoveries = []
        quote_pages = []
        kwargs = {"_recoveries": recoveries} if getattr(getattr(self, "cfg", None), "thai_recovery", False) else {}
        if getattr(getattr(self, "cfg", None), "thai_quote_pairs", False):
            kwargs["_quote_pages"] = quote_pages
        if self._repeat_words is None:
            page = self._page(img, index, _table_carry, **kwargs)
        else:
            from .thai_repeat import confirm
            page, records = self._capture(self._page, img, index, _table_carry, **kwargs)
            confirm([(page, records)], self._repeat_words, bonus=self._repeat_bonus)
        if recoveries:
            from .thai_recovery import recover
            recover([page], recoveries)
        return self._final_order(page, quote_pages[0] if quote_pages else ())

    def _page(self, img: np.ndarray, index: int = 0, _table_carry: dict | None = None, *,
              _recoveries: list | None = None, _quote_pages: list | None = None) -> schema.Page:
        t, T = time.perf_counter(), {}
        audit_on = self.cfg.audit or self.verifier is not None
        keep_crops = self.verifier is not None

        def tick(name):
            nonlocal t
            now = time.perf_counter()
            T[name] = round(T.get(name, 0.0) + now - t, 4)   # a stage can run twice (page re-read, automatic dewarp)
            t = now

        did_rect = did_warp = False
        if self.cfg.mobile_preprocess:
            outline = card_outline(img)
            if outline is not None and not self.look_at_outline(img, outline)[0]:
                img, did_rect = cut_out(img, outline), True
            img, did_flat = flatten_illumination_lab(img)
            if did_rect or did_flat:
                tick("mobile")
        photo_area = float(img.shape[0] * img.shape[1])
        angle, deskew, found = 0, 0.0, None      # found: the text lines of `img` as it stands, so they are detected once
        if self.page_ori is not None:
            angle = self.page_ori(img)
            img = rotate(img, angle)
            tick("rotate")
            found = self.det(img, unclip_ratio=self.cfg.det_unclip_ratio)
            tick("det")
            img, turn, deskew, found = self._follow_lines(img, found)
            angle = (angle + turn) % 360
            tick("rotate")
        curved, flatten = img, None              # flatten(picture, its text lines): what flattens this page, if anything
        if self.cfg.dewarp == "auto":
            from .dewarp import looks_photographed
            if found is None:                    # `rotate` is off, so nothing has turned the sheet level
                found = self.det(img, unclip_ratio=self.cfg.det_unclip_ratio)
                tick("det")
            lean = text_direction(found) or 0.0  # a sheet that still lies slanted or on its side would come out bent
            if (deskew or looks_photographed(found, img.shape[1])) and abs(lean) < self.cfg.level_min_deg:
                flatten = self._flatten_photo if self._fetch_dewarper() is not None else None
        elif self.cfg.dewarp:
            flatten = lambda picture, quads: self._flattener()(picture)
        if flatten is not None:
            img, did_warp = flatten(curved, found)
            found = None if did_warp else found
            tick("dewarp")
        shown = img                              # the page with its stamps, for whoever looks at it
        img, stamps, left = self._without_stamps(shown)
        if stamps:                               # text lines are found anew where a stamp was, and nowhere else
            quads = self.det(img, unclip_ratio=self.cfg.det_unclip_ratio)
            found = quads if found is None else [q for q in found if not touches(q, stamps)] + [q for q in quads if touches(q, stamps)]
            tick("det")
        found_img = img
        h, w = img.shape[:2]
        # Phase 4A: Run layout BEFORE text-line recognition so table/chart regions are detected once
        # with tight unclip and NEVER OCR'd twice (eliminates full-page double recognition over tables).
        def _run_layout_det_rec(page_img: np.ndarray):
            ph, pw = page_img.shape[:2]
            blks = [dict(label=b.label, score=b.score, bbox=b.bbox, order=b.order) for b in self.layout(page_img)]
            blks = [b for b in blks if b["label"] not in FIGURE_LABELS or not is_stamp(b["bbox"], stamps)]
            blks = [b for b in blks if b["label"] not in TABLE_LABELS or b["score"] >= self.cfg.table_min_score]
            for b in blks:
                if b["label"] in FORMULA_LABELS:
                    b["label"] = "text"
            tick("layout")

            p_quads = found if found is not None and page_img is found_img else self.det(page_img, unclip_ratio=self.cfg.det_unclip_ratio)
            q_all = p_quads
            if self.cfg.table_ocr:
                regions = [b for b in blks if b["label"] in TABLE_LABELS | {"chart"}]
                if regions:
                    p_bboxes = [
                        [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]
                        for q in p_quads
                    ]
                    owner = {}
                    for i, qb in enumerate(p_bboxes):
                        c = _center(qb)
                        hits = [r for r in regions if _inside(c, r["bbox"])]
                        if hits:
                            owner[i] = id(max(hits, key=lambda r: _overlap(qb, r["bbox"])))
                    replaced, extra_q = set(), []
                    for r in regions:
                        rx0, ry0, rx1, ry1 = [max(0, int(v)) for v in r["bbox"]]
                        rx1, ry1 = min(pw, rx1), min(ph, ry1)
                        if rx1 <= rx0 or ry1 <= ry0:
                            continue
                        r_quads = self.table_det(np.ascontiguousarray(page_img[ry0:ry1, rx0:rx1]), unclip_ratio=self.cfg.table_det_unclip_ratio)
                        if not r_quads:
                            continue
                        offset = np.array([rx0, ry0], dtype=np.float32)
                        for rq in r_quads:
                            extra_q.append(rq + offset)
                        replaced.add(id(r))
                    q_all = [q for i, q in enumerate(p_quads) if owner.get(i) not in replaced] + extra_q
            q_all = split_at_gutters(q_all, blks, page_img)
            tick("det")

            e_drops: list[dict] = []
            lns = self._recognize_quads(page_img, q_all, keep_crops=keep_crops, empty_drops=e_drops)
            if lns and blks:
                q_boxes = [
                    [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]
                    for q in q_all
                ]
                med_lh = statistics.median(max(1.0, l["bbox"][3] - l["bbox"][1]) for l in lns)
                strip_quads = []
                for b in blks:
                    if b["label"] not in ("text", "paragraph_title", "doc_title", "header") or b["score"] < 0.55:
                        continue
                    bx0, by0, bx1, by1 = [float(v) for v in b["bbox"]]
                    bx0, by0 = max(0.0, bx0), max(0.0, by0)
                    bx1, by1 = min(float(pw), bx1), min(float(ph), by1)
                    bw, bh = bx1 - bx0, by1 - by0
                    if not (8.0 <= bh <= min(22.0, 1.45 * med_lh) and bw >= 6.0 * bh):
                        continue
                    if any(
                        _inside(_center(qb), [bx0, by0, bx1, by1])
                        or _overlap(qb, [bx0, by0, bx1, by1]) / max(1.0, _area(qb)) >= 0.15
                        for qb in q_boxes
                    ):
                        continue
                    sq = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float32)
                    if stamps and touches(sq, stamps):
                        continue
                    strip_quads.append(sq)
                if strip_quads:
                    for rl in self._recognize_quads(page_img, strip_quads, keep_crops=keep_crops):
                        if rl["char_confidence"] >= 0.88 and len((rl.get("text") or "").strip()) >= 8:
                            lns.append(rl)
            tick("ocr")
            return blks, lns, e_drops

        blocks, lines, empty_drops = _run_layout_det_rec(img)
        # Self-verifying 180-deg orientation guard: if >=70% of substantial recognized lines had to be
        # flipped 180 deg by LineOrientation/Recognizer to read upright, doc_ori mis-oriented the page
        # (either false 180 or missed 180) — rotate 180 deg and re-run once so reading order is top-to-bottom.
        if self.page_ori is not None:
            sub_lines = [l for l in lines if len((l.get("text") or "").strip()) >= 4]
            if len(sub_lines) >= 4 and (sum(1 for l in sub_lines if l.get("_flipped")) / len(sub_lines)) >= 0.70:
                if did_warp:                      # the sheet was flattened upside down: flatten it the right way up
                    img = rotate(curved, 180)
                    shown, did_warp = flatten(img, self.det(img, unclip_ratio=self.cfg.det_unclip_ratio))
                else:
                    shown = rotate(shown, 180)
                img, stamps, left = self._without_stamps(shown)
                angle = (angle + 180) % 360
                h, w = img.shape[:2]
                blocks, lines, empty_drops = _run_layout_det_rec(img)
        watermark = None
        if self.cfg.skip_watermark:
            img, watermark = lift_watermark(img, lines)
            if watermark is not None:
                tick("watermark")
                first = lines
                blocks, lines, empty_drops = _run_layout_det_rec(img)
                lines = put_back(img, first, lines, watermark)
        lines = filter_bad_lines(lines, page_wh=(w, h))
        set_row_boxes(lines)
        mended: list[dict] = []
        if watermark is not None:
            lines = drop_copies(img, lines, watermark, log=mended)
        lines = mend_thai_page_scraps(lines, log=mended)
        alone = (lambda some: self._read_alone(img, [np.asarray(l["poly"], np.float32) for l in some])) if self.cfg.second_rec_path else None
        lines = drop_scraps(drop_background(img, lines, log=mended, alone=alone), log=mended)
        if self.cfg.skip_stamps and any(l["char_confidence"] < 0.7 for l in lines):
            lines = drop_stamp_lines(lines, left + find_stamps(img, dark=True), log=mended)
        if self.cfg.line_image and is_line_image(w, h, lines, empty_drops):
            lines, empty_drops = self._read_line_image(img, lines, empty_drops, keep_crops=keep_crops)
            tick("line_image")

        # Phase 4B: Chart-vs-Table disambiguation guard — demote mislabelled bar/pie charts before table parsing
        for b in blocks:
            if b["label"] in TABLE_LABELS:
                bx0, by0, bx1, by1 = [max(0, int(v)) for v in b["bbox"]]
                bx1, by1 = min(w, bx1), min(h, by1)
                if bx1 > bx0 and by1 > by0 and is_likely_chart_crop(img[by0:by1, bx0:bx1], b["bbox"], blocks):
                    b["label"] = "chart"

        # Keep original visual geometry before fallback or figure-to-text promotion.
        regions = None
        if self.cfg.thai_regions:
            from .thai_regions import capture
            regions = capture(img, blocks, lines, chart_tables=self.cfg.thai_chart_tables)
        effective_order = self.cfg.reading_order
        effective_cell_recovery = self.cfg.table_cell_recovery
        if effective_order == "auto":
            effective_order, auto_cell_rec = decide_layout_order_from_blocks(blocks, w, h)
            effective_cell_recovery = bool(effective_cell_recovery or auto_cell_rec)

        tables = [b for b in blocks if b["label"] in TABLE_LABELS] if self.tatr is not None else []
        if self.cfg.tables == "sure" and not is_prose([l["text"] for l in lines]) and not all(self._rows_as_printed(img, b, lines) for b in tables):
            tables = []                          # one doubtful table: the whole page stays plain lines, in the order they are printed
        lines, empty_drops = recover_table_dashes(img, lines, empty_drops, tables, keep_crops=keep_crops)
        if self.cfg.table_dashes:
            lines = add_lone_dashes(img, lines, tables, keep_crops=keep_crops)
        if self.cfg.dotted_blanks:
            lines = add_dotted_blanks(img, lines, self._read_upright, tables)
        raised: list[dict] = []
        if self.cfg.raised_numbers:
            lines = mark_raised(img, lines, self.rec, log=raised)
        rest = [b for b in blocks if b not in tables]
        table_lines = {id(b): [] for b in tables}
        free = []
        for i, l in enumerate(lines):
            c = _center(l["bbox"])
            hits = [b for b in tables if _inside(c, b["bbox"])]
            if hits:
                table_lines[id(max(hits, key=lambda b: _overlap(l["bbox"], b["bbox"])))].append(i)
            else:
                free.append(i)
        cell_audit_spans: list[schema.AuditSpan] = []
        recovered_count = 0
        for b in tables:
            b["html"], extra_lines, extra_spans = self._table_html(
                img, b, [lines[i] for i in table_lines[id(b)]],
                keep_crops=keep_crops, audit_on=audit_on,
                cell_recovery=effective_cell_recovery,
                all_lines=lines,
            )
            if extra_lines:
                base_idx = len(lines)
                lines.extend(extra_lines)
                table_lines[id(b)].extend(range(base_idx, len(lines)))
                recovered_count += len(extra_lines)
            if extra_spans:
                cell_audit_spans.extend(extra_spans)
            b["_lines"] = table_lines[id(b)]
        tick("tables")

        # Materialize line-level audits + Glare Occlusion + optional Dual-Engine Verifier on ALL surviving lines
        glare_issues: list[schema.AuditSpan] = []
        if audit_on:
            line_audits: list[schema.LineAudit] = []
            for i, l in enumerate(lines):
                l["_line_id"] = i
                raw_a = l.get("_raw_audit")
                a = materialize_line_audit(raw_a, l.get("_read_poly", l["poly"]), i, l.get("_flipped", False), self.cfg.audit_threshold) if raw_a else schema.LineAudit(
                    risk_score=0.0, needs_review=False, has_numeric=False, min_char_conf=1.0, min_margin=1.0,
                    min_num_conf=1.0, min_num_margin=1.0, min_dotcomma_margin=1.0,
                    max_blank_num_alt=0.0, max_blank_dotcomma_alt=0.0,
                )
                l["_audit"] = a
                line_audits.append(a)
            # Detect specular glare BEFORE verifier so glare-occluded lines block opt-in --numeric-rescue!
            if self.cfg.audit_glare and lines:
                glare_issues = detect_glare_occlusion(img, lines, photo_area=None if did_warp else photo_area)
            if self.verifier is not None and lines:
                before_texts = [l["text"] for l in lines] if self.cfg.numeric_rescue else None
                vkw = dict(risk_gate=self.cfg.verifier_risk_gate, risk_threshold=self.cfg.audit_threshold)
                if self.cfg.verifier in ("akson_num_h64", "triple"):
                    vkw["numeric_rescue"] = self.cfg.numeric_rescue
                read = [(l["_crop"], l, a) for l, a in zip(lines, line_audits) if "_crop" in l]      # counted dots were not read
                if read:
                    self.verifier.verify_lines(*(list(t) for t in zip(*read)), **vkw)
                # If opt-in numeric_rescue updated any table cell line, rebuild that table's HTML cleanly!
                if before_texts is not None:
                    prune = self.cfg.table_prune_empty_cols and self.cfg.table_model != "tatr"
                    for b in tables:
                        idxs_t = b.get("_lines", [])
                        if b.get("_cells") and any(lines[i]["text"] != before_texts[i] for i in idxs_t):
                            m_full = b.get("_table_M")
                            if m_full is not None:
                                cl = []
                                for i in idxs_t:
                                    l_i = lines[i]
                                    q = l_i.get("poly")
                                    if q and len(q) == 4:
                                        pts = np.asarray(q, dtype=np.float64)
                                    else:
                                        bx0, by0, bx1, by1 = l_i["bbox"]
                                        pts = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float64)
                                    tpts = pts @ m_full[:, :2].T + m_full[:, 2]
                                    cl.append(dict(text=l_i["text"], bbox=[
                                        float(tpts[:, 0].min()), float(tpts[:, 1].min()),
                                        float(tpts[:, 0].max()), float(tpts[:, 1].max()),
                                    ]))
                            else:
                                x0, y0 = max(0, int(b["bbox"][0])), max(0, int(b["bbox"][1]))
                                cl = [dict(text=lines[i]["text"], bbox=[lines[i]["bbox"][0] - x0, lines[i]["bbox"][1] - y0,
                                                                        lines[i]["bbox"][2] - x0, lines[i]["bbox"][3] - y0])
                                      for i in idxs_t]
                            b["html"] = grid_to_html(b["_cells"], cl, prune_empty_cols=prune)
                tick("verify")

        set_row_boxes(lines)   # the line list is final: on a tilted page, rows are grouped in the level frame
        if not rest and free:
            rest = [dict(label="text", score=1.0, bbox=[0.0, 0.0, float(w), float(h)], order=0.0)]
            blocks.append(rest[0])
        elif (self.cfg.line_fallback and not any(b["label"] in TABLE_LABELS for b in blocks)
              and layout_misses_lines(lines, free, rest)):
            blocks, rest, free = read_as_page_lines(lines, free, blocks, rest)
        orphan_blocks = assign_lines(lines, free, rest, create_orphan_blocks=True)
        if orphan_blocks:
            rest.extend(orphan_blocks)
            blocks.extend(orphan_blocks)
            fill_missing_order_dicts(blocks)
        promote_text_rich_figures(rest, lines, w * h, mode=self.cfg.figure_text, min_conf=self.cfg.figure_text_min_conf)
        if self.cfg.row_amounts and effective_order != "xycut":
            attach_row_amounts(rest, lines)
        frames: list[list[float]] | None = None

        def ordered(b: dict) -> list[int]:
            nonlocal frames
            idxs, split = b.get("_lines", []), b["label"] not in TABLE_LABELS
            if self.cfg.frame_order and split and len(idxs) >= 4:
                line_h = statistics.median(max(1.0, _rb(l)[3] - _rb(l)[1]) for l in lines)
                if frames is None:
                    frames = find_frames(img, line_h)
                framed = order_in_frames(idxs, lambda i: lines[i]["bbox"], frames,
                                         lambda sub: sort_block_lines(sub, lines, split_columns=True), line_h,
                                         figure=lambda i: bool(_FIGURE_RE.fullmatch(lines[i]["text"].strip())))
                if framed is not None:
                    return framed
            return sort_block_lines(idxs, lines, split_columns=split)

        for b in rest:
            b["_lines"] = ordered(b)

        out_blocks, md = [], []
        if effective_order == "layout" and self.cfg.order_guard and layout_order_inverted(blocks):
            effective_order = "rows"
        if effective_order == "rows":
            seq = row_major(blocks, self.cfg.row_overlap)
        elif effective_order == "xycut":
            seq = xy_cut_order(blocks, row_overlap=self.cfg.row_overlap)
        else:
            seq = sorted(blocks, key=lambda b: b["order"] if b.get("order") is not None else 1e9)

        if effective_order != "xycut":
            join_running_head(seq, lines)
            join_row_lists(seq, lines)
        if effective_order == "layout" and self.cfg.settle_order:
            is_num_blk = lambda b: bool(b.get("_lines")) and all(
                _FIGURE_RE.fullmatch((lines[i].get("text") or "").strip()) for i in b["_lines"]
            )
            settle_order(seq, lambda i: _rb(lines[i]), figure_block=is_num_blk)
        for k, b in enumerate(seq):
            idx = b["_lines"] if any(b is r for r in rest) else ordered(b)
            b["_lines"] = idx
            # A muted picture keeps its lines (boxes stay in `line_ids`) but contributes no text
            text = "" if b.get("_mute_text") else block_text(idx, lines, join_rows=b["label"] not in TABLE_LABELS)
            md_part = block_markdown(b, text, len(idx), self.cfg.keep_short_captions)
            if md_part:
                md.append(md_part)
            out_blocks.append(schema.Block(id=k, label=b["label"], bbox=[round(v, 1) for v in b["bbox"]],
                                           score=round(b["score"], 4), order=b["order"], text=plain_text(text),
                                           html=b.get("html") or None, line_ids=list(idx)))
        for l in lines:                          # the Markdown is made: from here on the text is for a reader without markup
            l["text"] = plain_text(l["text"])
            a = l.get("_audit")
            for sp in a.spans if a else ():      # a verifier quotes the text as it stood, with the marks round raised numbers
                sp.text, sp.message = plain_text(sp.text), plain_text(sp.message)
                sp.candidates = [[plain_text(t), *more] for t, *more in sp.candidates]
            if a:
                a.reasons = [plain_text(r) for r in a.reasons]
        tick("merge")

        # Page-level audit aggregation: Layer 1-3 line spans + Layer 4A ink loss + Layer 4B table math + Layer 5 dual
        audit_issues: list[schema.AuditSpan] = []
        audit_summary: dict = {}
        if audit_on:
            line_to_block = {li: b.id for b in out_blocks for li in b.line_ids}
            # Lines inside a muted picture are not in the output: nothing there for a reviewer to check
            muted = {li for b in seq if b.get("_mute_text") for li in b.get("_lines", [])}
            muted_bboxes = [b["bbox"] for b in seq if b.get("_mute_text")]
            emitted = [l for i, l in enumerate(lines) if i not in muted]
            for i, l in enumerate(lines):
                a: schema.LineAudit = l["_audit"]
                bid = line_to_block.get(i)
                for sp in a.spans:
                    sp.block_id = bid
                if i in muted:
                    continue
                if a.needs_review:
                    audit_issues.extend(a.spans)
                    if all(sp.kind in READING_RECORDS and sp.severity == "low" for sp in a.spans):   # nothing yet says why
                        audit_issues.append(schema.AuditSpan(
                            kind="low_line_confidence",
                            severity="medium",
                            bbox=list(l["bbox"]),
                            text=l["text"],
                            message="; ".join(a.reasons) or f"risk={a.risk_score:.2f}",
                            line_id=i,
                            block_id=bid,
                        ))
                else:
                    # Keep the low-severity trail of text that is not the recognizer's first reading: opt-in
                    # numeric_rescued cells, lines the language model re-read, lines the second recognizer read.
                    # Tax letters stay in the line's own audit: a receipt has one on every price, nothing to look at.
                    for sp in a.spans:
                        if sp.kind in READING_RECORDS and sp.kind != "tax_letter":
                            audit_issues.append(sp)
            for st in stamps:
                audit_issues.append(schema.AuditSpan(
                    kind="stamp", severity="low", bbox=[round(v, 1) for v in st.bbox], text="",
                    message="round stamp: taken out before reading, its own words are not in the text",
                ))
            if watermark is not None:
                audit_issues.append(schema.AuditSpan(
                    kind="watermark", severity="low", bbox=watermark.sample, text="",
                    message=f"'{watermark.text}' is printed {len(watermark.places)} times in pale ink behind the text: taken out before reading",
                ))
            for r in raised:
                audit_issues.append(schema.AuditSpan(
                    kind="raised_number", severity="low", bbox=list(r["bbox"]), text=r["to"],
                    message=f"small raised number kept apart from the text beside it: {', '.join(r['numbers'])}",
                    candidates=[[r["from"], round(r["conf"], 4)]],
                ))
            for m in mended:
                audit_issues.append(schema.AuditSpan(
                    kind="stray_mark", severity="low", bbox=list(m["bbox"]), text=m["to"],
                    message=(f"'{m['from']}' beside a Thai word taken for the quotation mark {m['to']}" if m["to"] else
                             f"reading '{m['from']}' left out: a stray mark on a Thai line, a scrap of one, or a pattern printed behind the text"),
                    candidates=[[m["from"], round(m["conf"], 4)]],
                ))
            if cell_audit_spans:
                audit_issues.extend(cell_audit_spans)
            if glare_issues:
                for gsp in glare_issues:
                    if gsp.line_id is not None and gsp.line_id in muted:
                        continue
                    if gsp.line_id is not None:
                        gsp.block_id = line_to_block.get(gsp.line_id)
                    audit_issues.append(gsp)
            if self.cfg.audit_ink_loss:
                audit_issues.extend(detect_ink_loss(img, seq, lines))
            surviving_drops = [
                ed for ed in empty_drops
                if not any(_inside(_center(ed["bbox"]), l["bbox"]) for l in lines)
                and not any(_inside(_center(ed["bbox"]), mb) for mb in muted_bboxes)
            ]
            if surviving_drops:
                drop_ot: dict[int, tuple[str, float]] = {}
                if self.verifier is not None:
                    v_idxs = [k for k, ed in enumerate(surviving_drops) if "_crop" in ed]
                    if v_idxs:
                        ot_batch = self.verifier.engine.recognize([surviving_drops[k]["_crop"] for k in v_idxs])
                        for k, item_r in zip(v_idxs, ot_batch):
                            ot_t = str(item_r[0]) if isinstance(item_r, tuple) else str(item_r)
                            ot_c = float(item_r[1]) if isinstance(item_r, tuple) and len(item_r) > 1 else 1.0
                            if ot_t.strip():
                                drop_ot[k] = (ot_t, ot_c)
                for k, ed in enumerate(surviving_drops):
                    cands = []
                    msg = "detected text box produced empty recognition — possible dropped text/number"
                    if k in drop_ot:
                        ot_t, ot_c = drop_ot[k]
                        cands = [[ot_t, round(ot_c, 4)]]
                        msg = f"empty recognition on detected box ({self._verifier_label} read '{ot_t}')"
                    audit_issues.append(schema.AuditSpan(
                        kind="empty_recognition",
                        severity="high",
                        bbox=ed["bbox"],
                        text="",
                        message=msg,
                        candidates=cands,
                    ))
            next_table_carry: dict | None = None
            if self.cfg.audit_table_math:
                used_carry = False
                for k, b in enumerate(seq):
                    if b.get("html"):
                        blines = [lines[i] for i in b.get("_lines", [])]
                        cur_carry = None
                        if (
                            not used_carry
                            and _table_carry is not None
                            and b["bbox"][1] <= 0.35 * h
                            and abs((b["bbox"][0] / max(w, 1)) - _table_carry["norm_x0"]) <= 0.06
                            and abs((b["bbox"][2] / max(w, 1)) - _table_carry["norm_x1"]) <= 0.06
                        ):
                            cur_carry = _table_carry
                            used_carry = True
                        audit_issues.extend(audit_table_arithmetic(
                            b["html"], b["bbox"], block_id=k, block_lines=blines, carry_in=cur_carry,
                        ))
                        if b["bbox"][3] >= 0.55 * h:
                            next_table_carry = extract_table_continuation_state(b["html"], b["bbox"], float(w))
            self._last_table_carry = next_table_carry
            audit_issues.extend(audit_thai_id_and_dates(emitted))
            decoded_qrs: list[dict] = []
            if self.cfg.audit_slip_qr:
                slip_issues, decoded_qrs = audit_slip_and_qr(shown, emitted, blocks=seq)
                audit_issues.extend(slip_issues)
            audit_issues.sort(key=lambda s: (_SEV_RANK.get(s.severity, 9), s.bbox[1], s.bbox[0]))
            n_lines = len(emitted)
            n_num = sum(1 for l in emitted if l["_audit"].has_numeric)
            n_flag = sum(1 for l in emitted if l["_audit"].needs_review)
            n_flag_num = sum(1 for l in emitted if l["_audit"].needs_review and l["_audit"].has_numeric)
            n_ver = sum(1 for l in emitted if l["_audit"].verifier_text is not None)
            n_dis = sum(1 for l in emitted if l["_audit"].verifier_agrees_num is False)
            audit_summary = {
                "total_lines": n_lines,
                "numeric_lines": n_num,
                "flagged_lines": n_flag,
                "flagged_numeric_lines": n_flag_num,
                "review_rate_pct": round(100.0 * n_flag / max(n_lines, 1), 2),
                "numeric_review_rate_pct": round(100.0 * n_flag_num / max(n_num, 1), 2) if n_num else 0.0,
                "total_issues": len(audit_issues),
                "high_severity_issues": sum(1 for s in audit_issues if s.severity == "high"),
                "issues_by_kind": dict(Counter(s.kind for s in audit_issues)),
                "dual_verified_lines": n_ver,
                "dual_disagreements": n_dis,
                "recovered_table_cells": recovered_count,
                "suggested_fixes": sum(1 for l in emitted if l["_audit"].suggested_fix is not None),
                "qr_codes_decoded": len(decoded_qrs),
                "qr_codes_crc_verified": sum(1 for q in decoded_qrs if q.get("parsed") and q["parsed"].get("crc_valid")),
            }
            tick("audit")
        else:
            self._last_table_carry = None

        schema_lines = [
            schema.Line(
                text=l["text"], confidence=l["confidence"], char_confidence=l["char_confidence"],
                bbox=l["bbox"], poly=l["poly"], audit=l.get("_audit") if audit_on else None,
            )
            for l in lines
        ]
        page = schema.Page(
            index=index, width=w, height=h, rotation=angle, deskew=deskew, dewarped=did_rect or did_warp, flattened=did_warp, rectified=did_rect,
            markdown=join_blocks(md), lines=schema_lines,
            blocks=out_blocks, timings=T if self.cfg.timings else {},
            audit_issues=audit_issues, audit_summary=audit_summary, regions=regions,
        )
        if self.cfg.thai_overlap:
            from .thai_overlap import suppress
            suppress(page, img, self.rec)
            tick("thai_overlap")
        if self.cfg.thai_ornaments:
            from .thai_ornaments import suppress_artifacts
            suppress_artifacts(page, img, self.rec)
            tick("thai_ornaments")
        if _recoveries is not None:
            from .thai_recovery import propose
            readings, _ = propose(page, img, self.det, self.rec)
            _recoveries.append(readings)
            tick("thai_recovery")
        if _quote_pages is not None:
            # Keep only coordinates while waiting for document-wide text decisions.
            if self.cfg.thai_quote_adaptive:
                from .thai_quote_adaptive import detect_adaptive as detect
            else:
                from .thai_quotes import detect
            _quote_pages.append(detect(page, img))
            tick("thai_quote_pairs")
        self._last_read = page, shown
        return page

    # ---------------------------------------------------------------- stages
    def _without_stamps(self, img) -> tuple[np.ndarray, list[Stamp], list[Stamp]]:
        """The page without its coloured round stamps, the stamps taken out, and those left in.

        Where something else stands in the ink of a stamp, what is there is read first: a line of text in that ink that runs
        out of the stamp is print, and the stamp stays. A signature is no reason to leave it."""
        stamps, left = [], []
        for st in find_stamps(img) if self.cfg.skip_stamps else []:
            (left if shares_ink(img, st) and self._print_crosses(img, st) else stamps).append(st)
        return lift_stamps(img, stamps), stamps, left

    def _print_crosses(self, img, stamp: Stamp) -> bool:
        x0, y0, crop = cut_round(img, stamp, 1.8)
        lines = self._recognize_quads(crop, self.det(crop, unclip_ratio=self.cfg.det_unclip_ratio))
        return any(crosses(crop, l, Stamp(stamp.x - x0, stamp.y - y0, stamp.r, stamp.ink)) for l in lines
                   if l["char_confidence"] >= 0.6 and len(l["text"]) >= 4)

    def _follow_lines(self, img, quads):
        """Turn a page whose text lines are not level, whatever the page classifier said.

        The classifier sees a photo's background too and often calls a sheet lying on its side upright; the lines cannot
        be mistaken. They do not say which way is up, so some of them are read.
        -> (image, quarter turn, further degrees, the text lines of that image)."""
        lean = text_direction(quads)
        if lean is None or abs(lean) < self.cfg.level_min_deg:
            return img, 0, 0.0, quads
        quarter = 90 * round(lean / 90.0)
        if quarter and self._reads_as_it_lies(img, quads):
            return img, 0, 0.0, quads
        rest = round(lean - quarter, 2)
        if abs(rest) < self.cfg.level_min_deg:
            rest = 0.0
        w, h = img.shape[1::-1]
        turned = rotate(img, quarter)
        out, quads = turned, rotate_quads(quads, w, h, quarter)
        if rest:
            w, h = turned.shape[1::-1]
            out, quads = level(turned, rest), level_quads(quads, w, h, rest)
            quads = self._detect_around(out, quads) or quads
        else:                                  # lines on their side are often missed or merged
            quads = self.det(out, unclip_ratio=self.cfg.det_unclip_ratio) or quads
        if self._upside_down(out, quads):
            quarter, quads = quarter + 180, rotate_quads(quads, *out.shape[1::-1], 180)
            out = level(rotate(turned, 180), rest)
        return out, quarter % 360, rest, quads

    def _detect_around(self, img, quads, margin: float = 0.12):
        """Text lines of the part of a levelled photo that holds the boxes `quads`.

        Turning a photo leaves empty corners. The detector takes those for giant letters and loses real lines, and the
        page gets smaller in its eyes; looking only where text was seen before avoids both."""
        p = np.concatenate(quads)
        lo, hi = p.min(0), p.max(0)
        m = margin * float((hi - lo).max())
        x0, y0 = np.maximum(lo - m, 0).astype(int)
        x1, y1 = np.minimum(np.ceil(hi + m), img.shape[1::-1]).astype(int)
        part = np.ascontiguousarray(img[y0:y1, x0:x1])
        return [q + np.float32([x0, y0]) for q in self.det(part, unclip_ratio=self.cfg.det_unclip_ratio)]

    def _reads_as_it_lies(self, img, quads, sample: int = 16) -> bool:
        """Do the short boxes read better as they are than on their side?

        In a table with its headings set on end, or a chart with its labels so, every long box says the page lies on its
        side. The figures between them, too short to have a direction, say otherwise when they are read."""
        crops = [crop_quad(img, q, allow_rot90=False) for q in quads]
        crops = [c for c in crops if c.shape[0] < 1.5 * c.shape[1] and c.shape[1] < 1.5 * c.shape[0]]
        crops = crops[::max(1, -(-len(crops) // sample))]
        if len(crops) < 4:
            return False
        lying, turned = self._surest(crops), self._surest([cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE) for c in crops])
        votes = [a > b for a, b in zip(lying, turned) if abs(a - b) > 0.1]
        return sum(votes) > 0.5 * len(votes)

    def _flatten_photo(self, img, quads) -> tuple[np.ndarray, bool]:
        """`dewarp="auto"`: flatten a photo, unless something that can be read would be lost. A page that cannot be
        flattened, for want of memory say, is still read."""
        try:
            # The audit checks a slip against its QR code. Without it the code is not read, and says nothing here.
            codes = qr_payloads(img) if self.cfg.audit and self.cfg.audit_slip_qr else set()
            flat, done = self.dewarper(img, quads=quads, wanted=lambda lost: self._can_be_read(img, lost))
            if done and codes and codes - qr_payloads(flat):
                return img, False                # a QR code was cut off, or bent until it cannot be read
            return flat, done
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"a photographed page is read without flattening, which failed ({type(e).__name__}: {e})", stacklevel=2)
            return img, False

    def look_at_outline(self, img, outline) -> tuple[bool, float]:
        """What the text of a photo says of a card found on it by its outline (`mobile.card_outline`).

        Whether text would be lost by cutting the card out: a picture printed on a page, or one half of a folded sheet, has
        an outline too. And the height of the print as a share of the card's short side: 0.054 or more on 22 receipts and
        28 made-up cards and slips, 0.051 or less on 17 of 20 larger sheets, the others being two picture books and a magazine."""
        if self._last_look is not None and self._last_look[0] is img:    # the router has asked the same just before
            return self._last_look[1]
        inside, beside = [], []
        for q in self.det(img, unclip_ratio=self.cfg.det_unclip_ratio):
            x, y = q.mean(0)
            (inside if cv2.pointPolygonTest(np.float32(outline), (float(x), float(y)), False) >= 0 else beside).append(q)
        heights = [min(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[3] - q[0])) for q in inside]
        said = bool(beside) and self._can_be_read(img, beside), float(np.median(heights)) / min(outline_size(outline)) if heights else 0.0
        self._last_look = img, said
        return said

    def _can_be_read(self, img, quads) -> bool:
        """Are these text boxes writing that someone may want: a sure line of Thai, or a third of them sure in any script?
        Packages, carpets and hands give boxes too, but at most 4 sure readings in 19 of them on 108 photos. Receipts,
        cards and tickets give 2 in 3 or more."""
        sure = [l["text"] for l in self._read_alone(img, quads) if l["char_confidence"] >= 0.9 and len("".join(l["text"].split())) >= 3]
        return any(len(re.findall("[ก-๎]", t)) >= 3 for t in sure) or len(sure) * 3 >= max(3, len(quads))

    def _read_alone(self, img, quads) -> list[dict]:
        """The lines as the first recognizer reads them. Bars that tell print from scraps and patterns were set with it;
        the second one is surer of them ("ONX" on a package beside the sheet: 0.68 and 0.92)."""
        second, self.rec.second = getattr(self.rec, "second", None), None
        try:
            return self._recognize_quads(img, quads)
        finally:
            self.rec.second = second

    def _surest(self, crops) -> list[float]:
        """How sure the recognizer is of each crop, upright or upside down, whichever reads better."""
        return [max(pair) for pair in zip(*self._both_ways(crops))]

    def _both_ways(self, crops) -> tuple[list[float], list[float]]:
        """The recognizer's confidence in each crop as it is, and turned by 180 degrees."""
        read = lambda cs: [r[2] if r[0].strip() else 0.0 for r in self.rec.recognize_detailed(cs, collect_audit=False)]
        return read(crops), read([cv2.rotate(c, cv2.ROTATE_180) for c in crops])

    def _upside_down(self, img, quads, sample: int = 12) -> bool:
        """Do most of the longest lines read better turned by 180 degrees?"""
        longest = sorted(quads, key=lambda q: -float(np.linalg.norm(q[1] - q[0])))[:sample]
        crops = [crop_quad(img, q) for q in longest]
        if self.cfg.line_flip:                 # the recognizer has already tried the unsure ones both ways
            flips = [bool(r[4]) for r in self.rec.recognize_detailed(crops, collect_audit=False) if r[0].strip()]
        else:
            flips = [b > a for a, b in zip(*self._both_ways(crops)) if a or b]
        return sum(flips) > 0.5 * len(flips)

    def _recognize_quads(self, img, quads, keep_crops: bool = False, empty_drops: list[dict] | None = None):
        if not quads:
            return []
        bboxes = [
            [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]
            for q in quads
        ]
        # Guard against rotating narrow upright single-glyph boxes (e.g. receipt quantity '1' with w=20, h=38)
        # sideways 90 deg: only allow rot90 when a tall box genuinely exceeds normal horizontal line height.
        horiz_hs = [b[3] - b[1] for b in bboxes if (b[2] - b[0]) >= (b[3] - b[1]) and (b[3] - b[1]) > 0]
        med_line_h = statistics.median(horiz_hs) if len(horiz_hs) >= 3 else None
        crops = []
        for q, b in zip(quads, bboxes):
            bw = max(1.0, b[2] - b[0])
            bh = max(1.0, b[3] - b[1])
            allow_rot = (med_line_h is None) or (bh > 1.65 * med_line_h) or (bh / bw >= 2.6)
            crops.append(crop_quad(img, q, allow_rot90=allow_rot))
        # Pad tiny isolated single-symbol crops (centered dashes '-'/'–', footnote '*') to median line height
        # so vertical resize to H=48/H=64 does not stretch a 2px dash 5-9x into a solid black block.
        crops = pad_small_crops(crops, bboxes)
        ori_flipped = [False] * len(crops)
        if crops:
            for k, up in enumerate(self.line_ori(crops)):
                if up:
                    crops[k] = np.ascontiguousarray(crops[k][::-1, ::-1])
                    ori_flipped[k] = True
        want_audit = self.rec.analyzer is not None
        out = []
        for q, bbox, crop, oflip, (text, conf, cconf, raw_audit, rflip) in zip(
            quads, bboxes, crops, ori_flipped, self.rec.recognize_detailed(crops, collect_audit=want_audit)
        ):
            if not text:
                if empty_drops is not None:
                    item = {"bbox": bbox, "poly": [[float(x), float(y)] for x, y in q]}
                    if keep_crops:
                        item["_crop"] = crop
                    empty_drops.append(item)
                continue
            entry = dict(
                text=text, confidence=round(conf, 4), char_confidence=round(cconf, 4),
                poly=[[float(x), float(y)] for x, y in q],
                bbox=bbox,
                _flipped=bool(oflip ^ rflip),
            )
            if want_audit:
                entry["_raw_audit"] = raw_audit
            if keep_crops:
                entry["_crop"] = np.ascontiguousarray(crop[::-1, ::-1]) if rflip else crop
            out.append(entry)
        self._read_again_lower(img, out)
        self._read_again_wider(img, out)
        return out

    def _read_upright(self, crops) -> list[tuple[str, float]]:
        """Text and confidence of cuts from lines that are known to stand upright."""
        keep, self.rec.flip = self.rec.flip, False
        try:
            return [(r[0], r[2]) for r in self.rec.recognize_detailed(crops, collect_audit=False)]
        finally:
            self.rec.flip = keep

    def _read_again_wider(self, img, lines: list[dict]) -> None:
        """Read a line again from two wider cuts where its reading cannot be right as it stands, or hangs on one glyph.

        Empty brackets are rare outside tick boxes: "(%)" comes back as "()" from a tight cut and whole from one a few pixels wider.
        A glyph alone in its box, read with some doubt, has no neighbours to lean on ("ง" read as "6"). A new reading
        counts only when both wider cuts give it, and for brackets only when it differs by what stands between them."""
        # On a page whose lines stand upright, a mark or a letter alone in its box is not the one thing printed upside down
        # ("ง" turned round is a fair "6"): it is read again as it stands.
        long = [l for l in lines if len(l["text"].strip()) >= 4]
        upright = len(long) >= 4 and sum(bool(l.get("_flipped")) for l in long) <= 0.1 * len(long)

        def turned(l):
            return bool(l.get("_flipped")) and upright and len(l["text"].strip()) <= 4

        def suspect(l):
            t = l["text"].strip()
            return turned(l) or not l.get("_flipped") and (bool(_EMPTY_BRACKETS_RE.search(t)) or (len(t) == 1 and l["char_confidence"] < 0.92))

        todo = [l for l in lines if suspect(l)]
        if not todo:
            return
        crops = []
        for l in todo:
            q = np.asarray(l["poly"], np.float32)
            a, d = q[1] - q[0], q[3] - q[0]
            h = max(1.0, float(np.linalg.norm(d)))
            a, d = a / max(1e-6, float(np.linalg.norm(a))), d / h
            for g in (0.1 * h, 0.2 * h):
                crops.append(crop_quad(img, q + np.float32([-a - d, a - d, a + d, -a + d]) * g, allow_rot90=False))
        keep, self.rec.flip = self.rec.flip, False
        try:
            got = self.rec.recognize_detailed(crops, collect_audit=any("_raw_audit" in l for l in todo))
        finally:
            self.rec.flip = keep
        for n, l in enumerate(todo):
            (t1, p1, c1, raw1, _), (t2, p2, c2, raw2, _) = got[2 * n], got[2 * n + 1]
            old, new = l["text"].strip(), t1.strip()
            if not new or new != t2.strip() or new == old:
                continue
            upended = turned(l)
            if upended:
                good = len(new) <= 5 and min(c1, c2) >= 0.6
            elif len(old) == 1:
                good = len(new) == 1 and min(c1, c2) >= 0.75 and (c1 + c2) / 2 > l["char_confidence"] - 0.05
            else:
                good = not _EMPTY_BRACKETS_RE.search(new) and _BRACKETS_RE.sub("()", new).replace(" ", "") == _BRACKETS_RE.sub("()", old).replace(" ", "")
            if good:
                first = l["char_confidence"]
                l["text"], l["confidence"], l["char_confidence"] = new, round(min(p1, p2), 4), round(min(c1, c2), 4)
                l["_flipped"] = l["_flipped"] and not upended
                less = 2 * n + int(c2 < c1)                  # the less sure of the two cuts speaks for the line
                if "_raw_audit" in l and got[less][3] is not None:
                    l["_raw_audit"] = dict(got[less][3], read_again={"from": old, "to": new, "conf": first})
                if "_crop" in l:
                    l["_crop"] = crops[less]

    def _read_again_lower(self, img, lines: list[dict]) -> None:
        """Read a line again from a lower cut where its box takes in the lines above or below it.

        Such a cut shows two or three lines at once. The new one ends a little inside the neighbours, whose boxes hold the
        marks of this line as well; it counts when the recognizer is surer of it. The box stays: rows are made with it."""
        todo, crops = [], []
        quads = [np.asarray(l["poly"], np.float32) for l in lines]
        size = [(float(np.linalg.norm(q[1] - q[0])), float(np.linalg.norm(q[3] - q[0]))) for q in quads]
        for i, l in enumerate(lines):
            q, (w, h) = quads[i], size[i]
            if h < 8 or w < 1.5 * h or l.get("_flipped"):
                continue
            a, d = (q[1] - q[0]) / w, (q[3] - q[0]) / h
            top, bottom, shared, near = 0.0, h, 0.0, []
            for j, o in enumerate(quads):
                wj, hj = size[j]
                if j == i or wj < 1.2 * hj or hj > h / 1.35 or not l["bbox"][1] - h < lines[j]["bbox"][3] or not lines[j]["bbox"][1] < l["bbox"][3] + h:
                    continue
                along, down = (o - q[0]) @ a, (o - q[0]) @ d
                y0, y1 = float(down[:2].mean()), float(down[2:].mean())
                over = min(y1, h) - max(y0, 0.0)
                if over <= 0 or min(along.max(), w) - max(along.min(), 0.0) < 0.4 * min(w, wj):
                    continue
                shared += over / hj
                near.append(hj)
                if y0 + y1 < h:
                    top = max(top, y1 - LOWER_CUT_ROOM * hj)
                else:
                    bottom = min(bottom, y0 + LOWER_CUT_ROOM * hj)
            if shared < 0.35 or not 0.7 * statistics.median(near) <= bottom - top <= 0.88 * h:
                continue
            new = np.float32([q[0] + d * top, q[1] + d * top, q[1] + d * bottom, q[0] + d * bottom])
            todo.append(l)
            crops.append(crop_quad(img, new, allow_rot90=False))
        if not todo:
            return
        keep, self.rec.flip = self.rec.flip, False
        try:
            got = self.rec.recognize_detailed(crops, collect_audit=any("_raw_audit" in l for l in todo))
        finally:
            self.rec.flip = keep
        for l, crop, (text, conf, cconf, raw_audit, _) in zip(todo, crops, got):
            if not text.strip() or len(text.strip()) < 0.6 * len(l["text"].strip()) or cconf < l["char_confidence"] + 0.01:
                continue
            l.update(text=text, confidence=round(conf, 4), char_confidence=round(cconf, 4))
            if "_raw_audit" in l:
                l["_raw_audit"] = raw_audit
            if "_crop" in l:
                l["_crop"] = crop

    def _read_line_image(self, img, lines, empty_drops, keep_crops: bool = False):
        """Read a line image (see `is_line_image`) whole and keep the better of that and the detector's crop.

        The whole picture replaces the detector's line when the detector's line came back blank or was not found
        at all (and the whole-picture reading is itself credible), or when the recognizer is more confident of the
        whole picture than of the detector's crop. Either way the text stays one recognizer reading of pixels in
        this image; nothing is merged or invented. Returns (lines, empty_drops)."""
        h, w = img.shape[:2]
        quad = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        whole = self._recognize_quads(img, [quad], keep_crops=keep_crops)
        if not whole or not whole[0]["text"].strip():
            return lines, empty_drops
        cand = whole[0]
        current = lines[0] if lines else None
        if current is None or not (current.get("text") or "").strip():
            take = cand["char_confidence"] >= LINE_IMAGE_MIN_CONF
        else:
            take = cand["char_confidence"] > current["char_confidence"]
        return ([cand], []) if take else (lines, empty_drops)

    def _lines(self, img, unclip_ratio, keep_crops: bool = False, empty_drops: list[dict] | None = None, det=None):
        quads = (det or self.det)(img, unclip_ratio=unclip_ratio)
        return self._recognize_quads(img, quads, keep_crops=keep_crops, empty_drops=empty_drops)

    def _region_ocr(self, img, lines, regions, keep_crops: bool = False, empty_drops: list[dict] | None = None):
        """Re-run detection + recognition inside each table/chart crop with a tighter unclip ratio, so text in
        neighbouring cells is not merged into one page-level box; the crop's lines replace the page lines whose
        centre falls in that region."""
        if not regions:
            return lines
        H, W = img.shape[:2]
        owner = {}
        for i, l in enumerate(lines):
            c = _center(l["bbox"])
            hits = [r for r in regions if _inside(c, r["bbox"])]
            if hits:
                owner[i] = id(max(hits, key=lambda r: _overlap(l["bbox"], r["bbox"])))
        replaced, extra = set(), []
        for r in regions:
            x0, y0, x1, y1 = [max(0, int(v)) for v in r["bbox"]]
            x1, y1 = min(W, x1), min(H, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            sub_drops: list[dict] | None = [] if empty_drops is not None else None
            got = self._lines(np.ascontiguousarray(img[y0:y1, x0:x1]), self.cfg.table_det_unclip_ratio,
                              keep_crops=keep_crops, empty_drops=sub_drops, det=self.table_det)
            if sub_drops:
                for ed in sub_drops:
                    ed["bbox"] = [ed["bbox"][0] + x0, ed["bbox"][1] + y0, ed["bbox"][2] + x0, ed["bbox"][3] + y0]
                    ed["poly"] = [[p[0] + x0, p[1] + y0] for p in ed["poly"]]
                empty_drops.extend(sub_drops)
            if not got:
                continue
            for l in got:
                l["bbox"] = [l["bbox"][0] + x0, l["bbox"][1] + y0, l["bbox"][2] + x0, l["bbox"][3] + y0]
                l["poly"] = [[p[0] + x0, p[1] + y0] for p in l["poly"]]
            replaced.add(id(r))
            extra += got
        return [l for i, l in enumerate(lines) if owner.get(i) not in replaced] + extra

    @staticmethod
    def _level_table_region(
        img: np.ndarray,
        block: dict,
        tlines: list[dict],
        all_lines: list[dict],
    ) -> tuple[np.ndarray, list[dict], np.ndarray | None, np.ndarray | None, int, int]:
        """Locally deskew a wide tilted table crop so slanted rows align horizontally before grid detection."""
        H, W = img.shape[:2]
        x0, y0, x1, y1 = [max(0, int(v)) for v in block["bbox"]]
        x1, y1 = min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            return np.empty((0, 0, 3), dtype=img.dtype), [], None, None, x0, y0
        theta = text_tilt(all_lines)
        hs = [max(1.0, l["bbox"][3] - l["bbox"][1]) for l in (tlines or all_lines)]
        med_lh = statistics.median(hs) if hs else 24.0
        if theta == 0.0 or (x1 - x0) * abs(math.tan(theta)) < 0.85 * med_lh:
            crop_lines = [
                dict(text=l["text"], bbox=[l["bbox"][0] - x0, l["bbox"][1] - y0, l["bbox"][2] - x0, l["bbox"][3] - y0])
                for l in tlines
            ]
            return np.ascontiguousarray(img[y0:y1, x0:x1]), crop_lines, None, None, x0, y0

        deg = math.degrees(theta)
        pad = max(24, int(math.ceil((x1 - x0) * abs(math.tan(theta)) + med_lh)))
        wx0, wy0 = max(0, x0 - pad), max(0, y0 - pad)
        wx1, wy1 = min(W, x1 + pad), min(H, y1 + pad)
        sub = img[wy0:wy1, wx0:wx1]
        sh, sw = sub.shape[:2]
        M, lw, lh = _levelling(sw, sh, deg)
        warped = cv2.warpAffine(sub, M, (lw, lh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        def _transform(pts_page: np.ndarray) -> np.ndarray:
            shifted = pts_page - np.array([wx0, wy0], dtype=np.float64)
            return shifted @ M[:, :2].T + M[:, 2]

        blk_pts = _transform(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64))
        t_polys: list[np.ndarray] = []
        for l in tlines:
            q = l.get("poly")
            if q and len(q) == 4:
                pts = np.asarray(q, dtype=np.float64)
            else:
                bx0, by0, bx1, by1 = l["bbox"]
                pts = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float64)
            t_polys.append(_transform(pts))

        margin = 16
        all_xs = [float(blk_pts[:, 0].min()), float(blk_pts[:, 0].max())]
        all_ys = [float(blk_pts[:, 1].min()), float(blk_pts[:, 1].max())]
        for q in t_polys:
            all_xs.extend([float(q[:, 0].min()), float(q[:, 0].max())])
            all_ys.extend([float(q[:, 1].min()), float(q[:, 1].max())])
        tx0 = max(0, int(math.floor(min(all_xs) - margin)))
        ty0 = max(0, int(math.floor(min(all_ys) - margin)))
        tx1 = min(lw, int(math.ceil(max(all_xs) + margin)))
        ty1 = min(lh, int(math.ceil(max(all_ys) + margin)))
        if tx1 <= tx0 or ty1 <= ty0:
            crop_lines = [
                dict(text=l["text"], bbox=[l["bbox"][0] - x0, l["bbox"][1] - y0, l["bbox"][2] - x0, l["bbox"][3] - y0])
                for l in tlines
            ]
            return np.ascontiguousarray(img[y0:y1, x0:x1]), crop_lines, None, None, x0, y0

        A = np.asarray(M[:, :2], dtype=np.float64)
        t_vec = np.asarray(M[:, 2], dtype=np.float64) - A @ np.array([wx0, wy0], dtype=np.float64) - np.array([tx0, ty0], dtype=np.float64)
        M_full = np.hstack([A, t_vec[:, None]]).astype(np.float64)
        M_inv = cv2.invertAffineTransform(M_full)
        crop_lines = [
            dict(
                text=l["text"],
                bbox=[
                    float(q[:, 0].min()) - tx0,
                    float(q[:, 1].min()) - ty0,
                    float(q[:, 0].max()) - tx0,
                    float(q[:, 1].max()) - ty0,
                ],
            )
            for l, q in zip(tlines, t_polys)
        ]
        return np.ascontiguousarray(warped[ty0:ty1, tx0:tx1]), crop_lines, M_full, M_inv, x0, y0

    def _rows_as_printed(self, img, block: dict, lines: list[dict]) -> bool:
        """Whether the grid found for a table block keeps the rows as they are printed (see `rows_as_printed`)."""
        inside_lines = [l for l in lines if _inside(_center(l["bbox"]), block["bbox"])]
        table_crop, inside, _, _, _, _ = self._level_table_region(img, block, inside_lines, lines)
        if table_crop.size == 0:
            return False
        return rows_as_printed(self.tatr(table_crop, inside)[0], inside)

    def _table_html(
        self,
        img,
        block,
        tlines,
        keep_crops: bool = False,
        audit_on: bool = False,
        cell_recovery: bool | None = None,
        all_lines: list[dict] | None = None,
    ):
        table_crop, crop_lines, m_full, m_inv, x0, y0 = self._level_table_region(
            img, block, tlines, all_lines if all_lines is not None else tlines
        )
        if table_crop.size == 0:
            return "", [], []
        cells, _ = self.tatr(table_crop, crop_lines)

        extra_lines: list[dict] = []
        extra_spans: list[schema.AuditSpan] = []
        do_cell_recovery = self.cfg.table_cell_recovery if cell_recovery is None else bool(cell_recovery)
        if do_cell_recovery and cells:
            empty_cands = find_empty_ink_cells(table_crop, cells, crop_lines)
            if empty_cands:
                sub_crops = []
                for item in empty_cands:
                    ix0, iy0, ix1, iy1 = [int(round(v)) for v in item["ink_bbox"]]
                    sub_crops.append(np.ascontiguousarray(table_crop[iy0:iy1, ix0:ix1]))
                want_audit = self.rec.analyzer is not None
                rec_res = self.rec.recognize_detailed(sub_crops, collect_audit=want_audit)
                unrec_items: list[tuple[dict, np.ndarray, list[float]]] = []
                for item, scrop, (text, conf, cconf, raw_audit, rflip) in zip(empty_cands, sub_crops, rec_res):
                    ix0, iy0, ix1, iy1 = item["ink_bbox"]
                    if m_inv is not None:
                        cpts = np.array([[ix0, iy0], [ix1, iy0], [ix1, iy1], [ix0, iy1]], dtype=np.float64)
                        ppts = cpts @ m_inv[:, :2].T + m_inv[:, 2]
                        ppoly = [[float(px), float(py)] for px, py in ppts]
                        pbbox = [float(ppts[:, 0].min()), float(ppts[:, 1].min()), float(ppts[:, 0].max()), float(ppts[:, 1].max())]
                    else:
                        pbbox = [float(ix0 + x0), float(iy0 + y0), float(ix1 + x0), float(iy1 + y0)]
                        ppoly = [[pbbox[0], pbbox[1]], [pbbox[2], pbbox[1]], [pbbox[2], pbbox[3]], [pbbox[0], pbbox[3]]]
                    if text and cconf >= 0.65:
                        entry = dict(
                            text=text, confidence=round(conf, 4), char_confidence=round(cconf, 4),
                            poly=ppoly, bbox=pbbox,
                        )
                        if want_audit:
                            entry["_raw_audit"] = raw_audit
                            entry["_flipped"] = bool(rflip)
                        if keep_crops:
                            entry["_crop"] = scrop
                        extra_lines.append(entry)
                        crop_lines.append(dict(text=text, bbox=[ix0, iy0, ix1, iy1]))
                    elif item["is_dash_shape"]:
                        # Transparently recover missed centered dash '-' inside empty Thai table cell
                        entry = dict(text="-", confidence=0.75, char_confidence=0.75, poly=ppoly, bbox=pbbox)
                        if want_audit:
                            entry["_raw_audit"] = {
                                "risk_score": 0.15, "needs_review": False, "has_numeric": False,
                                "min_char_conf": 0.75, "min_margin": 0.75, "min_num_conf": 1.0,
                                "min_num_margin": 1.0, "min_dotcomma_margin": 1.0,
                                "max_blank_num_alt": 0.0, "max_blank_dotcomma_alt": 0.0,
                                "reasons": ["cell_recovered_dash"], "suggested_fix": None, "raw_spans": [],
                            }
                            entry["_flipped"] = False
                        if keep_crops:
                            entry["_crop"] = scrop
                        extra_lines.append(entry)
                        crop_lines.append(dict(text="-", bbox=[ix0, iy0, ix1, iy1]))
                    elif audit_on and item["raw_ink_px"] >= 24:
                        unrec_items.append((item, scrop, pbbox))
                if unrec_items:
                    ot_batch = self.verifier.engine.recognize([u[1] for u in unrec_items]) if self.verifier is not None else []
                    for idx_u, (item, _scrop, pbbox) in enumerate(unrec_items):
                        cands = []
                        msg = f"unrecognized dark ink ({item['raw_ink_px']} px) inside empty table cell"
                        if idx_u < len(ot_batch):
                            ot_r = ot_batch[idx_u]
                            ot_t = str(ot_r[0]) if isinstance(ot_r, tuple) else str(ot_r)
                            ot_c = float(ot_r[1]) if isinstance(ot_r, tuple) and len(ot_r) > 1 else 1.0
                            if ot_t.strip():
                                cands = [[ot_t, round(ot_c, 4)]]
                                msg = f"unrecognized table cell ink ({self._verifier_label} read '{ot_t}')"
                        extra_spans.append(schema.AuditSpan(
                            kind="cell_ink_unrecognized",
                            severity="high",
                            bbox=pbbox,
                            text="",
                            message=msg,
                            candidates=cands,
                        ))

        prune = self.cfg.table_prune_empty_cols and self.cfg.table_model != "tatr"
        block["_cells"] = cells
        block["_table_M"] = m_full
        return grid_to_html(cells, crop_lines, prune_empty_cols=prune), extra_lines, extra_spans


# -------------------------------------------------------------------- merge helpers
def _center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _inside(pt, b, pad=2):
    return b[0] - pad <= pt[0] <= b[2] + pad and b[1] - pad <= pt[1] <= b[3] + pad


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _overlap(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return 0.0 if x1 <= x0 or y1 <= y0 else (x1 - x0) * (y1 - y0)


_NO_ORPHAN_ABSORB_LABELS = (
    frozenset({"header", "footer", "header_image", "footer_image", "number", "page_number", "figure_title"})
    | FIGURE_LABELS
)


_DIGIT_RE = re.compile(r"[0-9๐-๙]")


ROW_TILT_MIN_DEG = 1.5      # below this, axis-aligned boxes still line up row by row, and the direction read
                            # from the quads is no better than its own noise (at 0.6 degrees it moved lines
                            # between rows on two benchmark scans)
ROW_TILT_MAX_DEG = 30.0     # beyond this a quad's top edge is no longer certain: leave the boxes alone
ROW_TILT_MIN_ASPECT = 4.0   # only a line this many times longer than tall gives a usable direction
ROW_TILT_MIN_LINES = 3      # ... and at least this many of them


def text_tilt(lines: list[dict], least: float = ROW_TILT_MIN_DEG) -> float:
    """Angle of the page's text lines in radians (positive: a line runs downhill to the right), from the detector's
    quads: the length-weighted median direction of the long lines. 0.0 when the page is level to within
    `least` degrees, tilted beyond `ROW_TILT_MAX_DEG`, or has too few long lines to say."""
    samples: list[tuple[float, float]] = []
    for l in lines:
        q = l.get("poly")
        if not q or len(q) != 4:
            continue
        (ax, ay), (bx, by), (cx, cy), (dx, dy) = q                 # top-left, top-right, bottom-right, bottom-left
        ux, uy = (bx - ax) + (cx - dx), (by - ay) + (cy - dy)      # sum of the two long edges
        length = math.hypot(ux, uy) / 2.0
        height = (math.hypot(dx - ax, dy - ay) + math.hypot(cx - bx, cy - by)) / 2.0
        if ux <= 0 or height <= 0 or length < ROW_TILT_MIN_ASPECT * height:
            continue
        samples.append((math.atan2(uy, ux), length))
    if len(samples) < ROW_TILT_MIN_LINES:
        return 0.0
    samples.sort()
    half, acc, ang = sum(w for _, w in samples) / 2.0, 0.0, 0.0
    for ang, w in samples:
        acc += w
        if acc >= half:
            break
    return ang if math.radians(least) <= abs(ang) <= math.radians(ROW_TILT_MAX_DEG) else 0.0


def set_row_boxes(lines: list[dict]) -> float:
    """On a tilted page (a phone photo held a few degrees off), give every line a `_rbox`: its box in the frame
    where the text lines are level. Returns the tilt in radians (0.0: nothing set).

    Which lines share a printed row is decided from vertical overlap, and on a tilted page the axis-aligned boxes
    of one row's left and right ends no longer overlap: from about 3 degrees a receipt's price lines up with the
    item of the next row. The row sorters and `block_text` read `_rbox` when it is there (see `_rb`)."""
    theta = text_tilt(lines)
    for l in lines:
        l.pop("_rbox", None)
    if not theta:
        return 0.0
    c, s = math.cos(theta), math.sin(theta)
    for l in lines:
        q = l.get("poly")
        if not q or len(q) != 4:
            x0, y0, x1, y1 = l["bbox"]
            q = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
        xs = [x * c + y * s for x, y in q]
        ys = [-x * s + y * c for x, y in q]
        l["_rbox"] = [min(xs), min(ys), max(xs), max(ys)]
    return theta


def _rb(line: dict) -> list[float]:
    """The box that row and column grouping compares: the deskewed one on a tilted page, else the plain bbox."""
    return line.get("_rbox") or line["bbox"]


_SELF_KV_RE = re.compile(r"^[^\d:\s][^:]{0,24}:\s*\S")


def _is_paired_key_value_cols(left: list[int], right: list[int], lines: list[dict]) -> bool:
    """Return True when two side-by-side line columns look like a label/amount table, colon key-value list,
    or row-paired Thai person/committee list that MUST be read row-by-row rather than column-by-column."""
    if not left or not right:
        return True
    l_texts = [(lines[i].get("text") or "").strip() for i in left]
    r_texts = [(lines[i].get("text") or "").strip() for i in right]
    if sum(t.endswith(":") for t in l_texts) >= 0.4 * len(l_texts):
        return True
    if sum(t.startswith(":") for t in r_texts) >= 0.4 * len(r_texts):
        return True
    if any(sum(bool(_NAME_RE.match(t)) for t in side) >= 0.5 * len(side) for side in (l_texts, r_texts)):
        return True

    def _short_or_num_ratio(texts: list[str], ignore_self_kv: bool = False) -> float:
        hits = 0
        for t in texts:
            if ignore_self_kv and _SELF_KV_RE.match(t):
                continue
            if len(t) <= 12 or (len(t) <= 22 and _DIGIT_RE.search(t)):
                hits += 1
        return hits / len(texts)

    r_ratio = _short_or_num_ratio(r_texts, ignore_self_kv=True)
    if r_ratio >= 0.50:
        return True
    l_ratio = _short_or_num_ratio(l_texts)
    med_left = statistics.median(len(t) for t in l_texts)
    med_right = statistics.median(len(t) for t in r_texts)
    if min(len(left), len(right)) < 3 and min(med_left, med_right) < 25:
        return True
    smaller, larger = (left, right) if len(left) <= len(right) else (right, left)
    if abs(len(left) - len(right)) <= 1 and (
        min(l_ratio, r_ratio) >= 0.34 or min(med_left, med_right) <= 20
    ):
        aligned = 0
        for i in smaller:
            yi0, yi1 = _rb(lines[i])[1], _rb(lines[i])[3]
            hi = max(1.0, yi1 - yi0)
            if any(
                (min(yi1, _rb(lines[j])[3]) - max(yi0, _rb(lines[j])[1]))
                >= 0.45 * min(hi, max(1.0, _rb(lines[j])[3] - _rb(lines[j])[1]))
                for j in larger
            ):
                aligned += 1
        if aligned / len(smaller) >= 0.75:
            return True
    return False


def _stacked(a: list[float], b: list[float]) -> bool:
    """Do two line boxes lie over one another in a column? They do when they share 30% of the narrower one's width.

    The detector pads its boxes by a good part of a line's height on every side, so a short word at the end of a line
    overlaps its neighbour by that much. An overlap no longer than half a line is padding when the two are level."""
    over = min(a[2], b[2]) - max(a[0], b[0])
    if over < 0.30 * max(1.0, min(a[2] - a[0], b[2] - b[0])):
        return False
    ha, hb = max(1.0, a[3] - a[1]), max(1.0, b[3] - b[1])
    level = min(a[3], b[3]) - max(a[1], b[1]) >= 0.7 * min(ha, hb) and abs(a[1] + a[3] - b[1] - b[3]) <= 0.4 * min(ha, hb)
    return not (level and over <= 0.5 * min(ha, hb))


def _cluster_rows(idxs: list[int], lines: list[dict]) -> list[list[int]]:
    if len(idxs) <= 1:
        return [list(idxs)] if idxs else []
    hs = [max(1.0, _rb(lines[i])[3] - _rb(lines[i])[1]) for i in idxs]
    med_h = statistics.median(hs)
    # Sort by vertical centre (width-invariant on slightly tilted phone photos) then x0
    ordered = sorted(idxs, key=lambda i: (0.5 * (_rb(lines[i])[1] + _rb(lines[i])[3]), _rb(lines[i])[0]))
    rows: list[list[int]] = []
    for i in ordered:
        b = _rb(lines[i])
        x0, y0, x1, y1 = b[0], b[1], b[2], b[3]
        yc = 0.5 * (y0 + y1)
        bh, bw = max(1.0, y1 - y0), max(1.0, x1 - x0)
        placed = False
        for r in reversed(rows):
            # Horizontally overlapping lines are vertically stacked (critical on tilted photos!), never same row
            if any(_stacked(b, _rb(lines[k])) for k in r):
                continue
            ry0 = sum(_rb(lines[k])[1] for k in r) / len(r)
            ry1 = sum(_rb(lines[k])[3] for k in r) / len(r)
            ryc = 0.5 * (ry0 + ry1)
            ov = min(y1, ry1) - max(y0, ry0)
            min_h = max(1.0, min(bh, ry1 - ry0))
            if (ov > 0 and ov >= 0.45 * min_h) or abs(yc - ryc) <= 0.35 * med_h:
                r.append(i)
                placed = True
                break
            if y0 > ry1 + med_h:
                break
        if not placed:
            rows.append([i])
    rows.sort(key=lambda r: sum(0.5 * (_rb(lines[k])[1] + _rb(lines[k])[3]) for k in r) / len(r))
    return [sorted(r, key=lambda k: _rb(lines[k])[0]) for r in rows]


def _sort_lines_rows_only(idxs: list[int], lines: list[dict]) -> list[int]:
    if len(idxs) <= 1:
        return list(idxs)
    return [i for r in _cluster_rows(idxs, lines) for i in r]


def _is_colon_kv_subpair(c_label: list[int], c_val: list[int], lines: list[dict]) -> bool:
    """True when `c_label` is a column of `Label :` lines and `c_val` is its row-aligned `Value` column."""
    if len(c_label) < 2 or len(c_val) < 2 or abs(len(c_label) - len(c_val)) > 1:
        return False
    lt = [(lines[i].get("text") or "").strip() for i in c_label]
    vt = [(lines[i].get("text") or "").strip() for i in c_val]
    if sum(t.endswith(":") for t in lt) < 0.65 * len(lt):
        return False
    if sum(t.endswith(":") for t in vt) >= 0.35 * len(vt):
        return False
    aligned = 0
    for i in c_label:
        bi = _rb(lines[i])
        hi = max(1.0, bi[3] - bi[1])
        if any(
            min(bi[3], _rb(lines[j])[3]) - max(bi[1], _rb(lines[j])[1])
            >= 0.45 * min(hi, max(1.0, _rb(lines[j])[3] - _rb(lines[j])[1]))
            for j in c_val
        ):
            aligned += 1
    return aligned >= 0.75 * min(len(c_label), len(c_val))


def _has_complete_kv_rows(col: list[int], lines: list[dict]) -> bool:
    """True when `col` already consists of paired (Label : + Value) rows or self-contained `Label : Value` lines."""
    rows = _cluster_rows(col, lines)
    if len(rows) < 2:
        return False
    complete = 0
    for r in rows:
        if len(r) >= 2 and (lines[r[0]].get("text") or "").strip().endswith(":"):
            complete += 1
        elif len(r) == 1 and _SELF_KV_RE.match((lines[r[0]].get("text") or "").strip()):
            complete += 1
    return complete >= 0.65 * len(rows)


def _try_numbered_callout_split(sub: list[int], lines: list[dict], med_h: float) -> list[list[int]] | None:
    """Split a sequential numbered choice/item list (1., 2., 3., 4...) on the left from 1..3 side callout notes on the right."""
    if len(sub) < 5:
        return None
    callout_gap = max(10.0, 0.75 * med_h)
    by_x = sorted(sub, key=lambda i: (_rb(lines[i])[0], _rb(lines[i])[2]))
    cols: list[list[int]] = [[by_x[0]]]
    cur_x1 = _rb(lines[by_x[0]])[2]
    for i in by_x[1:]:
        if _rb(lines[i])[0] - cur_x1 >= callout_gap:
            cols.append([i])
            cur_x1 = _rb(lines[i])[2]
        else:
            cols[-1].append(i)
            cur_x1 = max(cur_x1, _rb(lines[i])[2])
    if len(cols) < 2:
        return None
    candidates = [(cols[0], [i for c in cols[1:] for i in c])]
    if len(cols) >= 3:
        candidates.append(([i for c in cols[:-1] for i in c], cols[-1]))
    for left, right in candidates:
        if len(left) < 4 or not (1 <= len(right) <= min(3, len(left) - 2)):
            continue
        if min(_rb(lines[i])[0] for i in right) - max(_rb(lines[i])[2] for i in left) < callout_gap:
            continue
        l_ord = _sort_lines_rows_only(left, lines)
        l_texts = [(lines[i].get("text") or "").strip() for i in l_ord]
        r_texts = [(lines[i].get("text") or "").strip() for i in right]
        nums = [int(m.group(1)) for m in map(_ITEM_NUMBER_RE.match, l_texts) if m]
        if len(nums) < 4 or sum(y == x + 1 for x, y in zip(nums, nums[1:])) < len(nums) - 1:
            continue
        if any(_ITEM_NUMBER_RE.match(t) for t in r_texts):
            continue
        if any(t.endswith(":") or t.startswith(":") for t in r_texts) or sum(t.endswith(":") for t in l_texts) >= 0.4 * len(l_texts):
            continue
        if all(_FIGURE_RE.fullmatch(t) for t in r_texts):
            continue
        if sum(
            len(t) <= 12 or (len(t) <= 22 and bool(_DIGIT_RE.search(t)))
            for t in r_texts if not _SELF_KV_RE.match(t)
        ) >= 0.5 * len(r_texts):
            continue
        return [left, right]
    return None


def _try_wrapped_row_cells(sub: list[int], lines: list[dict], med_h: float) -> list[int] | None:
    """For a non-numeric 2-column wrapped table separated by synchronized horizontal row gaps, read left cell then right cell per row."""
    if len(sub) < 8:
        return None
    v_gap = max(8.0, 0.30 * med_h)
    by_x = sorted(sub, key=lambda i: (_rb(lines[i])[0], _rb(lines[i])[2]))
    xcols: list[list[int]] = [[by_x[0]]]
    cx1 = _rb(lines[by_x[0]])[2]
    for i in by_x[1:]:
        if _rb(lines[i])[0] - cx1 >= v_gap:
            xcols.append([i])
            cx1 = _rb(lines[i])[2]
        else:
            xcols[-1].append(i)
            cx1 = max(cx1, _rb(lines[i])[2])
    if len(xcols) != 2 or min(len(xcols[0]), len(xcols[1])) < 3:
        return None
    r_texts_all = [(lines[i].get("text") or "").strip() for i in xcols[1]]
    if sum(bool(_FIGURE_RE.fullmatch(t)) or bool(_DIGIT_RE.search(t)) for t in r_texts_all) >= 0.35 * len(r_texts_all):
        return None
    by_y = sorted(sub, key=lambda i: (_rb(lines[i])[1], _rb(lines[i])[3]))
    rbands: list[list[int]] = [[by_y[0]]]
    cy1 = _rb(lines[by_y[0]])[3]
    for i in by_y[1:]:
        bi = _rb(lines[i])
        if bi[1] - cy1 >= 0.55 * med_h:
            rbands.append([i])
            cy1 = bi[3]
        else:
            rbands[-1].append(i)
            cy1 = max(cy1, bi[3])
    if len(rbands) < 3:
        return None
    left_set = set(xcols[0])
    both_sides = 0
    multi_wrapped = 0
    top_aligned = 0
    for rb in rbands:
        lc = [i for i in rb if i in left_set]
        rc = [i for i in rb if i not in left_set]
        if lc and rc:
            both_sides += 1
            if max(len(lc), len(rc)) >= 2:
                multi_wrapped += 1
            if abs(min(_rb(lines[i])[1] for i in lc) - min(_rb(lines[i])[1] for i in rc)) <= 0.65 * med_h:
                top_aligned += 1
    if both_sides < 0.8 * len(rbands) or multi_wrapped < 2 or top_aligned < 0.8 * both_sides:
        return None
    out: list[int] = []
    for rb in rbands:
        lc = [i for i in rb if i in left_set]
        rc = [i for i in rb if i not in left_set]
        if lc and rc and max(len(lc), len(rc)) >= 2:
            out.extend(_sort_lines_rows_only(lc, lines))
            out.extend(_sort_lines_rows_only(rc, lines))
        else:
            out.extend(_sort_lines_rows_only(rb, lines))
    return out if out != _sort_lines_rows_only(sub, lines) else None


def _try_multi_banner_cols(sub: list[int], lines: list[dict], med_h: float) -> list[list[int]] | None:
    """Split 3+ equal-height short side-by-side banner/card columns separated by clean vertical gutters."""
    if len(sub) < 6:
        return None
    gap = max(12.0, 0.50 * med_h)
    by_x = sorted(sub, key=lambda i: (_rb(lines[i])[0], _rb(lines[i])[2]))
    cols: list[list[int]] = [[by_x[0]]]
    cx1 = _rb(lines[by_x[0]])[2]
    for i in by_x[1:]:
        if _rb(lines[i])[0] - cx1 >= gap:
            cols.append([i])
            cx1 = _rb(lines[i])[2]
        else:
            cols[-1].append(i)
            cx1 = max(cx1, _rb(lines[i])[2])
    if len(cols) < 3:
        return None
    lens = [len(c) for c in cols]
    if min(lens) < 2 or max(lens) > 4 or max(lens) - min(lens) > 1 or sum(l >= 3 for l in lens) < 2:
        return None
    digit_cols = 0
    for c in cols:
        txts = [(lines[i].get("text") or "").strip() for i in c]
        if sum(bool(_FIGURE_RE.fullmatch(t)) for t in txts) >= 0.5 * len(txts):
            return None
        if sum(t.endswith(":") or t.startswith(":") for t in txts) >= 0.4 * len(txts):
            return None
        if sum(bool(_DIGIT_RE.search(t)) for t in txts) >= 0.65 * len(txts):
            digit_cols += 1
    if digit_cols >= 2:
        return None
    tops = [min(_rb(lines[i])[1] for i in c) for c in cols]
    bots = [max(_rb(lines[i])[3] for i in c) for c in cols]
    if max(tops) - min(tops) > 0.8 * med_h or max(bots) - min(bots) > 0.8 * med_h:
        return None
    for c in cols:
        cs = sorted(c, key=lambda i: _rb(lines[i])[1])
        for a, b in zip(cs, cs[1:]):
            if _rb(lines[b])[1] - _rb(lines[a])[3] > 0.6 * med_h:
                return None
    return cols


def sort_block_lines(idxs: list[int], lines: list[dict], split_columns: bool = False) -> list[int]:
    """DPI-adaptive reading order inside a block: cluster lines sharing a visual row (y-overlap >= 0.45
    of shorter height or vertical centre within 0.35 * median height), then sort rows top-to-bottom and
    segments within each row left-to-right. When `split_columns=True` and a non-table block (>=5 lines)
    contains genuinely independent multi-column prose/diagrams separated by a clean vertical gutter (and NOT
    a row-paired label/amount table), split columns left-to-right first, partitioning horizontally around
    wide spanning header/table bands when needed. Also separates paired `Label : | Value` sub-columns,
    1..3 side callout notes beside sequential numbered choices, and synchronized multi-line wrapped
    2-column study-table row cells."""
    if len(idxs) <= 1:
        return list(idxs)
    if split_columns and len(idxs) >= 5:
        hs = [max(1.0, _rb(lines[i])[3] - _rb(lines[i])[1]) for i in idxs]
        med_h = statistics.median(hs)
        gap_thr = max(12.0, 1.35 * med_h)

        def _try_x_split(sub: list[int]) -> list[list[int]] | None:
            if len(sub) < 6:
                return None
            by_x = sorted(sub, key=lambda i: (_rb(lines[i])[0], _rb(lines[i])[2]))
            cols: list[list[int]] = [[by_x[0]]]
            cur_x1 = _rb(lines[by_x[0]])[2]
            for i in by_x[1:]:
                if _rb(lines[i])[0] - cur_x1 >= gap_thr:
                    cols.append([i])
                    cur_x1 = _rb(lines[i])[2]
                else:
                    cols[-1].append(i)
                    cur_x1 = max(cur_x1, _rb(lines[i])[2])
            if len(cols) >= 2 and all(len(c) >= 2 for c in cols) and sum(len(c) for c in cols) >= 6:
                if not any(_is_paired_key_value_cols(cols[k], cols[k + 1], lines) for k in range(len(cols) - 1)):
                    return cols
            if len(cols) >= 3:
                mcols: list[list[int]] = []
                m = 0
                while m < len(cols):
                    if m + 1 < len(cols) and _is_colon_kv_subpair(cols[m], cols[m + 1], lines):
                        mcols.append(cols[m] + cols[m + 1])
                        m += 2
                    else:
                        mcols.append(cols[m])
                        m += 1
                if len(mcols) < len(cols):
                    if len(mcols) >= 3 and _has_complete_kv_rows(mcols[-1], lines):
                        left_rest = [i for c in mcols[:-1] for i in c]
                        if (
                            len(left_rest) >= 2
                            and min(_rb(lines[i])[0] for i in mcols[-1]) - max(_rb(lines[i])[2] for i in left_rest)
                            >= max(24.0, 2.0 * med_h)
                        ):
                            mcols = [left_rest, mcols[-1]]
                    if len(mcols) >= 2 and all(len(c) >= 2 for c in mcols) and sum(len(c) for c in mcols) >= 6:
                        if all(
                            _has_complete_kv_rows(mcols[k], lines)
                            or _has_complete_kv_rows(mcols[k + 1], lines)
                            or not _is_paired_key_value_cols(mcols[k], mcols[k + 1], lines)
                            for k in range(len(mcols) - 1)
                        ):
                            return mcols
            return None

        def _rec_cols(sub: list[int]) -> list[int]:
            cols = _try_x_split(sub)
            if cols is not None:
                out: list[int] = []
                for c in cols:
                    out.extend(_rec_cols(c))
                return out
            bc = _try_multi_banner_cols(sub, lines, med_h)
            if bc is not None:
                return [i for c in bc for i in _sort_lines_rows_only(c, lines)]
            co = _try_numbered_callout_split(sub, lines, med_h)
            if co is not None:
                return _sort_lines_rows_only(co[0], lines) + _rec_cols(co[1])
            wr = _try_wrapped_row_cells(sub, lines, med_h)
            if wr is not None:
                return wr
            if len(sub) >= 6:
                sx0 = min(_rb(lines[i])[0] for i in sub)
                sx1 = max(_rb(lines[i])[2] for i in sub)
                sw = max(1.0, sx1 - sx0)

                def _is_single_span(i: int) -> bool:
                    b = _rb(lines[i])
                    lw = b[2] - b[0]
                    if lw >= 0.58 * sw:
                        return True
                    return (
                        lw >= 0.25 * sw
                        and b[0] >= sx0 + 0.20 * sw
                        and b[2] <= sx1 - 0.20 * sw
                        and (b[0] < sx0 + 0.5 * sw < b[2])
                    )

                by_y = sorted(sub, key=lambda i: (_rb(lines[i])[1], _rb(lines[i])[3]))
                ybands: list[list[int]] = [[by_y[0]]]
                cy1 = _rb(lines[by_y[0]])[3]
                for i in by_y[1:]:
                    bi = _rb(lines[i])
                    span_break = (
                        (_is_single_span(i) or (len(ybands[-1]) == 1 and _is_single_span(ybands[-1][0])))
                        and any(
                            _stacked(bi, _rb(lines[k]))
                            or (min(bi[3], _rb(lines[k])[3]) - max(bi[1], _rb(lines[k])[1]))
                            < 0.45 * min(max(1.0, bi[3] - bi[1]), max(1.0, _rb(lines[k])[3] - _rb(lines[k])[1]))
                            for k in ybands[-1]
                        )
                    )
                    if bi[1] - cy1 >= -0.15 * med_h or span_break:
                        ybands.append([i])
                        cy1 = bi[3]
                    else:
                        ybands[-1].append(i)
                        cy1 = max(cy1, bi[3])
                if len(ybands) > 1:
                    def _is_wide_band(band: list[int]) -> bool:
                        if any((_rb(lines[i])[2] - _rb(lines[i])[0]) >= 0.58 * sw for i in band):
                            return True
                        if len(band) == 1 and _is_single_span(band[0]):
                            return True
                        bx0 = min(_rb(lines[i])[0] for i in band)
                        bx1 = max(_rb(lines[i])[2] for i in band)
                        if len(band) >= 4 and (bx1 - bx0) >= 0.75 * sw and _try_x_split(band) is None:
                            return max(len(r) for r in _cluster_rows(band, lines)) >= 4
                        return False

                    wflags = [_is_wide_band(band) for band in ybands]
                    if any(wflags) and not all(wflags):
                        merged: list[tuple[bool, list[int]]] = []
                        for wf, band in zip(wflags, ybands):
                            if merged and merged[-1][0] == wf:
                                merged[-1][1].extend(band)
                            else:
                                merged.append((wf, list(band)))
                        if len(merged) > 1 and any(
                            not is_w and (
                                _try_x_split(grp) is not None
                                or _try_multi_banner_cols(grp, lines, med_h) is not None
                                or _try_numbered_callout_split(grp, lines, med_h) is not None
                                or _try_wrapped_row_cells(grp, lines, med_h) is not None
                            )
                            for is_w, grp in merged
                        ):
                            out = []
                            for is_w, grp in merged:
                                out.extend(_sort_lines_rows_only(grp, lines) if is_w else _rec_cols(grp))
                            return out
                # Strip leading wide/centered title lines (>= 0.55 * sw) and re-check callout/wrapped 2-col below
                top_wide: list[int] = []
                tk = 0
                while tk < len(by_y):
                    tb = _rb(lines[by_y[tk]])
                    tlw = tb[2] - tb[0]
                    tcentered = (
                        tlw >= 0.25 * sw
                        and tb[0] >= sx0 + 0.20 * sw
                        and tb[2] <= sx1 - 0.20 * sw
                        and (tb[0] < sx0 + 0.5 * sw < tb[2])
                    )
                    if (tlw >= 0.55 * sw or tcentered) and (
                        tk + 1 == len(by_y) or _rb(lines[by_y[tk + 1]])[1] >= tb[3] - 0.2 * med_h
                    ):
                        top_wide.append(by_y[tk])
                        tk += 1
                    else:
                        break
                if top_wide and len(by_y) - tk >= 5:
                    rest = by_y[tk:]
                    bc2 = _try_multi_banner_cols(rest, lines, med_h)
                    if bc2 is not None:
                        return top_wide + [i for c in bc2 for i in _sort_lines_rows_only(c, lines)]
                    co2 = _try_numbered_callout_split(rest, lines, med_h)
                    if co2 is not None:
                        return top_wide + _sort_lines_rows_only(co2[0], lines) + _rec_cols(co2[1])
                    wr2 = _try_wrapped_row_cells(rest, lines, med_h)
                    if wr2 is not None:
                        return top_wide + wr2
            return _sort_lines_rows_only(sub, lines)

        return _rec_cols(list(idxs))
    return _sort_lines_rows_only(idxs, lines)


def assign_lines(lines, idxs, regions, create_orphan_blocks: bool = False) -> list[dict]:
    """Assign each line to the region containing its centre (largest overlap, non-figure, smallest region first).

    When `create_orphan_blocks=True` (default in `Converter.page()`), distant uncovered lines are NEVER pulled
    into small header/footer/figure boxes (which would scramble page reading order); nearby body regions within
    `2.2 * line_h` absorb adjacent orphans, and genuinely uncovered orphans are grouped by vertical proximity
    into clean synthetic `text` blocks returned to the caller.
    When `create_orphan_blocks=False` (legacy compatibility), uncovered lines fall back to nearest region."""
    for r in regions:
        r.setdefault("_lines", [])
    orphans: list[int] = []
    body_regions = [r for r in regions if r.get("label") not in _NO_ORPHAN_ABSORB_LABELS]
    if not create_orphan_blocks:
        for i in idxs:
            lb = lines[i]["bbox"]
            c = _center(lb)
            hits = [r for r in regions if _inside(c, r["bbox"])]
            if hits:
                la = max(1.0, _area(lb))
                best = max(hits, key=lambda r: (_overlap(lb, r["bbox"]) / la, r["label"] not in FIGURE_LABELS, -_area(r["bbox"])))
                best["_lines"].append(i)
                continue
            if regions:
                def _dist_all(r):
                    b = r["bbox"]
                    dx, dy = max(b[0] - c[0], 0.0, c[0] - b[2]), max(b[1] - c[1], 0.0, c[1] - b[3])
                    return (dx * dx + dy * dy) ** 0.5
                min(regions, key=_dist_all)["_lines"].append(i)
        return []

    # Pass 1: assign lines whose center lies inside a region; collect uncovered lines.
    uncovered: list[int] = []
    for i in idxs:
        lb = lines[i]["bbox"]
        c = _center(lb)
        hits = [r for r in regions if _inside(c, r["bbox"])]
        if hits:
            la = max(1.0, _area(lb))
            best = max(hits, key=lambda r: (_overlap(lb, r["bbox"]) / la, r["label"] not in FIGURE_LABELS, -_area(r["bbox"])))
            best["_lines"].append(i)
        else:
            uncovered.append(i)

    def _jumped_over(lb: list[float], lh: float, lw: float, r: dict) -> bool:
        rb = r["bbox"]
        for o in regions:
            if o is r or o.get("label") in FIGURE_LABELS:
                continue
            ob = o["bbox"]
            ow = max(1.0, ob[2] - ob[0])
            if min(lb[2], ob[2]) - max(lb[0], ob[0]) < 0.25 * min(lw, ow):
                continue
            if lb[3] <= ob[1] + 0.35 * lh and ob[3] <= rb[1] + 0.35 * lh:
                return True
            if rb[3] <= ob[1] + 0.35 * lh and ob[3] <= lb[1] + 0.35 * lh:
                return True
        return False

    cand: dict[int, tuple[dict, float]] = {}
    for i in uncovered:
        lb = lines[i]["bbox"]
        c = _center(lb)
        lh = max(12.0, lb[3] - lb[1])
        max_snap = max(36.0, 2.2 * lh)
        lw = max(1.0, lb[2] - lb[0])
        eligible_regions = [
            r for r in body_regions
            if (r.get("label") not in HEADING_LABELS or lb[3] > r["bbox"][1] + 0.25 * lh)
            and not _jumped_over(lb, lh, lw, r)
        ]
        if eligible_regions:
            def _dist(r):
                b = r["bbox"]
                dx, dy = max(b[0] - c[0], 0.0, c[0] - b[2]), max(b[1] - c[1], 0.0, c[1] - b[3])
                return (dx * dx + dy * dy) ** 0.5
            best = min(eligible_regions, key=_dist)
            d_reg = _dist(best)
            if d_reg <= max_snap:
                cand[i] = (best, d_reg)

    # Pass 2: fixed-point pruning so a multi-line uncovered orphan column never tears in half when
    # multiple lines fall inside `max_snap` of a nearby region.
    changed = True
    while changed:
        changed = False
        for i in list(cand):
            best, _d_reg = cand[i]
            lb = lines[i]["bbox"]
            lh = max(12.0, lb[3] - lb[1])
            rb = best["bbox"]
            v_reg = max(rb[1] - lb[3], lb[1] - rb[3], 0.0)
            if v_reg < 0.8 * lh:
                continue
            for j in uncovered:
                if j == i or (j in cand and cand[j][0] is best):
                    continue
                jb = lines[j]["bbox"]
                if _stacked(lb, jb):
                    v_mate = max(jb[1] - lb[3], lb[1] - jb[3], 0.0)
                    if v_mate <= 0.45 * lh and 2.5 * v_mate < v_reg:
                        del cand[i]
                        changed = True
                        break
    for i in uncovered:
        if i in cand:
            cand[i][0]["_lines"].append(i)
        else:
            orphans.append(i)

    if not orphans:
        return []

    # Group genuinely uncovered orphan lines by vertical proximity into clean synthetic `text` blocks
    # so xy_cut_order places them naturally between headers, body blocks, and footers! Never bridge
    # across an intervening populated region's vertical center.
    populated = [r for r in regions if r.get("_lines") or r.get("html")]
    med_h = statistics.median(max(12.0, lines[i]["bbox"][3] - lines[i]["bbox"][1]) for i in orphans)
    y_gap_thr = max(40.0, 2.8 * med_h)
    orph_sorted = sorted(orphans, key=lambda i: (lines[i]["bbox"][1], lines[i]["bbox"][0]))
    groups: list[list[int]] = [[orph_sorted[0]]]
    cur_y1 = lines[orph_sorted[0]]["bbox"][3]
    cur_last_yc = 0.5 * (lines[orph_sorted[0]]["bbox"][1] + lines[orph_sorted[0]]["bbox"][3])
    for i in orph_sorted[1:]:
        b = lines[i]["bbox"]
        yc = 0.5 * (b[1] + b[3])
        crossed = any(
            cur_last_yc + 0.4 * med_h < 0.5 * (r["bbox"][1] + r["bbox"][3]) < yc - 0.4 * med_h
            for r in populated
        )
        if b[1] - cur_y1 > y_gap_thr or crossed:
            groups.append([i])
            cur_y1 = b[3]
        else:
            groups[-1].append(i)
            cur_y1 = max(cur_y1, b[3])
        cur_last_yc = yc

    new_blocks: list[dict] = []
    for g in groups:
        x0 = min(lines[i]["bbox"][0] for i in g)
        y0 = min(lines[i]["bbox"][1] for i in g)
        x1 = max(lines[i]["bbox"][2] for i in g)
        y1 = max(lines[i]["bbox"][3] for i in g)
        new_blocks.append(dict(label="text", score=0.95, bbox=[x0, y0, x1, y1], order=None, _lines=list(g)))
    return new_blocks


# audit spans that only record where a line's text came from
READING_RECORDS = ("numeric_rescued", "lm_rescored", "tax_letter", "second_reader", "read_again")


def qr_payloads(img: np.ndarray) -> set[str]:
    """What the QR codes of a picture say. Read at reduced size and at full size: on a large photo a small code shows only
    in the second, and a large one with a coarse or worn print often only in the first."""
    return {c["payload"] for side in {min(1600, max(img.shape[:2])), max(img.shape[:2])}
            for c in detect_and_decode_qrs(img, work_max_side=side)}


LINE_FALLBACK_MIN_LINES = 6       # fewer lines than this say too little about the layout model's coverage
LINE_FALLBACK_MAX_COVERED = 0.5   # share of the text lines the layout regions may hold and still count as a miss


# "152,165,100 บาท", "1,029.50", "๕,๐๐๐", "15 %": a sum of money or a rate, not a year, a page or a list number
_AMOUNT_RE = re.compile(
    r"[-–(]?\s*(?:฿|THB)?\s*(?:[0-9๐-๙]{1,3}(?:[,.][0-9๐-๙]{3})+(?:\.[0-9๐-๙]+)?|[0-9๐-๙]{1,3}(?:,[0-9๐-๙]{3})*,[0-9๐-๙]{5}|[0-9๐-๙]+\.[0-9๐-๙]{2}|[0-9๐-๙]+(?=\s*(?:บาท|%|฿)))"
    rf"(?:{AFTER_PRICE})?" r"\s*(?:ล้านบาท|พันบาท|บาท|%|฿|THB)?\s*\)?")
_SUMS_HEADING_RE = re.compile(r"(?:จำนวนเงิน|หน่วย)?\s*[::]?\s*\(?\s*(?:ล้าน|พัน)?บาท\s*\)?|จำนวนเงิน")


# A line that is a figure and nothing else: "1", "1.00", "27.00V", "250.-", "๑,๒๐๐ บาท"
_FIGURE_RE = re.compile(r"[-–(฿ ]*[0-9๐-๙][0-9๐-๙,. ]*" rf"(?:{AFTER_PRICE})?" r"(?:-|%|บาท|฿)?[) ]*")


def _lean(lines: list[dict]) -> float:
    """The slope of the text lines that `set_row_boxes` left in the boxes, because it is too small for it."""
    return 0.0 if any("_rbox" in l for l in lines) else math.tan(text_tilt(lines, 0.0))


def _leans_into(a: list[float], b: list[float], lean: float) -> bool:
    """Does the box `a`, far to the right, reach into the row of `b` only because the page leans? 900 pixels away 1.2
    degrees are half a row: the row sorters would put `a` behind `b`, the line above or below its own."""
    drop, h = lean * (a[0] + a[2] - b[0] - b[2]) / 2, min(a[3] - a[1], b[3] - b[1])
    return min(a[3], b[3]) - max(a[1], b[1]) >= 0.45 * h and min(a[3] - drop, b[3]) - max(a[1] - drop, b[1]) < 0.3 * h


def attach_row_amounts(regions: list[dict], lines: list[dict]) -> int:
    """Put sums of money that the layout model boxed on their own back on the row of the item they belong to.

    In a budget or a quotation the sums stand far to the right of the items. The layout model makes each one a block,
    and often orders all of them after the last item, so no sum is next to what it is for. A block that holds nothing
    but sums, each level with a text line to its left, joins the block of that line. A figure with text of its own right
    above or below it belongs to that text, in a column of its own, and stays; a heading over the sums ("บาท") is no
    such text. Returns how many blocks moved."""
    apart = frozenset({"header_image", "footer_image", "number", "page_number"}) | FIGURE_LABELS   # at the top of a page the model takes items and sums for its head
    text = [b for b in regions if b["label"] not in TABLE_LABELS | apart and b.get("_lines") and not b.get("_mute_text")]
    sums = [b for b in text if all(_AMOUNT_RE.fullmatch((lines[i].get("text") or "").strip()) for i in b["_lines"])]
    ids = {id(b) for b in sums}
    items = [(i, b) for b in text if id(b) not in ids for i in b["_lines"]]
    moved, lean = 0, _lean(lines)
    for b in sums:
        goes = []
        for i in b["_lines"]:
            x0, y0, x1, y1 = _rb(lines[i])
            left = []
            for j, owner in items:
                q = _rb(lines[j])
                level = min(y1, q[3]) - max(y0, q[1]) >= 0.5 * min(y1 - y0, q[3] - q[1])
                if level and q[2] <= x0 + 0.3 * (y1 - y0):
                    left.append((q[2], j, owner))
            if not left or any(_rb(lines[j])[2] <= x0 and _leans_into(_rb(lines[i]), _rb(lines[j]), lean) for j, _ in items):
                break
            edge, _, owner = max(left, key=lambda t: t[0])
            if any(q[0] >= edge - 0.3 * (y1 - y0) and min(x1, q[2]) - max(x0, q[0]) >= 0.5 * min(x1 - x0, q[2] - q[0])
                   and max(y0 - q[3], q[1] - y1) <= y1 - y0
                   for q in (_rb(lines[j]) for j, _ in items
                             if _rb(lines[j])[3] > (y0 + y1) / 2 or not _SUMS_HEADING_RE.fullmatch(lines[j]["text"].strip()))):
                break
            goes.append((i, owner))
        else:
            for i, owner in goes:
                owner["_lines"] = owner["_lines"] + [i]
                q, r = owner["bbox"], lines[i]["bbox"]
                owner["bbox"] = [min(q[0], r[0]), min(q[1], r[1]), max(q[2], r[2]), max(q[3], r[3])]
            b["_lines"] = []
            moved += 1
    return moved + _return_stray_sums(text, lines)


def _return_stray_sums(text: list[dict], lines: list[dict]) -> int:
    """The same for a single sum boxed with the text of another row: one that stands alone on its row inside its own
    block, while a line of another block stands to its left, goes to that block. A figure with text of its own block to
    its right heads that row (`10.30 พิธีเปิด` in the right column of a programme) and stays, and with it the other figures
    of its column. Another figure beside it (unit price, then amount) is no such text: the two go together or stay
    together."""
    is_sum = lambda j: _AMOUNT_RE.fullmatch((lines[j].get("text") or "").strip())
    moved, lean = 0, _lean(lines)
    for b in text:
        if len(b["_lines"]) < 2:
            continue
        stray, fixed = [], []
        for i in b["_lines"]:
            if not is_sum(i):
                continue
            x0, y0, x1, y1 = _rb(lines[i])
            left, near = [], False
            for o in text:
                for j in o["_lines"]:
                    if j == i or (o is b and is_sum(j)):
                        continue
                    q = _rb(lines[j])
                    level = min(y1, q[3]) - max(y0, q[1]) >= 0.5 * min(y1 - y0, q[3] - q[1])
                    if q[2] <= x0 and _leans_into(_rb(lines[i]), q, lean):
                        near = True        # which row it is on is not sure
                    elif level and q[2] <= x0 + 0.3 * (y1 - y0):
                        left.append((q[2], j, o))
                    elif level and o is b and q[0] >= x1 - 0.3 * (y1 - y0):
                        near = True        # it heads this row
                    elif (not is_sum(j) and not _SUMS_HEADING_RE.fullmatch(lines[j]["text"].strip())
                          and min(x1, q[2]) - max(x0, q[0]) >= 0.5 * min(x1 - x0, q[2] - q[0]) and max(y0 - q[3], q[1] - y1) <= y1 - y0):
                        near = True        # text right above or below: a column of its own
            if near or not left:
                fixed.append(i)
            elif not any(o is b for _, _, o in left):              # else it stands behind its own item already
                stray.append((i, max(left, key=lambda t: t[0])[2]))
        share = lambda i, j, a: (lambda p, q: min(p[a + 2], q[a + 2]) - max(p[a], q[a]) >= 0.5 * min(p[a + 2] - p[a], q[a + 2] - q[a]))(_rb(lines[i]), _rb(lines[j]))
        stay = fixed + [i for i, _ in stray if any(share(i, j, 0) for j in fixed)]        # its column stays, and so does the row of each
        for i, owner in stray:
            if i in stay or any(share(i, j, 1) for j in stay):
                continue
            b["_lines"] = [k for k in b["_lines"] if k != i]
            owner["_lines"] = owner["_lines"] + [i]
            q, z = owner["bbox"], lines[i]["bbox"]
            owner["bbox"] = [min(q[0], z[0]), min(q[1], z[1]), max(q[2], z[2]), max(q[3], z[3])]
            moved += 1
    return moved


_HEAD_LABELS = frozenset({"header", "number", "page_number"})


def join_running_head(seq: list[dict], lines: list[dict]) -> int:
    """The running head of a page is read across, row by row, whatever blocks the layout model cut it into.

    A head often has a page number on its first row and volume, title and date on the next. The model boxes the number
    with the title under it, so block by block the volume comes before the page number. When the first blocks of the page
    are head blocks that stand side by side, their lines are read as one block. Returns how many blocks were joined."""
    head = []
    for b in seq:
        if b["label"] not in _HEAD_LABELS or not b.get("_lines"):
            break
        head.append(b)
    if len(head) < 2:
        return 0
    boxes = [b["bbox"] for b in head]
    beside = any(min(p[3], q[3]) - max(p[1], q[1]) >= 0.3 * min(p[3] - p[1], q[3] - q[1]) for n, p in enumerate(boxes) for q in boxes[n + 1:])
    if not beside:
        return 0
    # Two blocks of several rows each are columns (a title on two rows, a journal's name on two), and a number half-way
    # between two rows belongs to neither. Only a head whose pieces stand on the rows of one block is read across.
    level = lambda i, j: abs(_rb(lines[i])[1] + _rb(lines[i])[3] - _rb(lines[j])[1] - _rb(lines[j])[3]) <= 0.35 * (_rb(lines[i])[3] - _rb(lines[i])[1] + _rb(lines[j])[3] - _rb(lines[j])[1])
    tallest = max(head, key=lambda b: sum(not any(level(i, j) for j in b["_lines"][:n]) for n, i in enumerate(b["_lines"])))
    for b in head:
        if b is not tallest and not all(level(i, b["_lines"][0]) for i in b["_lines"]):
            return 0
        if b is not tallest and not any(level(b["_lines"][0], j) for j in tallest["_lines"]):
            return 0
    head[0]["_lines"] = _sort_lines_rows_only([i for b in head for i in b["_lines"]], lines)
    head[0]["bbox"] = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    for b in head[1:]:
        b["_lines"] = []
    return len(head) - 1


_NAME_RE = re.compile(r"\s*(?:[0-9๐-๙]{1,3}[.)]\s*)?(?:นางสาว|นาย|นาง|น\.\s?ส\.|ดร\.|ด\.\s?[ชญ]\.|เด็กชาย|เด็กหญิง|(?:Mr|Mrs|Ms|Miss|Dr)\b\.?)\s*[เแโใไ]?")
_LIST_LABELS = ("text", "content", "abstract", "reference")
_ITEM_NUMBER_RE = re.compile(r"\s*([0-9๐-๙]{1,3})\s*[.)]")


def _counts_up(texts: list[str]) -> bool:
    """Do the numbers these lines begin with go up one by one?"""
    found = [int(m.group(1)) for m in map(_ITEM_NUMBER_RE.match, texts) if m]
    return len(found) >= 3 and sum(y == x + 1 for x, y in zip(found, found[1:])) >= 0.6 * (len(found) - 1)


def _beside_in_list(left: dict, right: dict, lines: list[dict]) -> bool:
    """Are these two blocks neighbouring columns of one list of people (name, then post)?

    All of this must hold: at least three lines on each side, one line per row, nine in ten lines of the shorter side level
    with a line of the other, a gap after the left entries of at least a quarter of the distance between the columns, and
    entries that begin with a title (นาย, นาง, นางสาว): seven in ten on each side, the first one among them. Names in
    alphabetical order down both columns are read down, and so are names numbered down both columns."""
    if len(left["_lines"]) < 3 or len(right["_lines"]) < 3:
        return False
    L, R = [[_rb(lines[i]) for i in t["_lines"]] for t in (left, right)]
    lx, rx = statistics.median(q[0] for q in L), statistics.median(q[0] for q in R)
    h = statistics.median(q[3] - q[1] for q in L + R)
    single = all(min(p[3], q[3]) - max(p[1], q[1]) < 0.45 * min(p[3] - p[1], q[3] - q[1]) for S in (L, R) for m, p in enumerate(S) for q in S[m + 1:])
    if not single or max(q[2] for q in L) >= min(q[0] for q in R):
        return False
    few, many = (L, R) if len(L) <= len(R) else (R, L)
    level = sum(any(abs((p[1] + p[3]) - (q[1] + q[3])) <= 0.5 * h for q in many) for p in few)
    if level < 0.9 * len(few) or len(many) - len(few) > 0.34 * len(many) or statistics.median(rx - q[2] for q in L) < 0.25 * (rx - lx):
        return False
    down = [[lines[i]["text"] for i in sorted(t["_lines"], key=lambda i: _rb(lines[i])[1])] for t in (left, right)]
    if all(any(map(_ITEM_NUMBER_RE.match, side)) for side in down) and any(_counts_up(side) for side in down):
        return False
    names = [[_NAME_RE.sub("", t, count=1).strip() if _NAME_RE.match(t) else None for t in side] for side in down]
    if any(side[0] is None or sum(n is None for n in side) > 0.3 * len(side) for side in names):
        return False
    return not all(side == sorted(side) for side in ([n for n in s if n] for s in names))


_THAI_VERSE_CHAR_RE = re.compile(r"[\u0e00-\u0e7f]")


def _is_verse_pair(left: dict, right: dict, lines: list[dict]) -> bool:
    """Two side-by-side blocks of Thai verse hemistichs (กลอน / กาพย์ / บทเพลง) split down the central caesura."""
    if len(left["_lines"]) < 6 or len(right["_lines"]) < 6:
        return False
    if abs(len(left["_lines"]) - len(right["_lines"])) > 1:
        return False
    L_idx = sorted(left["_lines"], key=lambda i: _rb(lines[i])[1])
    R_idx = sorted(right["_lines"], key=lambda i: _rb(lines[i])[1])
    L = [_rb(lines[i]) for i in L_idx]
    R = [_rb(lines[i]) for i in R_idx]
    h = statistics.median(q[3] - q[1] for q in L + R)
    if h <= 0:
        return False
    single = all(
        min(p[3], q[3]) - max(p[1], q[1]) < 0.45 * min(p[3] - p[1], q[3] - q[1])
        for S in (L, R) for m, p in enumerate(S) for q in S[m + 1:]
    )
    if not single:
        return False
    if statistics.median(q[0] for q in R) <= statistics.median(q[0] for q in L) + 2.0 * h:
        return False
    paired_gaps: list[float] = []
    for p in L:
        matches = [q for q in R if abs((p[1] + p[3]) - (q[1] + q[3])) <= 0.55 * h]
        if matches:
            q = min(matches, key=lambda q: abs((p[1] + p[3]) - (q[1] + q[3])))
            if p[2] > q[0] + 0.25 * h:
                return False
            paired_gaps.append(q[0] - p[2])
    if len(paired_gaps) < 0.85 * min(len(L), len(R)):
        return False
    med_gap = statistics.median(paired_gaps)
    if not (0.2 * h <= med_gap <= 5.0 * h):
        return False
    lt = [(lines[i].get("text") or "").strip() for i in L_idx]
    rt = [(lines[i].get("text") or "").strip() for i in R_idx]
    for side in (lt, rt):
        lens = [len(s) for s in side if s]
        if not lens or not (9 <= statistics.median(lens) <= 25) or max(lens) > 32:
            return False
        joined = "".join("".join(s.split()) for s in side)
        if not joined:
            return False
        if len(_THAI_VERSE_CHAR_RE.findall(joined)) < 0.85 * len(joined):
            return False
        if len(_DIGIT_RE.findall(joined)) > 0.04 * len(joined):
            return False
        if sum(bool(_ITEM_NUMBER_RE.match(s)) for s in side) >= 0.2 * len(side):
            return False
        if sum(":" in s for s in side) >= 0.15 * len(side):
            return False
        if sum(s.count(" ") >= 2 for s in side) >= 0.25 * len(side):
            return False
    return True


def _stands_apart(b: dict, left: dict, right: dict, lines: list[dict]) -> bool:
    """Is block `b` a further column beside these two, or a heading of the right one alone (ผู้ไม่มาประชุม)?"""
    q, p, r = b["bbox"], left["bbox"], right["bbox"]
    h = statistics.median(_rb(lines[i])[3] - _rb(lines[i])[1] for i in right["_lines"])
    top, foot = min(p[1], r[1]), max(p[3], r[3])
    if min(q[3], foot) - max(q[1], top) >= 0.5 * (foot - top) and (q[0] >= r[2] or q[2] <= p[0]):
        return True
    return -2 * h <= q[3] - r[1] <= 0.5 * h and q[0] >= r[0] - h


def join_row_lists(seq: list[dict], lines: list[dict]) -> int:
    """Two blocks side by side that are one list of people set in two columns are read row by row (see `_beside_in_list`).

    Columns of running text, of an index or of a price list are read one after the other, and so are two lists that each
    have a heading of their own, and lists of three columns. Returns how many blocks were joined."""
    joined = 0
    for a, b in zip(seq, seq[1:]):
        if not all(c["label"] in _LIST_LABELS and c.get("_lines") for c in (a, b)):
            continue
        left, right = sorted((a, b), key=lambda t: t["bbox"][0])
        if not (_beside_in_list(left, right, lines) or _is_verse_pair(left, right, lines)) or any(_stands_apart(c, left, right, lines) for c in seq if c is not a and c is not b and c.get("_lines")):
            continue
        boxes = [a["bbox"], b["bbox"]]
        a["_lines"] = _sort_lines_rows_only(a["_lines"] + b["_lines"], lines)
        a["bbox"] = [min(q[0] for q in boxes), min(q[1] for q in boxes), max(q[2] for q in boxes), max(q[3] for q in boxes)]
        b["_lines"] = []
        joined += 1
    return joined


_EMPTY_BRACKETS_RE, _BRACKETS_RE = re.compile(r"\(\s*\)"), re.compile(r"\([^()]*\)")


def layout_misses_lines(lines: list[dict], idxs: list[int], regions: list[dict]) -> bool:
    """True when the layout model's regions hold at most half of the page's text lines.

    On a receipt or slip photographed in the hand the layout model often boxes the header and the last line and
    nothing in between. Lines outside every region are then snapped one by one to whichever region is nearest,
    which sends the cells of one printed row (quantity, item, price) to different blocks."""
    if len(idxs) < LINE_FALLBACK_MIN_LINES:
        return False
    covered = sum(1 for i in idxs if any(_inside(_center(lines[i]["bbox"]), r["bbox"]) for r in regions))
    return covered <= LINE_FALLBACK_MAX_COVERED * len(idxs)


def read_as_page_lines(lines: list[dict], idxs: list[int], blocks: list[dict], regions: list[dict]):
    """Replace the layout model's text regions by one text block holding every line that is not inside a picture.

    Pictures keep their own lines (so `figure_text` still applies to them). Returns (blocks, regions, idxs still to
    assign): the new block already carries its lines, and only the lines inside pictures are left to assign."""
    figures = [r for r in regions if r["label"] in FIGURE_LABELS]
    in_figure = {i for i in idxs if any(_inside(_center(lines[i]["bbox"]), f["bbox"]) for f in figures)}
    own = [i for i in idxs if i not in in_figure]
    if not own:
        return blocks, regions, idxs
    dropped = [r for r in regions if r["label"] not in FIGURE_LABELS]
    orders = [r["order"] for r in dropped if r.get("order") is not None]
    boxes = [lines[i]["bbox"] for i in own]
    page = dict(label="text", score=0.95, order=min(orders) if orders else 0.0, _lines=own,
                bbox=[min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)])
    kept = [b for b in blocks if not any(b is d for d in dropped)]
    return kept + [page], figures + [page], sorted(in_figure)


def _continues_row(a: list[float], b: list[float]) -> bool:
    """Line box `b` carries on the visual row of line box `a`: it starts to the right of `a` without lying over it,
    and the two overlap vertically by at least 45% of the shorter one (the row test of `sort_block_lines`)."""
    ha, hb = a[3] - a[1], b[3] - b[1]
    if ha <= 0 or hb <= 0 or b[0] < a[0]:
        return False
    if min(a[2], b[2]) - max(a[0], b[0]) > 0.3 * min(a[2] - a[0], b[2] - b[0]):
        return False
    return min(a[3], b[3]) - max(a[1], b[1]) >= 0.45 * min(ha, hb)


def block_text(idxs: list[int], lines: list[dict], join_rows: bool = True) -> str:
    """A block's text from its lines in reading order: one output line per visual row.

    The detector splits a printed row wherever it has a wide gap: a receipt's quantity, item and price, a form's
    label and value. With `join_rows`, consecutive lines that sit side by side on one row are joined by a space,
    so the row comes out as it is printed ("1 กล้วยหอมทอง 9.00N") instead of as three lines."""
    out: list[str] = []
    prev: int | None = None
    for i in idxs:
        t = lines[i]["text"]
        if not t or not t.strip():
            continue
        if join_rows and prev is not None and _continues_row(_rb(lines[prev]), _rb(lines[i])):
            out[-1] += " " + t
        else:
            out.append(t)
        prev = i
    return "\n".join(out)


def promote_text_rich_figures(blocks, lines, page_area, mode: str = "keep", min_conf: float = 0.90):
    """Slides and screenshots are often labelled `image`: keep their text by relabelling text-rich ones.

    `mode` is `Config.figure_text`. A photograph is labelled `image` too, and what the recognizer makes of the
    packaging or signage in it is not the document's text: under "drop", or under "confident" when the lines
    inside do not read like print, the picture is muted (`_mute_text`) and stays a bare <figure>.
    """
    for b in blocks:
        if b["label"] not in FIGURE_LABELS:
            continue
        idx = b.get("_lines", [])
        if mode != "keep" and idx:
            if mode == "drop" or statistics.median(lines[i]["char_confidence"] for i in idx) < min_conf:
                b["_mute_text"] = True
                continue
        if b["label"] == "chart":
            continue
        text = "\n".join(lines[i]["text"] for i in idx).strip()
        if len(idx) >= 3 or len(text) >= 50 or (_area(b["bbox"]) >= 0.18 * page_area and idx and len(text) >= 15):
            b["label"] = "text"


def row_major(blocks, min_overlap=0.3):
    """Snowball-proof row-major reading order: group genuinely side-by-side blocks into rows, then read
    each row left to right. Horizontally overlapping (vertically stacked) blocks never share a row, and
    tall decorative sidebars/images (>3.5x height ratio) never swallow body text into one giant row."""
    return _row_major_generic(blocks, get_bbox=lambda b: b["bbox"], min_overlap=min_overlap)


ORDER_GUARD_MIN_RATIO = 0.5   # share of stacked block pairs read bottom block first that marks an order as failed
ORDER_GUARD_MIN_PAIRS = 2     # ... and the least number of such pairs (one alone can be a sidebar or a caption)


def layout_order_inverted(blocks: list[dict]) -> bool:
    """True when the layout model's reading order runs against the page: of the block pairs that sit one above
    the other in the same column, at least half are read lower block first.

    Whatever the layout (one column, several, a title across the top), two blocks stacked in one column are read
    top down. A predicted order that breaks this for a pair may be placing a sidebar or a caption; one that breaks
    it for most pairs has failed, and D2RO does fail this way on some pages (a letter read from the signature up
    to the letterhead). Blocks that carry no text have no say.

    One block alone can make up that share: a heading across the top that is read after everything under it is
    inverted against each block below. That still counts, on purpose: on the benchmark page where it happens
    (a title over two columns, read last) the rows order is the right one.
    """
    seq = [b for b in sorted(blocks, key=lambda b: b["order"] if b.get("order") is not None else 1e9)
           if b.get("_lines") or b.get("html")]
    pairs = inverted = 0
    for i, first in enumerate(seq):
        a = first["bbox"]
        for later in seq[i + 1:]:
            b = later["bbox"]
            if min(a[2], b[2]) - max(a[0], b[0]) < 0.5 * min(a[2] - a[0], b[2] - b[0]):
                continue  # side by side, not stacked: either order can be right
            if a[3] <= b[1] + 2:
                pairs += 1
            elif b[3] <= a[1] + 2:
                pairs += 1
                inverted += 1
    return inverted >= ORDER_GUARD_MIN_PAIRS and inverted >= ORDER_GUARD_MIN_RATIO * pairs


def _projection_split(blocks: list[dict], axis: int, min_gap: float) -> list[list[dict]] | None:
    """Split `blocks` along axis (0 = X columns, 1 = Y bands) at every clean whitespace gap >= min_gap."""
    if len(blocks) <= 1:
        return None
    ordered = sorted(blocks, key=lambda b: (b["bbox"][axis], b["bbox"][axis + 2]))
    groups: list[list[dict]] = [[ordered[0]]]
    cur_end = ordered[0]["bbox"][axis + 2]
    for b in ordered[1:]:
        start, end = b["bbox"][axis], b["bbox"][axis + 2]
        if start - cur_end >= min_gap:
            groups.append([b])
            cur_end = end
        else:
            groups[-1].append(b)
            cur_end = max(cur_end, end)
    return groups if len(groups) > 1 else None


def xy_cut_order(blocks: list[dict], min_y_gap: float = 4.0, min_x_gap: float = 10.0,
                 row_overlap: float = 0.3) -> list[dict]:
    """Column-aware recursive XY-Cut reading order for multi-column Thai documents.

    Preserves full-width horizontal dividers (titles, full-width tables, footers) while splitting
    multi-column regions vertically left-to-right so each column is read top-to-bottom even when
    paragraphs in adjacent columns happen to align horizontally. Falls back to `row_major()` for
    tightly overlapping clusters that cannot be cleanly cut on either axis.
    """
    if len(blocks) <= 1:
        return list(blocks)

    def _split_around_span(subset: list[dict]) -> list[list[dict]] | None:
        """Partition a region horizontally around full-width spanning blocks without slicing multi-column bodies."""
        sx0 = min(b["bbox"][0] for b in subset)
        sx1 = max(b["bbox"][2] for b in subset)
        sw = max(1.0, sx1 - sx0)
        # Blocks covering >= 60% of the region width act as full-width horizontal dividers
        wide = [b for b in subset if (b["bbox"][2] - b["bbox"][0]) >= 0.60 * sw]
        if not wide or len(wide) == len(subset):
            return None
        # Build Y bands strictly above/on/below wide blocks (only when clean Y separation exists)
        y_bands = _projection_split(subset, 1, min_y_gap)
        if not y_bands:
            return None
        wide_ids = {id(b) for b in wide}
        merged: list[list[dict]] = []
        buf: list[dict] = []
        for band in y_bands:
            if any(id(b) in wide_ids for b in band):
                if buf:
                    merged.append(buf)
                    buf = []
                merged.append(band)
            else:
                buf.extend(band)
        if buf:
            merged.append(buf)
        return merged if len(merged) > 1 else None

    def _rec(subset: list[dict]) -> list[dict]:
        if len(subset) <= 1:
            return list(subset)
        # 1. If a clean vertical column gutter spans the whole subset, split columns left-to-right first
        x_cols = _projection_split(subset, 0, min_x_gap)
        if x_cols is not None:
            out = []
            for col in x_cols:
                out.extend(_rec(col))
            return out
        # 2. Otherwise separate full-width headers/tables/footers from multi-column bodies
        span_parts = _split_around_span(subset)
        if span_parts is not None:
            out = []
            for part in span_parts:
                out.extend(_rec(part))
            return out
        # 3. Otherwise standard horizontal cut top-to-bottom
        y_parts = _projection_split(subset, 1, min_y_gap)
        if y_parts is not None:
            out = []
            for part in y_parts:
                out.extend(_rec(part))
            return out
        return row_major(subset, min_overlap=row_overlap)

    return _rec(blocks)


def block_markdown(b, text, n_lines, keep_short_captions=False):
    label = b["label"]
    if label in TABLE_LABELS and b.get("html"):
        return table_rows(b["html"])
    if label in FIGURE_LABELS:
        marker = "<figure>\n</figure>"
        if text and (keep_short_captions or n_lines >= 2 or len(text) >= 40 or b["score"] < 0.85):
            return marker + "\n\n" + text_block(text)
        return marker
    return heading_block(text) if label in HEADING_LABELS else text_block(text)


# -------------------------------------------------------------------- line images
LINE_IMAGE_MAX_H = 256        # px. A taller input is a page or a photo, not a crop of one line
LINE_IMAGE_MIN_ASPECT = 1.5   # width / height. Squarer inputs are icons, stamps or single glyphs
LINE_IMAGE_MIN_COVER = 0.6    # the one detected line must span this share of the width to be "the" line
LOWER_CUT_ROOM = 0.3         # share of a neighbour's height left in the lower second cut of a line
LINE_IMAGE_MIN_CONF = 0.80    # char_confidence the whole-picture reading needs when there is nothing to beat


def is_line_image(w: int, h: int, lines: list[dict], empty_drops: list[dict] | None = None) -> bool:
    """True when the input picture is itself one line of text: a small landscape strip in which the detector
    found nothing, or a single line that spans it. Two or more detected lines, or one short line inside a wider
    picture, mean the picture has structure of its own and is left to the normal pipeline."""
    if h <= 0 or h > LINE_IMAGE_MAX_H or w < LINE_IMAGE_MIN_ASPECT * h:
        return False
    found = list(lines) + list(empty_drops or [])
    if len(found) > 1:
        return False
    if found:
        b = found[0]["bbox"]
        if (b[2] - b[0]) < LINE_IMAGE_MIN_COVER * w:
            return False
    return True


# -------------------------------------------------------------------- small-crop padding & detection filter
def pad_small_crops(crops: list[np.ndarray], bboxes: list[list[float]]) -> list[np.ndarray]:
    """Pad tiny isolated single-symbol crops (e.g. centered table dashes '-'/'–', footnote '*') up to the page's
    median line height using local border-background color so H=48/H=64 recognition does not stretch a 2px dash
    5-9x vertically into a full-height black brick. Wide small lines (e.g. chart axis labels) are untouched."""
    if len(crops) < 3 or len(crops) != len(bboxes):
        return crops
    med_h = statistics.median(max(1.0, b[3] - b[1]) for b in bboxes)
    if med_h < 12.0:
        return crops
    target_h = int(round(med_h))
    pad_x = max(2, int(round(0.20 * med_h)))
    out: list[np.ndarray] = []
    for crop, b in zip(crops, bboxes):
        bh = b[3] - b[1]
        bw = b[2] - b[0]
        if crop.size > 0 and bh < 0.65 * med_h and bw < 0.85 * med_h and crop.shape[0] < target_h:
            # Estimate local paper background from the 80th percentile of outer border pixels
            if crop.ndim == 3:
                edges = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]], axis=0)
                bg = [int(round(float(v))) for v in np.percentile(edges, 80, axis=0)]
            else:
                edges = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]], axis=0)
                bg = int(round(float(np.percentile(edges, 80))))
            pad_y = target_h - crop.shape[0]
            pt = pad_y // 2
            pb = pad_y - pt
            out.append(cv2.copyMakeBorder(crop, pt, pb, pad_x, pad_x, cv2.BORDER_CONSTANT, value=bg))
        else:
            out.append(crop)
    return out


_DASH_CHARS = frozenset("-–—")
_UNREAD_MARK_CONF = 0.5   # a lone glyph the recognizer itself rates below even odds is not a reading


def recover_table_dashes(img, lines, empty_drops, tables, keep_crops: bool = False):
    """Read the lone dashes the detector boxed inside a table but the recognizer could not.

    '-' is how Thai financial tables print "nothing here", and it is the one cell the recognizer fails on: a
    dash alone in a box comes back blank, or as a stray '1' / '■' at p < 0.4. A box that is tiny against the
    page's line height, sits inside a table, was read as nothing or as one glyph below even odds, and whose ink
    is a single solid horizontal bar becomes '-'. Every other box is returned exactly as it came in.
    Returns (lines, empty_drops) with the recovered dashes moved into `lines`.
    """
    if not tables or (not empty_drops and not lines):
        return lines, empty_drops
    heights = [max(1.0, l["bbox"][3] - l["bbox"][1]) for l in lines]
    if len(heights) < 3:
        return lines, empty_drops
    med_h = statistics.median(heights)
    H, W = img.shape[:2]

    def tiny_in_table(b):
        return (b[3] - b[1]) < 0.65 * med_h and (b[2] - b[0]) < 0.85 * med_h and any(_inside(_center(b), t["bbox"]) for t in tables)

    # The detector sometimes boxes a dash edge to edge; look a little wider so the whole mark and the white
    # around it are in view. Any neighbouring ink that comes into view makes the shape test refuse.
    pad = max(2, int(round(0.12 * med_h)))

    def dash_line(item):
        x0, y0 = max(0, int(item["bbox"][0]) - pad), max(0, int(item["bbox"][1]) - pad)
        x1, y1 = min(W, int(round(item["bbox"][2])) + pad), min(H, int(round(item["bbox"][3])) + pad)
        if x1 <= x0 or y1 <= y0 or not is_dash_ink(img[y0:y1, x0:x1], med_h):
            return None
        entry = dict(
            text="-", confidence=0.75, char_confidence=0.75, poly=item["poly"], bbox=item["bbox"], _flipped=False,
            _raw_audit={
                "risk_score": 0.15, "needs_review": False, "has_numeric": False,
                "min_char_conf": 0.75, "min_margin": 0.75, "min_num_conf": 1.0,
                "min_num_margin": 1.0, "min_dotcomma_margin": 1.0,
                "max_blank_num_alt": 0.0, "max_blank_dotcomma_alt": 0.0,
                "reasons": ["dash_shape_recovered"], "suggested_fix": None, "raw_spans": [],
            },
        )
        if keep_crops:
            entry["_crop"] = item.get("_crop", np.ascontiguousarray(img[y0:y1, x0:x1]))
        return entry

    out_lines, out_drops = [], []
    for l in lines:
        text = (l.get("text") or "").strip()
        unread = len(text) == 1 and text not in _DASH_CHARS and l.get("char_confidence", 1.0) < _UNREAD_MARK_CONF
        if not (unread and tiny_in_table(l["bbox"])):
            out_lines.append(l)
            continue
        out_lines.append(dash_line(l) or l)
    for ed in empty_drops:
        dash = dash_line(ed) if tiny_in_table(ed["bbox"]) else None
        if dash is not None:
            out_lines.append(dash)
        else:
            out_drops.append(ed)
    return out_lines, out_drops


def add_lone_dashes(img, lines, tables, keep_crops: bool = False):
    """Lines plus one '-' line for every lone dash printed in a table that no text line covers (see find_lone_dashes)."""
    if not tables or len(lines) < 3:
        return lines
    line_h = statistics.median(max(1.0, l["bbox"][3] - l["bbox"][1]) for l in lines)
    H, W = img.shape[:2]
    pad, out = max(2, int(round(0.12 * line_h))), list(lines)
    for t in tables:
        x0, y0, x1, y1 = max(0, int(t["bbox"][0])), max(0, int(t["bbox"][1])), min(W, int(t["bbox"][2])), min(H, int(t["bbox"][3]))
        if x1 <= x0 or y1 <= y0:
            continue
        inside = [dict(text=l["text"], bbox=[l["bbox"][0] - x0, l["bbox"][1] - y0, l["bbox"][2] - x0, l["bbox"][3] - y0])
                  for l in out if _inside(_center(l["bbox"]), t["bbox"])]
        for b in find_lone_dashes(img[y0:y1, x0:x1], inside, line_h):
            q = [max(0.0, b[0] + x0 - pad), max(0.0, b[1] + y0 - pad), min(float(W), b[2] + x0 + pad), min(float(H), b[3] + y0 + pad)]
            entry = dict(text="-", confidence=0.75, char_confidence=0.75, bbox=q, _flipped=False,
                         poly=[[q[0], q[1]], [q[2], q[1]], [q[2], q[3]], [q[0], q[3]]],
                         _raw_audit={
                             "risk_score": 0.15, "needs_review": False, "has_numeric": False,
                             "min_char_conf": 0.75, "min_margin": 0.75, "min_num_conf": 1.0,
                             "min_num_margin": 1.0, "min_dotcomma_margin": 1.0,
                             "max_blank_num_alt": 0.0, "max_blank_dotcomma_alt": 0.0,
                             "reasons": ["dash_shape_recovered"], "suggested_fix": None, "raw_spans": [],
                         })
            if keep_crops:
                entry["_crop"] = np.ascontiguousarray(img[int(q[1]):int(np.ceil(q[3])), int(q[0]):int(np.ceil(q[2]))])
            out.append(entry)
    return out


_SCRAP_RE = re.compile(r"[A-Za-z0-9 ()'.,%]{1,4}")
_SCRAP_MAX_CONF = 0.75      # a mark or a speck read as a letter is never read with more certainty than this


def mend_thai_page_scraps(lines: list[dict], log: list[dict] | None = None) -> list[dict]:
    """On a page printed in Thai letters and Thai digits, settle the boxes that were read as a few Latin characters.

    Letterpress sets “ ” apart from the word, so they get a box of their own and are read as 66 and 99; and a tone mark
    that sticks out of its line is read as "8" or "44". Where the box stands tells them from print: a quotation mark
    hangs in the upper half of a row, right next to a Thai word, and a stray mark lies in the upper or lower part of a Thai line.
    A page where more than 2% of the characters are Arabic digits or Latin letters is left alone. What was changed or
    left out goes to `log`, for the audit."""
    texts = [(l.get("text") or "").strip() for l in lines]
    scraps = {i for i, t in enumerate(texts) if t and re.search(r"[A-Za-z0-9]", t) and _SCRAP_RE.fullmatch(t)}
    if not scraps:
        return lines
    rest = "".join(t for i, t in enumerate(texts) if i not in scraps)
    if len(re.findall(r"[ก-ฮ]", rest)) < 100 or len(re.findall(r"[A-Za-z0-9]", rest)) > 0.02 * len(rest):
        return lines
    hosts = [_rb(l) for i, l in enumerate(lines) if i not in scraps and len(re.findall(r"[ก-ฮ]", texts[i])) >= 2]
    drop: set[int] = set()

    def note(i: int, to: str) -> None:
        if log is not None:
            log.append({"from": texts[i], "to": to, "bbox": lines[i]["bbox"], "conf": float(lines[i].get("char_confidence", 0.0))})

    for i in scraps:
        x0, y0, x1, y1 = _rb(lines[i])
        h = max(1.0, y1 - y0)
        if texts[i] in ("66", "99"):
            # the row it hangs in: a Thai line beside it, its centre lower than the centre of the box
            gaps = {"left": [], "right": []}
            for a, b, c, d in hosts:
                hh = d - b
                if h < hh and y1 <= b + 0.62 * hh and min(y1, d) - max(y0, b) >= 0.4 * h and 0.1 * hh <= (b + d) / 2 - (y0 + y1) / 2 <= 0.6 * hh:
                    gaps["left"].append(max(0.0, x0 - c) if c < x1 else math.inf)
                    gaps["right"].append(max(0.0, a - x1) if a > x0 else math.inf)
            left, right = min(gaps["left"], default=math.inf), min(gaps["right"], default=math.inf)
            if min(left, right) <= 2.0 * h:
                lines[i]["text"] = "“" if right < left else "”"
                note(i, lines[i]["text"])
                continue
        if lines[i].get("char_confidence", 1.0) >= _SCRAP_MAX_CONF:
            continue
        for a, b, c, d in hosts:
            # a number written into the blank of a printed line sits in the middle of it, a mark above or below the letters
            aside = y1 <= b + 0.6 * (d - b) or y0 >= b + 0.6 * (d - b)
            if (aside and h < 0.95 * (d - b) and min(x1, c) - max(x0, a) >= 0.8 * (x1 - x0)
                    and min(y1, d) - max(y0, b) >= 0.2 * h):
                drop.add(i)
                note(i, "")
                break
    return [l for i, l in enumerate(lines) if i not in drop]


def filter_bad_lines(lines, overlap_min=0.5, band=0.45, page_wh: tuple[int, int] | None = None):
    """Drop lines that are both tiny (vs the page median) and nested in the top/bottom band of a bigger line
    (the detector boxing a Thai vowel or tone mark separately), plus isolated low-confidence page-edge speckles."""
    if not lines:
        return lines
    boxes = [l["bbox"] for l in lines]
    med_h = statistics.median(max(1.0, b[3] - b[1]) for b in boxes)
    med_a = statistics.median(_area(b) for b in boxes)
    min_h, min_a = max(10, med_h * 0.32), max(36.0, med_a * 0.08)
    small = [(b[3] - b[1]) < min_h or _area(b) < min_a for b in boxes]
    drop = set()
    if page_wh is not None:
        pw, ph = page_wh
        mx, my = 0.015 * pw, 0.015 * ph
        for i, b in enumerate(boxes):
            bh = b[3] - b[1]
            bw = b[2] - b[0]
            if bh < 0.55 * med_h and bw < 1.20 * med_h:
                cx, cy = _center(b)
                if cx < mx or cx > pw - mx or cy < my or cy > ph - my:
                    txt = (lines[i].get("text") or "").strip()
                    if lines[i].get("char_confidence", 1.0) < 0.50 and len(txt) <= 3:
                        drop.add(i)
    for i, inner in enumerate(boxes):
        if i in drop or not small[i]:
            continue
        ia, text = _area(inner), (lines[i]["text"] or "").strip()
        for j, outer in enumerate(boxes):
            if i == j or j in drop or ia >= _area(outer):
                continue
            ov = _overlap(inner, outer)
            if ia <= 0 or ov <= 0:
                continue
            nested = False
            if ov / ia >= overlap_min:
                bh = max(1.0, outer[3] - outer[1]) * band
                top = _overlap(inner, [outer[0], outer[1], outer[2], outer[1] + bh])
                bot = _overlap(inner, [outer[0], outer[3] - bh, outer[2], outer[3]])
                nested = top / ov >= 0.5 or bot / ov >= 0.5
            if not nested:
                yo = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1])) / max(1.0, min(inner[3] - inner[1], outer[3] - outer[1]))
                nested = yo >= 0.55 and ov / ia >= max(0.35, overlap_min - 0.15) and ia <= _area(outer) * 0.45 and len(text) <= 3
            if nested:
                drop.add(i)
                break
    return [l for i, l in enumerate(lines) if i not in drop]
