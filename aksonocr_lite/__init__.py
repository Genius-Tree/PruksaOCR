"""AksonOCR-Lite: Thai document OCR with a grapheme-cluster CTC recognizer (layout, text, tables) on ONNX Runtime."""
from .highlight import (
    FlagEntry,
    FlagIndex,
    build_flag_index,
    render_blocks_html,
    render_receipt_rows_html,
    render_vlm_receipt_html,
)
from .pipeline import Config, Converter, config_from_kwargs
from .router import (
    DocumentClassification,
    EscalationDecision,
    HybridPolicy,
    PreRouteResult,
    classify_document_post,
    route_document_pre,
    should_escalate_to_vlm,
)
from .schema import AuditSpan, Block, Line, LineAudit, Page
from .vlm import VLMConfig, VLMConverter

__version__ = "1.0.0rc1"
__all__ = [
    "load",
    "Converter",
    "Config",
    "Page",
    "Block",
    "Line",
    "LineAudit",
    "AuditSpan",
    "FlagEntry",
    "FlagIndex",
    "build_flag_index",
    "render_blocks_html",
    "render_receipt_rows_html",
    "render_vlm_receipt_html",
    "PreRouteResult",
    "DocumentClassification",
    "HybridPolicy",
    "EscalationDecision",
    "route_document_pre",
    "classify_document_post",
    "should_escalate_to_vlm",
    "__version__",
]


def load(**kw) -> Converter:
    """Build a converter. Keyword arguments are Config fields, e.g. load(device="cpu", dewarp=True, audit=True).

    Page regions are included by default. Set thai_regions=False for compact output.
    mode="table" separates grids in charts and mode="historical" reports quotation pairs.
    The default mode is "standard". These modes leave recognized text and its order intact.

    A CLI flag keeps its Config name here: `--cell-recovery` is `table_cell_recovery=True` (`cell_recovery=True`
    is accepted too). An unknown name raises TypeError naming the closest field."""
    from .models import touch_manifest

    cfg = config_from_kwargs(**kw)  # reject a mistyped option before any weights are fetched
    touch_manifest()
    return Converter(cfg)
