"""AksonOCR-Lite: Thai document OCR with a grapheme-cluster CTC recognizer (layout, text, tables) on ONNX Runtime."""
from .pipeline import Config, Converter, config_from_kwargs
from .schema import AuditSpan, Block, Line, LineAudit, Page
from .vlm import VLMConfig, VLMConverter

__version__ = "1.0.0"
__all__ = ["load", "Converter", "Config", "Page", "Block", "Line", "LineAudit", "AuditSpan", "__version__"]


def load(**kw) -> Converter:
    """Build a converter. Keyword arguments are Config fields, e.g. load(device="cpu", dewarp=True, audit=True).

    A CLI flag keeps its Config name here: `--cell-recovery` is `table_cell_recovery=True` (`cell_recovery=True`
    is accepted too). An unknown name raises TypeError naming the closest field."""
    from .models import touch_manifest

    cfg = config_from_kwargs(**kw)  # reject a mistyped option before any weights are fetched
    touch_manifest()
    return Converter(cfg)
