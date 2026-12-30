"""Output types (including optional verifiable OCR audit telemetry)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class AuditSpan:
    """Localized verification finding (in page pixel coordinates) for human-in-the-loop review."""
    kind: str                                  # low_num_margin | blank_dotcomma_drop | format_anomaly | dual_disagree | ink_loss | table_math_mismatch | ...
    severity: str                              # high | medium | low
    bbox: list[float]                          # [x0, y0, x1, y1] in page pixel space
    text: str = ""
    message: str = ""
    candidates: list[list] = field(default_factory=list)  # [[candidate_text, score], ...]
    suggested_fix: str | None = None           # advisory 1-click fix (never silently overwrites text)
    line_id: int | None = None
    block_id: int | None = None


@dataclass
class LineAudit:
    """Per-line error-detection telemetry (populated when Config.audit=True)."""
    risk_score: float
    needs_review: bool
    has_numeric: bool
    min_char_conf: float
    min_margin: float
    min_num_conf: float
    min_num_margin: float
    min_dotcomma_margin: float
    max_blank_num_alt: float
    max_blank_dotcomma_alt: float
    reasons: list[str] = field(default_factory=list)
    verifier_text: str | None = None
    verifier_agrees_num: bool | None = None
    suggested_fix: str | None = None
    spans: list[AuditSpan] = field(default_factory=list)


@dataclass
class Line:
    text: str
    confidence: float            # product of per-character probabilities: falls with line length
    bbox: list[float]            # x0, y0, x1, y1
    poly: list[list[float]]      # 4 points, clockwise from top-left
    char_confidence: float = 0.0
    """Geometric mean of the per-character probabilities -- threshold on this, not `confidence`.

    `confidence` is their product, so it drops with length even when quality does not: measured on
    scanned Thai reports the median is 0.97 at 3-5 characters but 0.54 at 21-40, while this stays
    ~0.99 in every length bucket. It also underflows to exactly 0.0 when one character is
    near-zero, which is why this is computed in log space at decode time rather than derived here.
    """
    audit: LineAudit | None = None


@dataclass
class Block:
    id: int
    label: str                   # PP-DocLayoutV3 label (text, paragraph_title, table, image, ...)
    bbox: list[float]
    score: float
    order: float
    text: str = ""               # OCR text of the block (newline between lines)
    html: str | None = None      # tables: <table> HTML
    line_ids: list[int] = field(default_factory=list)


@dataclass
class Page:
    index: int
    width: int
    height: int
    rotation: int                # counter-clockwise rotation applied before OCR (0/90/180/270)
    dewarped: bool               # `rectified` or `flattened`
    markdown: str
    lines: list[Line]
    blocks: list[Block]
    timings: dict
    audit_issues: list[AuditSpan] = field(default_factory=list)
    audit_summary: dict = field(default_factory=dict)
    deskew: float = 0.0          # further counter-clockwise degrees applied after `rotation` to level a slanted photo
    flattened: bool = False      # a photographed page flattened after those turns (Config.dewarp). The coordinates refer to
                                 # the flat picture, which `Converter.picture(image, page)` returns
    rectified: bool = False      # a card cut out of its photo and squared up by `mobile_preprocess`
    regions: list[dict] | None = None  # read-only geometry and indices into lines, omitted when disabled

    @property
    def text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks if b.text and b.label not in ("image", "chart", "seal"))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["text"] = self.text
        if self.regions is None:
            d.pop("regions", None)
        # Keep backward-compatible compact JSON when audit mode is off
        if not self.audit_summary and not self.audit_issues:
            d.pop("audit_issues", None)
            d.pop("audit_summary", None)
        for line in d["lines"]:
            if line.get("audit") is None:
                line.pop("audit", None)
        return d
