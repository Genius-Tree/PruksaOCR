# Phase 2 Report: Table Structure Upgrades, Cell-Level Ink Recovery & Safe Advisory Fixes

> Completed: `2026-12-08` · License: **100% Commercial-Open (Apache-2.0)**
> Test Suite: **`42/42 passed`** (`tests/test_units.py`, `tests/test_e2e.py`, `tests/test_eval_metrics.py`, `tests/test_phase1_audit.py`, `tests/test_phase2_table.py`)
> Prior Reports: [phase0-baseline-and-failure-analysis.md](phase0-baseline-and-failure-analysis.md) · [phase1-verifiable-ocr-report.md](phase1-verifiable-ocr-report.md)

---

## 1. What Was Shipped in Phase 2

Phase 2 addresses the two biggest end-to-end failure modes discovered on real Thai financial/government tables after Phase 1: (1) **table geometry drift, phantom empty columns, and missed short cells (`-`, `0`, small numbers)**, and (2) **actionable 1-click fix suggestions** for obvious `,`↔`.` / dropped-dot numeric syntax errors — while strictly preserving the **Zero-Halu Contract** (never silently mutating `line.text`).

1. **Multi-Backend Commercial-Open Table Structure ([aksonocr_lite/table.py](../aksonocr_lite/table.py), [aksonocr_lite/models.py](../aksonocr_lite/models.py)):**
   - **OpenCV Pixel-Exact Wired-Line Grid (`extract_wired_grid`, `table_model="wired"`):** Extracts horizontal/vertical gridlines morphologically in **< 5 ms** with **0 MB extra model weights**, automatically reconstructs `rowspan`/`colspan` whenever an internal border wall is absent, and falls back seamlessly to TATR v1.1 on wireless/borderless tables.
   - **Official PaddlePaddle Apache-2.0 ONNX Backends (lazy-downloaded on demand):**
     - `PP-LCNet_x1_0_table_cls_onnx` (`table_cls.onnx`, 6.8 MB) — wired vs. wireless table classifier.
     - `SLANet_plus_onnx` (`slanet_plus.onnx`, 7.8 MB) — ultra-lightweight Apache-2.0 neural structure model.
     - `SLANeXt_wired_onnx` / `SLANeXt_wireless_onnx` (368 MB each) — experimental high-capacity structure decoders with `(w, h)` coordinate calibration (`box_scale="wh"`) and column/row grid regularization (`regularize_grid_boxes`).
   - **Containment-First Cell Matching (`match_lines_to_cells`):** Assigns text lines to cells by containment ratio (`intersection / line_area`) + center-in-cell fallback, then sorts multi-line cells in top-to-bottom `(y, x)` order instead of brittle IoU-only matching.
   - **Phantom Spacer Column Pruning (`_prune_empty_columns`):** Automatically prunes 100%-empty spacer columns emitted by table detectors on sparse/wireless layouts while keeping spans consistent.

2. **Cell-Level Ink Recovery (`table_cell_recovery=True`, `--cell-recovery`):**
   - `find_empty_ink_cells()` scans every empty cell interior (cropping 3 px inside borders to ignore ruling lines) for dark ink (`raw_px >= 5` for centered horizontal dashes `-`, `raw_px >= 16` for general glyph ink).
   - Crops and re-recognizes those cells directly through the CTC recognizer (with full audit telemetry).
   - **Zero-Halu Fallback:** If dark ink is confirmed inside an empty cell but recognition still returns empty, emits a localized **`cell_ink_unrecognized`** (`severity="high"`) issue with the exact cell bounding box instead of silently dropping it or guessing a number.
   - Runs **before** audit/verifier/ink-loss/table-math passes so recovered cells feed cleanly into arithmetic column checks and dual-engine verification.

3. **Zero-Halu Advisory `suggested_fix` ([aksonocr_lite/audit.py](../aksonocr_lite/audit.py), [aksonocr_lite/schema.py](../aksonocr_lite/schema.py), [tools/audit_preview.py](../tools/audit_preview.py)):**
   - Added optional `suggested_fix: str | None` field to `AuditSpan` and `LineAudit` (omitted from JSON when `None` for 100% backward compatibility).
   - **CTC Posterior Proposing (`_propose_safe_fix`):** Triggers **only** when a numeric token fails strict syntax validation (e.g., `possible_comma_as_dot`, `multi_dot_amount`, `bad_comma_group`). Evaluates 1- or 2-position `.`↔`,` swaps or blank-frame `.` insertions directly from CTC posteriors and emits a suggestion **only** when the candidate becomes 100% syntactically valid.
   - **Dual-Engine Guarded Proposing (`OpenThai22Verifier`):** Proposes the secondary engine's reading **only** when Akson's reading has an explicit syntax anomaly or numeric trailing dot (`[0-9๐-๙]\.$`, preventing false fixes on Thai abbreviations like `พ.ศ.` / `กก.`) and the secondary reading is strictly valid.
   - **Never mutates `line.text`:** All suggestions are strictly advisory and displayed as clickable review badges in `tools/audit_preview.py`.

---

## 2. Verification & Benchmark Results

### A. Advisory `suggested_fix` Accuracy & Safety (12,500 Exact-GT Financial Lines)

Evaluated on exact ground-truth numeric financial benchmarks (`synth_num`, `s3_num_gate`, `s3_row_gate`) measuring **Suggestion Precision** (exact match to ground truth when proposed), **Broken-OK Count** (`broke_ok` — how often a suggestion was wrongly emitted on an already-correct line), and **Effective `Num-EM`** if a reviewer accepts valid suggestions:

| Suite | Lines | Mode | Proposed | Exact Fix / Proposed (Precision) | `broke_ok` ↓ | Baseline `Num-EM` | **Post-Accept `Num-EM`** | Gain |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`synth_num`** *(budget cells)* | 1,500 | CTC-only | 33 | `27 / 33` (**81.8%**) | **0** | 93.73% | **95.53%** | `+1.80` |
| **`synth_num`** *(budget cells)* | 1,500 | CTC + Dual (`openthai22`) | 36 | `30 / 36` (**83.3%**) | **0** | 93.73% | **95.73%** | **`+2.00`** |
| **`s3_num_gate`** *(seen+unseen)* | 8,000 | CTC-only | 134 | `79 / 134` (**59.0%**) | **0** | 93.19% | **94.17%** | `+0.98` |
| **`s3_num_gate`** *(seen+unseen)* | 8,000 | CTC + Dual (`openthai22`) | 158 | `98 / 158` (**62.0%**) | **0** | 93.19% | **94.41%** | **`+1.22`** |
| **`s3_row_gate`** *(multi-col rows)* | 3,000 | CTC-only | 84 | `51 / 84` (**60.7%**) | **0** | 86.17% | **87.87%** | `+1.70` |
| **`s3_row_gate`** *(multi-col rows)* | 3,000 | CTC + Dual (`openthai22`) | 162 | `107 / 162` (**66.0%**) | 4 *(0.13%)* | 86.17% | **89.60%** | **`+3.43`** |

> [!NOTE]
> CTC-only `suggested_fix` achieved **`broke_ok = 0` across all 12,500 lines (0.000% false-break rate)**, and CTC + Dual achieved **`broke_ok = 0` across all 9,500 cell-level lines (`synth_num` + `s3_num_gate`)**, confirming that the `[0-9๐-๙]\.$` guard and strict syntax gate eliminate spurious edits on valid text.

---

### B. Controlled Synthetic Thai Financial Tables (Wired Merged + Wireless Dash)

| Test Table | Backend | Filled Cells Match | Recovered Cells | Latency (CPU) |
|---|---|---:|---:|---:|
| **Wired Merged + Dash/Zero** *(20 cells)* | Phase 1 `tatr` | `17 / 20` (85.0%) | 0 | 1.03s |
| **Wired Merged + Dash/Zero** *(20 cells)* | **Phase 2 `wired` + `--cell-recovery`** | **`18 / 20` (90.0%)** | +1 | **0.91s** |
| **Wired Merged + Dash/Zero** *(20 cells)* | **Phase 2 `slanet_plus` + `--cell-recovery`** | **`18 / 20` (90.0%)** | +1 | 0.99s |
| **Wireless + Dash** *(15 cells)* | Phase 1 `tatr` | `13 / 15` (86.7%) | 0 | 0.86s |
| **Wireless + Dash** *(15 cells)* | **Phase 2 `slanet_plus` + `--cell-recovery`** | **`15 / 15` (100.0%)** | **+2** | **0.82s** |

---

### C. Held-Out Real Thai Financial Scan Evaluation (6 Pages, Aggregated Metrics Only)

Comparison of **Phase 1** (`tatr`, `--audit --verifier openthai22 --line-flip auto`) vs. **Phase 2** (`--table-model wired --cell-recovery --audit --verifier openthai22 --line-flip auto`) across 6 challenging real-world Thai financial/budget scan pages (dense wired tables, wireless Thai-numeral summary tables, faint dash cells):

| Page Profile | Phase 1 Table / Lines | Phase 2 Table / Lines | Empty Drops (`empty_recognition`) | High-Severity Issues | Advisory `suggested_fix` Spans | Notes |
|---|---|---|---:|---:|---:|---|
| **Dense Budget Table A** *(p.48)* | `29×10` · 230 lines (210 cells) | `29×10` · 230 lines (210 cells) | `0 → 0` | `35 → 35` | 0 | Preserved 100% of cells; caught genuine `-48,929` col-8 sum mismatch (`2.77s`). |
| **Multi-Col Financial B** *(p.44)* | `14×11` · 172 lines (141 cells) | `14×11` · **179 lines (148 cells, +7)** | **`5 → 0`** | **`35 → 30`** | **1** | Recovered 7 missed cells; suggested decimal fix (`XX,XX → XX.XX`) (`2.20s`). |
| **Financial Summary C1** *(p.40)* | `16×9` · 101 lines (96 cells) | `16×9` · **109 lines (105 cells, +8)** | **`3 → 0`** | **`22 → 19`** | **1** | Recovered 8 missed cells; suggested trailing-dot cleanup (`XX.XX. → XX.XX`) (`1.73s`). |
| **Dense Table C2** *(p.60)* | `21×8` · 171 lines (153 cells) | `21×8` · **179 lines (161 cells, +8)** | **`4 → 0`** | **`87 → 83`** | **4** | Recovered 8 missed cells; proposed 4 decimal/dot fixes (`2.24s`). |
| **Sparse Dash Table D** *(p.33)* | `10×6` + `7×6` · 119 lines | `10×6` + `7×6` · 119 lines | `0 → 0` | `13 → 27` *(+14 cell ink)* | 0 | Flagged 14 faint `-` cells via `cell_ink_unrecognized` (exact cell bboxes) instead of silently omitting them. |
| **Wireless Thai-Numeral E** *(p.5)* | `7×6` *(3 phantom cols)* · 63 lines | **`7×3` (pruned!)** · 63 lines | `0 → 0` | `48 → 48` | **5** *(3 lines)* | Removed 3 empty spacer columns cleanly; proposed Thai-numeral `.`→`,` thousands fixes (`1.62s`). |

---

## 3. Honest Engineering Findings & Trade-Offs

1. **Why `wired` (OpenCV Wired Grid → TATR) and `slanet_plus` Beat Standalone `SLANeXt` Today:**
   - Although `SLANeXt_wired` / `SLANeXt_wireless` (368 MB) predict strong HTML structure tokens, in PP-StructureV3 they are designed to pair with a dedicated cell detector (`RT-DETR-L_wired/wireless_table_cell_det`, 129 MB). Using `SLANeXt`'s raw regression `loc` boxes alone caused 25–35% filled-cell loss on dense 29×10 budget tables (`131–153/210` vs. **`210/210`** for `wired` and `slanet_plus`).
   - Therefore, **`table_model="wired"`** (0 MB extra weights, fast CPU, 100% cell retention) and **`table_model="slanet_plus"`** (7.8 MB, 100% on synthetic wireless + dash tables) are the recommended production defaults. Integrating `RT-DETR-L` cell detection remains an optional Phase 2.5 enhancement.
2. **Faint Single-Glyph Dash (`-`) Cells on Low-Contrast Scans (Page Profile D):**
   - Cell-level ink recovery recovered **+23 real table cells** across Pages B/C1/C2 (`empty_recognition` dropped `12 → 0`), and correctly caught **14 faint `-` cells** on Page Profile D. However, the tiny 1.5M CTC recognizer still outputs blank on very thin low-contrast isolated dashes, so they surface as `cell_ink_unrecognized` rather than decoded `"-"`. This guarantees **zero silent loss** today, while full recognition of tiny isolated glyphs (`-`, `0`, `.`, `,`) will be solved cleanly by the higher-resolution **`H=64` stride-4 recognizer in Phase 3**.
3. **Why Recognizer Capacity Is Now the Primary Ceiling:**
   - Across Phases 0–2, we eliminated silent drops, cut human review workload by 2–5× (AUROC `0.963–0.986`), added +1.2 to +3.4 pts via safe advisory `suggested_fix`, and fixed table geometry + cell recovery.
   - The remaining core error source (`~3–6%` numeric lines: `,`↔`.` confusion on 150-DPI scans, `0↔8`/`๑↔9`, faded `-` cells) is strictly bounded by the 1.5M (`H=48`, stride-8) `rec.onnx` backbone — which Phase 3 will replace.

---

## 4. Usage Guide

### Python API
```python
import aksonocr_lite

conv = aksonocr_lite.load(
    device="cpu",
    table_model="wired",         # "wired" (0 MB extra, OpenCV wired -> TATR) | "slanet_plus" (7.8 MB) | "tatr"
    table_cell_recovery=True,    # crop & re-read dark ink in empty cells; flag unreadable ink
    line_flip="auto",            # 38% faster rec with upside-down rescue
    audit=True,                  # 5-layer zero-halu audit + advisory suggested_fix
    verifier="openthai22",       # optional 8 MB Apache-2.0 dual-engine verifier
)

for page in conv.convert("financial_report.pdf"):
    print(page.markdown)
    for issue in page.audit_issues:
        fix = f" -> suggest: {issue.suggested_fix!r}" if issue.suggested_fix else ""
        print(f"[{issue.severity}] {issue.kind} @ {issue.bbox}: {issue.message}{fix}")
```

### Command Line
```bash
# Recommended verifiable financial/table mode (0 MB extra table weights)
aksonocr report.pdf -f json -o out/ \
  --table-model wired --cell-recovery \
  --line-flip auto --audit --verifier openthai22

# Ultra-light Apache-2.0 neural table mode (best for wireless/borderless tables)
aksonocr report.pdf -f json -o out/ \
  --table-model slanet_plus --cell-recovery \
  --line-flip auto --audit --verifier openthai22

# Interactive visual HTML review report (zoomed crops + 1-click suggested_fix badges)
python tools/audit_preview.py report.pdf:40,44,48 \
  --table-model wired --cell-recovery --line-flip auto --verifier openthai22 \
  -o preview_out/
```

---

## 5. Next Phase: Phase 3 — High-Resolution Recognizer (`H=64` Stride-4) & Synthetic Financial Engine

With verifiable auditing (Phase 1) and table/cell recovery (Phase 2) verified on CPU, the next high-leverage step is **Phase 3**:
1. **CPU-Ready Preparation (Can build immediately without touching GPUs):**
   - 100% Commercial-Open **Synthetic Thai Accounting/Receipt/Table-Cell Generator** (OFL/Apache Thai+Latin fonts, exact GT for Arabic+Thai digits, `.`, `,`, `%`, `฿`, `-`, `(1,250.00)` negative amounts, 150-DPI blur/JPEG/dot-comma-speckle/ruling-line augmentations).
   - Training + export scripts for **`SVTRv2-CTC` (`H=64`, stride-4, 20–30M)** and **`PARSeq-Thai-Num` (20M Attention)** with **5–10× numeric/punctuation loss weight** + **KL-distillation anchor** so punctuation dots/commas never collapse under downsampling.
2. **GPU Training (On 2× DGX Spark GB10 once `GeniusTree-ASR-v5` finishes):**
   - Train, benchmark against the exact Phase 0/1/2 gate suites (`18,942` lines), and export to drop-in Apache-2.0 ONNX.
