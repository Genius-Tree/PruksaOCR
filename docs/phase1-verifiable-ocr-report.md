# Phase 1 Report: Verifiable Zero-Halu Thai OCR (Audit Engine + Speed & Layout Upgrades)

> Completed: `2026-12-08` · License: **100% Apache-2.0** (core + optional `iapp/OpenThai2.2-OCR-Text-20261127` verifier)
> Test Suite: **`36/36 passed`** (`tests/test_units.py`, `tests/test_e2e.py`, `tests/test_eval_metrics.py`, `tests/test_phase1_audit.py`)
> Baseline Reference: [phase0-baseline-and-failure-analysis.md](phase0-baseline-and-failure-analysis.md)

---

## 1. What Was Shipped in Phase 1

1. **5-Layer Zero-Halu Audit Engine ([aksonocr_lite/audit.py](../aksonocr_lite/audit.py), [aksonocr_lite/schema.py](../aksonocr_lite/schema.py)):**
   - **Layer 1 — Per-Character CTC Telemetry & Exact Page-Space Localization:** Extracts per-token probability and top-1 vs top-2 margin (`p1 - p2`) directly from CTC posteriors with strict gates on `[0-9๐-๙.,-%/฿]`, and projects every uncertain character span `[u0, u1]` (accounting for 180° flips) back to an exact `[x0, y0, x1, y1]` page pixel bounding box + top-3 candidates.
   - **Layer 2 — Blank-Frame Runner-Up & Empty-Recognition Detector:** Inspects CTC `blank` frames for non-adjacent `.`/`,`/digit runner-ups (catching silently dropped decimals like `571,982.56 → 571,98256` even at `char_conf=0.996`), and flags any detected text crop whose recognition collapses to `""` (`empty_recognition`, severity `high`, `risk_score=1.0`) rather than dropping it silently.
   - **Layer 3 — Deterministic Numeric Syntax Auditor:** Zero-ML structural rules catching `mixed_thai_arabic_digits` (`๒๕๖9`), `multi_dot_amount` (`687.105.61`), `mixed_multi_dot_comma` (`47,400.453.83`), `bad_comma_group` (`571,98256`), `double_punct` (`12..50`), and `possible_comma_as_dot` (`78.238`) while cleanly exempting valid dates (`08.12.2569`) and short section indices (`1.2.3`).
   - **Layer 4 — Ink-Loss Detector + Accounting Table Arithmetic Cross-Check:**
     - `detect_ink_loss`: Removes horizontal/vertical table gridlines morphologically and detects substantial uncovered dark-ink clusters inside text/table blocks (catching missed cells/numbers).
     - `audit_table_arithmetic`: Parses extracted HTML tables (`rowspan`/`colspan`, Thai numerals, `(1,250.00)` negative accounting notation) and cross-checks vertical column totals (`Σ rows == Total`), **7% VAT** (`subtotal × 0.07 == VAT`, `subtotal + VAT == Grand Total`), and horizontal `Qty × Unit Price == Amount` — pinpointing the lowest-margin suspect cell bbox when mismatched.
   - **Layer 5 — Optional Dual-Engine Cross-Verifier (`verifier="openthai22"`):** Lazy-loads `iapp/OpenThai2.2-OCR-Text-20261127` (~8 MB ONNX, Apache-2.0) on numeric/uncertain crops. Flags any strict numeric (`[0-9๐-๙.,]`) disagreement with both readings and confidences — **never silently overwriting grounded digits**.
2. **Preprocessing, Speed & Reading Order Upgrades ([aksonocr_lite/rec.py](../aksonocr_lite/rec.py), [aksonocr_lite/pipeline.py](../aksonocr_lite/pipeline.py), [aksonocr_lite/cli.py](../aksonocr_lite/cli.py)):**
   - **Adaptive Resize (`INTER_AREA` shrink / `INTER_CUBIC` enlarge):** Eliminates bilinear blur on tiny dots/commas (`synth_stress` `CER 0.286% → 0.270%`, `Num-EM 96.67% → 96.83%`, zero regressions on all 18,942 lines).
   - **Smart 180° Flip (`line_flip="auto"`):** Runs the 180° second pass only on uncertain lines (`char_conf < 0.92` or `min_char_conf < 0.72`) — **38.6% faster recognizer** (`4.18 → 2.57 ms/line`) with **100.0% identical accuracy and upside-down recovery (`52/60` vs `52/60`)**.
   - **Column-Aware Recursive XY-Cut (`reading_order="xycut"`):** Separates full-width titles/tables/footers while reading multi-column bodies column-by-column left-to-right.
   - **100% Backward Compatible:** Default `audit=False` preserves exact 1.0.0 output schema and JSON keys.

---

## 2. Production Verification Gate Results (18,942 Lines)

Comparison of **Baseline (`1 - Line.char_confidence`)** vs **Phase 1 CTC Audit (`audit=True`)** vs **Phase 1 + Dual Verifier (`audit=True, verifier="openthai22"`)** on numeric/`.`/`,` errors:

| Suite | Lines (`Num`) | Base Num Err | `Num-EM` ↑ | AUROC ↑ (Base → P1 CTC → P1+Dual) | AUPRC ↑ (Base → P1+Dual) | Recall@15% ↑ (Base → P1 CTC → P1+Dual) | **Residual Err@15%** ↓ (Base → P1+Dual) | **Review % for 95% Recall** ↓ (Base → P1 CTC → P1+Dual) |
|---|---:|---:|---:|---|---|---|---:|---|
| **`synth_stress`** *(public)* | 600 (600) | 3.17% | **96.83%** | `0.7947 → 0.9524 → `**`0.9819`** | `0.2477 → `**`0.6386`** | `50.0% → 89.5% → `**`100.0%`** | `1.961% → `**`0.000%`** | `57.2% → 40.3% → `**`11.7%`** *(4.9× less)* |
| **`synth_num`** *(budget cells)* | 1,500 (1,500) | 6.27% | **93.73%** | `0.9537 → 0.9815 → `**`0.9858`** | `0.6563 → `**`0.8500`** | `85.1% → 96.8% → `**`95.7%`** | `1.098% → `**`0.314%`** | `25.1% → 12.5% → `**`9.7%`** *(2.6× less)* |
| **`s3_num_gate`** *(seen+unseen)* | 8,000 (8,000) | 6.81% | **93.19%** | `0.9500 → 0.9755 → `**`0.9827`** | `0.6733 → `**`0.8590`** | `83.1% → 94.3% → `**`96.3%`** | `1.353% → `**`0.294%`** *(23× drop)* | `26.5% → 17.4% → `**`12.3%`** *(2.2× less)* |
| **`s3_row_gate`** *(multi-col rows)* | 3,000 (3,000) | 13.83% | **86.17%** | `0.8794 → 0.9650 → `**`0.9776`** | `0.6371 → `**`0.8666`** | `59.3% → 83.1% → `**`86.0%`** | `6.627% → `**`2.275%`** | `51.4% → 22.5% → `**`21.6%`** *(2.4× less)* |
| **`real150_b3_b7`** *(real scans)* | 5,842 (3,764) | 5.47% | **94.53%** | `0.9315 → 0.9567 → `**`0.9632`** | `0.5113 → `**`0.6237`** | `80.1% → 92.7% → `**`93.7%`** | `1.282% → `**`0.406%`** *(13.5× drop)* | `31.3% → 26.9% → `**`17.9%`** *(1.75× less)* |

### Speed & End-to-End Verification
- **Recognizer Speed (`600` lines, uncontended CPU):**
  - `line_flip=True`: `2.51s` (`4.18 ms/line`), upside-down rescued `52/60`
  - **`line_flip="auto"`**: **`1.54s` (`2.57 ms/line`, 38.6% faster)**, **identical `CER` & `Num-EM` & `52/60` upside-down rescue!**
- **Full-Page Latency (real budget tables `talad_040`/`041`, prose `talad_063`):**
  - Default baseline (`line_flip=True`, no audit): `1.28s–1.93s/page`
  - **Phase 1 (`line_flip="auto"`, `audit=True`)**: `1.22s–1.96s/page` (net zero overhead!)
  - **Phase 1 + Dual Verifier (`verifier="openthai22"`)**: `1.39s–1.99s/page` (~0.1s extra for dual-engine numeric verification!)
- **End-to-End Synthetic Thai Tax Invoice (`Subtotal 33,000 + VAT 7% 2,310 = Grand Total 35,310`):**
  - Clean invoice: **`0/9` numeric lines flagged (`0.0%` false alarm), `0/9` dual disagreements, `0` high-severity issues.**
  - Corrupted digit (`8,000.00 → 8,500.00`, even though both OCR engines read `8,500.00` confidently): **immediately caught by `table_math_mismatch` (`severity="high"`: `col 4 row 4 total '33,000.00' != sum 33,500.00 (diff +500.00)`) with exact cell pixel bbox!**

---

## 3. Usage Guide

### Python API
```python
import aksonocr_lite

# Fast CPU verifiable mode (5-Layer Audit + Auto 180° flip + Dual-Engine Numeric Verifier)
conv = aksonocr_lite.load(
    device="cpu",
    line_flip="auto",           # 38% faster rec, keeps upside-down recovery
    reading_order="xycut",      # or "rows" (default)
    audit=True,                 # enables Layers 1-4 (CTC margins, blank drops, syntax, ink loss, table math)
    audit_threshold=0.25,       # tune up to 0.40 for lower review rate, down to 0.15 for max recall
    verifier="openthai22",      # optional Layer 5 (~8 MB Apache-2.0 dual-engine cross-verifier)
)

for page in conv.convert("invoice.pdf"):
    print(page.markdown)
    print("Audit summary:", page.audit_summary)
    for issue in page.audit_issues:
        # Exact page pixel bbox [x0, y0, x1, y1] + top candidates for human review UI
        print(f"[{issue.severity}] {issue.kind} @ {issue.bbox}: {issue.message} | cands={issue.candidates}")
```

### Command Line
```bash
# JSON output with full localized audit_issues + audit_summary
aksonocr invoice.pdf -f json -o out/ --line-flip auto --audit --verifier openthai22

# Multi-column report with XY-Cut reading order + CTC audit (zero extra models)
aksonocr report.pdf -f json -o out/ --reading-order xycut --line-flip auto --audit
```

---

## 4. Next Steps (Phase 2 & Phase 3)

- **Phase 2 (CPU / Ready Now):** Upgrade Table Structure from TATR v1.1 (`0.749` TEDS) to **OpenCV Wired-Line Grid + `SLANeXt_wired`/`SLANeXt_wireless` (Apache-2.0)** + optional **`PP-FormulaNet_plus-M` (Apache-2.0)** for LaTeX formulas — keeping all table numbers grounded via CTC + 5-Layer Audit.
- **Phase 3 (2× DGX Spark GB10, after `GeniusTree-ASR-v5` finishes):** Train higher-capacity **`SVTRv2-CTC` (20–30M, `H=64`, stride-4, Thai Grapheme-Cluster)** + **`PARSeq-Thai-Num` (20M Attention)** on 100% Commercial-Open synthetic accounting/receipt data + 3-Family Consensus real data with **5–10× weighted loss on `[0-9๐-๙.,-%/฿]`** and **KL-distillation anchor** to crush the remaining `,`↔`.` and `0↔8`/`๑↔9` errors.
