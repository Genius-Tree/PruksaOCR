# Phase 4B Report: Thai Bank-Slip EMVCo QR Cross-Verifier, Mobile Front-End & 2D Table Math

> Completed: `2026-12-08` · License: **100% Commercial-Open (Apache-2.0 / MIT / BSD)**
> Prior Report: [phase4a-quickwins-report.md](phase4a-quickwins-report.md)

---

## 1. What Was Built

### 1.1 Thai Bank-Slip & PromptPay EMVCo QR Cryptographic Cross-Verifier ([aksonocr_lite/slip_audit.py](../aksonocr_lite/slip_audit.py))
- **Dual Apache-2.0 QR Decoder:** Primary `zxing-cpp` (Apache-2.0, fast C++ Reed-Solomon on tilted/low-res mini-QRs) with zero-extra-dep fallback to `cv2.QRCodeDetectorAruco` + `cv2.QRCodeDetector` (OpenCV Apache-2.0) and targeted 2× Lanczos + CLAHE crop retry on square `image`/`seal` blocks.
- **Exact `CRC-16/CCITT-FALSE` (`poly=0x1021, init=0xFFFF`) Verification** across both Thai standards:
  1. **BOT Slip-Verify Mini-QR** (`Tag 00 -> Sub 00="000001"`, `Sub 01=<3-digit BOT sending bank code>`, `Sub 02=<transRef>`, `Tag 51="TH"`, `Tag 91=<CRC16>`): cross-verifies `transRef` (`slip_qr_ref_mismatch` with exact CRC16-verified `suggested_fix`), sending bank header (`slip_qr_bank_mismatch`), and embedded `YYYYMMDD` prefix (`slip_qr_date_mismatch`). *(Accurately respects that BOT Mini-QR does not encode transfer amount.)*
  2. **PromptPay Payment / Bill-Payment QR** (`Tag 00="01"`, `Tag 29/30`, `Tag 53="764"`, `Tag 54=Amount`, `Tag 63=<CRC16>`): cryptographically cross-verifies exact payment amount (`qr_amount_mismatch`) and 13-digit Tax/National ID (`qr_id_mismatch`).
- **Deterministic Bank-Slip Rules (even without QR):** `amount + fee == total` (`slip_amount_fee_mismatch`), unmasked 13-digit PromptPay Mod-11 validation (`invalid_promptpay_id`), and `slip_qr_undecodable` advisory flag.

### 1.2 Mobile Photo / ID Card Front-End & Specular Glare Audit ([aksonocr_lite/mobile.py](../aksonocr_lite/mobile.py))
- **4-Point Card/Document Rectification (`rectify_card_or_doc`, opt-in `--mobile-preprocess`):** OpenCV contour/hull 4-corner homography (`<10 ms`) with strict area (`0.15–0.88`), angle (`55–125°`), and foreground/background contrast (`>= 18`) gates so flat scanned PDFs are never warped. Snaps near-CR80 Thai ID cards (`1.586:1`) with `min_short_side >= 640 px`.
- **Chroma-Preserving `CIE L*a*b*` Shadow Flattening (`flatten_illumination_lab`, opt-in `--mobile-preprocess`):** Applies divisive Retinex strictly on $L^*$ while leaving $a^*, b^*$ intact (keeping blue ink on cyan Thai ID plastic & pastel slip palettes vivid); auto-skips when `P95(L_bg) - P5(L_bg) <= 28`.
- **Specular Glare Occlusion Detector (`detect_glare_occlusion`, default ON with `audit=True`):** Detects `(V >= 245 & S <= 20)` hotspots surrounded by darker/colored halos (`median(S_halo) >= 22` or `median(V_halo) <= 228`) → **zero false positives on white scanned paper**, emits `glare_occlusion` (`severity="high"`) on glare-occluded/truncated lines, and sets `_glare_occluded=True` to **block opt-in `--numeric-rescue`** from guessing over glare-clipped digits.

### 1.3 2D Table Math Triangulation, `%` Share, Multi-Page Carry & Chart Guard ([audit.py](../aksonocr_lite/audit.py), [table.py](../aksonocr_lite/table.py), [pipeline.py](../aksonocr_lite/pipeline.py))
- **Horizontal Row-Sums & 2D `(r, c)` Cell Triangulation:** When a table genuinely satisfies horizontal summation (`>= 60%` of rows) and both row `r` and column `c` mismatch by the exact same delta `Δ`, emits `table_cell_math_triangulated` pinpointing cell `(r, c)` with algebraic `suggested_fix = cell_val - Δ`.
- **Percentage Share Verification (`parse_percentage_number`):** Cross-checks paired `(count, ร้อยละ/%)` columns against `part / total * 100` (`table_pct_mismatch`, gated by `>= 60%` consistency).
- **Multi-Page Table Continuation (`Converter.convert()`):** Carries column headers (`non_additive_cols`) and running column sums across consecutive pages via `extract_table_continuation_state()`.
- **Chart-vs-Table Disambiguation (`is_likely_chart_crop`) & DPI-Adaptive Thai Cell Wrapping:** Demotes mislabelled bar/pie charts (`11×11` morphological solid-fill detection + `chart` IoU guard), replaces hardcoded `round(y/8.0)` cell line sorting with `0.45 * med_line_h`, joins wrapped Thai words inside a cell without artificial ASCII spaces, and adds fill-density verification to `is_dash_shape`.

---

## 2. Live Verification Results

- **Unit Tests:** **`59 passed in 15.74s`** (`tests/test_phase4b.py` + all Phase 0–4A suites).
- **6 Real Scanned Financial PDFs (`890` lines, `--numeric-rescue`):**
  - **0 false `glare_occlusion`**, **0 false 2D math / `%` / QR alarms**, **0 speed overhead** (`19.88s → 19.89s` total), preserving `12/12` exact rescues and `1/1` true `-48,929` math catch.
- **Real Photographed Thai National ID Card (`--mobile-preprocess`, `1.01s`):**
  - Cleanly 4-point rectified off the dark desk to exact CR80 `1015×640` (`1.586:1`), flattened shadows in `CIE L*a*b*` (improving glare-damaged `'31 NMar. 203'` → `'31 Mar. 243'` while preserving blue-on-cyan ink), pinpointed the exact specular glare spot (`glare_occlusion`, `12%` overlap), and caught `date_be_ce_mismatch` (`expected CE year 2023`).
- **End-to-End Thai Bank Transfer Slip with Real BOT Mini-QR (`0.74s`):**
  - Decoded and CRC16-verified BOT Mini-QR (`qr_codes_crc_verified=1`), auto-accepted all 6 clean financial lines, and **immediately caught a live `0 → O` OCR confusion in `transRef`** (`20261208KBANKO0987654`) with exact CRC16-verified `suggested_fix='20261208KBANK00987654'`.
