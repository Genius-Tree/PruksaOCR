# Phase 5B-1: PP-DocLayoutV4 (D²RO), Orientation Self-Verification & Thai Reading-Order Upgrade

> Evaluated head-to-head on official [`iapp/OpenThaiOCR-Bench-v1`](https://huggingface.co/datasets/iapp/OpenThaiOCR-Bench-v1) (`415` real Thai pages across 5 sets, `ocrbench_score.py` + paired bootstrap 95% CIs against all 36 published Thai AI Leaderboard models) and verified for **zero regression** across `64/64` unit/integration tests, real Thai ID cards, BOT Mini-QR bank slips, and 6 scanned Thai government PDFs.
> License: **100% Apache-2.0 / Commercial-Open** (`PaddlePaddle/PP-DocLayoutV4_onnx`).

## 1. Key Engineering Changes

1. **DBNet Thai Diacritic Absorption & Expansion (`aksonocr_lite/det.py`):**
   - Upgrades `drop_mark_fragments()` with `_protruding_ink_height()` to absorb detached floating Thai vowels/tone marks (`ิ ี ึ ื ั ่ ้ ุ ู`) on large-font/vintage scans and expand parent quad `y0/y1` bounds, while strictly protecting dense adjacent lines on Thai ID cards, forms, and tables.
2. **PP-DocLayoutV4 Quad + D²RO Dual-Relation Reading Order (`aksonocr_lite/layout.py`, `aksonocr_lite/models.py`):**
   - Adds Apache-2.0 `PaddlePaddle/PP-DocLayoutV4_onnx` (`136.86 MB`, `1.5×` faster on CPU than V3: `290 ms` vs `436 ms`), decoding 4-point quads, PaddleX NMS/containment deduplication, and native antisymmetric D²RO reading order across all 25 classes (default `--layout-model v4 --reading-order layout`; `--layout-model v3` and `--reading-order rows` remain selectable).
   - Upgrades `fill_missing_order()` and `row_major()` to be snowball-proof (horizontally overlapping stacked blocks never share a row; tall sidebars `> 2.8×` height ratio never swallow body blocks; unordered grid captions and multi-part headers sort left-to-right and anchor by column overlap).
3. **Orphan-Block Ordering, Tilted-Line Sorting & Diagram Column Splitting (`aksonocr_lite/pipeline.py`):**
   - `assign_lines(..., create_orphan_blocks=True)` stops pulling uncovered body lines into small `header`/`footer`/`figure` boxes and routes synthetic orphan blocks through `fill_missing_order_dicts()`.
   - `_sort_lines_rows_only()` clusters visual rows using vertical centers and horizontal non-overlap (`x_ov < 0.30 * min_w`), preventing slightly tilted phone photographs from reversing stacked lines.
   - `sort_block_lines(..., split_columns=True)` splits genuinely multi-column diagram/infographic blocks along clean vertical gutters while strictly preserving row-paired item/amount tables (`_is_paired_key_value_cols()`).
4. **Orientation Guards (`aksonocr_lite/orient.py`, `aksonocr_lite/pipeline.py`):**
   - Skips full-page `PageOrientation` on tiny single-line snippets (`min(h, w) < 160` or wide narrow banners), eliminating false `180°` flips on cropped strips.
   - Adds a self-verifying `180°` flip consensus check in `Converter.page()`: when `>= 70%` of substantial recognized lines (`>= 4` chars, `n >= 4`) had to be flipped `180°` to read upright, rotates the page `180°` and re-runs once so reading order is top-to-bottom.

## 2. Official `iapp/OpenThaiOCR-Bench-v1` Progression (415 Pages, 36 Official Models)

| Configuration (CPU ONNX, `$0` API) | Overall | Rank / 37 | Royal Gazette (47) | Budget (54) | Old Books (61) | ThaiOCRBench (195) | OCR104 (58) | CPU Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`V3 + rows`, pre-3.2) | `82.51%` | #19 | `92.86%` | `75.33%` | `66.41%` | `82.73%` | `95.21%` | `1.52 s/pg` |
| Post-3.2 (`V3 + rows`, det+orphan) | `85.44%` | #14 | `94.01%` | `77.76%` | `77.52%` | `82.43%` | `95.47%` | `1.28 s/pg` |
| **Default: `V4 + D²RO` (`layout`)** | **`87.45%`** | **#11** | **`94.68%`** | `74.94%` | **`78.49%`** | **`92.76%`** | **`96.38%`** | **`1.24 s/pg`** |
| `V3 + layout` (existing V3 weights) | `87.10%` | #11 | `94.15%` | `74.48%` | `78.85%` | `91.62%` | `96.38%` | `1.30 s/pg` |
| `V4 + rows` (`--reading-order rows`) | `86.95%` | #12 | `94.68%` | **`78.31%` (#1)** | `78.39%` | `86.97%` | `96.38%` | `1.24 s/pg` |

### Paired Bootstrap 95% CI Highlights (`ocrbench_score.py`, `ref = V4 + D²RO`)
- **Statistically tied** with **`Gemini 3.1 Pro Preview`** (`87.99%`, diff `-0.54 pp`, CI `[-2.02, +0.90]`) and **`Gemma 4 31B`** (`88.39%`, diff `-0.94 pp`, CI `[-1.95, +0.04]`).
- **Ahead** of **`Typhoon OCR V2 2B`** (`87.10%`, `+0.34 pp`) and **`P220-ThaiOCR-9B`** (`86.51%`, `+0.94 pp`).
- **Statistically significant wins (`95% CI > 0`)** over **`OpenThai2.2-OCR-Text`** (`+1.74 pp`), **`OvisOCR3`** (`+2.02 pp`), **`Gemini 2.5 Flash`** (`+2.47 pp`), **`Pathumma Vision 3.0 preview`** (`+2.48 pp`), **`dots.mocr`** (`+4.30 pp`), **`OneOCR (Windows)`** (`+4.35 pp` — **#1 CPU/System OCR**), **`Typhoon OCR V2 0.8B`** (`+5.31 pp`), **`Apple Vision`** (`+5.46 pp`), **`Google Cloud Vision`** (`+6.96 pp`), **`PaddleOCR`** (`+11.79 pp`), and **`Tesseract`** (`+16.55 pp`).
- Full machine-readable leaderboard & telemetry saved in [`eval/openthaibench_v1_results.json`](../eval/openthaibench_v1_results.json).

## 3. Non-Regression Verification
- `pytest -q`: **`64 passed`** (zero failures).
- Real Thai ID card (`--mobile-preprocess`): `33/33` lines preserved, `date_be_ce_mismatch=1`, `glare_occlusion=1`, `ink_loss` false alerts reduced `16 -> 10`.
- BOT Mini-QR bank slips (`clean` & `tampered`): `18/18` lines preserved, `slip_qr_ref_mismatch=2`, faster (`4.12s`).
- 6 scanned Thai government PDFs (`--numeric-rescue`): `889` lines, `numeric_rescued=17`, `table_math_mismatch=1`, faster (`18.35s`).
