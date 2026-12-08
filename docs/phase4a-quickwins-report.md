# Phase 4A Report: Surgical Speed, Audit Calibration & Zero-Halu Precision Wins

> Completed: `2026-12-08` · License: **100% Commercial-Open (Apache-2.0 / MIT)** · Zero Retraining Required
> Scope: 5 evidence-backed surgical upgrades from the Phase 4 research forensics (`models.py`, `pipeline.py`, `table.py`, `audit.py`, `num_h64.py`, `tests/test_phase4a.py`).
> Prior Report: [phase3.1-id-slip-replay-report.md](phase3.1-id-slip-replay-report.md)

---

## 1. What Was Implemented

1. **Speed & Apple Silicon Hygiene (`models.py`, `table.py`, `pipeline.py`):**
   - **Apple Silicon P-Core Thread Cap (`models.py`):** `cpu_threads()` queries `sysctl -n hw.perflevel0.physicalcpu` on `darwin/arm64` and caps to `<= 8` P-cores, stopping ORT threads from spilling onto slower E-cores (with opt-in `AKSONOCR_COREML=1` restricted strictly to fixed-shape `layout.onnx` & `table_cell_det_*.onnx`).
   - **Eliminated Double Full-Page Table OCR (`pipeline.py`):** `Converter.page()` now runs `layout()` *before* line recognition, runs `det` once on the page and once inside table/chart regions, drops replaced page quads *before* `crop_quad` / `line_ori` / `rec.onnx`, and runs a single width-bucketed `rec` pass across all surviving quads (`1.5–1.7×` faster `det+ocr`).
   - **Lazy Table Sub-Model Loading (`table.py`) & Batched Fallback Verifier (`pipeline.py`):** `HybridTableStructure` lazy-loads `table_cls`/`slanext_*`/`table_cell_det_*` only when a non-chart table exists *and* `<5 ms` OpenCV `extract_wired_grid()` returns empty (saving ~1 GB RAM & cold startup on ID cards, bank slips, and wired tables). `empty_drops` and `cell_ink_unrecognized` verifier calls are now batched.
2. **Table Math `colspan` & Average-Row Fix (`audit.py`):**
   - `_parse_html_table_grids()` propagates `<th colspan="k">` / top-row header labels across all spanned child columns for `non_additive_cols` without ever double-counting spanned data cells, and excludes average rows (`"เฉลี่ย"`, `"average"`, `"mean"`, `"avg"` — e.g. `"รวมเฉลี่ย"`) from additive `total_rows`.
3. **Audit Calibration & Post-Rescue State Cleanup (`audit.py`, `num_h64.py`, `pipeline.py`):**
   - **Dash Equivalence (`-`/`–`/`—`):** Merges dash variants in `CTCAnalyzer.analyze()` margin calculation so `-` vs `–` splits never fire false high-risk alerts while `-` vs `<blank>` / digits still flag. Ensures numeric `needs_review` lines always carry explicit `reasons`.
   - **Dual-Agreement Risk Damping:** When `H48` and `AksonNum-H64` independently agree on a syntactically valid numeric stream (`h64_conf >= 0.85, h64_margin >= 0.85`, no severe blank drop), damps `H48`-only margin risk (`* 0.35`) and recomputes `needs_review`.
   - **Post-Rescue State Cleanup:** Opt-in `--numeric-rescue` prunes stale `H48` margin/syntax spans, refreshes `risk_score`/`needs_review` from `H64` telemetry, and preserves a transparent `severity="low"` `numeric_rescued` audit trail.
4. **Blank-Frame Dropped-Decimal Rescue, OOD Guard & `:T` / `flip="auto"` Hygiene (`num_h64.py`):**
   - Rescues dropped decimal points (e.g. `'714' → '7.14'`) when `H48` shows `max_blank_dotcomma_alt >= 0.15` and `H64` confirms the exact digits with `+1` dot at `conf >= 0.95, margin >= 0.92`.
   - Rejects spurious cross-token Thai-digit hallucinations on non-Thai-digit lines (e.g. cyan ID card labels) and requires `h64_conf >= 0.78` on multi-char rescues (driving real-scan `broke_ok` to `0`).
   - Added `bucket=16` width grouping, exact `:T_valid` right-padding timestep slicing, and `flip="auto"` (`flip_margin=0.15`) parity for standalone `AksonNumH64Recognizer`.
5. **Aspect-Preserving Small-Crop Padding & Border-Speckle Guard (`pipeline.py`):**
   - `pad_small_crops()` pads tiny isolated single-symbol crops (`bh < 0.65 * med_h` and `bw < 0.85 * med_h`, such as centered table dashes `-`/`–` and footnote `*`) up to `med_h` with local paper-background median color so `H=48`/`H=64` resizing stops stretching a 2 px dash 5–9× vertically into a digit-like black block (leaving wide small chart lines untouched).
   - `filter_bad_lines(..., page_wh=(w, h))` filters isolated tiny low-confidence (`char_conf < 0.50`) margin speckles within `1.5%` of page borders.

---

## 2. Full 8-Gate Non-Regression & Calibration Results (`19,342` Lines, `eval/phase4a_results.json`)

| Benchmark Suite | `H64` `Num-EM` (`P3.1 → P4A`) | `Spec` `Num-EM` (`P3.1 → P4A`, `broke`) | Dual AUROC (`P3.1 → P4A`) | Dual AUPRC (`P3.1 → P4A`) | Rev@95% Recall (`P3.1 → P4A`) |
|---|---:|---:|---:|---:|---:|
| **`synth_stress`** *(600)* | `99.17% → 99.17%` | `98.17% → 98.17%` (`0`) | `0.9913 → 0.9921` | `0.9354 → 0.9522` | `6.00% → 4.33%` |
| **`synth_id_slip`** *(400 unseen)* | `98.29% → 98.29%` | `95.70% → 95.70%` (`0`) | `0.9902 → 0.9957` | `0.8814 → 0.9378` | `9.17% → 8.02%` |
| **`synth_num`** *(1,500)* | `95.07% → 94.87%` | `96.13% → 96.13%` (`0`) | `0.9935 → 0.9948` | `0.8981 → 0.9133` | `8.67% → 7.47%` |
| **`s3_num_gate`** *(8,000)* | `95.56% → 95.53%` | `95.67% → 95.67%` (`2`) | `0.9931 → 0.9950` | `0.9113 → 0.9276` | `9.12% → 7.62%` |
| **`s3_row_gate`** *(3,000)* | `92.97% → 93.00%` | `90.37% → 90.37%` (`0`) | `0.9941 → 0.9956` | `0.9677 → 0.9743` | `15.93% → 14.90%` |
| **`real150_heldout_b3_b7`** *(5,842 real)* | `82.45% → 82.78%` | `94.66% → 94.68%` (**`0`**) | `0.9663 → 0.9661` | `0.6669 → 0.6642` | `15.27% → 16.33%` |
| ↳ **`Book 3 (1-bit real)`** *(4,831)* | `82.44% → 82.70%` | `94.42% → 94.48%` (**`0`**) | `0.9741 → 0.9760` | `0.6706 → 0.6849` | `14.02% → 12.55%` |
| ↳ **`Book 7 (Color JPEG real)`** *(1,011)* | `82.49% → 83.15%` | `95.55% → 95.55%` (**`0`**) | `0.9098 → 0.9132*` | `0.5156 → 0.5366*` | `62.32% → 66.62%` |

*\*Pipeline mode (`flip=False`, matching `Converter` where crops are pre-oriented) achieves `0.9132` AUROC / `0.5366` AUPRC on Book 7; standalone `flip="auto"` boosts Book 7 `H64` to `83.15%` (`+0.66 pts`).*

---

## 3. Real Document Verification (Anonymized Local Test)

### A. 6 Real Scanned Financial PDF Pages (`890` Lines, `SLANeXt + RT-DETR-L + AksonNum-H64 v3`)

| Mode | Total Time (6 pp) | Warm Page Speedup | Flagged Lines (`%`) | High Severity | `dual_disagree` | `table_math_mismatch` | Rescued (`Visual Check`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Phase 3.1 strict** | `25.52s` | `1.00×` | `154 (17.30%)` | `185` | `76` | `5` *(4 FP + 1 real)* | `0` |
| **Phase 4A strict** | **`19.78s`** *(incl. cold lazy table load on p.1)* | **`1.24–1.51×`** *(`det+ocr` `1.47–1.74×`)* | **`100 (11.24%)`** *(`-35.1%`)* | **`116`** *(`-37.3%`)* | **`49`** *(`-35.5%`)* | **`2`** *(0 FP on Doc D!)* | `0` |
| **Phase 3.1 + rescue** | `26.85s` | `1.00×` | `154 (17.30%)` | `173` | `64` | `5` | `12 / 12` |
| **Phase 4A + rescue** | **`19.79s`** | **`1.24–1.51×`** | **`90 (10.11%)`** *(`-41.6%`)* | **`78`** *(`-54.9%`!)* | **`37`** *(`-42.2%`)* | **`1`** *(1/1 real `-48,929`!)* | **`12 / 12 (100% exact)`** |

- Visually audited all `12 / 12` rescued cells: includes the newly rescued dropped decimal **`'714' → '7.14'`** (`Doc B`), `4` comma→dot decimals, `1` dust-dot removal, `3` dash rescues (fixing a `103.00 vs 100.00` sum mismatch on `Doc E`), and `3` mangled Thai-digit chart dates (`Doc F`).
- `Doc D` (`p.60`): `high` dropped **`64 → 17` (`-73.4%` strict) / `60 → 7` (`-88.3%` rescue)**, `dual_disagree` dropped **`25 → 7`**, and `table_math_mismatch` dropped **`4 → 0`**.

### B. Real Photographed Thai National ID Card (Private Local Test)
- Page runtime dropped **`2.06s → 1.00s` (`2.06×` faster!)** with **zero table models loaded** (lazy init).
- `dual_disagree` dropped **`12 → 7` (`-41.7%`)**, `high_severity` dropped **`19 → 14` (`-26.3%`)**, while preserving `100%` of core fields, valid Mod-11 ID check, and the `date_be_ce_mismatch` glare-truncation catch.

---

## 4. Unit Tests
- Full suite: **`54 passed`** (`tests/test_phase4a.py` + all Phase 0–3.1 tests).
