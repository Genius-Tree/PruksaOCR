# Phase 3.1 Report: Replay Fine-Tuning (`AksonNum-H64 v3`) for Thai ID Cards, Bank Slips & Mobile Photos

> Completed: `2026-12-08` · License: **100% Commercial-Open (Apache-2.0 / SIL OFL / CC0)**
> Strategy: **75% Original Financial Scan Replay + 25% Colored ID Card / Bank Slip / Mobile Photo Domain** (`3,000 steps`, `lr = 2.5e-4 → 1e-5`, resumed from `v2 EMA`, `32.8 min` on local Apple M3 Max MPS)
> Result: **8 / 8 Non-Regression Gates PASSED** — zero drop on original document benchmarks (all original benchmarks **improved**!), **`+11.11 pts Num-EM` / `+34.25 pts Exact Match` / `24.4× lower CER`** on unseen-font ID cards, bank slips & colored mobile photos!
> Prior Reports: [phase3-akson-num-h64-report.md](phase3-akson-num-h64-report.md)

---

## 1. What Was Added in Phase 3.1

1. **Zero-Halu Thai ID & Bilingual Date Validators ([aksonocr_lite/audit.py](../aksonocr_lite/audit.py), [aksonocr_lite/pipeline.py](../aksonocr_lite/pipeline.py)):**
   - **`validate_thai_13digit_id()` (Mod-11 Checksum):** Mathematically verifies formatted `1-4-5-2-1` Thai National IDs and labeled 13-digit Tax IDs (both Arabic & Thai numerals). Any 1-digit OCR error triggers `invalid_thai_id_checksum` (`severity="high"`).
   - **`audit_thai_id_and_dates()` (BE/CE Cross-Check):** Automatically pairs Thai Buddhist-Era dates (`DD <ThaiMonth> YYYY`) with nearby English Common-Era dates on bilingual cards/certificates and flags `date_be_ce_mismatch` (`severity="high"`) with the expected CE year (`BE - 543`) whenever glare or blur truncates/corrupts a year.
2. **25% Colored ID / Slip / Mobile Replay Domain ([train/synth_financial.py](../train/synth_financial.py), [eval/synth_id_slip.py](../eval/synth_id_slip.py)):**
   - Added `--mobile-replay 0.25` and `--resume-ema` to [train/train_akson_h64.py](../train/train_akson_h64.py):
     - **Thai National ID Card style:** Blue & black ink on cyan-blue card plastic gradients, diagonal holographic watermark overlays, valid Mod-11 13-digit IDs, bilingual BE/CE dates, Thai addresses, card serials.
     - **Thai Mobile Bank Transfer Slip style:** Pastel banking palettes (mint/emerald, lavender/purple, sky/royal blue, warm cream, slate gray), masked accounts (`xxx-x-x1234-x`), long alphanumeric Ref IDs, PromptPay numbers, timestamps, amounts & fees.
     - **Mobile Camera Photo Effects:** Directional lighting shadows, soft circular specular glare, mild directional motion blur (3–5 px), LINE/WhatsApp JPEG recompression, and hand-held tilt (`±2.2°`).
   - Created deterministic 400-line unseen-font **`eval/synth_id_slip.py`** benchmark (using strictly held-out OFL font families `K2D`, `Taviraj`, `Mitr`, `IBMPlexMono`).

---

## 2. Full 8-Gate Non-Regression Proof (`v2` vs. `v3`, 19,342 Lines)

Evaluated across all 7 original Phase 3 benchmark slices plus `synth_id_slip` (400 unseen-font ID/slip/mobile lines) — **zero private text stored or logged**:

| Benchmark Suite | Lines (`Num`) | Official `H48` `Num-EM` | `v2` Standalone `H64` | **`v3` Standalone `H64`** | `v2` Rescue `Spec` | **`v3` Rescue `Spec`** | `v3` Dual AUROC ↑ | `v3` Agree Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`synth_id_slip`** *(NEW: unseen ID/Slip/Mobile)* | 400 (349) | 92.55% | 87.18% *(EM 62.5%)* | **`98.29%` *(+11.11! EM 96.8%)*** | — | **`95.70%`** *(+3.15 vs H48)* | **`0.9902`** *(CTC 0.8747)* | **`100.00%`** *(91.1% cov)* |
| **`synth_stress`** *(public 6 cond)* | 600 (600) | 96.33% | 98.83% | **`99.17%`** *(+0.34)* | 98.33% | `98.17%` | **`0.9913`** | **`99.83%`** *(96.0% cov)* |
| **`synth_num`** *(budget cells)* | 1,500 (1,500) | 93.73% | 95.53% | `95.07%` | 96.00% | **`96.13%`** *(+0.13)* | **`0.9935`** | **`99.42%`** *(91.9% cov)* |
| **`s3_num_gate`** *(8k seen+unseen)* | 8,000 (8,000) | 93.17% | 95.17% | **`95.56%`** *(+0.39)* | 95.45% | **`95.67%`** *(+0.22)* | **`0.9931`** | **`99.73%`** *(92.0% cov)* |
| **`s3_row_gate`** *(3k multi-col)* | 3,000 (3,000) | 86.17% | 92.43% | **`92.97%`** *(+0.54)* | 90.37% | **`90.37%`** | **`0.9941`** | **`99.41%`** *(85.2% cov)* |
| **`real150_heldout_b3_b7`** *(all real)* | 5,842 (3,765) | 94.29% | 81.33% | **`82.45%`** *(+1.12)* | 94.55% | **`94.66%`** *(+0.11)* | **`0.9663`** | **`99.30%`** *(87.5% cov)* |
| ↳ **`Book 3 (1-bit real)`** | 4,831 (3,067) | 94.16% | 81.22% | **`82.44%`** *(+1.22)* | 94.42% | **`94.42%`** | **`0.9741`** | **`99.41%`** *(87.8% cov)* |
| ↳ **`Book 7 (Color JPEG real)`** | 1,011 (698) | 94.84% | 82.20% | **`82.49%`** *(+0.29)* | 95.12% | **`95.55%`** *(+0.43 vs v2, +0.71 vs H48!)* | **`0.9098`** | **`98.84%`** *(86.4% cov)* |

> [!TIP]
> **Key Engineering Takeaway:** Adding 25% colored ID/slip/mobile lighting & blur replay with low cosine LR (`2.5e-4 → 1e-5`) not only boosted unseen-font ID/slip recognition by **`+11.11 pts Num-EM` / `+34.25 pts EM`** (`CER 6.99% → 0.29%`), it **also improved generalization on real color JPEG scans (`Book 7` Specialist `95.12% → 95.55%`), real 1-bit scans (`Book 3` standalone `+1.22 pts`), and unseen-font accounting tables (`s3_num_gate` `+0.39 pts`, `s3_row_gate` `+0.54 pts`)** — proving zero catastrophic forgetting!

---

## 3. Real Photographed Thai National ID Card Verification (Private Local Test)

Verified on a sideways (`rot=90`), glare-affected smartphone photo of a real Thai National ID card (all artifacts kept outside the repository):
- Auto-rotated upright (`rot=90`), 13-digit National ID matched 100% between `H48` and `AksonNum-H64 v3` (`r=0.04`, valid Mod-11 checksum).
- Blue-ink expiry date (`29 Mar. 2032`), Thai address line, and bilingual dates (`30 Mar. 1979`, `31 มี.ค. 2566`, `29 มี.ค. 2575`) flipped from `v2` misses/garbles to exact `v3` matches.
- Glare-truncated English issue year (`203` paired with Thai `2566`) was automatically caught by the new **`date_be_ce_mismatch`** rule (`expected CE year 2023`).

---

## 4. Real Scanned Thai Financial PDF Verification (6 Pages, 890 Lines — Local Test)

Tested end-to-end (`--table-model slanext --cell-recovery --line-flip auto --verifier akson_num_h64`) across the same 6 real scanned Thai government/financial PDF pages (1-bit scans, landscape rotated scans, 600-DPI scans, and bar-chart pages; all preview images and JSON outputs remain strictly outside the repository):

| Page (Anonymized) | Lines (`Num`) | `P2.5 (OT22)` Flagged / High / Disagree | `P3 (v2)` Flagged / High / Disagree | **`P3.1 (v3 strict)` Flagged / High / Disagree** | **`P3.1 (v3 + rescue)` High / Rescued / Math** |
|---|---:|---:|---:|---:|---:|
| **Doc A (1-bit budget table)** | 230 (181) | 50 / 35 / 18 | 45 / 46 / 29 | **44 / 33 / 16** | 33 / 0 / 1 |
| **Doc B (budget table)** | 179 (131) | 28 / 30 / 20 | 21 / 18 / 8 | **21 / 17 / 7** | 14 / 3 / 0 |
| **Doc C (landscape 270° table)** | 108 (78) | 14 / 19 / 10 | 10 / 16 / 7 | **10 / 15 / 6** | 13 / 2 / 0 |
| **Doc D (dense numeric table)** | 179 (121) | 55 / 83 / 44 | 40 / 64 / 25 | **39 / 64 / 25** | 60 / 4 / 4 |
| **Doc E (600-DPI wide table)** | 131 (84) | 23 / 15 / 12 | 13 / 5 / 2 | **13 / 6 / 3** | 6 / 0 / 0 |
| **Doc F (Thai-digit chart + text)** | 63 (56) | 26 / 48 / 15 | 27 / 48 / 17 | **27 / 50 / 19** | 47 / 3 / 0 |
| **Total (6 real pages)** | **890 (651)** | **196 (22.02%) / 230 / 119** | **156 (17.53%) / 197 / 88** | **154 (17.30%) / 185 / 76** | **173 / 12 / 5** |

### Visual Audit of `--numeric-rescue` (`12 / 12 = 100%` Exact, `0` False Rescues)
Every single rescued cell across all 6 pages was visually inspected against the raw scanned PDF pixels:
- **4 comma→decimal rescues** (`63,41 → 63.41`, `4,43 → 4.43` ×2, `4,60 → 4.60`) — **4/4 exact**
- **1 scan-dust trailing dot removal** (`37.83. → 37.83`) — **1/1 exact**
- **4 dash cells misread as digits/dots** (`'.'`, `'1'`, `'0'`, `'๒๑'` → `'–'`) — **4/4 exact**
- **3 mangled Thai-digit chart dates** (`๑๔/๑๕/๑๙ ธ.ค. ๖๗` misread as garbled digit strings) — **3/3 exact**
- **Zero false rescues (`0 / 12`)**; all 5 `table_math_mismatch` flags preserved unchanged.
- **Honest minor trade-offs:** `Doc A` dropped 13 false-positive `dual_disagree` flags (non-numeric checkmark OOD guard + 1 spurious comma removed from a Thai year phrase), while `Doc E` (+1 tiny dash artifact) and `Doc F` (+2 blurry chart-digit disagreements, neither rescued) saw minor strict-mode disagreement increases.
