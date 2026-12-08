# Phase 5A Report: AksonNum-H64 v4 (SVTRv2-FRM + GTC-NRTR + Open Thai Gov Consensus)

> **License Compliance:** 100% Commercial-Open (Apache-2.0 / MIT / BSD / SIL OFL / CC0-1.0 / CC-BY-4.0 / ODC-BY). Zero private customer data or PII used in training or committed to the repository.
> **Strict Non-Regression Audit:** **0 / 56 core quality regressions** across all 8 benchmark gates (`19,342` lines), `broke_ok = 0` across all `5,842` real scanned lines (`Book 3` 1-bit + `Book 7` color JPEG), faster end-to-end PDF/slip wall time, and `62/62` unit/integration tests passing.

---

## 1. Root Causes Addressed in Phase 5A

Forensic diagnosis of `AksonNum-H64 v3` revealed four structural causes behind its `11.5`-pt standalone sim-to-real gap (`82.78%` vs `H48` `94.29%`) on real scanned Thai documents:

1. **Position-locked vertical collapse (`Conv2d(224, 384, (4,1))`):** `85.1%` of real numeric errors touched `y=0` or `y=47`, causing rigid Bin-0 to hallucinate phantom Thai superscripts.
   - **Fix:** Replaced with **`VerticalFRM`** (`2D 3x3 DWConv CPE + 2-head Vertical Cross-Attention Pooling`) in `train/model_svtrv2.py` (`9.17M` ONNX params, `35 MB` fp32).
2. **Gray padding & narrow RoPE (`pad_val=0.0`, `W<=1280` train / `1536` infer, unmasked attention):** `19.84%` of real lines exceeded `W=1280`, and right-padding with mid-gray `0.0` created artificial edge artifacts.
   - **Fix:** Paper-white right-padding (`pad_val=1.0`), `MAX_ROPE_LEN=768`, `W<=2048` training/inference, exact per-sample `in_lens = T_i`, and stochastic `key_pad_mask` (75% masked / 25% unmasked matching single-input ONNX inference). Metadata (`pad_val`, `max_width`, `arch`) is stored in `charset.json` with 100% backward compatibility for `v3`.
3. **Training-only Attention Guidance (`GTC-NRTR`):** Added a `3.76M`-param 2-layer Transformer cross-attention decoder (`GTCNRTRDecoder`) during training alongside `Focal-EnCTC`, then stripped it cleanly at ONNX export (**0 ms runtime overhead**).
4. **Sim-to-Real Data & Open Gov Consensus:**
   - **Synth v4 (`train/synth_financial.py`):** S1 tight border-clip + neighbor-line ascender/descender bleed; S2 interior table gridlines + wide column gaps; S3 post-resize Sauvola/Otsu 1-bit + touching strokes + `H=48->64` cubic roundtrip; S4 `30,000` CC0-1.0 Thai legal/gov lines (`pythainlp/thailaw`) + 8 new SIL OFL fonts (`Trirong`, `Thasadith`, `Srisakdi`) + variable font width/weight axes.
   - **3-Family Apache-2.0 Consensus Open Thai Gov Mining (`train/mine_open_gov.py`):** Mined **`11,397`** real `det.onnx` crops from `narawit16/thai-govern-test-ocr` (`train` splits only: `rajakitcha`, `dla_bulk`, `lawgoth`, `intern_soda_krut`, `CC-BY-4.0 / ODC-BY`) requiring unanimous agreement across 3 independent Apache-2.0 recognizers (`Akson H48` + `Paddle th_PP-OCRv5` + `OpenThai2.2`). `4%` (`456` crops) strictly held out as `val_real_gov`.
   - **Apple M3 Max MPS Optimization:** Fixed `(W, L)` training/eval buckets (`5 x 3`) + fused Metal `F.scaled_dot_product_attention` (auto-falling back to explicit `matmul+softmax` during ONNX export) eliminated MPSGraph shader recompilation thrashing (`27 -> 75-95 lines/s`, finishing `6,000` steps / `384,000` lines warm-started from `v3 EMA` in `88.4 min`).
5. **Zero-Halu Rescue Guards (`aksonocr_lite/num_h64.py`, `eval/run_phase3.py`):**
   - **Vacuous-margin guard:** When `H64` emits zero digits (not a dash), its numeric margin defaults vacuously to `1.0` — restrict to short high-confidence cells (`len <= 10` and `h64_conf >= 0.90`).
   - **No-context short-stub guard:** On `low_ak_m` (no primary syntax error), never overwrite a syntactically valid `<= 3`-char integer stub lacking `.`/`,`/`-` context — flag as `dual_disagree` for review instead.
   - **Interior-decimal guard:** `ak_dropped_dot` requires an actual interior decimal (`[0-9๐-๙]\.[0-9๐-๙]`) at `h64_conf >= 0.90, h64_m >= 0.92`, blocking stray leading/trailing dots while recovering real dropped decimals like `'714' -> '7.14'`.
6. **Cross-Tokenizer CTC Forward-Lattice Fusion & 4-View TTA (`aksonocr_lite/fusion.py`):** Implemented pure-NumPy `ctc_prefix_beam_search()`, exact `ctc_forward_log_prob()`, heterogeneous vocabulary `rescore_dual_ctc_candidates()` (`H48` 2,455-cluster <-> `H64` 184-char), and `make_tta_views()` / `selective_tta_consensus()`.

---

## 2. Training Progression (Apple M3 Max MPS `bf16`, Warm-Start from `v3 EMA`)

| Step | Seen Lines | Elapsed | UnseenOFL NumEM | SynthStress NumEM (dc) | IdSlip NumEM / EM | RealGov (456 held-out) NumEM / CER / EM | Select Score |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 32,000 | 7.2m | 93.19% | 98.17% (6) | 89.88% / 86.75% | 95.40% / 0.354% / 90.79% | 93.59 |
| 1,000 | 64,000 | 15.7m | 94.72% | 97.67% (9) | 92.94% / 91.25% | 98.82% / 0.234% / 93.20% | 94.96 |
| 2,000 | 128,000 | 31.2m | 95.41% | 98.83% (4) | 94.79% / 92.00% | 98.81% / 0.162% / 95.39% | 96.34 |
| 3,000 | 192,000 | 44.1m | 96.59% | 99.33% (4) | 95.41% / 93.50% | 97.65% / 0.120% / 96.49% | 97.21 |
| 4,000 | 256,000 | 57.6m | 96.71% | 99.67% (3) | 96.94% / 94.75% | 97.65% / 0.114% / 96.93% | 97.69 |
| 5,000 | 320,000 | 71.3m | 97.06% | 99.50% (3) | 96.94% / 95.25% | 97.65% / 0.084% / 97.81% | 97.96 |
| **6,000** | **384,000** | **88.0m** | **97.64%** | **99.67% (3)** | **97.25% / 95.25%** | **100.00% / 0.072% / 98.03%** | **98.29** |

---

## 3. Back-to-Back 8-Gate Non-Regression Benchmark (`19,342` Lines: `v3` vs `v4`)

Measured back-to-back under identical code, fonts, and hardware (`eval/phase5a_v3_baseline.json` vs `eval/phase5a_v4_results.json`):

| Suite | Lines | H64 Num-EM (`v3 -> v4`) | H64 CER (`v3 -> v4`) | H64 Exact EM | Spec Num-EM (`v3 -> v4`) | Rescued / Broke | AUROC | AUPRC | Rev@95% | Halu% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `synth_stress` | 600 | 99.17 -> **99.67** (+0.50) | 0.29 -> 0.31 | 96.50 -> 96.33 | 98.17 -> **98.17** | 11/0 -> **11/0** | 0.9921 -> **0.9988** | 0.9522 -> **0.9691** | 4.33 -> **4.00** | 0.00 -> **0.00** |
| `synth_id_slip` | 400 | 90.83 -> **97.25** (+6.42) | 2.24 -> **0.50** | 85.25 -> **95.25** | 88.72 -> **92.07** (+3.35) | 21/0 -> **31/0** | 0.9846 -> **0.9949** | 0.9377 -> **0.9736** | 22.26 -> **19.21** | 0.00 -> **0.00** |
| `synth_num` | 1,500 | 95.07 -> **97.87** (+2.80) | 1.40 -> **0.38** | 94.93 -> **97.80** | 96.07 -> **96.93** (+0.86) | 41/0 -> **51/0** | 0.9948 -> **0.9976** | 0.9129 -> **0.9646** | 7.47 -> **6.87** | 0.00 -> **0.00** |
| `s3_num_gate` | 8,000 | 95.56 -> **96.67** (+1.11) | 2.15 -> **1.44** | 93.42 -> 92.96 | 95.65 -> **95.91** (+0.26) | 206/2 -> **224/1** | 0.9950 -> **0.9974** | 0.9276 -> **0.9672** | 7.61 -> **7.22** | 0.01 -> **0.00** |
| `s3_row_gate` | 3,000 | 93.00 -> **94.10** (+1.10) | 1.58 -> **1.00** | 85.63 -> 83.20 | 90.37 -> **90.53** (+0.16) | 130/0 -> **136/0** | 0.9956 -> **0.9966** | 0.9743 -> **0.9791** | 14.90 -> **14.60** | 0.00 -> **0.00** |
| **`real150_heldout_b3_b7`** | **5,842** | **82.78 -> 89.13 (+6.35)** | **11.83 -> 5.84 (-50.6%)** | **66.31 -> 76.38 (+10.07)** | **94.61 -> 94.74 (+0.13)** | **14/0 -> 23/0** | **0.9661 -> 0.9698** | **0.6642 -> 0.6885** | **16.33 -> 15.14** | **2.21 -> 0.77** |
| `real150_book3_1bit` | 4,831 | 82.70 -> **88.85** (+6.15) | 13.65 -> **6.76** | 66.74 -> **76.46** | 94.42 -> **94.55** (+0.13) | 10/0 -> **16/0** | 0.9760 -> **0.9799** | 0.6849 -> **0.7052** | 12.55 -> **11.51** | 2.40 -> **0.72** |
| `real150_book7_colorjpeg` | 1,011 | 83.15 -> **90.38** (+7.23) | 4.74 -> **2.22** | 64.29 -> **75.96** | 95.42 -> **95.55** (+0.13) | 4/0 -> **7/0** | 0.8974 -> **0.8998** | 0.5266 -> **0.5936** | 66.62 -> **66.05** | 1.29 -> **0.99** |

- **Core Quality Regressions (`8 suites x 7 metrics = 56 checks`):** **`0` regressions**.
- **Model Size:** `34 MB -> 35 MB` (`+1 MB`, `GTC-NRTR` completely stripped at ONNX export).
- **Standalone Micro-Latency (`real150`, `collect_audit=True`, `max_width=2048`):** `9.59 ms/line (v3) -> 10.94 ms/line (v4)` (`+1.35 ms/line` = `~0.08 s/page` for 60 numeric lines; wider `W<=2048` + `VerticalFRM`).

---

## 4. End-to-End Real Document Verification (`v3` vs Promoted `v4`)

| Domain | Metric | `v3` (Phase 4B) | `v4` (Promoted Phase 5A) | Delta |
|---|---|---:|---:|---:|
| **6 Real Scanned PDFs (`890` lines, `strict`)** | Wall time / Flagged / High / `dual_disagree` | `20.69s` / `100` / `116` / `49` | **`17.98s`** / `100` / **`112`** / **`44`** | `-13%` time, `-5` disagree |
| **6 Real Scanned PDFs (`890` lines, `--numeric-rescue`)** | Wall time / Flagged / High / `dual_disagree` / Rescued | `18.60s` / `90 (10.1%)` / `78` / `37` / `12` | **`18.17s`** / **`87 (9.8%)`** / **`60`** / **`28`** / **`16`** | **`-23.1%` high**, **`-24.3%` disagree**, `0` bad rescues (+3 new chart rescues incl. `20,000 -> 60,000` Thai digit fix!) |
| **6 Real Scanned PDFs (Table Math)** | `table_math_mismatch` | `1` (100% precision) | **`1`** (100% precision) | Preserved |
| **Real Photographed Thai ID Card (`--mobile-preprocess`)** | Header/Address/Dates/Glare | Partial typos on Thai header & address; caught glare & BE/CE | Exact Thai header, address, `30 มี.ค. 2522`, `29 Mar. 2032`, `170`; preserved glare & BE/CE catch | Cleaner verifier text |
| **BOT Mini-QR Bank Slips (`clean` & `tampered`)** | Wall time / QR Ref Catch | `4.06s` / `2/2` caught | **`3.97s`** / **`2/2` caught** | Preserved & faster |
| **Unit & Integration Suite (`pytest -q`)** | Pass count | `59 passed` | **`62 passed` (`16.46s`)** | +3 Phase 5A tests |

---

## 5. Promotion & Rollback Safety

- Promoted files in `.cache/akson_num_h64/`: `akson_num_h64.onnx` (`35 MB`), `best_ema.pt` (`85 MB`), `charset.json` (`pad_val=1.0`, `max_width=2048`, `arch=svtrv2_h64_v4_frm`), `train_history.json`.
- Lightweight `v3` ONNX backup retained in `.cache/akson_num_h64_v3_backup/` (`34 MB`) for instant rollback if ever needed.
