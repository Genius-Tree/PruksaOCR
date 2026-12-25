# PruksaOCR Benchmarks

[← Back to README](README.md)

All leaderboard numbers on this page are measured on all **415 real Thai pages** of the official public [`iapp/OpenThaiOCR-Bench-v1`](https://huggingface.co/datasets/iapp/OpenThaiOCR-Bench-v1) benchmark (`5` document categories: Royal Gazette, Thai Parliament Budget PDFs, Old Books, ThaiOCRBench, OCR104), scored with the **official `ocrbench_score.py`** against all **36 published Thai AI Leaderboard models**.

- Strictly read-only external benchmark (never trained on).
- PruksaOCR: measured on 2026-12-25 at commit `865e213`, with default settings and the published weights only. The 1.0 release of 2026-12-08 scored `87.45%`; what changed since is in the [Phase 6](docs/phase6-thai-accuracy-report.md) and [Phase 7](docs/phase7-accuracy-report.md) reports.
- For the last round of page rules (Phase 7), 199 of the 415 pages were opened to look for faults, and the other 216 were only scored. The rules lowered the error from 10.31 to 9.35 on the opened pages and from 10.67 to 10.34 on the others, so part of the gain comes from pages that were looked at.
- Machine-readable results: [`eval/openthaibench_v1_results.json`](eval/openthaibench_v1_results.json)
- Runner & chart scripts: [`eval/run_openthaibench.py`](eval/run_openthaibench.py), [`tools/plot_openthaibench.py`](tools/plot_openthaibench.py)

---

- [1. Overall Accuracy (415 Pages)](#1-overall-accuracy-415-pages)
- [2. ThaiOCRBench (195 Real Thai Pages)](#2-thaiocrbench-195-real-thai-pages)
- [3. Thai Parliament Budget PDFs & Numeric Accuracy (54 Pages)](#3-thai-parliament-budget-pdfs--numeric-accuracy-54-pages)
- [4. Per-Category Breakdown: Royal Gazette, Old Books & OCR104](#4-per-category-breakdown-royal-gazette-old-books--ocr104)
- [5. Engineering Progression & CPU Speed](#5-engineering-progression--cpu-speed)
- [6. Paired Bootstrap 95% Confidence Intervals](#6-paired-bootstrap-95-confidence-intervals)
- [7. Leaderboard Table (Top 25, PaddleOCR and Tesseract)](#7-leaderboard-table-top-25-paddleocr-and-tesseract)

---

## 1. Overall Accuracy (415 Pages)

**PruksaOCR** (`PP-DocLayoutV4 + D²RO`, CPU ONNX, `$0` API) ranks **#6 / 37 overall (`89.99%`)** and **#1 among all CPU / System OCR engines** (`+6.89 pp` ahead of Windows OneOCR, `+8.01 pp` ahead of Apple Vision, `+9.50 pp` ahead of Google Cloud Vision, `+14.33 pp` ahead of PaddleOCR). The five engines ahead of it are paid APIs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/overall_dark.png">
  <img alt="OpenThaiOCR-Bench-v1 Overall Thai OCR Accuracy (415 Pages)" src="assets/charts/overall_light.png" width="100%">
</picture>

---

## 2. ThaiOCRBench (195 Real Thai Pages)

Covers diverse real-world Thai documents, brochures, posters, forms, receipts, infographics, and skewed mobile photos. PruksaOCR reaches **`95.58%`** on CPU — ahead of **`Gemma 4 31B` (`94.88%`)**, **`OpenThai2.2-OCR-Markdown` (`92.91%`)**, **`Muse Spark 1.3` (`92.10%`)**, **`Typhoon OCR V2 2B` (`91.93%`)** and **`Apple Vision` (`89.15%`)**, and within `0.30 pp` of `Gemini 3.1 Pro` (`95.88%`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/thaiocrbench_dark.png">
  <img alt="ThaiOCRBench 195 Pages Accuracy Comparison" src="assets/charts/thaiocrbench_light.png" width="100%">
</picture>

---

## 3. Thai Parliament Budget PDFs & Numeric Accuracy (54 Pages)

Dense multi-column financial tables packed with Thai/Arabic numerals, commas, and decimal points.
- With `--reading-order rows`, PruksaOCR ranks **#1 / 37 overall on Budget PDFs (`79.75%`)**, ahead of `GPT-6.2 Astra` (`77.75%`), `GPT-6.2 Sol` (`77.56%`), and `Gemini 4 Argon` (`77.15%`).
- On **Budget Strict Numeric Accuracy** (`0-9`, `๐-๙`, `.`, `,`), PruksaOCR with `--reading-order rows` ranks **#2 / 37 (`87.32%`)** behind OneOCR (`87.56%`) — ahead of every LLM and VLM on the entire leaderboard. The default order reaches `76.61%` overall and `86.02%` numeric.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/budget_dark.png">
  <img alt="Thai Parliament Budget PDFs Overall and Numeric Accuracy" src="assets/charts/budget_light.png" width="100%">
</picture>

---

## 4. Per-Category Breakdown: Royal Gazette, Old Books & OCR104

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/per_set_grid_dark.png">
  <img alt="Per-Category Breakdown: Royal Gazette, Old Books, and OCR104" src="assets/charts/per_set_grid_light.png" width="100%">
</picture>

---

## 5. Engineering Progression & CPU Speed

Measured across all 415 pages on Apple Silicon CPU (`ONNX Runtime`, `$0` API, zero VLM):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/progression_dark.png">
  <img alt="PruksaOCR Engineering Progression" src="assets/charts/progression_light.png" width="100%">
</picture>

| Stage (`CPU ONNX`, `$0` API) | Overall | Rank / 37 | Gazette (47) | Budget (54) | Old Books (61) | ThaiOCRBench (195) | OCR104 (58) | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`V3 + rows`) | `82.51%` | #19 | `92.86%` | `75.33%` | `66.41%` | `82.73%` | `95.21%` | `1.52 s/pg` |
| + Diacritic Absorption & Orphan Blocks | `85.44%` | #14 | `94.01%` | `77.76%` | `77.52%` | `82.43%` | `95.47%` | `1.28 s/pg` |
| + Orientation, Tilted Sort & Layout Order (`V3`) | `87.10%` | #12 | `94.15%` | `74.48%` | `78.85%` | `91.62%` | `96.38%` | `1.30 s/pg` |
| PruksaOCR 1.0 Default (`PP-DocLayoutV4 D²RO`) | `87.45%` | #11 | `94.68%` | `74.94%` | `78.49%` | `92.76%` | `96.38%` | `1.24 s/pg` |
| PruksaOCR 1.0 (`--reading-order rows`) | `86.95%` | #12 | `94.68%` | `78.31%` | `78.39%` | `86.97%` | `96.38%` | `1.24 s/pg` |
| **PruksaOCR now, default** (Thai language model, page rules, photos flattened) | **`89.99%`** | **#6** | **`95.39%`** | `76.61%` | **`83.78%`** | **`95.58%`** | **`98.60%`** | about `1.6 s/pg` |
| PruksaOCR now (`--reading-order rows`) | `89.27%` | #7 | `95.39%` | **`79.75%` (#1)** | `83.42%` | `89.17%` | `98.60%` | about `1.6 s/pg` |

The speeds of the first five rows were taken on 2026-12-08. The last two are from the [Phase 6 report](docs/phase6-thai-accuracy-report.md): 16 benchmark pages took `1.60 s` each, with other programs running on the machine. Timed side by side on 32 benchmark pages, version 1.0 and the current code need the same processor time (`7.26 s` and `7.35 s` per page on one thread). A photo that has to be flattened takes longer, about `2.7 s`.

---

## 6. Paired Bootstrap 95% Confidence Intervals

Computed by official `ocrbench_score.py --ref` (`10,000` paired bootstrap resamples across all 415 pages; positive `Δ` means **PruksaOCR** has lower CER / higher accuracy). A tie means the interval includes zero:

| Engine | Type | Overall Acc | Δ vs PruksaOCR | 95% Bootstrap CI | Verdict |
|---|---|---:|---:|---|---|
| `GPT-6.2 Sol` | Paid API | `90.63%` | `-0.64 pp` | `[-1.25, -0.04]` | GPT-6.2 Sol higher (p < 0.05) |
| `Gemini 3.8 Flash` | Paid API | `90.57%` | `-0.58 pp` | `[-1.10, -0.06]` | Gemini 3.8 Flash higher (p < 0.05) |
| `Gemini 4 Argon` | Paid API | `90.57%` | `-0.57 pp` | `[-1.10, -0.05]` | Gemini 4 Argon higher (p < 0.05) |
| `GPT-6.2 Astra` | Paid API | `90.56%` | `-0.57 pp` | `[-1.16, +0.01]` | **Statistical tie** |
| `GPT-6.1 Terra` | Paid API | `90.14%` | `-0.15 pp` | `[-0.83, +0.56]` | **Statistical tie** |
| **`PruksaOCR (default)`** | **CPU ONNX** | **`89.99%`** | `0.00 pp` | — | **Reference (#1 CPU)** |
| `Muse Spark 1.3` | Paid API | `89.69%` | `+0.30 pp` | `[-0.33, +0.97]` | **Statistical tie** |
| `OpenThai2.2-OCR-Markdown` | Open VLM | `88.60%` | **`+1.39 pp`** | `[+0.58, +2.37]` | **PruksaOCR wins (p < 0.05)** |
| `Gemma 4 31B` | Open VLM | `88.39%` | **`+1.60 pp`** | `[+0.87, +2.41]` | **PruksaOCR wins (p < 0.05)** |
| `Muse Glimmer 30B` | Open VLM | `88.10%` | **`+1.90 pp`** | `[+1.15, +2.70]` | **PruksaOCR wins (p < 0.05)** |
| `Gemini 3.1 Pro (preview)` | Paid API | `87.99%` | **`+2.00 pp`** | `[+0.75, +3.34]` | **PruksaOCR wins (p < 0.05)** |
| `Typhoon OCR V2 2B` | Open VLM | `87.10%` | **`+2.89 pp`** | `[+1.83, +4.11]` | **PruksaOCR wins (p < 0.05)** |
| `P220-ThaiOCR-9B` | Open VLM | `86.51%` | **`+3.49 pp`** | `[+2.56, +4.56]` | **PruksaOCR wins (p < 0.05)** |
| `OpenThai2.2-OCR-Text` | Open VLM | `85.71%` | **`+4.28 pp`** | `[+2.96, +5.81]` | **PruksaOCR wins (p < 0.05)** |
| `OvisOCR3` | Open VLM | `85.43%` | **`+4.56 pp`** | `[+3.46, +5.76]` | **PruksaOCR wins (p < 0.05)** |
| `Gemini 2.5 Flash` | Paid API | `84.98%` | **`+5.01 pp`** | `[+3.77, +6.31]` | **PruksaOCR wins (p < 0.05)** |
| `Pathumma Vision 3.0 preview` | Open VLM | `84.97%` | **`+5.02 pp`** | `[+3.43, +6.80]` | **PruksaOCR wins (p < 0.05)** |
| `dots.mocr` | Open VLM | `83.15%` | **`+6.85 pp`** | `[+5.20, +8.64]` | **PruksaOCR wins (p < 0.05)** |
| `OneOCR (Windows)` | CPU / System | `83.10%` | **`+6.89 pp`** | `[+4.83, +9.12]` | **PruksaOCR wins (p < 0.05)** |
| `Typhoon OCR V2 0.8B` | Open VLM | `82.14%` | **`+7.85 pp`** | `[+5.85, +10.06]` | **PruksaOCR wins (p < 0.05)** |
| `Apple Vision (macOS)` | CPU / System | `81.99%` | **`+8.01 pp`** | `[+6.53, +9.49]` | **PruksaOCR wins (p < 0.05)** |
| `Google Cloud Vision` | Paid API | `80.49%` | **`+9.50 pp`** | `[+7.94, +11.16]` | **PruksaOCR wins (p < 0.05)** |
| `PaddleOCR` | CPU / System | `75.66%` | **`+14.33 pp`** | `[+12.80, +15.91]` | **PruksaOCR wins (p < 0.05)** |
| `Tesseract (tha+eng)` | CPU / System | `70.90%` | **`+19.10 pp`** | `[+17.02, +21.24]` | **PruksaOCR wins (p < 0.05)** |

---

## 7. Leaderboard Table (Top 25, PaddleOCR and Tesseract)

| # | Engine | Type | Overall | Gazette (47) | Budget (54) | Budget Num | Old Books (61) | ThaiOCRBench (195) | OCR104 (58) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | GPT-6.2 Sol | Paid API | `90.63` | `95.45` | `77.56` | `86.48` | `83.47` | `96.69` | `100.00` |
| 2 | Gemini 3.8 Flash | Paid API | `90.57` | `95.45` | `76.35` | `85.86` | `85.58` | `95.91` | `99.56` |
| 3 | Gemini 4 Argon | Paid API | `90.57` | `95.48` | `77.15` | `86.35` | `83.67` | `96.53` | `100.00` |
| 4 | GPT-6.2 Astra | Paid API | `90.56` | `95.47` | `77.75` | `86.37` | `83.72` | `96.20` | `99.68` |
| 5 | GPT-6.1 Terra | Paid API | `90.14` | `95.37` | `76.00` | `86.42` | `84.03` | `95.95` | `99.35` |
| **6** | **PruksaOCR (default)** | **CPU ONNX** | **`89.99`** | **`95.39`** | **`76.61`** | **`86.02`** | **`83.78`** | **`95.58`** | **`98.60`** |
| 7 | Muse Spark 1.3 | Paid API | `89.69` | `95.43` | `76.31` | `86.28` | `85.16` | `92.10` | `99.45` |
| — | **PruksaOCR (`--reading-order rows`)** | **CPU ONNX** | **`89.27`** | **`95.39`** | **`79.75`** | **`87.32`** | **`83.42`** | **`89.17`** | **`98.60`** |
| 8 | OpenThai2.2-OCR-Markdown | Open VLM | `88.60` | `95.79` | `76.99` | `83.95` | `80.60` | `92.91` | `96.71` |
| 9 | Gemma 4 31B | Open VLM | `88.39` | `95.05` | `74.64` | `86.29` | `81.18` | `94.88` | `96.19` |
| 10 | Muse Glimmer 30B | Open VLM | `88.10` | `94.97` | `76.43` | `85.72` | `82.74` | `88.34` | `98.00` |
| 11 | Gemini 3.1 Pro (preview) | Paid API | `87.99` | `95.47` | `66.16` | `74.70` | `83.01` | `95.88` | `99.43` |
| 12 | Typhoon OCR V2 2B | Open VLM | `87.10` | `92.94` | `75.30` | `85.72` | `79.40` | `91.93` | `95.95` |
| 13 | P220-ThaiOCR-9B | Open VLM | `86.51` | `94.56` | `76.22` | `84.04` | `77.97` | `85.74` | `98.04` |
| 14 | OpenThai2.2-OCR-Text | Open VLM | `85.71` | `95.26` | `76.12` | `85.13` | `81.58` | `84.27` | `91.33` |
| 15 | OvisOCR3 | Open VLM | `85.43` | `95.16` | `75.51` | `83.74` | `79.88` | `85.84` | `90.76` |
| 16 | Gemini 2.5 Flash | Paid API | `84.98` | `94.38` | `61.46` | `72.42` | `80.27` | `89.12` | `99.68` |
| 17 | Pathumma Vision 3.0 preview | Open VLM | `84.97` | `94.76` | `70.58` | `74.35` | `81.57` | `86.09` | `91.85` |
| 18 | dots.mocr | Open VLM | `83.15` | `94.67` | `77.03` | `86.01` | `78.73` | `78.66` | `86.64` |
| 19 | OneOCR (Windows) | CPU / System | `83.10` | `95.41` | `77.10` | `87.56` | `81.40` | `82.01` | `79.59` |
| 20 | Typhoon OCR V2 0.8B | Open VLM | `82.14` | `90.88` | `69.37` | `78.72` | `77.44` | `86.13` | `86.89` |
| 21 | Apple Vision (macOS) | CPU / System | `81.99` | `89.34` | `53.23` | `57.53` | `81.00` | `89.15` | `97.21` |
| 22 | Typhoon OCR 7B v1 | Open VLM | `81.18` | `89.54` | `67.36` | `72.12` | `81.24` | `70.69` | `97.07` |
| 23 | Pathumma Vision 3.0.0-re | Open VLM | `81.11` | `90.89` | `60.85` | `76.73` | `82.82` | `74.68` | `96.33` |
| 24 | Qwen3-VL-8B-Instruct | Open VLM | `80.99` | `92.56` | `71.42` | `78.11` | `67.70` | `78.87` | `94.38` |
| 25 | Google Cloud Vision | Paid API | `80.49` | `88.16` | `56.59` | `70.25` | `76.15` | `85.97` | `95.56` |
| 30 | PaddleOCR | CPU / System | `75.66` | `85.79` | `71.13` | `70.35` | `55.68` | `75.73` | `89.98` |
| 33 | Tesseract (tha+eng) | CPU / System | `70.90` | `79.85` | `61.43` | `65.52` | `53.36` | `74.92` | `84.91` |

---

## Reproducing the Scores and Charts

With the optional numeric verifier (`--verifier akson_num_h64`, weights not included) the default reaches `90.04%`.

```bash
# Run official 415-page benchmark (requires local copy of iapp/OpenThaiOCR-Bench-v1 in .cache/openthaibench_v1)
python -m eval.run_openthaibench --verifier none --tag default                       # default settings
python -m eval.run_openthaibench --verifier none --tag rows --reading-order rows

# Score both with the scorer that comes with the dataset (pip install ftfy rapidfuzz numpy pyarrow huggingface_hub)
D=.cache/openthaibench_v1
python $D/ocrbench_score.py $D default=$D/akson_preds/default_rescue_md.jsonl rows=$D/akson_preds/rows_rescue_md.jsonl --ref default

# Regenerate all 10 Light & Dark PNG charts
python tools/plot_openthaibench.py --results eval/openthaibench_v1_results.json --out assets/charts
```
