# Pruksa-OCR Benchmarks

[← Back to README](README.md)

All leaderboard numbers on this page are measured on all **415 real Thai pages** of the official public [`iapp/OpenThaiOCR-Bench-v1`](https://huggingface.co/datasets/iapp/OpenThaiOCR-Bench-v1) benchmark (`5` document categories: Royal Gazette, Thai Parliament Budget PDFs, Old Books, ThaiOCRBench, OCR104), scored with the **official `ocrbench_score.py`** against all **36 published Thai AI Leaderboard models**.

- Strictly read-only external benchmark (never trained on).
- Machine-readable results: [`eval/openthaibench_v1_results.json`](eval/openthaibench_v1_results.json)
- Runner & chart scripts: [`eval/run_openthaibench.py`](eval/run_openthaibench.py), [`tools/plot_openthaibench.py`](tools/plot_openthaibench.py)

---

- [1. Overall Accuracy (415 Pages)](#1-overall-accuracy-415-pages)
- [2. ThaiOCRBench (195 Real Thai Pages)](#2-thaiocrbench-195-real-thai-pages)
- [3. Thai Parliament Budget PDFs & Numeric Accuracy (54 Pages)](#3-thai-parliament-budget-pdfs--numeric-accuracy-54-pages)
- [4. Per-Category Breakdown: Royal Gazette, Old Books & OCR104](#4-per-category-breakdown-royal-gazette-old-books--ocr104)
- [5. Engineering Progression & CPU Speed](#5-engineering-progression--cpu-speed)
- [6. Paired Bootstrap 95% Confidence Intervals](#6-paired-bootstrap-95-confidence-intervals)
- [7. Full Leaderboard Table (Top 25)](#7-full-leaderboard-table-top-25)

---

## 1. Overall Accuracy (415 Pages)

**Pruksa-OCR** (`PP-DocLayoutV4 + D²RO`, CPU ONNX, `1.24 s/page`, `$0` API) ranks **#11 / 37 overall (`87.45%`)** and **#1 among all CPU / System OCR engines** (`+4.35 pp` ahead of Windows OneOCR, `+5.46 pp` ahead of Apple Vision, `+6.96 pp` ahead of Google Cloud Vision, `+11.79 pp` ahead of PaddleOCR).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/overall_dark.png">
  <img alt="OpenThaiOCR-Bench-v1 Overall Thai OCR Accuracy (415 Pages)" src="assets/charts/overall_light.png" width="100%">
</picture>

---

## 2. ThaiOCRBench (195 Real Thai Pages)

Covers diverse real-world Thai documents, brochures, posters, forms, receipts, infographics, and skewed mobile photos. Pruksa-OCR reaches **`92.76%`** on CPU — ahead of **`Muse Spark 1.3` (`92.10%`)**, **`Typhoon OCR V2 2B` (`91.93%`)**, **`Apple Vision` (`89.15%`)**, **`Gemini 2.5 Flash` (`89.12%`)**, and **`Google Cloud Vision` (`85.97%`)**, and within `0.15 pp` of `OpenThai2.2-OCR-Markdown` (`92.91%`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/thaiocrbench_dark.png">
  <img alt="ThaiOCRBench 195 Pages Accuracy Comparison" src="assets/charts/thaiocrbench_light.png" width="100%">
</picture>

---

## 3. Thai Parliament Budget PDFs & Numeric Accuracy (54 Pages)

Dense multi-column financial tables packed with Thai/Arabic numerals, commas, and decimal points.
- With `--reading-order rows`, Pruksa-OCR ranks **#1 / 37 overall on Budget PDFs (`78.31%`)**, edging out `GPT-6.2 Astra` (`77.75%`), `GPT-6.2 Sol` (`77.56%`), and `Gemini 4 Argon` (`77.15%`).
- On **Budget Strict Numeric Accuracy** (`0-9`, `๐-๙`, `.`, `,`), Pruksa-OCR ranks **#2 / 37 (`86.71%`)** — ahead of every LLM and VLM on the entire leaderboard.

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
  <img alt="Pruksa-OCR Engineering Progression" src="assets/charts/progression_light.png" width="100%">
</picture>

| Stage (`CPU ONNX`, `$0` API) | Overall | Rank / 37 | Gazette (47) | Budget (54) | Old Books (61) | ThaiOCRBench (195) | OCR104 (58) | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`V3 + rows`) | `82.51%` | #19 | `92.86%` | `75.33%` | `66.41%` | `82.73%` | `95.21%` | `1.52 s/pg` |
| + Diacritic Absorption & Orphan Blocks | `85.44%` | #14 | `94.01%` | `77.76%` | `77.52%` | `82.43%` | `95.47%` | `1.28 s/pg` |
| + Orientation, Tilted Sort & Layout Order (`V3`) | `87.10%` | #11 | `94.15%` | `74.48%` | **`78.85%`** | `91.62%` | `96.38%` | `1.30 s/pg` |
| **Pruksa-OCR 1.0 Default (`PP-DocLayoutV4 D²RO`)** | **`87.45%`** | **#11** | **`94.68%`** | `74.94%` | `78.49%` | **`92.76%`** | **`96.38%`** | **`1.24 s/pg`** |
| Pruksa-OCR 1.0 (`--reading-order rows`) | `86.95%` | #12 | **`94.68%`** | **`78.31%` (#1)** | `78.39%` | `86.97%` | **`96.38%`** | **`1.24 s/pg`** |

---

## 6. Paired Bootstrap 95% Confidence Intervals

Computed by official `ocrbench_score.py --ref akson_best` (`1,000` paired bootstrap resamples across all 415 pages; positive `Δ` means **Pruksa-OCR V4+D²RO** has lower CER / higher accuracy):

| Engine | Type | Overall Acc | Δ vs Pruksa-OCR | 95% Bootstrap CI | Verdict |
|---|---|---:|---:|---|---|
| `OpenThai2.2-OCR-Markdown` | Open VLM | `88.60%` | `-1.15 pp` | `[-1.84, -0.47]` | OpenThai2.2 MD higher |
| `Gemma 4 31B` | Open VLM | `88.39%` | `-0.94 pp` | `[-1.95, +0.04]` | **Statistical tie** |
| `Gemini 3.1 Pro (preview)` | Paid API | `87.99%` | `-0.54 pp` | `[-2.02, +0.90]` | **Statistical tie** |
| **`Pruksa-OCR 1.0 (V4+D²RO)`** | **CPU ONNX** | **`87.45%`** | `0.00 pp` | — | **Reference (#1 CPU)** |
| `Typhoon OCR V2 2B` | Open VLM | `87.10%` | `+0.34 pp` | `[-0.60, +1.35]` | Pruksa-OCR ahead (tie) |
| `P220-ThaiOCR-9B` | Open VLM | `86.51%` | `+0.94 pp` | `[-0.30, +2.18]` | Pruksa-OCR ahead (tie) |
| `OpenThai2.2-OCR-Text` | Open VLM | `85.71%` | **`+1.74 pp`** | `[+0.50, +3.13]` | **Pruksa-OCR wins (p < 0.05)** |
| `OvisOCR3` | Open VLM | `85.43%` | **`+2.02 pp`** | `[+0.67, +3.37]` | **Pruksa-OCR wins (p < 0.05)** |
| `Gemini 2.5 Flash` | Paid API | `84.98%` | **`+2.47 pp`** | `[+1.07, +3.84]` | **Pruksa-OCR wins (p < 0.05)** |
| `Pathumma Vision 3.0 preview` | Open VLM | `84.97%` | **`+2.48 pp`** | `[+0.71, +4.35]` | **Pruksa-OCR wins (p < 0.05)** |
| `dots.mocr` | Open VLM | `83.15%` | **`+4.30 pp`** | `[+2.47, +6.23]` | **Pruksa-OCR wins (p < 0.05)** |
| `OneOCR (Windows)` | CPU / System | `83.10%` | **`+4.35 pp`** | `[+2.05, +6.71]` | **Pruksa-OCR wins (p < 0.05)** |
| `Typhoon OCR V2 0.8B` | Open VLM | `82.14%` | **`+5.31 pp`** | `[+3.39, +7.40]` | **Pruksa-OCR wins (p < 0.05)** |
| `Apple Vision (macOS)` | CPU / System | `81.99%` | **`+5.46 pp`** | `[+3.97, +6.95]` | **Pruksa-OCR wins (p < 0.05)** |
| `Google Cloud Vision` | Paid API | `80.49%` | **`+6.96 pp`** | `[+5.46, +8.55]` | **Pruksa-OCR wins (p < 0.05)** |
| `PaddleOCR` | CPU / System | `75.66%` | **`+11.79 pp`** | — | **Pruksa-OCR wins** |
| `Tesseract (tha+eng)` | CPU / System | `70.90%` | **`+16.55 pp`** | — | **Pruksa-OCR wins** |

---

## 7. Full Leaderboard Table (Top 25)

| # | Engine | Type | Overall | Gazette (47) | Budget (54) | Budget Num | Old Books (61) | ThaiOCRBench (195) | OCR104 (58) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | GPT-6.2 Sol | Paid API | `90.63` | `95.45` | `77.56` | `86.48` | `83.47` | `96.69` | `100.00` |
| 2 | Gemini 3.8 Flash | Paid API | `90.57` | `95.45` | `76.35` | `85.86` | `85.58` | `95.91` | `99.56` |
| 3 | Gemini 4 Argon | Paid API | `90.57` | `95.48` | `77.15` | `86.35` | `83.67` | `96.53` | `100.00` |
| 4 | GPT-6.2 Astra | Paid API | `90.56` | `95.47` | `77.75` | `86.37` | `83.72` | `96.20` | `99.68` |
| 5 | GPT-6.1 Terra | Paid API | `90.14` | `95.37` | `76.00` | `86.42` | `84.03` | `95.95` | `99.35` |
| 6 | Muse Spark 1.3 | Paid API | `89.69` | `95.43` | `76.31` | `86.28` | `85.16` | `92.10` | `99.45` |
| 7 | OpenThai2.2-OCR-Markdown | Open VLM | `88.60` | `95.79` | `76.99` | `83.95` | `80.60` | `92.91` | `96.71` |
| 8 | Gemma 4 31B | Open VLM | `88.39` | `95.05` | `74.64` | `86.29` | `81.18` | `94.88` | `96.19` |
| 9 | Muse Glimmer 30B | Open VLM | `88.10` | `94.97` | `76.43` | `85.72` | `82.74` | `88.34` | `98.00` |
| 10 | Gemini 3.1 Pro (preview) | Paid API | `87.99` | `95.47` | `66.16` | `74.70` | `83.01` | `95.88` | `99.43` |
| **11** | **Pruksa-OCR 1.0 (V4+D²RO)** | **CPU ONNX** | **`87.45`** | **`94.68`** | **`74.94`** | **`84.67`** | **`78.49`** | **`92.76`** | **`96.38`** |
| 12 | Typhoon OCR V2 2B | Open VLM | `87.10` | `92.94` | `75.30` | `85.72` | `79.40` | `91.93` | `95.95` |
| — | **Pruksa-OCR 1.0 (V4+rows)** | **CPU ONNX** | **`86.95`** | **`94.68`** | **`78.31`** | **`86.71`** | **`78.39`** | **`86.97`** | **`96.38`** |
| 13 | P220-ThaiOCR-9B | Open VLM | `86.51` | `94.56` | `76.22` | `84.04` | `77.97` | `85.74` | `98.04` |
| 14 | OpenThai2.2-OCR-Text | Open VLM | `85.71` | `95.26` | `76.12` | `85.13` | `81.58` | `84.27` | `91.33` |
| 15 | OvisOCR3 | Open VLM | `85.43` | `95.16` | `75.51` | `83.74` | `79.88` | `85.84` | `90.76` |
| 16 | Gemini 2.5 Flash | Paid API | `84.98` | `94.38` | `61.46` | `72.42` | `80.27` | `89.12` | `99.68` |
| 17 | Pathumma Vision 3.0 preview | Open VLM | `84.97` | `94.76` | `70.58` | `74.35` | `81.57` | `86.09` | `91.85` |
| 18 | dots.mocr | Open VLM | `83.15` | `94.67` | `77.03` | `86.01` | `78.73` | `78.66` | `86.64` |
| 19 | OneOCR (Windows) | CPU / System | `83.10` | `95.41` | `77.10` | `87.56` | `81.40` | `82.01` | `79.59` |
| 20 | Typhoon OCR V2 0.8B | Open VLM | `82.14` | `90.88` | `69.37` | `78.72` | `77.44` | `86.13` | `86.89` |
| 21 | Apple Vision (macOS) | CPU / System | `81.99` | `89.34` | `53.23` | `57.53` | `81.00` | `89.15` | `97.21` |
| 22 | Qwen3-VL-8B-Instruct | Open VLM | `80.99` | `92.56` | `71.42` | `78.11` | `67.70` | `78.87` | `94.38` |
| 23 | Google Cloud Vision | Paid API | `80.49` | `88.16` | `56.59` | `70.25` | `76.15` | `85.97` | `95.56` |
| 24 | PaddleOCR | CPU / System | `75.66` | `85.79` | `71.13` | `70.35` | `55.68` | `75.73` | `89.98` |
| 25 | Tesseract (tha+eng) | CPU / System | `70.90` | `79.85` | `61.43` | `65.52` | `53.36` | `74.92` | `84.91` |

---

## Reproducing the Charts

```bash
# Run official 415-page benchmark (requires local copy of iapp/OpenThaiOCR-Bench-v1 in .cache/openthaibench_v1)
python -m eval.run_openthaibench --layout-model v4 --reading-order layout

# Regenerate all 10 Light & Dark PNG charts
python tools/plot_openthaibench.py --results eval/openthaibench_v1_results.json --out assets/charts
```
