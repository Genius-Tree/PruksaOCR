# Pruksa-OCR

**Verifiable, Zero-Hallucination Thai Document OCR on CPU ONNX** — built by [Genius-Tree](https://github.com/Genius-Tree) on top of the Apache-2.0 [AksonOCR-Lite](https://github.com/Remtir/AksonOCR-Lite) engine.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat-square)](pyproject.toml)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20%7C%20GPU-005CED?style=flat-square)](pyproject.toml)
[![OpenThaiOCR-Bench-v1](https://img.shields.io/badge/OpenThaiOCR--Bench--v1-87.45%25%20(%2311%2F37)-2ea44f?style=flat-square)](docs/phase5b-layout-v4-and-leaderboard-report.md)

Pruksa-OCR extends AksonOCR-Lite for **high-stakes Thai production documents** (scanned government/financial PDFs, multi-column reports, photographed Thai National ID cards, and Thai mobile bank transfer slips) while staying **100% Commercial-Open (Apache-2.0 / MIT)**, **CPU-only (~1.24 s/page, `$0` API)**, and **Zero-Hallucination** (grounded to pixel bounding boxes with localized error detection).

---

## Highlights

- **#1 CPU/System OCR on [`iapp/OpenThaiOCR-Bench-v1`](https://huggingface.co/datasets/iapp/OpenThaiOCR-Bench-v1) (`415` real Thai pages, `ocrbench_score.py` vs 36 official models):**
  - **`87.45%` overall (#11 / 37)** at **`1.24 s/page` on CPU** — statistically beating `OneOCR` (`+4.35 pp`), `dots.mocr` (`+4.30 pp`), `Gemini 2.5 Flash` (`+2.47 pp`), `Pathumma Vision 3.0` (`+2.48 pp`), `OvisOCR3` (`+2.02 pp`), `OpenThai2.2-OCR-Text` (`+1.74 pp`), `Apple Vision` (`+5.46 pp`), `Google Cloud Vision` (`+6.96 pp`), `PaddleOCR` (`+11.79 pp`), and `Tesseract` (`+16.55 pp`), while statistically tying `Gemini 3.1 Pro` (`87.99%`) and `Gemma 4 31B` (`88.39%`).
  - **`ThaiOCRBench`: `92.76%`** (ahead of `Typhoon OCR V2 2B 91.93%` and `Muse Spark 1.3 92.10%`).
  - **`Budget PDFs` (`--reading-order rows`): `78.31%` (#1 / 37)** and **`Budget Strict Numeric`: `86.71%` (#2 / 37)**.
- **PP-DocLayoutV4 (D²RO) + Thai Reading-Order & Orientation Engine:**
  - Apache-2.0 `PP-DocLayoutV4_onnx` (`1.5×` faster than V3 on CPU) with native dual-relation reading order (`--layout-model v4 --reading-order layout`, with `--layout-model v3` and `--reading-order rows` selectable).
  - DBNet floating Thai diacritic absorption & expansion (`ิ ี ึ ื ั ่ ้ ุ ู`) with ink-height protection for dense ID cards & tables.
  - Self-verifying `180°` page-flip consensus + tiny-crop orientation guard + tilted-photo line sorting + diagram column splitting.
- **5-Layer Verifiable Zero-Halu Audit Engine (`--audit`):**
  - Token-level CTC probability margins on digits (`0-9`, `๐-๙`), `.` and `,`, blank-spike drop detection, un-boxed ink-loss detection, deterministic Thai numeric syntax & 13-digit Mod-11 ID/BE-CE date verification, and 2D table arithmetic cross-checks (column/row totals, 7% VAT, `qty × price`, multi-page carry-over).
  - Optional secondary verifier support (`--verifier openthai22 | akson_num_h64 | triple`) and audited opt-in `--numeric-rescue`.
- **Hybrid Tables & Mobile/Slip Verification:**
  - OpenCV pixel-exact wired grids + Apache-2.0 `PP-TableMagic` (`SLANeXt` + `RT-DETR-L` cell detection) + empty-cell ink recovery + bar/pie chart disambiguation guard.
  - Opt-in `--mobile-preprocess` (4-point card/slip perspective rectification + chroma-preserving CIE L\*a\*b\* shadow flattening), specular glare detection, and cryptographic **BOT Slip-Verify Mini-QR & PromptPay EMVCo CRC16** cross-verification.

---

## Install

```bash
pip install git+https://github.com/Genius-Tree/pruksa-ocr
```

No PyTorch or PaddlePaddle installation is required at runtime — everything runs on `onnxruntime` (CPU or CUDA).

---

## Quick Start

### CLI (`pruksa-ocr` or `aksonocr`)

```bash
# Default: PP-DocLayoutV4 (D2RO reading order) -> Markdown
pruksa-ocr report.pdf --out out/

# Verifiable Zero-Halu Audit + Hybrid Tables + JSON telemetry
pruksa-ocr financial.pdf -f json -o out/ --table-model wired --cell-recovery --audit

# Row-major reading order (best for horizontal budget/ledger tables)
pruksa-ocr budget.pdf --reading-order rows --audit

# Photographed Thai National ID card / Mobile Bank Slip
pruksa-ocr id_card.jpg -f json -o out/ --mobile-preprocess --audit
pruksa-ocr bank_slip.png -f json -o out/ --audit

# Interactive HTML visual audit overlay
python tools/audit_preview.py financial.pdf:1-3 --out preview/ --verifier none
```

### Python API

```python
import aksonocr_lite

conv = aksonocr_lite.load(
    layout_model="v4",       # "v4" (PP-DocLayoutV4 D2RO, default) | "v3"
    reading_order="layout",  # "layout" | "rows" | "xycut"
    table_model="wired",     # "tatr" | "wired" | "slanext" | "slanet_det"
    audit=True,              # 5-layer zero-halu audit telemetry
)

for page in conv.convert("report.pdf"):
    print(page.markdown)
    print(page.audit_summary)
    for issue in page.audit_issues:
        print(issue.severity, issue.kind, issue.bbox, issue.message)
```

---

## Benchmarks (`iapp/OpenThaiOCR-Bench-v1`, 415 Pages)

| Configuration (CPU ONNX, `$0` API) | Overall | Rank / 37 | Gazette (47) | Budget (54) | OldBooks (61) | ThaiOCRBench (195) | OCR104 (58) | Speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Default: `V4 + D²RO` (`layout`)** | **`87.45%`** | **#11** | **`94.68%`** | `74.94%` | **`78.49%`** | **`92.76%`** | **`96.38%`** | **`1.24 s/pg`** |
| `V3 + layout` | `87.10%` | #11 | `94.15%` | `74.48%` | `78.85%` | `91.62%` | `96.38%` | `1.30 s/pg` |
| `V4 + rows` (`--reading-order rows`) | `86.95%` | #12 | `94.68%` | **`78.31%` (#1)** | `78.39%` | `86.97%` | `96.38%` | `1.24 s/pg` |

See detailed phase engineering reports and commercial-open license audit in [`docs/`](docs/):
- [Commercial-Open License Matrix](docs/commercial-open-license-matrix.md)
- [Phase 1: 5-Layer Zero-Halu Audit Engine](docs/phase1-verifiable-ocr-report.md)
- [Phase 2 & 2.5: Hybrid Tables & PP-TableMagic](docs/phase2.5-pp-tablemagic-report.md)
- [Phase 4B: BOT Mini-QR, Mobile Rectification & Glare](docs/phase4b-qr-mobile-table-report.md)
- [Phase 5A: AksonNum-H64 v4 Verifier](docs/phase5a-akson-num-h64-v4-report.md)
- [Phase 5B-1: PP-DocLayoutV4 (D²RO) & OpenThaiOCR-Bench-v1 Leaderboard](docs/phase5b-layout-v4-and-leaderboard-report.md)

---

## Credits & Attribution

Pruksa-OCR stands on the shoulders of generous open-source work from the Thai and global OCR communities. All components are used under **Apache-2.0 / MIT** licenses (see [LICENSE](LICENSE), [NOTICE](NOTICE), and [Commercial-Open License Matrix](docs/commercial-open-license-matrix.md)):

| Upstream Project / Author | Role in Pruksa-OCR | License |
|---|---|---|
| **[AksonOCR-Lite](https://github.com/Remtir/AksonOCR-Lite)** by **Teetouch Jaknamon** | Core upstream codebase, ONNX Runtime pipeline architecture, and Thai grapheme-cluster CTC recognizer (`rec.onnx`) | Apache-2.0 |
| **[PaddlePaddle / PaddleOCR / PaddleX](https://github.com/PaddlePaddle/PaddleOCR)** | `PP-DocLayoutV4` (D²RO), `PP-DocLayoutV3`, `PP-OCRv6_medium_det`, `PP-LCNet` page/line orientation, `PP-TableMagic` (`SLANeXt`, `SLANet_plus`, `RT-DETR-L` cell det), and PaddleX post-processing | Apache-2.0 |
| **[Microsoft Table Transformer (TATR)](https://huggingface.co/microsoft/table-transformer-structure-recognition-v1.1-all)** | Table structure recognition (`tatr.onnx`) | MIT |
| **[MonkeyOCRv2](https://github.com/Yuliang-Liu/MonkeyOCRv2)** | Optional curved/photographed page dewarping (`dewarp_mask.onnx`, `dewarp_grid.onnx`) | Apache-2.0 |
| **[iApp Technology](https://huggingface.co/iapp)** | [`OpenThaiOCR-Bench-v1`](https://huggingface.co/datasets/iapp/OpenThaiOCR-Bench-v1) public Thai OCR leaderboard benchmark (`CC-BY-SA-4.0`, read-only evaluation) and optional `OpenThai2.2-OCR-Text` verifier (`Apache-2.0`) | CC-BY-SA-4.0 / Apache-2.0 |

Bug fixes discovered while building Pruksa-OCR (Thai diacritic absorption, orphan-block ordering, tilted-photo line sorting, snowball-proof `fill_missing_order`, and orientation guards) are contributed back upstream to [`Remtir/AksonOCR-Lite`](https://github.com/Remtir/AksonOCR-Lite).

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

