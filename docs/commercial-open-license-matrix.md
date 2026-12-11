# Commercial-Open License Matrix — Verifiable Thai OCR

> Audited: `2026-12-08` via Hugging Face API (`HfApi`) and upstream repositories.
> Goal: **100% Commercial-Open** (free for commercial SaaS/on-prem deployment, modification, and open-source redistribution — **NO AGPL, NO NC, NO undisclosed proprietary customer data**).

---

## 1. Core Pipeline & Recognizer Base Models (GREEN — Commercial-Permissive)

| Component / Model | Repo / Origin | License (Verified) | Commercial OK? | Role in Verifiable Thai OCR |
|---|---|---|---|---|
| **AksonOCR-Lite** (code + `rec.onnx`) | `Remtir/AksonOCR-Lite` | **Apache-2.0** | Yes | Baseline pipeline, grapheme-cluster vocabulary (`2,455` classes), CTC decoding & LM rescoring architecture |
| **PP-DocLayoutV3** (`layout.onnx`) | `PaddlePaddle/PP-DocLayoutV3_onnx` | **Apache-2.0** | Yes | Document layout detection (25 classes) + baseline reading order |
| **PP-OCRv6_medium_det** (`det.onnx`) | `PaddlePaddle/PP-OCRv6_medium_det_onnx` | **Apache-2.0** | Yes | Text-line DB detection |
| **PP-OCRv6_small_det / tiny_det** (`det_small.onnx`, `det_tiny.onnx`) | `PaddlePaddle/PP-OCRv6_small_det_onnx`, `PaddlePaddle/PP-OCRv6_tiny_det_onnx` | **Apache-2.0** | Yes | Optional faster full-page detection (`--det-model`); table and chart crops keep the medium detector |
| **PP-LCNet Orientation** (`doc_ori`, `textline_ori`) | `PaddlePaddle/PP-LCNet_x1_0_*_onnx` | **Apache-2.0** | Yes | Page 0/90/180/270° and line 0/180° orientation |
| **MonkeyOCRv2 Dewarp** (`dewarp_mask`, `dewarp_grid`) | `Yuliang-Liu/MonkeyOCRv2` | **Apache-2.0** | Yes | Photographed/curled page flattening |
| **OpenThai2.2-OCR-Text** (`20261127`) | `iapp/OpenThai2.2-OCR-Text-20261127` | **Apache-2.0** | Yes | Fast CPU secondary recognizer (`rec.onnx` + `rec2.onnx` + `judge9.onnx`) for **Dual-Engine Cross-Verification** |
| **SVTRv2 / OpenOCR** | `Topdu/OpenOCR` (Fudan FVL) | **Apache-2.0** | Yes | Phase 3 Primary Recognizer architecture (`H=64`, stride-4, 15–30M Grapheme-Cluster CTC) |
| **PARSeq** | `baudm/parseq` | **Apache-2.0** *(note: avoid BSD/MIT third-party baselines if unused)* | Yes | Phase 3 Secondary Recognizer architecture (Permuted Attention on line crops for zero-halu dual-engine verification) |
| **SLANeXt Wired & Wireless** | `PaddlePaddle/SLANeXt_wired`, `SLANeXt_wireless` | **Apache-2.0** | Yes | Phase 2 Table Structure upgrade (replacing TATR v1.1) |
| **Table Transformer v1.1** (`tatr.onnx`) | `microsoft/table-transformer-structure-recognition-v1.1-all` | **MIT** | Yes | Current baseline table grid detector |
| **PP-FormulaNet_plus-M** | `PaddlePaddle/PP-FormulaNet_plus-M` | **Apache-2.0** | Yes | Optional LaTeX formula recognition on `display_formula` / `inline_formula` blocks |
| **pypdfium2** | `pypdfium2-team/pypdfium2` | **Apache-2.0 / BSD-3** | Yes | PDF rendering (avoids AGPL PyMuPDF) |

---

## 2. Optional VLM Teachers / Structure Assistants (GREEN / YELLOW — Check Terms)

| Model | Repo | License (Verified) | Commercial OK? | Caution / Rule |
|---|---|---|---|---|
| **OpenThai2.2-OCR-Markdown** (0.63B) | `iapp/OpenThai2.2-OCR-Markdown-20261127` | **OpenMDW-1.1** *(HF tag: `other`, base: NVIDIA Nemotron 3.5 Parse)* | Yes (permissive, no revenue cap, no output ownership claim) | Retain OpenMDW-1.1 attribution notice if redistributed; safe as teacher & structure-only verifier |
| **Typhoon OCR V2 2B / 0.8B** | `typhoon-ai/typhoon-ocr2-2b`, `typhoon-ocr2-0.8b` | **Apache-2.0** + *OpenTyphoon Terms & Conditions* | Yes (verify OpenTyphoon ToS before bundling weights) | Great teacher for 3-family consensus & benchmark comparison; keep optional |
| **PepperOCR-VL** (4.5B) | `sionic-ai/PepperOCR-VL` | **AGPL-3.0** | **RED — Avoid for Commercial-Open** | Copyleft triggers network-service source disclosure; **do NOT include** in product or distillation pipeline |

---

## 3. Public Benchmarks & Training Datasets

| Dataset | Repo | License (Verified) | Eval Use | Train Use Policy |
|---|---|---|---|---|
| **MDPBench** | `Delores-Lin/MDPBench` (`Yuliang-Liu/MultimodalOCR`) | **Apache-2.0** | Yes (Eval only — **never train on eval!**) | Eval only |
| **SEA-DocBench** | `xingranzhao/SEA-Vision` | **Apache-2.0** (code/benchmark) | Yes (Eval only) | Eval only |
| **ThaiOCRBench** | `typhoon-ai/ThaiOCRBench` | **CC-BY-SA-4.0** | Yes (Eval only) | Eval only |
| **OpenThaiOCR-Bench-v1** | `iapp/OpenThaiOCR-Bench-v1` | **CC-BY-SA-4.0** | Yes (Eval only) | Eval only |
| **Thai-Synth-Receipts** | `DuckerMaster/Thai-Synth-Receipts` | **MIT** | Yes | Yes (clean commercial-permissive) |
| **Netra-Thai-Accounting-Synth** | `botnick/Netra-Thai-Accounting-Synth` | **CC-BY-SA-4.0** *(component licenses: CC-BY-SA + CC0 + OFL)* | Yes | Caution: ShareAlike if derived/redistributed; prefer for eval or release under compatible license |
| **thai-ocr-evaluation** | `openthaigpt/thai-ocr-evaluation` | **CC-BY-SA-4.0** | Yes (Eval only) | Eval only |
| **Custom Synthetic Accounting & Financial Generator** *(to build in Phase 3)* | In-house (SIL OFL / Apache-2.0 / GPL-with-font-exception fonts: Sarabun, Noto Sans Thai, IBM Plex Sans Thai, Prompt, Kanit, Tlwg) | **Apache-2.0 / MIT** | Yes | **Primary Phase 3 numeric + `.` + `,` exact-GT generator (100% clean, zero legal risk)** |

---

## 4. Private Local Data Guardrail

- External local evaluation files in `../AksonOCR-Lite-eval/train/` (`lines150.pkl`, `lm_corpus*.txt`, `dbcorpus/`) contain **private customer report text**.
- **Strict Policy:** Read-only local diagnostic validation only. **NEVER** copy, embed, commit, log raw customer excerpts, or publish any weights trained on private customer text into this open-source repository.
- All public benchmarks, synthetic unit/eval datasets, and open-source training recipes in `AksonOCR-Lite` MUST use **100% clean Commercial-Open data and OFL/Apache fonts only**.
