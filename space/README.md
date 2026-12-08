---
title: PruksaOCR
emoji: 🌿
colorFrom: emerald
colorTo: teal
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: true
license: apache-2.0
short_description: Verifiable, Zero-Hallucination Thai Document OCR on CPU ONNX (87.45%)
---

# 🌿 PruksaOCR — Live Python Demo (CPU ONNX)

**Verifiable, Zero-Hallucination Thai Document OCR** built by [Genius-Tree](https://github.com/Genius-Tree/PruksaOCR) on top of [AksonOCR-Lite](https://github.com/Remtir/AksonOCR-Lite) (Apache-2.0) and [PaddlePaddle PP-DocLayoutV4](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx).

- **87.45% Overall (#11/37)** on `iapp/OpenThaiOCR-Bench-v1` (415 real Thai pages) — **#1 CPU / System OCR** (`+4.35 pp` vs OneOCR)
- **#1 / 37 on Thai Parliament Budget PDFs (`78.31%`)** and **#2 Strict Numeric (`86.71%`)** with `--reading-order rows`
- **5-Layer Zero-Halu Audit (`--audit`):** CTC token margins (`.`, `,`, digits), Thai ID Mod-11, BE/CE date cross-check, 2D accounting table math, specular glare detection, and cryptographic **BOT Mini-QR / PromptPay CRC-16** verification.
