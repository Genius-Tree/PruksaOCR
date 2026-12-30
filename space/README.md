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
short_description: Verifiable, Zero-Hallucination Thai Document OCR on CPU ONNX (90.0%)
---

# 🌿 PruksaOCR — Live Python Demo (CPU ONNX)

In the advanced document menu, the CPU reader includes region metadata in JSON.
Choose **เอกสารทั่วไป / หลายคอลัมน์** for standard review, **ตรวจตารางในกราฟ (table)**
to identify grids inside charts, or **ตรวจอัญประกาศในเอกสารเก่า (historical)** to
report possible quotation pairs. These choices keep the same text and reading order.
The automatic router and the accounting preset retain their own layout settings.

**Verifiable, Zero-Hallucination Thai Document OCR** built by [Genius-Tree](https://github.com/Genius-Tree/PruksaOCR) on top of [AksonOCR-Lite](https://github.com/Remtir/AksonOCR-Lite) (Apache-2.0) and [PaddlePaddle PP-DocLayoutV4](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx).

- **90.0% Overall (#6/37)** on `iapp/OpenThaiOCR-Bench-v1` (415 real Thai pages) — **#1 CPU / System OCR** (`+6.89 pp` vs OneOCR)
- **#1 / 37 on Thai Parliament Budget PDFs (`79.75%`)** and **#2 for the numbers on those pages (`87.32%`)**, with `--reading-order rows`
- **5-Layer Zero-Halu Audit (`--audit`):** CTC token margins (`.`, `,`, digits), Thai ID Mod-11, BE/CE date cross-check, 2D accounting table math, specular glare detection, and cryptographic **BOT Mini-QR / PromptPay CRC-16** verification.
