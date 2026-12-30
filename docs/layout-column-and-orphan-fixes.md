# ปรับลำดับคอลัมน์ หัวกระดาษ และกู้แถบข้อความความละเอียดต่ำ

30 ธันวาคม 2026 · สาขา `feat/layout-column-and-orphan-fixes` (`baecd54`) · [Engineering Memory](ENGINEERING_MEMORY.md) · [ผลยืนยันและเวลา](../eval/layout_fixes_results.json) · [ผลรายหน้าปิดผนึก](../eval/layout_fixes_unseen_pages.jsonl) · [สคริปต์ประเมิน](../eval/bench_layout_fixes.py)

## ขอบเขตการเปลี่ยนแปลง

เปรียบเทียบกับฐาน `origin/main` (`b536bac`) ซึ่งมีโค้ด `aksonocr_lite/` ตรงกับ `e9d707a` ทุกไบต์ (`git diff e9d707a b536bac -- aksonocr_lite/` ว่างเปล่า) การปรับปรุงรอบนี้ประกอบด้วย 4 กฎที่แก้ปัญหาเชิงโครงสร้างโดยไม่ลบข้อความเดิม (`0` deleted chars บนชุด RC1 132 หน้า และ `0` regressions บนชุดปิดผนึก 142 หน้า):

1. **`assign_lines` ([pipeline.py](../aksonocr_lite/pipeline.py))**: เพิ่ม `figure_title` เข้า `_NO_ORPHAN_ABSORB_LABELS`, กัน `HEADING_LABELS` (`paragraph_title`, `doc_title`) ไม่ให้ดึงบรรทัดเหนือขอบบน, กันการดึงบรรทัดข้ามบล็อกที่ไม่ใช่รูปภาพในคอลัมน์เดียวกัน (`>= 25%` ของความกว้างแคบกว่า), และกันการรวม orphan ข้ามศูนย์กลางแนวตั้งของบล็อกที่มีข้อความอยู่
2. **`sort_block_lines` / `_is_paired_key_value_cols` / `_cluster_rows` ([pipeline.py](../aksonocr_lite/pipeline.py))**:
   - แยกคอลัมน์แบบ DPI-adaptive (`gap_thr = max(12.0, 1.35 * med_h)`) รอบแถบกว้างและหัวข้อกึ่งกลาง (`_is_single_span` + `span_break`)
   - ละเว้นบรรทัดคู่ในตัวเอง (`_SELF_KV_RE` เช่น `แผ่นที่ : 1/1`, `วันที่ : 6 ก.พ. 2567`) เมื่อคำนวณ `r_ratio` ฝั่งขวา
   - ใช้ `max(len(r) for r in _cluster_rows(band, lines)) >= 4` สำหรับเกณฑ์แถวตารางกว้าง 4 ช่อง
   - กันไม่ให้แยกรายการคู่ `label:` / `: value`, รายชื่อบุคคลหรือกรรมาธิการไทย 2 คอลัมน์ (`_NAME_RE`), และคอลัมน์ label สั้น `< 3` บรรทัด (median `< 25` ตัวอักษร)
3. **`finish_paired_columns` & `finish_split_masthead` ([order.py](../aksonocr_lite/order.py))**:
   - เรียงหัว/ที่อยู่ 2 คอลัมน์ที่แยก 2 ชั้น (`[L1, R1, *extras, L2, R2] → [*extras, L1, L2, R1, R2]`) เมื่อ `L1` และ `R1` สิ้นสุดระดับเดียวกัน (`abs(y1_r - y1_l) <= 1.2 * line_h`) และไม่เป็นคู่ `[HEADING, body, HEADING, body]`
   - รวม masthead ฝั่งซ้ายที่ถูกตัดเป็น 2 บล็อกติดกัน (`[L1, R1, L2] → [L1, L2, R1]`) เมื่อ `R1` อยู่ขวาห่าง `>= 3.0 * line_h` และ `>= 70%` ของความกว้าง `R1` ยังพ้นขวา `L2`
4. **กู้คืนแถบข้อความเดี่ยวความละเอียดต่ำใน `_run_layout_det_rec` ([pipeline.py](../aksonocr_lite/pipeline.py))**: ส่งเฉพาะบล็อก PP-DocLayout แถวเดี่ยวความมั่นใจสูง (`score >= 0.55`, `8.0 <= bh <= min(22.0, 1.45 * med_lh)`, `bw >= 6.0 * bh`) ที่ไม่มีกล่อง DBNet ทับ (`overlap/area < 0.15`) และไม่ชนตราประทับที่ลบออก เข้า `_recognize_quads` และรับเฉพาะผลที่มั่นใจ (`char_confidence >= 0.88`, `len >= 8`)

## 1. ยืนยันบนชุดเอกสารปิดผนึก 142 หน้า (ไม่เคยเปิดดูระหว่างพัฒนา)

ใช้ชุดที่ผ่านการคัดซ้ำ 142 หน้า 43 เอกสาร (180,609 อักขระอ้างอิง; คัดออก 1 จาก 143 หน้าเพราะข้อความใกล้เคียงคลังเดิม) ตรวจเทียบฐาน `e9d707a` ตรงกันแบบ bit-exact **4/4 หน้า** และตรวจความครบถ้วนของ `regions` ผ่าน **142/142 หน้า**

| หมวด | หน้า | เอกสาร | อักขระอ้างอิง | Pooled CER เดิม → ใหม่ | Page-mean เดิม → ใหม่ | ดีขึ้น / แย่ลง / เท่าเดิม |
|---|---:|---:|---:|---:|---:|---:|
| `general` | 71 | 15 | 108,641 | `0.028295 → 0.028295` | `96.197% → 96.197%` | `0 / 0 / 71` |
| `tables` | 5 | 5 | 8,379 | `0.027808 → 0.027808` | `97.122% → 97.122%` | `0 / 0 / 5` |
| `old_books` | 54 | 11 | 47,025 | `0.123934 → 0.123934` | `84.830% → 84.830%` | `0 / 0 / 54` |
| `charts` | 12 | 12 | 16,564 | `0.275839 → 0.274873` (`+0.0966 pp`) | `67.591% → 67.810%` | **`1 / 0 / 11`** |
| **รวม** | **142** | **43** | **180,609** | **`0.075877 → 0.075788` (`+0.0089 pp`)** | **`89.490% → 89.508%` (`+0.019 pp`)** | **`1 / 0 / 141`** |

- ช่วงความเชื่อมั่น 95% (paired bootstrap สุ่มระดับเอกสาร 10,000 รอบ): Pooled CER `[-0.000315, 0.000000]` (หรือ accuracy `[-0.0000, +0.0315] pp`), Page-mean `[+0.000, +0.065] pp`, Leave-one-doc-out CER `[-0.000095, 0.000000]`
- หน้าที่เปลี่ยนแปลงมีเพียง 1 หน้า: `ty_A448D1F5` (`charts`): **`2.13% → 4.76%` (`+2.627 pp`)**, จำนวนบรรทัด `144 → 144` (เรียงลำดับดีขึ้นล้วน) · **ไม่พบหน้าถดถอยแม้แต่หน้าเดียว**

## 2. ผลบนชุดพัฒนา/กันถดถอย (RC1 132 หน้า และ `OpenThaiOCR-Bench-v1` 415 หน้า)

- **RC1 132 หน้า** (`changed=14/132`, `char_multiset_diffs=[('ty_B272389D', 58, 0)]` — กู้เพิ่ม `+58` ตัว, ลบ `0` ตัว):
  - `modern_v1` (n=100): `89.162% → 89.932%` (**`+0.770 pp`**, 95% CI `[+0.254, +1.422]`, **`9 / 0 / 91`**)
  - `receipts` (n=15): `84.784% → 87.895%` (**`+3.111 pp`**, 95% CI `[+0.610, +6.140]`, **`4 / 0 / 11`**)
  - `table` (n=32): `87.171% → 87.171%` (`+0.000 pp`, `0 / 0 / 32`)
  - `all_132` (n=132): `88.679% → 89.262%` (**`+0.583 pp`**, 95% CI `[+0.189, +1.064]`, **`9 / 0 / 123`**)
- **`OpenThaiOCR-Bench-v1` 415 หน้า** (`ocrbench_score.py --ref base`, `missing=0`):
  - `mean CER`: `0.099181 → 0.099082` (`delta_cer = -0.0000982`, 95% CI `[-0.0003091, +0.0000145]`, accuracy `90.082% → 90.092%`)
  - `royal_gazette` (`0.046085`), `budget` (`0.233543`), `old_books` (`0.160426`), `ocr104` (`0.013967`) คงเดิม `0.0000`
  - `thaiocrbench`: ดีขึ้น `0.041881 → 0.041390` (`BE5569A1` `+8.769 pp`, `607413B9` `+1.514 pp`, `77009AF9` `−0.706 pp`)

## 3. วัดเวลา CPU แบบสลับคู่ (16 หน้า × 2 รอบกลับลำดับ = 32 คู่ / 64 ครั้ง)

ใช้ตัวอ่าน `base` (`e9d707a` ใน `.cache/layout_fixes_eval/base_src`) และ `new` (`baecd54`) ใน subprocess แยก อุ่นเครื่องก่อนวัด ใช้ `AKSONOCR_THREADS=2`, `cv2.setNumThreads(1)` เริ่มจับเวลาจาก `Converter.page(pixels).to_dict()` จนสร้าง JSON แบบ UTF-8 เสร็จ ผลลัพธ์ตรงกันทั้ง 2 รอบ (deterministic) **16/16 หน้า** ทั้งสองรุ่น และ `regions` ถูกต้องครบ **64/64 ครั้ง**

| ตัววัด | ฐาน (`e9d707a`) | ใหม่ (`baecd54`) | ผลต่าง |
|---|---:|---:|---:|
| เฉลี่ยต่อหน้า | 3,475.06 ms | 3,472.73 ms | **`−0.067%`** (`−2.32 ms`) |
| มัธยฐานต่อหน้า | 3,128.64 ms | 3,120.03 ms | `−8.61 ms` |
| p95 ต่อหน้า | 5,582.79 ms | 5,595.12 ms | `+12.33 ms` |
| มัธยฐานผลต่างรายคู่ (`new − base`) | — | — | **`−1.07 ms`** |
| ขนาด JSON เฉลี่ยต่างกัน | — | — | `+0.1 bytes` |

สรุป: ไม่พบต้นทุนเวลาเพิ่มที่มีนัยสำคัญบนชุดนี้

## 4. ตรวจแพ็กเกจ Wheel, `twine` และหลายรุ่น Python

| รายการตรวจ | ผล |
|---|---|
| `sdist` → `wheel` (สร้างจาก `sdist` ด้วย `pyproject-build --installer uv`) | สำเร็จ: `pruksaocr-1.0.0rc1.tar.gz` (3.8 MB), `pruksaocr-1.0.0rc1-py3-none-any.whl` (3.6 MB) |
| `twine check --strict` | `PASSED` ทั้ง wheel และ sdist |
| ตรวจไฟล์ภายในแพ็กเกจ | `aksonocr_lite/` 48 ไฟล์ (44 `.py`), **ไม่มี** `.onnx`, `.cache/`, `.venv/`, `weights/`, หรือ `.img` |
| SHA-256 (`whl`) | `d74a7fc1d010648c9412f8fcd4d820da4f8b0ae78b99e75e71dce84e09846f15` |
| SHA-256 (`tar.gz`) | `f568dfa80a3be7a7dcfce7c597e3c3410d1b5aa8a7d240d6eb710049a8ff36b9` |
| Python `3.10.19` (`pytest -m "not e2e" -q` + `--help` ทั้ง 2 CLI) | `1394 passed, 10 skipped, 4 deselected` (19.03 s) |
| Python `3.12` (ชุดเต็มรวม E2E + Space บน `baecd54`) | `1417 passed` (52.58 s) |
| Python `3.13.14` (`pytest -m "not e2e" -q` + `--help` ทั้ง 2 CLI) | `1394 passed, 10 skipped, 4 deselected` (18.58 s) |
| ติดตั้ง wheel นอกซอร์ส + `uv pip check` + CLI จาก `/tmp` (`n54_38.img`) | `All installed packages are compatible` (51 แพ็กเกจ) · `pruksaocr` (`standard`): `lines=145, regions=7` (5.99 s) · `aksonocr --mode table`: `lines=145, regions=7` (5.95 s) |

## คำสั่งรันซ้ำ

```bash
HF_HUB_OFFLINE=1 AKSONOCR_THREADS=2 PYTHONPATH=.:.cache/openthaibench_v1 \
  .venv/bin/python eval/bench_layout_fixes.py
```

## ข้อจำกัดและขั้นตอนก่อนปล่อย

- การตรวจชุดหลายรุ่น Python และ wheel รอบนี้ทำบน macOS ARM64 ยังต้องให้ GitHub Actions รัน CI บน Ubuntu ทั้ง 3 งาน (`3.10`, `3.13`, `3.12 E2E`) หลังเปิด PR
- เลขรุ่นใน `pyproject.toml` ยังเป็น `1.0.0rc1` ยังไม่ได้สร้าง tag หรือเผยแพร่ขึ้น PyPI (อย่าใช้ tag `v*` ทดสอบเพราะ `release.yml` จะเผยแพร่จริง)
