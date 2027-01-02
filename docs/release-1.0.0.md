# PruksaOCR 1.0.0

2 มกราคม 2027 · [Engineering Memory](ENGINEERING_MEMORY.md) · [บันทึก RC1](release-1.0.0rc1.md)

**รุ่นเสถียร GA (`1.0.0`)** รวมงานทั้งหมดหลัง [`1.0.0rc1`](release-1.0.0rc1.md) ตั้งแต่โหมดเอกสาร การปรับโครงสร้างคอลัมน์/ตาราง/เส้นประ ไปจนถึงการปรับปรุง CharLM และการเสริมความแข็งแกร่งจากการรีวิวเชิงวิพากษ์โดย **Carbon (`Gemini Carbon (High)`)** ครบทุกรอบ (PR #26–#30) พร้อมแก้ไขการแยก `sys.path` ของ worker ใน [`eval/bench_layout_fixes.py`](../eval/bench_layout_fixes.py) และปรับเลขรุ่นเป็น `1.0.0` ทั้งใน [`pyproject.toml`](../pyproject.toml) และ [`aksonocr_lite/__init__.py`](../aksonocr_lite/__init__.py)

## สิ่งที่เปลี่ยนจาก `1.0.0rc1`

1. **[PR #26](https://github.com/Genius-Tree/PruksaOCR/pull/26) (`b536bac`) — โหมดเอกสารและข้อมูลบริเวณ (`regions`)**: เปิดข้อมูล `regions` เป็นค่าเริ่มต้น (ปิดได้ด้วย `--no-thai-regions` / `thai_regions=False`) และเพิ่มโหมด `standard`, `table`, `historical` โดยคงข้อความและลำดับเดิม
2. **[PR #27](https://github.com/Genius-Tree/PruksaOCR/pull/27) (`a8d3992`) — ลำดับคอลัมน์ หัวกระดาษ และแถบข้อความความละเอียดต่ำ**: ปรับ `assign_lines`, `sort_block_lines`, `_is_paired_key_value_cols`, `finish_paired_columns`, `finish_split_masthead` และกู้คืนแถบข้อความเดี่ยวความละเอียดต่ำ รวมถึงบันทึกผลวิจัย PySR (`thai-pysr`, ไม่เปิดใช้เป็นค่าเริ่มต้น)
3. **[PR #28](https://github.com/Genius-Tree/PruksaOCR/pull/28) (`e88054d`) — รอบที่ 2–3 + Carbon hardening (`Wave 3d`)**:
   - ปรับแนวตารางกว้างที่เอียงเฉพาะส่วน (`_level_table_region`), รองรับยอดเงินจุดทศนิยมหาย (`_AMOUNT_RE`), รวมวรรคกลอนไทย, จัดกลุ่มคอลัมน์คู่ `Label : | Value`, แยก callout ข้างตัวเลือกข้อสอบ และอ่านตารางสรุป 2 คอลัมน์ที่ห่อบรรทัดทีละเซลล์
   - กัน `drop_mark_fragments` ลบบรรทัดจริงที่กว้างด้วย `_is_writing`, ป้องกันการดึงคอลัมน์ orphan, แยกคอลัมน์แบนเนอร์ 3+ คอลัมน์, ดึง `vision_footnote` ใต้ตาราง/กราฟกลับติดบล็อกแม่
   - ขยายคลังศัพท์อังกฤษเอกสาร 2 ภาษา, แก้ `Al → AI` ในบริบทไทย (กัน `Al-Jazeera`), `_rescore_double_dot_amounts`, `_rescore_paiyannoi`, และ `_rescore_dropped_decimal_amounts`
4. **[PR #29](https://github.com/Genius-Tree/PruksaOCR/pull/29) (`86f62ac`) — รอบที่ 4 + Carbon hardening (`Wave 4c`)**:
   - เก็บ `/` หน้าเส้นประในเลขหนังสือราชการ (`_SLASH_SEP_RE` ใน `aksonocr_lite/blanks.py`) แก้ `ocr104/25` จาก `36.842% → 0.000%`
   - เลื่อน `doc_title` บนสุดของหน้าที่หลุดไปท้ายบล็อกภาพ (`promote_top_title` ใน `aksonocr_lite/order.py`; ตรวจ `settle_order` 2-pass idempotency `0/20,000` failures)
   - ชดเชย Witten-Bell cross-script backoff เฉพาะผู้ท้าชิงที่ลด OOV (`_non_thai_backoff_penalty` ใน `aksonocr_lite/lm.py`) โดยคง `lm.logp` เดิมใน `_decode_beams` และคุ้มครองจุดตัวย่อเดี่ยว `.` หลังอักษรไทย (`ผอ./รศ./ผศ.`)
5. **[PR #30](https://github.com/Genius-Tree/PruksaOCR/pull/30) (`ad74ef8`) — รอบที่ 5 + Carbon hardening (`Wave 5b`)**:
   - แก้ beam-pruning collapse ใน `Rescorer._decode_beams` (ใช้ full-text dedup key `b[2]` และ `beam: 8 → 12`)
   - Single-pass `(min_oov, min_words)` DP + word-consolidation tie-breaker (`word_margin_drop=1.0`, พื้น `min_word_margin=0.2`, วัดจำนวนคำบนข้อความที่คงเว้นวรรค) พร้อมปิดชุด `"เปน"` compounds 413 คำ
   - กันเลขไทย `๐-๙` ใน `_THAI_SCRIPT = re.compile(r"[ก-ฺเ-๎๐-๙]")` (คุ้มครอง `฿` และสัญลักษณ์โบราณ `\u0e4f/\u0e5a/\u0e5b`) และลด cache เหลือ closure cache เดียวโดยไม่มี reference cycle
6. **สุขอนามัยการประเมินผลและการออกรุ่น (`1.0.0`)**:
   - แก้บั๊ก `sys.path[0] == ""` ใน [`eval/bench_layout_fixes.py`](../eval/bench_layout_fixes.py) ด้วย `_WORKER_BOOTSTRAP` (รองรับ Python 3.10–3.13 เพราะ `PYTHONSAFEPATH=1` ไม่มีผลบน Python 3.10), `_worker_env`, การตรวจ `AKSONOCR_EXPECTED_PKG_DIR`, และ lazy import `ocrbench_score` เพื่อให้นำเข้าใน CI ที่ไม่มี `.cache/` ได้ พร้อมชุดทดสอบ [`tests/test_eval_bench_layout_fixes.py`](../tests/test_eval_bench_layout_fixes.py)
   - ปรับเลขรุ่นเป็น `1.0.0` โดยไม่เปลี่ยนแปลงตรรกะของตัวอ่านจาก `ad74ef8`

## ผลประเมินที่ยืนยันแล้ว

ตัวเลขความแม่นยำและเวลาด้านล่างมาจากโค้ดตัวอ่านชุดเดียวกับ `ad74ef8` (`Wave 5b` hardened) เนื่องจาก release นี้ไม่ได้แก้ไข `aksonocr_lite/` นอกจากเลขรุ่น `__version__`

### `OpenThaiOCR-Bench-v1` (415 หน้า, `ocrbench_score.py` ทางการ)

| ชุดทดสอบ | `1.0.0rc1` | `main` (`a8d3992`) | `Wave 4` (`86f62ac`) | **`1.0.0` (`ad74ef8`)** | ผลต่าง vs `86f62ac` |
|---|---:|---:|---:|---:|---:|
| **5-set macro CER** | `0.099181` (`90.082%`) | `0.099082` (`90.092%`) | `0.095436` (`90.456%`) | **`0.095182` (`90.482%`)** | **`−0.000254`** (`CI95 [−0.000359, −0.000159]`, `B/W/T = 61/11/343`) |
| ↳ `ocr104` (n=58) | `0.013967` (`98.603%`) | `0.013967` | `0.001437` | **`0.001437` (`99.856%`, 57/58 exact)** | `0.000000` |
| ↳ `thaiocrbench` (n=195) | `0.041881` (`95.812%`) | `0.041390` | `0.035720` | **`0.035589` (`96.441%`)** | **`−0.000131`** |
| ↳ `royal_gazette` (n=47) | `0.046085` (`95.391%`) | `0.046085` | `0.046054` | **`0.046054` (`95.395%`)** | `0.000000` |
| ↳ `old_books` (n=61) | `0.160426` (`83.957%`) | `0.160426` | `0.160426` | **`0.159352` (`84.065%`)** | **`−0.001075`** |
| ↳ `budget` (n=54) | `0.233543` (`76.646%`) | `0.233543` | `0.233543` | **`0.233477` (`76.652%`)** | **`−0.000065`** |

- เทียบ `main` (`a8d3992`): `delta = −0.003901` (`CI95 [−0.007211, −0.001471]`)

### ชุดเอกสารปิดผนึก 142 หน้า (43 เอกสาร, 180,609 อักขระ — วัดเฉพาะค่าสรุปรวม)

| เทียบกับ | Pooled CER | ผลต่าง Pooled | Page-mean | ผลต่าง Page-mean | B / W / T |
|---|---:|---:|---:|---:|---:|
| vs `1.0.0rc1` (`0.075877` / `89.490%`) | **`0.075196`** | **`+0.0681 pp`** (`CI95 [+0.0283, +0.1195]`) | **`89.580%`** | **`+0.0907 pp`** (`CI95 [+0.0321, +0.1586]`) | **`52 / 11 / 79`** |
| vs `Wave 4` `86f62ac` (`0.075871` / `89.497%`) | **`0.075196`** | **`+0.0675 pp`** (`CI95 [+0.0341, +0.1110]`) | **`89.580%`** | **`+0.0838 pp`** (`CI95 [+0.0433, +0.1313]`) | **`52 / 10 / 80`** |

- เทียบ `Wave 4` (`86f62ac`) ดีขึ้นครบทุกหมวด: `charts` **`+0.024 pp`** (`3/0/9`), `general` **`+0.028 pp`** (`14/2/55`), `old_books` **`+0.183 pp`** (`33/8/13`), `tables` **`+0.024 pp`** (`2/0/3`); leave-one-doc-out CER **`[−0.000723, −0.000557]`**

### ชุด RC1 132 หน้า และเวลาประมวลผล CPU

- **RC1 132 หน้า** (รวม 32 หน้า `cell_groups`): `Wave 3d` อยู่ที่ `modern_v1 = 90.377%`, `receipts = 89.670%` (`+4.886 pp` จาก `1.0.0rc1`), `business = 80.586%`, `table = 87.173%`, `all_132 = 89.601%` (`+0.922 pp` จาก `1.0.0rc1`); `Wave 4` ดีขึ้นอีก 2 หน้า (`0` regression) และ `Wave 5` เปลี่ยนอีก 31 หน้า (รายละเอียดใน [Engineering Memory](ENGINEERING_MEMORY.md))
- **เวลา CPU แบบสลับคู่** (16 หน้า × 2 รอบกลับลำดับ = 32 คู่ / 64 ครั้ง, `AKSONOCR_THREADS=2`, `PYTHONSAFEPATH=1`, เทียบ `86f62ac`): `3,493.68 → 3,524.88 ms` (**`+0.893%`**, median `3,128.54 → 3,184.65 ms`, p95 `5,658.45 → 5,625.86 ms`, deterministic `16/16`, `regions` ครบ `64/64`)

## การติดตั้งและแพ็กเกจ

ใช้ Python `3.10` ขึ้นไป ติดตั้งจาก wheel ใน GitHub Release (`v1.0.0`) และเตรียมโมเดลตาม [MODEL_CARD.md](../MODEL_CARD.md)

```bash
python -m pip install pruksaocr-1.0.0-py3-none-any.whl
python -c 'import aksonocr_lite as a; print(a.__version__)'
pruksaocr report.pdf -f json -o out/
```

| ไฟล์ | ขนาด | SHA-256 |
|---|---:|---|
| `pruksaocr-1.0.0-py3-none-any.whl` | 3.6 MB (54 ไฟล์, `aksonocr_lite/` 48 ไฟล์) | `7ee446e3b5d6aacaabeda98fad0a8463bba6b11642b05cd6358ec1432ea3903b` |
| `pruksaocr-1.0.0.tar.gz` | 3.8 MB | `922424015f6ea944a4e1bdb938766cc5847f2037fd96ca66a52cdd74cd86f4c7` |

- ผ่าน `twine check --strict` ทั้ง wheel และ sdist
- ตรวจแล้วว่าไม่มีไฟล์ `.onnx`, `.cache`, `.env`, `.img` หรือ `weights/` ในทั้ง wheel และ sdist (คง `aksonocr_lite/data/thai_lm.npz` และ `aksonocr_lite/data/thai_words.txt.gz` ครบ)
- ทดสอบติดตั้ง wheel จาก `/tmp` ใน venv ใหม่ (`Python 3.12.15`): `import aksonocr_lite` ให้ `__version__ == "1.0.0"`, `pruksaocr --help` และ `aksonocr --help` ทำงานได้, และ `uv pip check` ผ่านทั้ง 25 แพ็กเกจ

## ผลทดสอบ (macOS ARM64)

| Python | คำสั่ง | ผล |
|---|---|---|
| `3.10.19` | `uv run --python 3.10.19 --extra dev pytest -m "not e2e" -q` | **`1,425 passed, 10 skipped, 4 deselected`** (21.99 s) |
| `3.13.14` | `uv run --python 3.13.14 --extra dev pytest -m "not e2e" -q` | **`1,425 passed, 10 skipped, 4 deselected`** (21.53 s) |
| `3.12.15` | `uv run --python 3.12 --extra dev --extra thai-repeat pytest -q` | **`1,429 passed, 10 skipped`** (41.47 s) |

## หมายเหตุการเผยแพร่

- แนบไฟล์ wheel และ sdist ที่ผ่านการตรวจแล้วไว้บน GitHub Release `v1.0.0` โดยตรง
- ปัจจุบัน repository ยังไม่มี GitHub environment ชื่อ `pypi` ดังนั้นงานเผยแพร่อัตโนมัติขึ้น PyPI ใน [`.github/workflows/release.yml`](../.github/workflows/release.yml) ต้องตั้งค่า Trusted Publishing / environment `pypi` ก่อนจึงจะส่งขึ้น PyPI ได้
- ข้อจำกัดที่เหลือใน benchmark หลักเป็นระดับโมเดล (`rec.onnx`, โดเมนกฎหมายของ `thai_lm.npz`) และ artifact ของเฉลยชุดทดสอบเอง (ดูรายละเอียดใน [Engineering Memory](ENGINEERING_MEMORY.md))
