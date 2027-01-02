# PruksaOCR Engineering Memory

อัปเดต 2 มกราคม 2027 · บันทึกการตัดสินใจและผลทดสอบสำหรับทีม OCR ทีมประเมินผล และทีมที่นำตัวอ่านไปใช้

## สถานะส่งต่องาน

### Release 1.0.0 (GA) · 2 มกราคม 2027

**สาขา `release/1.0.0`** (แตกจาก `main` ที่ `ad74ef8` หลังรวม PR #26–#30) ปรับเลขรุ่นจาก `1.0.0rc1` เป็น **`1.0.0`** ทั้งใน `pyproject.toml` และ `aksonocr_lite/__init__.py`, เพิ่มรายงาน [docs/release-1.0.0.md](release-1.0.0.md), และลิงก์ใน `README.md` โดยไม่เปลี่ยนตรรกะของตัวอ่านจาก `ad74ef8`

- **แก้บั๊กการแยก `sys.path` ของ worker ใน `eval/bench_layout_fixes.py`**: เพิ่ม `_WORKER_BOOTSTRAP` (กัน `sys.path[0] == ""` / `ROOT_DIR` ทั้งบน Python 3.10–3.13 เนื่องจาก `PYTHONSAFEPATH=1` ไม่มีผลบน Python 3.10), `_worker_env` (ตั้ง `PYTHONSAFEPATH=1` และ `AKSONOCR_EXPECTED_PKG_DIR`), ใช้ `os.pathsep`, และย้าย `import ocrbench_score` เป็น lazy import `_official()` เพื่อให้นำเข้าใน CI ที่ไม่มี `.cache/` ได้ พร้อมชุดทดสอบ `tests/test_eval_bench_layout_fixes.py` (4 ข้อ: ตรวจเลขรุ่นตรง `pyproject.toml`, ลำดับโหลด `fake_base` เหนือ `ROOT_DIR`, fail-fast เมื่อ `base_src` ไม่มีแพ็กเกจ, และโหลด `ROOT_DIR` สำหรับ worker ใหม่)
- **ผลทดสอบ (macOS ARM64, sequential)**:
  - Python `3.10.19`: **`1,425 passed, 10 skipped, 4 deselected`** (21.99 s)
  - Python `3.13.14`: **`1,425 passed, 10 skipped, 4 deselected`** (21.53 s)
  - Python `3.12.15`: **`1,429 passed, 10 skipped`** (41.47 s)
- **แพ็กเกจ (`twine check --strict` PASSED, smoke-install venv ใหม่ผ่านทั้ง `pruksaocr --help`, `aksonocr --help`, `uv pip check`)**:
  - `pruksaocr-1.0.0-py3-none-any.whl` (3.6 MB, 54 ไฟล์ / `aksonocr_lite/` 48 ไฟล์): SHA-256 `7ee446e3b5d6aacaabeda98fad0a8463bba6b11642b05cd6358ec1432ea3903b`
  - `pruksaocr-1.0.0.tar.gz` (3.8 MB): SHA-256 `922424015f6ea944a4e1bdb938766cc5847f2037fd96ca66a52cdd74cd86f4c7`
  - หมายเหตุ: GitHub repo ยังไม่มี environment `pypi` ดังนั้น workflow `release.yml` จะติดเฉพาะขั้น publish PyPI จนกว่าจะตั้งค่า Trusted Publishing; ไฟล์ wheel และ sdist ถูกแนบโดยตรงบน GitHub Release `v1.0.0`
- **รีวิวโดย Carbon (`Gemini Carbon (High)`)**: ไม่พบ `HIGH` — แก้ `MEDIUM` 2 ข้อ (`docs/release-1.0.0.md` อ้าง commit PR #26 จาก `7343e9f` เป็น `b536bac`, และลบ `uv.lock` ที่ไม่ต้องการติดตาม) และ `LOW` 1 ข้อ (guard `__file__ is None`, `_pp_real` dedup และ relative `root_path` ใน `eval/bench_layout_fixes.py`) โดยไม่เปลี่ยนไฟล์ใน wheel/sdist จึงคง SHA-256 เดิมทั้งคู่

### รอบที่ 5: แก้ beam-pruning collapse, เพิ่ม word-consolidation tie-breaker และคงสัญญาณเลขไทย + hardening โดย Carbon (High) · 2 มกราคม 2027

**สาขา `feat/wave5-lm-beam-and-word-consolidation`** (แตกจาก `main` ที่ `86f62ac` หลังรวม [PR #29](https://github.com/Genius-Tree/PruksaOCR/pull/29)) แก้เฉพาะ `aksonocr_lite/lm.py`, `tests/test_lm_default_and_rows.py` และบันทึกนี้ **ได้ผลบวกมีนัยสำคัญทางสถิติสูงทั้งบน `OpenThaiOCR-Bench-v1` 415 หน้า (`61/11/343`) และชุดปิดผนึก 142 หน้า (`52/10/80`, ดีขึ้นทุกหมวดและทุกชุด leave-one-doc-out!)**:

1. **แก้ beam-pruning collapse ใน `Rescorer._decode_beams` (`aksonocr_lite/lm.py`)**: เปลี่ยน dedup key จาก `(b[1], b[2][-12:])` เป็น `b[2]` (เนื่องจาก `h` เป็น pure function ของ `txt`) และเพิ่มค่าเริ่มต้น `beam: int = 8 → 12` เพื่อไม่ให้ beam ที่แก้คำ OOV ต้นบรรทัดถูกยุบทิ้งเมื่อตามด้วยอักษรเหมือนกันเกิน 12 ตัว (แก้ `ดร.ชัยวุฒิ`, `อินโดนีเซีย`, `โครงการ`, `ต่อต้าน`, `โควิด`, `เม.ย.`)
2. **Single-pass `(min_oov, min_words)` DP + word-consolidation tie-breaker (`aksonocr_lite/lm.py`)**: เมื่อ `d_oov == 0` แต่ผู้ท้าชิงรวมคำสั้นในพจนานุกรมหลายคำให้เป็นคำยาวจริงได้ (`dw = cand_w - greedy_w < 0` เช่น `ชื่อ|สัตย์|สุจริต → ซื่อสัตย์สุจริต`, `ต่อ|ด้าน → ต่อต้าน`, `แต่|อย่าง|ใต → แต่อย่างใด`) ลด `margin` ลง `word_margin_drop=1.0` ต่อคำที่ลดได้โดยคงพื้น `min_word_margin=0.2` (กัน `+0.0001` noise flip และกัน cross-space phantom consolidation โดยวัด `cand_w` บนข้อความที่ **คงเว้นวรรค** ส่วน `oov` ยังใช้ `.replace(" ", "")`)
3. **กันเลขไทย `๐-๙` ไม่ให้เสียสัญญาณใน `_non_thai_backoff_penalty` (`_THAI_SCRIPT = re.compile(r"[ก-ฺเ-๎๐-๙]")`)**: คง Witten-Bell contrast สำหรับคู่คำ+เลขไทยในหนังสือเก่า/ราชกิจจาฯ (เช่น `เล่ม ๖๓` vs `เติม ๖๓` บน `ws4_59456`) ขณะที่ยังคุ้มครอง `฿` (`\u0e3f`, 0 ครั้งใน `thai_lm.npz`), `\u0e4f/\u0e5a/\u0e5b`, อักษรละติน และเลขอารบิก

**ผลรีวิวและการเสริมความแข็งแกร่งโดย Carbon (High) (`HARDEN FIRST → แก้ครบ 6/6 ข้อ`)**

- **[HIGH] ปิดชุด `"เปน"` compounds 413 คำ**: เพิ่ม `old_pen = _OLD_SPELLING | {w.replace("เป็น", "เปน") for w in words if "เป็น" in w}` เพื่อกัน `word_margin_drop` ไม่ให้แก้ `"ความเปนจริง"` (3 คำ) เป็น `"ความเป็นจริง"` (1 คำ) แม้ CTC มั่นใจ `"ป"` 97%
- **[HIGH] ปรับ `_THAI_SCRIPT = re.compile(r"[ก-ฺเ-๎๐-๙]")`**: ตัด `฿` (`\u0e3f`) และสัญลักษณ์โบราณ `\u0e4f, \u0e5a, \u0e5b` ออก (ไม่มีใน `BUNDLED_LM`)
- **[MEDIUM] รวม `adj` ค่าเดียวทั้ง `d == 0` และ `d < 0`**: กันไม่ให้ `best_obj` ผสม raw `sc` กับ backoff-adjusted `sc + adj + bonus`
- **[MEDIUM] วัดจำนวนคำบนข้อความที่คงเว้นวรรค + พื้น `min_word_margin = 0.2`**: กัน phantom cross-space consolidation (`"ความ ชื่อ ตรง"`) และ zero-margin flips
- **[MEDIUM] ลด cache จาก 3×100k เหลือ 1 closure cache บน `_seg_run`**: ไม่ผูก `self` → **ยืนยัน `del r` คืน memory ทันทีไม่มี reference cycle (`ref alive after del r: False`)**
- **[LOW] `self.maxw` จาก `self.words` + อัปเดต module docstring**

**ผลทดสอบที่ยืนยันแล้ว (`Wave 5b` hardened, 689 หน้า + TRUE 32-pair CPU timing)**

| ชุดทดสอบ | `main` (`a8d3992`) | `Wave 4` (`86f62ac`) | **รอบที่ 5 (`Wave 5b`)** | ผลต่าง vs `86f62ac` | B/W/T vs `86f62ac` |
|---|---:|---:|---:|---:|---:|
| **`OpenThaiOCR-Bench-v1`** (415 หน้า, 5-set macro CER) | `0.099082` | `0.095436` | **`0.095182` (`90.482%`)** | **`−0.000254`** (CI95 **`[−0.000359, −0.000159]`**) | **`61 / 11 / 343`** |
| ↳ `ocr104` (n=58) | `0.013967` | `0.001437` | **`0.001437` (`99.856%`)** | `0.000000` | `0 / 0 / 58` |
| ↳ `thaiocrbench` (n=195) | `0.041390` | `0.035720` | **`0.035589` (`96.441%`)** | **`−0.000131`** | — |
| ↳ `old_books` (n=61) | `0.160426` | `0.160426` | **`0.159352` (`84.065%`)** | **`−0.001075`** | — |
| ↳ `budget` (n=54) | `0.233543` | `0.233543` | **`0.233477` (`76.652%`)** | **`−0.000065`** | — |
| ↳ `royal_gazette` (n=47) | `0.046085` | `0.046054` | **`0.046054` (`95.395%`)** | `0.000000` | — |
| **RC1 `all_132`** (รวม 32 หน้า `cell_groups`) | `89.262%` | — | เปลี่ยน **31 หน้า** (แก้ `บุคลากร`, `จุดยืน`, `ความพึงพอใจ`, `การดำรงชีวิต`, `การลงทุน`, `ระดับดี`, `กรุงเทพมหานคร`, `ได้แก่`, `ตารางกรมธรรม์`, `ภาษีมูลค่าเพิ่ม`, `เจ้าพระยาทิพากรวงศ`, `ข้าพเจ้า`, `เห็น`, `น่ากลัว`, `คนละเรื่อง`) | — | 31 changed |
| **Sealed Unseen 142 หน้า** (ปิดผนึก, ปฏิบัติแบบ aggregate เท่านั้น) | `0.075788` | `0.075871` | **`0.075196` (`89.580%` page-mean)** | **`+0.0675 pp` pooled** (CI95 **`[+0.0341, +0.1110 pp]`**), **`+0.0838 pp` page-mean** | **`52 / 10 / 80`** (vs RC1 **`52/11/79`**) |
| ↳ แยกหมวด Unseen 142 | — | — | `charts` **+0.024 pp** (`3/0/9`), `general` **+0.028 pp** (`14/2/55`), `old_books` **+0.183 pp** (`33/8/13`), `tables` **+0.024 pp** (`2/0/3`) | **leave-one-doc-out `[−0.000723, −0.000557]`** (ทุกเอกสารดีขึ้น!) | — |
| **TRUE 32-pair CPU timing** (`AKSONOCR_THREADS=2`, `PYTHONSAFEPATH=1`) | — | `3,493.68 ms` | **`3,524.88 ms`** (p95 `5,658.5 → 5,625.9 ms`) | **`+0.893%`** (เกณฑ์ `<= +1.5%`) | `det=16/16`, `regions=64/64` |

- **Unit tests (ผ่านครบ 3 รุ่น Python หลัง Carbon hardening)**:
  - Python `3.12`: **`1,425 passed, 10 skipped`** (40.20 s)
  - Python `3.10.19`: **`1,403 passed, 28 skipped, 4 deselected`** (16.00 s)
  - Python `3.13.14`: **`1,403 passed, 28 skipped, 4 deselected`** (15.62 s)
- **ข้อค้นพบสำคัญด้านเครื่องมือวัด (`eval/bench_layout_fixes.py`)**: `_spawn_worker` รัน `python -c` จาก `cwd=ROOT_DIR` ทำให้ Python ใส่ `""` (`ROOT_DIR`) ไว้หน้า `PYTHONPATH` จึงอาจโหลดโค้ดปัจจุบันแทน `BASE_SRC` หากไม่ตั้ง `PYTHONSAFEPATH=1` และ `sys.path.insert(0, ...)` — ในรอบที่ 5 นี้แก้และใส่ `assert aksonocr_lite.__file__.startswith(_exp)` ใน `.cache/wave5_eval/run_unseen_timing.py` ยืนยันแล้วว่า spot-check `4/4` กับ `a8d3992` และ timing เทียบ `86f62ac` โหลดไฟล์ถูกตัว 100% (ควรแก้ใน `eval/bench_layout_fixes.py` แยกเป็นงานเล็กในรอบถัดไป)

### รอบที่ 4: แก้ cross-script Witten-Bell backoff ใน CharLM, เก็บ `/` หน้าเส้นประ, เลื่อน `doc_title` บนสุด + hardening โดย Carbon (High) · 1 มกราคม 2027

**สาขา `feat/wave4-lm-blanks-order`** (แตกจาก `main` ที่ `e88054d` หลังรวม [PR #28](https://github.com/Genius-Tree/PruksaOCR/pull/28)) แก้เฉพาะ `aksonocr_lite/lm.py`, `aksonocr_lite/blanks.py`, `aksonocr_lite/order.py`, `tests/test_lm_default_and_rows.py`, `tests/test_dotted_blanks.py`, `tests/test_settle_order.py` และบันทึกนี้ ดัน **`ocr104` จาก `99.13%` ขึ้นเป็น `99.86%` (`57/58` บรรทัดถูก 100.00%!)** และ **`OpenThaiOCR-Bench-v1` (5-set macro CER) ลงจาก `0.096952` (`90.305%`) เป็น `0.095436` (`90.456%`, มีนัยสำคัญทางสถิติ, `B/W/T = 4/0/411`)** โดย **ไม่พบหน้าถดถอยแม้แต่หน้าเดียวใน 547 หน้า (`132/132 RC1 + 415/415 OTB`)**:

1. **แก้เส้นประที่มี `/` ติดท้ายเลขหนังสือราชการ (`_SLASH_SEP_RE` ใน `put_dots`, `aksonocr_lite/blanks.py`)**: บนบรรทัดอย่าง `ที่ อว ๐๖๑๕/.........` (`ocr104/25`) `_fill_inside` ตัด sub-crop ซ้ายตรงปลาย `/` ทำให้ `/` หลุดออกจากชิ้นที่อ่านซ้ำ จึงรองรับ `/` ที่ติดท้ายตัวอักษร/ตัวเลข/สระ-วรรณยุกต์ไทย (ไม่เพิ่ม `/` ลง `_DOT_JUNK` แบบเหมาเข่ง) พร้อมรองรับกรณี `prefix/........../2567` (กันจุดซ้ำ), `บัญชี/..` (รวมช่วงสระ-วรรณยุกต์ไทย `U+0E31..0E3A`, `U+0E47..0E4E` ใน `sep`), และ `_DOT_JUNK` ต่อท้าย `/` (แก้ `ocr104/25`: `36.842% → 0.000%`, **`−36.842 pp`**)
2. **เลื่อน `doc_title` บนสุดของหน้าที่ D2RO วางหลุดลงไปท้ายบล็อกภาพ (`promote_top_title` ใน `aksonocr_lite/order.py`)**: เมื่อ `doc_title` อยู่ที่แถบบนสุดของหน้า (ระดับเดียวกับกลุ่ม `top_band` ต่อเนื่องจากหัวรายการ โดยไม่รวม `table`), มีบล็อกข้อความลึกด้านล่างคั่น (`>= bt[3] + 4.0 * line_h`), และไม่มีข้อความต่อท้ายใต้ `doc_title` ในคอลัมน์เดียวกัน ให้เลื่อนกลับไปวางข้างกลุ่ม `top_band` ตามลำดับ `x0` (แก้ `thaiocrbench/EBDA8D6A`: `19.055% → 13.803%`, **`−5.251 pp`**; **ยืนยัน 2-pass `settle_order` idempotency fuzz `0 / 20,000 failures`!**)
3. **แก้ Witten-Bell backoff penalty บนตัวอักษรที่ไม่ใช่ภาษาไทยแบบ OOV-only (`_non_thai_backoff_penalty` ใน `Rescorer.choose`, `aksonocr_lite/lm.py`)**:
   - **ต้นตอ**: `thai_lm.npz` มีตัวเลขและเครื่องหมายวรรคตอนจริง (`0-9`, `๐-๙`, `:`, `/`, `A-Z`, `×`) จึงเกิดปัญหาเมื่อคำจริงที่ลงท้ายบ่อย (เช่น `ขนาด`) ตามด้วยอักขระที่ไม่เคยเห็นในประวัติ (`p('งขนาด','2') = 2.70e-12`) โดน Witten-Bell backoff กดต่ำกว่าคำสะกดผิดที่หลุดพจนานุกรม (`p('งขนาค','2') = 1.21e-5`)
   - **วิธีแก้**: **คง `lm.logp` เดิม 100% ใน `_decode_beams`** เพื่อรักษาสัญญาณจริงเมื่อ `greedy_oov == 0` (`p('ลขที่','5') = 1.43e-2` vs `p('ลขที','5') = 5.70e-15`) แล้วชดเชยส่วนต่าง `log(u) - log(p)` เฉพาะผู้ท้าชิงที่ **ลด OOV (`d < 0`)** ภายในลูปเดียวของ `choose()` โดย **ยกเว้นจุดตัวย่อเดี่ยว `.` หลังอักษรไทย** (ป้องกัน `ผอ. → ขอ.`, `รศ. → รส.`, `ผศ. → ผล.`) และเรียก `lm.p(h, ch)` เฉพาะตัวอักษรที่ไม่ใช่ไทย (ลด overhead ~10x) (แก้ `ocr104/31`: `5.556% → 0.000%`, **`−5.556 pp`**; `thaiocrbench/78BB936B`: `เฉลีย → เฉลี่ย`, `−0.026 pp`; `ty_2039254F`: `โดoดรง → โดoตรง`; `ty_D0741A06`: `ใช้ฟธี! → ใช้ฟรี!`)

**ผลรีวิวและการเสริมความแข็งแกร่งโดย Carbon (High) (`HARDEN FIRST → แก้ครบ 7/7 ข้อ`)**

- **[HIGH] `order.py` (`promote_top_title`)**: เพิ่มตัวกันไม่ให้ดึง `doc_title` ของคอลัมน์ขวาที่มีข้อความต่อด้านล่าง (`_across >= 0.5`), จำกัด `top_band` ให้เป็น contiguous prefix ของ `earlier_text`, และยกเว้น `"table"` จาก `top_band` (ปิด infinite ping-pong กับ `finish_paired_columns`/`attach_table_footnotes` และ non-convergence กับ `read_down` → **`0 / 20,000` fuzz failures**)
- **[HIGH] `lm.py` (`_non_thai_backoff_penalty`)**: ยกเว้นจุดตัวย่อเดี่ยว `.` หลังอักษรไทย (ยืนยันบน `thai_lm.npz`: `ผอ. สมชาย`, `รศ. สมชาย`, `ผศ. สมชาย` คงเดิม 3/3) และย้าย `lm.p(h, ch)` เข้าใน `if not _THAI.match(ch):`
- **[MEDIUM] `lm.py` (`Rescorer.choose`)**: รวม backoff guard เข้าลูปเดียวแทน `if best_txt != greedy:` เพื่อกันคำแข่งที่บังเอิญชนะ Pass 1 (`ขนาน` vs `ขนาด`) และบรรทัดหลาย OOV
- **[MEDIUM] `blanks.py` (`put_dots`)**: จัดการ `prefix/........../2567` (กันจุดซ้ำ), เพิ่มช่วงสระ-วรรณยุกต์ไทยหน้า `/` (`บัญชี/..`), และรองรับ `_DOT_JUNK` ต่อท้าย `/`

**ผลทดสอบที่ยืนยันแล้ว (Wave 4b ครบ 547 หน้า + Wave 4c hardened ตรวจซ้ำ)**

| ชุดทดสอบ | RC1 เดิม | `main` (`a8d3992`) | `Wave 3d` (`e88054d`) | **รอบที่ 4 (`Wave 4b / 4c`)** | ผลต่าง vs `e88054d` | B/W/T vs `e88054d` |
|---|---:|---:|---:|---:|---:|---:|
| `OpenThaiOCR-Bench-v1` (5-set macro CER, ทางการ) | 0.099181 | 0.099082 | 0.096952 | **0.095436** (**90.456%**) | **−0.001516** (CI95 **`[−0.004302, −0.00000027]`**) | **4 / 0 / 411** |
| ↳ `ocr104` (n=58) | 0.013967 | 0.013967 | 0.008747 | **0.001437** (**99.856%**) | **−0.007310** (57/58 exact!) | **2 / 0 / 56** |
| ↳ `thaiocrbench` (n=195) | 0.041881 | 0.041390 | 0.035990 | **0.035720** (**96.428%**) | **−0.000271** | **2 / 0 / 193** |
| ↳ `royal_gazette` (n=47) / `old_books` (n=61) / `budget` (n=54) | — | — | `0.046054` / `0.160426` / `0.233543` | คงเดิม bit-exact | `0.000000` | `0 / 0 / 162` |
| RC1 `all_132` (รวม 32 หน้า `cell_groups`) | 88.679% | 89.262% | 89.601% | เปลี่ยนดีขึ้น 2 หน้า (`ty_2039254F`, `ty_D0741A06`) | **0 regression** | **2 / 0 / 130** |
| Sealed Unseen 142 หน้า (Wave 4c hardened, ปิดผนึก) | 0.075877 | 0.075788 | 0.075860 | 0.075871 (vs RC1 **+0.0006 pp**) | +0.000011 (CI95 `[−0.000029, +0.000054]`, คร่อมศูนย์) | 2 / 3 / 137 (vs RC1 4/5/133) |
| 32-pair CPU timing (`AKSONOCR_THREADS=2`, Wave 4c) | — | — | `4,017.77 ms` | **`4,054.05 ms`** (**med `3,665.5 → 3,488.4 ms`**, **p95 `6,726.9 → 6,595.3 ms`**) | **`+0.903%`** (เกณฑ์ `<= +1.5%`) | `det=16/16`, `regions=64/64` |

- **ผลต่าง Wave 4c หลัง Carbon hardening เทียบ Wave 4b**: หน้าหลักทั้ง 7 หน้า (`ocr104/25`, `ocr104/31`, `thaiocrbench/EBDA8D6A`, `thaiocrbench/78BB936B`, `thaiocrbench/546DFFCD`, `ty_D0741A06`, `ty_AF83C6F8`) ตรงกับ Wave 4b แบบ **bit-exact** ที่ `AKSONOCR_THREADS=2` และความต่างบน `ty_2039254F`/`ty_26F9D02C` เป็น 1 ตัวอักษรบนข้อความเบลอ (`เลนที่→เลบที่`, `รถษี→เกษี`) · `Wave 4b` บนชุดปิดผนึก 142 หน้าได้ `B/W/T = 1/0/141` (`0.075849`) และ timing `+1.303%`; หลังย้าย `lm.p(h, ch)` ใน Wave 4c timing ลดลงเหลือ **`+0.903%`** (median เร็วขึ้น ~177 ms!)
- **Unit tests (ผ่านครบ 3 รุ่น Python หลัง Carbon hardening)**:
  - Python `3.12`: **`1,421 passed, 10 skipped`** (48.21 s)
  - Python `3.10.19`: **`1,399 passed, 28 skipped, 4 deselected`** (18.37 s)
  - Python `3.13.14`: **`1,399 passed, 28 skipped, 4 deselected`** (17.61 s)

**บทเรียนเชิงลบรอบที่ 4 (ห้ามทำซ้ำ)**

1. **ห้าม reset `hist = lm.start` บนอักขระที่ไม่ใช่ภาษาไทยทั้งหมดใน `Rescorer._decode_beams`**: เพราะ `thai_lm.npz` เรียนรู้การเชื่อมโยงภาษาไทย→ตัวเลข/เครื่องหมายวรรคตอนจริงไว้ (`เลขที่ 5`, `แผ่นที่ :`, `มาตรา ๕๗`, `เล่ม ๖๓`, `กทม.`) การล้าง `hist` ทำให้เกิด regression >= 8 จุดบนหน้า `d_oov == 0`
2. **ห้ามเพิ่ม `find_filled_frames` แบบแยกกล่องสีทึบจากพื้นหลังด้วย threshold เดียวเข้า `frames.py`**: ทดลองกับผังองค์กร `thaiocrbench/607413B9` แล้ว CER แย่ลง **`26.61% → 27.80%` (`+1.19 pp`)** เพราะกล่องระดับล่างรวมกันเป็นกลุ่มผิดชั้น และไม่มีผลกับ `FECFF8A0`
3. **`thaiocrbench/230D44A3` (`CER 19.62%, bag=0.10%`)**: เป็นตาราง swimlane 11 คอลัมน์ที่ OCR อ่านตัวอักษรแม่น **`99.90%`** ส่วน CER เกิดจากเฉลยอ้างอิงอ่านลำดับแผนผังต่างจากการเรียงแถวตาราง HTML ห้ามแก้ตารางให้พังตามเฉลย

**หมายเหตุ `ocr104` เส้นสุดท้ายที่เหลือ (`ocr104/57`)**: `'อำเภอบางปะกง'` → `'อำเภอขางปะกง'` เพราะ CTC มั่นใจ `'ข' p=0.9487` เทียบ `'บ' p=0.0481`, และ `'ขาง'` อยู่ในพจนานุกรม (`oov=0`) ทำให้ `alpha * delta_lm` แพ้ `margin=2.0` (แก้ได้ในรอบถัดไปเฉพาะเมื่อมี bigram/lexicon ชื่ออำเภอจริงหรือปรับ `rec.onnx` รุ่นถัดไป)

### รอบที่ 3: กัน `drop_mark_fragments` ลบบรรทัดจริง ป้องกัน orphan-column, table footnote, 3-column banner และแก้ตัวอักษรแบบ CTC-grounded · 30 ธันวาคม 2026

**สาขา `feat/wave3-det-orphan-footnote-and-ctc-fixes`** (แตกจากรอบที่ 2 `379374e` บน `feat/table-tilt-and-column-semantics`) แก้เฉพาะ `aksonocr_lite/det.py`, `aksonocr_lite/pipeline.py`, `aksonocr_lite/order.py`, `aksonocr_lite/lm.py`, `tests/test_phase5a.py`, `tests/test_settle_order.py` และบันทึกนี้ โดย **ไม่พบหน้าถดถอยจริงบน RC1 132 หน้า (`0` deleted printed chars)** และได้ผลต่างมีนัยสำคัญทางสถิติบน **`OpenThaiOCR-Bench-v1` 415 หน้า** (ทั้งเทียบ Wave 2 และเทียบ `main`):

1. **กัน `drop_mark_fragments` Case 1 ไม่ให้ลบบรรทัดจริงที่กว้าง (`aksonocr_lite/det.py`)**: ส่ง `reader=self.reader` จาก `TextDetector.__call__` เข้า `drop_mark_fragments(quads, img_bgr=img_bgr, reader=self.reader)` และเมื่อ `ar > 2.5` (`w / h > 2.5`) ให้ตรวจ `_is_writing(reader, crop_quad(..., allow_rot90=False))` ก่อนทิ้ง กู้คืนบรรทัดหัวกระดาษ/ข้อความจริงที่เดิมถูกลบ เช่น `thaiocrbench/D7A122A5` (`+6.228 pp`), `thaiocrbench/9BBB9DB3` (`+0.937 pp`), `ty_1246E9A0` (`'ไม่เกิน 2,000.- บาท'`, `+0.830 pp`), `ty_26F9D02C` (`'กรุงเทพมหานคร'`, `+1.421 pp`), `ty_AD0FD66E` (`'Emall GHBHOUSEODHIPAYA.CO.TH'`), `ty_CDC4DB78` (`'Program of Nursing Specialty in Oncology'`, `'เฉพาะทาง'`, `'Nursing'`), `ty_9E3893EA` (`'TRAVEL INTERNATIONAL'`)
2. **กัน `assign_lines` ไม่ให้ดึงบรรทัดในคอลัมน์ orphan ขึ้นไปรวมกับบล็อกใกล้เคียง (`aksonocr_lite/pipeline.py`)**: แยกเป็น 2 pass เมื่อ `create_orphan_blocks=True` หากบรรทัด orphan อยู่ห่างขอบบน/ล่างของบล็อกที่ใกล้ที่สุด `>= 0.8 * lh` และมีบรรทัด orphan อีกเส้นที่ซ้อนแนวตั้งแนบชิดกว่า (`v_mate <= 0.45 * lh`, `2.5 * v_mate < v_reg`) ที่ไม่ได้ snap เข้าบล็อกเดียวกัน ให้เก็บไว้รวมในบล็อก orphan แทน (แก้ `ty_80D11A41` `+4.697 pp`, `ty_A336836F` `+4.252 pp`, `ty_6E30E0ED` `+3.627 pp`, `ty_ACD760E5` `+1.989 pp`, `ty_30BAA813` `+0.847 pp`)
3. **แยกคอลัมน์แบนเนอร์สั้นความสูงเท่ากัน 3+ คอลัมน์ (`_try_multi_banner_cols` ใน `sort_block_lines`, `aksonocr_lite/pipeline.py`)**: แยกคอลัมน์ตามช่องว่างแนวนอน `max(12.0, 0.50 * med_h)` เมื่อมี `>= 3` คอลัมน์ที่จำนวนบรรทัดใกล้กัน (`max - min <= 1`), หัว/ท้ายใกล้ระดับ (`<= 0.8 * med_h`), เว้นบรรทัดในคอลัมน์แน่น (`<= 0.6 * med_h`), และไม่ใช่ตารางตัวเลขหรือคู่ `:` KV (แก้ `thaiocrbench/EBDA8D6A` `+2.176 pp`)
4. **ดึง `vision_footnote` ใต้ตาราง/กราฟกลับติดกับบล็อกแม่ (`attach_table_footnotes` ใน `aksonocr_lite/order.py`)**: เมื่อโมเดลลำดับวางบล็อกคอลัมน์อื่น (ที่ไม่ทับแนวนอนกับบล็อกแม่) มาคั่นระหว่าง `table/chart/figure/image` กับ `vision_footnote` ที่อยู่ใต้บล็อกแม่ `0..2.5 * line_h` โดยบังคับให้ `fn` **ต้องอยู่ภายในกรอบคอลัมน์แนวนอนของบล็อกแม่** (`bf[0] >= bp[0] - 1.5 * line_h and bf[2] <= bp[2] + 1.5 * line_h`) เพื่อกันไม่ให้ดึงหมายเหตุกว้างที่ครอบคลุมทั้ง 2 กราฟขึ้นมาแทรกกลาง (แก้ `ty_63E36967` `+7.773 pp`, และคง `C065E1E9`/`0B0966A3` ตรงกับ Wave 2 แบบ bit-exact)
5. **ปรับเกณฑ์ CTC สำหรับ `Al → AI` และแก้จำนวนเงินจุดคู่ (`aksonocr_lite/lm.py`)**:
   - ลด floor ของ `Al → AI` ในบริบทไทยจาก `max(0.10, latin_floor)` เป็น `latin_floor` (แก้ `ocr104/50` `(Al) และอุปกรณ์ → (AI) และอุปกรณ์`, CER `6.67% → 0.00%`, `+6.667 pp`)
   - เพิ่ม `_rescore_double_dot_amounts` แก้จุดหลักพันที่อ่านพลาดในจำนวนเงินรูปแบบ `\d{1,3}(?:\.\d{3})+\.\d{2}` เมื่อ CTC มี `,` รอง (`p(',') >= 0.01`, `p('.') < 0.99`) โดยเว้นรหัสมาตรฐาน (`ICS`, `ISO`, `TIS`, `IP`, `ver`, `version`, `มอก.`) (แก้ `ocr104/68` `63.000.00 → 63,000.00`, CER `11.11% → 0.00%`, `+11.111 pp`; `ty_38274EF4` `1.000.00 → 1,000.00`; `ty_D0741A06` `1.065.48 → 1,065.48`; `ty_C584460B` `1.140.67 → 1,140.67`)
6. **แก้ `ๆ → ฯ` เมื่อติดอักษรไทยโดยมีหลักฐาน CTC + CharLM (`_rescore_paiyannoi` ใน `aksonocr_lite/lm.py`)**: แก้เฉพาะ `ๆ` ที่**ไม่เว้นวรรค**ตามหลังอักษรไทย (ปกป้องหนังสือเก่าก่อน พ.ศ. 2483 เช่น `กรุงเทพ ๆ`, `เหี่ยว ๆ`) เมื่อเป็น `ฯลๆ` (`p_mai < 0.99, p_pai >= 0.01`) หรือ `logp(ฯ) - logp(ๆ) >= 10.0` และ `p_mai < 0.95, p_pai >= 0.03` (แก้ `gazette_2026-06-30-00115208_p0000` CER `0.15% → 0.00%`, `thaiocrbench/ED25450C`, `ty_41C6B25C`, `n33_83`, `n8_11`, `ty_CDC4DB78`, `ty_AD0FD66E`)

**ผลทดสอบที่ยืนยันแล้ว (เทียบ `RC1`, `main` @ `a8d3992`, และ `Wave 2` @ `379374e`)**

| ชุดทดสอบ | RC1 เดิม | `main` (`a8d3992`) | รอบที่ 2 (`379374e`) | **รอบที่ 3 (`wave3b`)** | ผลต่าง vs `379374e` | ผลต่าง vs `a8d3992` | B/W/T vs `379374e` |
|---|---:|---:|---:|---:|---:|---:|---:|
| RC1 `modern_v1` (n=100) | 89.162% | 89.932% | 90.148% | **90.376%** | **+0.228 pp** (CI95 `[+0.028, +0.474]`) | **+0.444 pp** | **12 / 2* / 86** |
| RC1 `receipts` (n=15) | 84.784% | 87.895% | 88.874% | **89.663%** | **+0.789 pp** (CI95 `[+0.133, +1.572]`) | **+1.768 pp** | **5 / 0 / 10** |
| RC1 `business` (n=20) | 79.137% | 79.792% | 80.139% | **80.586%** | **+0.447 pp** (CI95 `[−0.317, +1.426]`) | **+0.794 pp** | **4 / 1* / 15** |
| RC1 `table` (n=32) | 87.171% | 87.171% | 87.171% | **87.173%** | **+0.002 pp** (CI95 `[+0.000, +0.005]`) | **+0.002 pp** | **1 / 0 / 31** |
| RC1 `all_132` (n=132) | 88.679% | 89.262% | 89.426% | **89.600%** | **+0.173 pp** (vs RC1 **+0.921 pp**) | **+0.338 pp** | **13 / 2* / 117** |
| `OpenThaiOCR-Bench-v1` (5-set macro CER, ทางการ) | 0.099181 | 0.099082 | 0.097782 | **0.096952** (**90.305%**) | **−0.000830** (CI95 `[−0.001820, −0.000147]`) | **−0.002130** (CI95 `[−0.003913, −0.000729]`) | **15 / 1 / 399** (415 หน้า) |
| ↳ `ocr104` (n=58) | 0.013967 | 0.013967 | 0.011812 | **0.008747** (**99.125%**) | **−0.003065** | **−0.005220** | — |
| ↳ `thaiocrbench` (n=195) | 0.041881 | 0.041390 | 0.037046 | **0.035990** (**96.401%**) | **−0.001056** | **−0.005400** | — |
| ↳ `royal_gazette` (n=47) | 0.046085 | 0.046085 | 0.046085 | **0.046054** (**95.395%**) | **−0.000031** | **−0.000031** | — |
| ↳ `budget` (n=54) / `old_books` (n=61) | 0.233543 / 0.160426 | เดิม | เดิม | เดิม | 0.000000 | 0.000000 | — |
| Sealed Unseen 142 หน้า (pooled CER, ปิดผนึก) | 0.075877 | 0.075788 | 0.075788 | 0.075860 | +0.000072 (CI95 `[−0.000011, +0.000194]`, คร่อมศูนย์) | vs RC1 **+0.0017 pp** pooled / **+0.0079 pp** page-mean | 1 / 2 / 139 (vs RC1 2/2/138) |

*\*หมายเหตุ RC1 2 หน้าที่คะแนนตัวเลขลดลงเทียบ Wave 2 (`ty_CDC4DB78 −1.454 pp`, `ty_9E3893EA −3.216 pp`) ตรวจสอบแล้วเป็น**ข้อความพิมพ์จริงที่กู้คืนได้**แต่ผู้ทำเฉลยละไว้: `ty_CDC4DB78` กู้ `'Program of Nursing Specialty in Oncology'` (`cconf=0.9825`), `'เฉพาะทาง'`, `'Nursing'` และแก้ `'โครงการๆ → โครงการฯ'` (ตรงเฉลย); `ty_9E3893EA` กู้ `'TRAVEL INTERNATIONAL'` (`cconf=0.9851`) และจัดแถว `'ฮ่องกง 5,915 บาท'` ถูกต้อง · ค่าเฉลี่ยไม่ถ่วงน้ำหนัก 415 หน้าของ `OpenThaiOCR-Bench-v1`: `0.078247 → 0.077319` (`−0.000928`, CI95 `[−0.001747, −0.000305]`, `B/W/T = 15/1/399`; เทียบ `main` `0.080589 → 0.077319`, `19/1/395`; เทียบ `RC1` `0.080820 → 0.077319`, `20/1/394`; เฉพาะหน้า `thaiocrbench/77009AF9` `−0.050 pp` จากการย้ายบรรทัดเดียวในไดอะแกรม)*

- **หมายเหตุชุด RC1 หลังแก้ `attach_table_footnotes` 2 บรรทัด**: ทวน `ty_63E36967` สดแล้วยังคงได้ `+7.773 pp` (`32.37% → 24.59%`) และไม่พบหน้า RC1 อื่นที่ `attach_table_footnotes` ทำงาน · `C065E1E9` และ `0B0966A3` บน OTB กลับมาตรงกับ Wave 2 แบบ bit-exact (`11.02%`, `6.75%`)
- **ชุดเอกสารปิดผนึก 142 หน้า (ไม่เคยเปิดดูรายหน้าระหว่างพัฒนา)**: spot-check `4/4` bit-exact กับ `a8d3992`, `regions` ครบ `142/142`; `charts` (12), `old_books` (54), `tables` (5) ไม่เปลี่ยน (`0.0000 pp`), เปลี่ยนเฉพาะ `general` (71) `3` หน้า (`1/2/68`) ต่างรวมไม่เกิน ~13 อักขระจาก `180,609` ตัว (CI95 คร่อมศูนย์)
- **วัดเวลา CPU แบบสลับคู่ (16 หน้า RC1 × 2 รอบกลับลำดับ = 32 คู่ / 64 ครั้ง, `AKSONOCR_THREADS=2`, เทียบ `a8d3992`)**: `base mean=4,189.30 ms` (`med=3,675.21`, `p95=6,847.43`) vs `new mean=4,218.28 ms` (`med=3,811.31`, `p95=6,924.09`), ผลต่างรวม **`+0.692%`** (**มัธยฐานรายคู่ `−23.32 ms`**, ต่ำกว่าเกณฑ์ `<= +1.5%`), deterministic `16/16` หน้า, `regions` ครบ `64/64` ครั้ง
- **Unit tests (ผ่านครบ 3 รุ่น Python)**:
  - Python `3.12`: **`1,428 passed`** (45.81 s, ชุดเต็มรวม E2E + Space)
  - Python `3.10.19`: **`1,405 passed, 10 skipped, 4 deselected`** (28.88 s)
  - Python `3.13.14`: **`1,405 passed, 10 skipped, 4 deselected`** (25.60 s)

**บทเรียนเชิงลบรอบที่ 3 (ห้ามทำซ้ำ)**

1. **การรวมแถว TATR ภายในช่องเส้นแนวนอน (`fit_rows_to_rules`) แบบไม่ตรวจเส้นแนวตั้ง** ทำให้ตาราง RC1 ถดถอยถึง 26 หน้า (เช่น `ty_79ADE1F2 −7.29 pp`, `ty_1F7EC6DA −5.48 pp`, `ty_2039254F −2.10 pp`) ห้ามรวมแถว TATR ตามเส้นแนวนอนอย่างเดียว
2. **`attach_table_footnotes` ต้องตรวจว่า `fn` อยู่ในขอบเขตแนวนอนของ `parent`** (`bf[0] >= bp[0] - 1.5 * line_h and bf[2] <= bp[2] + 1.5 * line_h`) มิฉะนั้นหมายเหตุกว้างที่คล่อมกราฟคู่ (`C065E1E9 −21.49 pp`, `0B0966A3 −2.57 pp`) จะถูกดึงขึ้นมาแทรกกลาง
3. **ตัวเลขจุดคู่แบบ `ICS : 59.140.30`** (`gazette_2026-04-27-00113465_p0001`) คือรหัสมาตรฐาน ไม่ใช่จำนวนเงิน ต้องคงตัวกัน ASCII-only + code prefix + หลักฐาน `,` จาก CTC เสมอ
4. **หนังสือเก่าก่อน พ.ศ. 2483** (`ws4_50503`, `ws3_43385`) พิมพ์ `ๆ` หลังเว้นวรรค (`กรุงเทพ ๆ`, `เหี่ยว ๆ`) ห้ามแปลง `ๆ` ที่มีช่องว่างนำหน้าเป็น `ฯ`

**ไฟล์แคชรอบที่ 3 (ห้าม commit `.cache/`)**

- `.cache/wave3_eval/{rc1_132_wave3.json,rc1_132_wave3c.json,otb_wave3.jsonl,otb_wave3b.jsonl,otb_wave3d.jsonl,otb_compare_wave3b.json,otb_compare_wave3b_vs_main.json,otb_compare_wave3d.json,wave3_unseen_and_timing.json,wave3_unseen_pages.jsonl,wave3d_unseen_and_timing.json,wave3d_unseen_pages.jsonl,run_unseen_timing.py}`

#### รอบเสริมหลังรีวิวโดย Carbon (High) — Hardening + กู้จุดทศนิยมหายจาก CTC blank frame (`Wave 3d`) · 1 มกราคม 2027

**ผลตรวจรีวิวเชิงลึกจาก Carbon (High)** บน diff `a8d3992..0f6eba2` พบจุดเสี่ยง 4 กลุ่ม แก้ครบทั้งหมดพร้อมเพิ่มตัวกู้จุดทศนิยมหายและ regression tests (ยืนยันบน `feat/wave3-det-orphan-footnote-and-ctc-fixes`):

1. **`aksonocr_lite/order.py`**: ย้าย `attach_table_footnotes` มาทำงาน **ก่อน** `finish_paired_columns` และ `finish_split_masthead` เพื่อคืนคุณสมบัติ idempotent รอบที่ 2 (`settle_order(...) == 0`) และกัน coordinate mismatch ระหว่างหน้าเอียง (`_rbox`) กับ `parent["bbox"]` ที่ไม่มี `_lines`
2. **`aksonocr_lite/pipeline.py`**: เปลี่ยน Pass 2 ของ `assign_lines` เป็น fixed-point pruning loop (กันคอลัมน์ orphan 3+ บรรทัดที่ low-DPI ขาดครึ่ง), เพิ่ม `_try_multi_banner_cols` เข้า `ybands`/`top_wide` พร้อมตัวกัน `max(lens) <= 4` และ `digit_cols < 2` (กันไม่ให้แยกใบเสร็จจำลอง 3 คอลัมน์ 8 แถว `tests/test_tilted_rows.py`), และลบ dead state `block["_table_m_inv"]`
3. **`aksonocr_lite/det.py`**: ใช้ `max(ar, q_w / max(q_h, 1.0)) > 2.5` (tilt-invariant จาก `_line_axes`) สำหรับตัวกัน `_is_writing`, และ clamp `expand_top`/`expand_bot` เฉพาะกับกล่องที่ `_is_writing` กู้คืนไว้จริง (`rescued`) เพื่อกัน `parent` กลืน `wide_hdr` ที่กู้คืน โดยยังคงขยายครอบสระ/วรรณยุกต์ไทยลอยเหนือบรรทัดได้เหมือนเดิม (**บทเรียน**: การ clamp กับกล่องข้างเคียงทุกกล่องที่รอดชีวิตทำให้ `ws3_56976 −0.688 pp` และ `ty_58E654DA −0.062 pp` จึงจำกัดเฉพาะ `rescued` เท่านั้น)
4. **`aksonocr_lite/lm.py`**: ปรับ module docstring ให้ตรงความจริง, กัน `right_ch != "-"` ใน `Al → AI` (กัน `Al-Jazeera → AI-Jazeera`), เพิ่ม `,` ใน negative lookbehind ของ `_DOUBLE_DOT_AMOUNT_RE`, จำกัด `_CODE_PREFIX_RE` เฉพาะ 16 ตัวอักษรหน้ายอดเงิน, จับคู่ตำแหน่ง `[0-9.,]` แบบ 1-to-1 รองรับยอดซ้ำบนบรรทัดเดียวกัน (`1  1.000.00  1.000.00`), แก้ `out[:char_idx]` ใน `_rescore_paiyannoi`, และเพิ่ม **`_rescore_dropped_decimal_amounts`** ตรวจเฟรม blank ของ CTC ระหว่างหลักที่ 3–4 ในยอดรูปแบบ `\d{1,3}(?:,\d{3})*,\d{5}` (`p('.') >= 0.01`)

**ผลยืนยัน `Wave 3d` (เทียบ `0f6eba2` / `a8d3992` / `RC1`)**

- **RC1 132 หน้า**: เทียบ `0f6eba2` **`B/W/T = 1 / 0 / 131`** (`ty_26F9D02C` `84.044% → 84.153%`, **`+0.109 pp`**, กู้ทั้ง `25,90000 → 25,900.00` และ `1,69439 → 1,694.39` ครบ; `ws3_56976`, `ty_58E654DA`, `ws3_40639`, `ws3_55364`, `ws3_53449`, `d35_47` ตรงกับ `0f6eba2` แบบ bit-exact!) → `modern_v1 = 90.377%`, `receipts = 89.670%`, `business = 80.586%`, `table = 87.173%`, `all_132 = 89.601%` (vs RC1 **`+0.922 pp`**)
- **`OpenThaiOCR-Bench-v1` (415 หน้า, `ocrbench_score.py` ทางการ)**: **`mean CER = 0.096952` (`90.305%`)**, `missing=0`, เทียบ `wave3b` **`+0.0000 [+0.0000, +0.0000]`** (`W=0`, เปลี่ยน 1 หน้า `ws4_61743` `+0.000 pp`), เทียบ `main` **`−0.002130` (`[−0.003913, −0.000729]`)**, เทียบ `wave2` **`−0.000830` (`[−0.001820, −0.000147]`)**
- **Sealed Unseen 142 หน้า (ปิดผนึก, ไม่เปิดดูรายหน้า)**: ตรงกับ `0f6eba2` (`pooled CER = 0.075860`, CI95 คร่อมศูนย์; vs RC1 `+0.0017 pp` pooled / `+0.0079 pp` page-mean; `regions 142/142`, spot-check `4/4` bit-exact)
- **32-pair Interleaved CPU Timing (`AKSONOCR_THREADS=2`, vs `a8d3992`)**: `3,978.01 → 4,002.11 ms` (**`+0.606%`**, `med pair diff = +2.04 ms`, `p95: 6,499.09 → 6,485.79 ms`, `deterministic 16/16`, `regions 64/64`, `mean_json_byte_diff = 0.0 B`)
- **Tests (3 รุ่น Python)**: Python `3.12`: **`1,428 passed`** (44.75 s); Python `3.10.19`: **`1,405 passed, 10 skipped, 4 deselected`** (18.60 s); Python `3.13.14`: **`1,405 passed, 10 skipped, 4 deselected`** (17.57 s)

**รายการ Do-Not-Chase เพิ่มเติม (ยืนยันจากเฉลยอ้างอิงแล้ว)**

- **`budget`**: `notice2566_p0136`, `parliament_spec_year_68_00001937_p0310/p0272/p0349`, `parliament_year_66_00001800_p0306` มีคำเฉลยเป็น raw PDF y-stream ที่สลับซ้าย-ขวาปนกัน ขณะที่ตัวอ่านของเราอ่านคอลัมน์ซ้ายจบแล้วต่อคอลัมน์ขวาถูกต้อง 100%
- **`royal_gazette`**: หน้าที่เหลือส่วนใหญ่ (`CER ~7.5–10.9%`, `ogap = 0.00 pp`) มาจากท้ายกระดาษที่มองไม่เห็น `Powered by TCPDF (www.tcpdf.org)` 33 ตัวอักษรใน PDF text layer

### รอบที่ 2: ปรับแนวตารางเอียง จัดกลุ่มคอลัมน์ใบกำกับ กลอนไทย ตารางสรุป/ข้อสอบ และขยายคำศัพท์อังกฤษ · 30 ธันวาคม 2026

**สาขา `feat/table-tilt-and-column-semantics`** (แตกจาก `main` ที่ `a8d3992` หลังรวม [PR #27](https://github.com/Genius-Tree/PruksaOCR/pull/27) ซึ่งมีผลวิจัย PySR และรอบที่ 1 `feat/layout-column-and-orphan-fixes` แล้ว) แก้เฉพาะ `aksonocr_lite/pipeline.py`, `aksonocr_lite/lm.py`, `tests/test_phase5a.py` และบันทึกนี้ โดย **ไม่พบหน้าถดถอยแม้แต่หน้าเดียวใน 689 หน้าที่วัด (`0` worse บน RC1 132 + OTB 415 + Unseen 142)** และไม่มีการลบตัวอักษรที่พิมพ์จริง:

1. **ปรับแนวตารางกว้างที่เอียงเฉพาะส่วน (`Converter._level_table_region`, `_rows_as_printed`, `_table_html` ใน `aksonocr_lite/pipeline.py`)**: ภาพถ่ายโทรศัพท์ที่เอียง 1.5°–5.0° (ต่ำกว่า `level_min_deg=5.0°`) มี `set_row_boxes` แก้ระดับให้บล็อกข้อความแล้ว แต่ `_table_html` / `_rows_as_printed` เดิมตัดภาพตรงตามแกน จึงทำให้ตารางกว้าง (เช่น `ty_41C6B25C` กว้าง 2,864 px เอียง `+2.33°`) ตกขวาเกิน 2 แถว เมื่อ `(x1 - x0) * abs(tan(theta)) >= 0.85 * med_lh` ให้หมุนเฉพาะหน้าต่างรอบตารางด้วย `_levelling` + `cv2.INTER_CUBIC` และแปลงพิกัด `extra_lines` / `extra_spans` และ `numeric_rescue` กลับด้วย `M_inv` / `M_full` ส่วนใบเสร็จแคบ (เช่น `ty_2D4E64D8`) จะไม่ถูกหมุน
2. **รองรับยอดเงินที่มีจุลภาคแต่จุดทศนิยมหาย (`_AMOUNT_RE` ใน `aksonocr_lite/pipeline.py`)**: เพิ่ม `|[0-9๐-๙]{1,3}(?:,[0-9๐-๙]{3})*,[0-9๐-๙]{5}` เพื่อจับยอดอย่าง `25,90000` และ `1,69439` โดยไม่แตะรหัสไปรษณีย์ 5 หลักอย่าง `10230`
3. **รวมวรรคกลอน/กาพย์/บทเพลงไทยที่ถูกแยกเป็น 2 บล็อก (`_is_verse_pair` ใน `join_row_lists`, `aksonocr_lite/pipeline.py`)**: จับคู่บรรทัดซ้าย-ขวาทีละแถวเมื่อทั้งสองฝั่งมี `>= 6` แถว หนึ่งบรรทัดต่อแถว ความยาวมัธยฐาน 9–25 ตัวอักษร (สูงสุด `<= 32`) เป็นอักษรไทย `>= 85%` ตัวเลข `<= 4%` ไม่ใช่รายการเลขข้อ ไม่มี `:` และไม่เกิน 1 ช่องว่างต่อบรรทัดส่วนใหญ่
4. **จัดกลุ่มคอลัมน์ย่อยและโครงสร้างข้อสอบ/ตารางสรุปใน `sort_block_lines` (`aksonocr_lite/pipeline.py`)**:
   - **รวมคอลัมน์คู่ `Label : | Value` ในหัวใบเสร็จ/ใบแจ้งหนี้ (`_is_colon_kv_subpair`, `_has_complete_kv_rows`)**: รวมคอลัมน์ป้ายที่ลงท้าย `:` กับคอลัมน์ค่าข้างเคียงก่อนแยกฝั่งซ้าย-ขวาของบล็อก (แก้ `ty_D0741A06` และ `ty_ACD760E5`)
   - **แยกตัวเลือกเลขข้อเรียงลำดับ `1..5` ออกจากโน้ต/callout ข้างขวา (`_try_numbered_callout_split`)**: รองรับทั้งรายการตัวเลือกแนวตั้งและตารางตัวเลือก 2 คอลัมน์แนวนอน โดยมีโน้ตไม่เกิน 3 บรรทัดทางขวา (แก้ `thaiocrbench/B1D44CA8`)
   - **อ่านตารางสรุป 2 คอลัมน์ที่ห่อหลายบรรทัดทีละเซลล์ตามแถว (`_try_wrapped_row_cells`)**: สำหรับตารางไม่มีตัวเลขที่แยกแถวด้วยช่องว่างแนวนอน `>= 0.55 * med_h` และห่อข้อความหลายบรรทัดทั้งสองฝั่ง พร้อมตัดบรรทัดหัวเรื่องกว้าง/กึ่งกลางด้านบน (`>= 0.55 * sw`) ออกก่อน (แก้ `thaiocrbench/178F2951`)
5. **ขยายคำศัพท์อังกฤษเอกสาร 2 ภาษาและแก้ `Al → AI` เมื่อมีบริบทไทย (`aksonocr_lite/lm.py`)**: เพิ่มศัพท์เอกสารที่พบบ่อย (`insurance`, `assistance`, `services`, `provided`, `claim`, `plain`, `building`, `authorized`, `person`, `director`, `schedule`, `coverage`, `policy`, `travel`, `personal`, `hospital`, `medicine`, `faculty`, `internet`, `international`, `general`, `tear`, `wear`, `near` — **จงใจไม่ใส่ `road` เพื่อกัน `Read → Road`**) และใน `_rescore_latin` แก้คำว่า `Al` เป็น `AI` เฉพาะบรรทัดที่มีอักษรไทย ไม่ติดตัวเลข `p('l') < latin_gate` และมี `I` เป็นตัวเลือก CTC (`p_I >= max(0.10, latin_floor)`)

**ผลทดสอบที่ยืนยันแล้ว (เทียบทั้ง `main` @ `a8d3992` และ `RC1`)**

| ชุดทดสอบ | RC1 เดิม | `main` (`a8d3992`) | รอบที่ 2 (`wave2`) | ผลต่าง vs `a8d3992` | B/W/T vs `a8d3992` |
|---|---:|---:|---:|---:|---:|
| RC1 `modern_v1` (n=100) | 89.162% | 89.932% | **90.148%** | **+0.216 pp** (CI95 `[+0.036, +0.457]`) | **7 / 0 / 93** |
| RC1 `receipts` (n=15) | 84.784% | 87.895% | **88.874%** | **+0.979 pp** (CI95 `[+0.000, +2.181]`) | **3 / 0 / 12** |
| RC1 `business` (n=20) | 79.137% | 79.792% | **80.139%** | **+0.347 pp** (CI95 `[+0.003, +1.018]`) | **4 / 0 / 16** |
| RC1 `table` (n=32) | 87.171% | 87.171% | 87.171% | +0.000 pp | 0 / 0 / 32 |
| RC1 `all_132` (n=132) | 88.679% | 89.262% | **89.426%** | **+0.164 pp** (CI95 `[+0.027, +0.344]`) | **7 / 0 / 125** |
| `OpenThaiOCR-Bench-v1` (n=415, mean CER) | 0.099181 | 0.099082 | **0.097782** | **−0.001300** (CI95 `[−0.002826, −0.000165]`) | **4 / 0 / 411** |
| ↳ `thaiocrbench` (n=195) | 0.041881 | 0.041390 | **0.037046** | **−0.004345** | — |
| ↳ `ocr104` (n=58) | 0.013967 | 0.013967 | **0.011812** | **−0.002155** | — |
| ↳ `royal_gazette` / `budget` / `old_books` | 0.0461 / 0.2335 / 0.1604 | เดิม | เดิม | 0.0000 | — |
| Sealed Unseen 142 หน้า (pooled CER) | 0.075877 | 0.075788 | 0.075788 | 0.0000 (vs RC1 `+0.0089 pp`) | 0 / 0 / 142 (vs RC1 **1/0/141**) |
| Sealed Unseen 142 หน้า (page-mean) | 89.490% | 89.508% | 89.508% | +0.000 pp (vs RC1 `+0.019 pp`) | 0 / 0 / 142 |

- **หน้าที่ดีขึ้นเทียบ `a8d3992` — RC1 (7/132 หน้า, `0` deleted printed chars)**: `ty_ACD760E5` (+7.182 pp), `ty_D0741A06` (+6.650 pp, `Year → Tear`), `ty_26F9D02C` (+4.153 pp), `ty_41C6B25C` (+3.348 pp), `ty_2039254F` (+0.164 pp, `Insuranxe → Insurance`, `Authorizod → Authorized`), `ty_1F7EC6DA` (+0.072 pp, `Direetor → Director`, `Poliey → Policy`), `ty_A336836F` (+0.050 pp, `Assistamce → Assistance`, `Clain → Claim`) · สะสมเทียบ RC1 = **+0.747 pp** (`13/0/119`, `+58` อักขระกู้คืนจากรอบที่ 1 บน `ty_B272389D`)
- **หน้าที่ดีขึ้นเทียบ `a8d3992` — `OpenThaiOCR-Bench-v1` (4/415 หน้า, `missing=0`, นัยสำคัญทางสถิติ CI95 ไม่คร่อมศูนย์)**: `thaiocrbench/B2DEDBA0` (`60.40% → 11.79%`, **+48.609 pp**), `thaiocrbench/178F2951` (`21.27% → 1.27%`, **+20.000 pp**), `thaiocrbench/B1D44CA8` (`24.70% → 8.59%`, **+16.109 pp**), `ocr104/48` (`12.50% → 0.00%`, **+12.500 pp**)
- **วัดเวลา CPU แบบสลับคู่ (16 หน้า RC1 × 2 รอบกลับลำดับ = 32 คู่ / 64 ครั้ง, `AKSONOCR_THREADS=2`, เทียบ `a8d3992`)**: `base mean=3,993.80 ms` (`med=3,927.11`, `p95=6,223.82`) vs `new mean=3,978.38 ms` (`med=3,880.09`, `p95=6,235.41`), ผลต่างรวม **`−0.386%`** (`mean pair diff = −15.42 ms`, `median pair diff = +22.95 ms`, `mean_json_byte_diff = +0.4 B`), deterministic `16/16` หน้า, `regions` ครบ `64/64` ครั้ง (และ `142/142` หน้าบนชุดปิดผนึก; baseline spot-check ตรง `4/4` แบบ bit-exact กับ `a8d3992`)
- **Unit tests**: Python 3.10.19 `1,400 passed, 10 skipped, 4 deselected` (24.26 s); Python 3.13.14 `1,400 passed, 10 skipped, 4 deselected` (41.37 s); Python 3.12 ชุดเต็มผ่าน `1,422/1,423` (แก้ fixture `mcq_grid` ใน `tests/test_phase5a.py` 1 บรรทัดให้สัดส่วนความยาวหมายเหตุสอดคล้องกับ `< 0.50` แล้ว `tests/test_phase5a.py` ผ่าน `14/14` ใน 0.25 s)

**สิ่งตกค้างจากคำเฉลยอ้างอิงที่ค้นพบเพิ่ม (ห้ามแก้ตัวอ่านให้ตามเฉลยที่เสีย)**

- **`old_books` (`wikisource_l4`)**:
  - `ws4_59307` (`CER=1.000`): ภาพพิมพ์เป็น**ภาษาอังกฤษ** (*Aladdin, and the Wonderful Lamp...*) แต่คำเฉลย Wikisource เป็น**ฉบับแปลภาษาไทย**
  - `ws4_78001` (`CER=1.000`, `len 97 → 763`): คำเฉลย Wikisource ถอดเฉพาะหัวกระดาษ 97 ตัวอักษรและละสารบัญทั้งหน้าด้านล่าง
  - `ws4_53961` (`CER=0.686`), `ws4_65395`, `ws4_65399`, `ws4_35705` (`CER ~0.15`): คำเฉลยมีโค้ด MediaWiki ดิบที่ตัวให้คะแนนไม่ได้ล้าง (`|-style="vertical-align:top;"`, `ส4 `, `ส5 `) และละเลขหน้าพิมพ์จริง (`๑๐๑`–`๑๐๓`)
  - `ws4_45570` และ `ws4_77475`: ผู้เรียบเรียง Wikisource ย้ายบล็อกผู้ลงนามรับสนองขึ้นไปไว้บนสุดแทนตำแหน่งจริงท้ายหน้า
- **`royal_gazette`**: `gazette_2026-04-27-00113465_p0002` มีความต่างระหว่างเลขไทยที่พิมพ์จริงกับเลขอารบิกใน PDF text layer รวมถึงท้ายกระดาษ `Powered by TCPDF (www.tcpdf.org)` 33 ตัวอักษร
- **RC1 `table` (32 หน้า)**: `n6_56`, `n46_4`, `n33_83` (และชุดเดียวกัน `n6_*`, `n33_*`, `n46_4`, `d35_54`) มีคำเฉลยเป็นลำดับ PDF y-stream ดิบ ขณะที่ตัวอ่านส่งออก HTML table ถูกต้องตามแถว/คอลัมน์จริง

**สถานะสาขาและไฟล์แคช (ห้าม commit `.cache/`)**

- `main` / `origin/main`: อยู่ที่ `a8d3992` (รวม [PR #27](https://github.com/Genius-Tree/PruksaOCR/pull/27) และ CI ผ่าน 3/3 แล้ว)
- สาขาปัจจุบัน: `feat/table-tilt-and-column-semantics` (ยังไม่ push หรือเปิด PR)
- แคชฐาน `a8d3992` และผลรอบที่ 2: `.cache/wave2_eval/{rc1_132_a8d3992.json,rc1_132_wave2.json,otb_a8d3992.jsonl,otb_wave2.jsonl,otb_compare_wave2.json,wave2_unseen_and_timing.json,wave2_unseen_pages.jsonl}`

### ปรับลำดับคอลัมน์ หัวกระดาษ และกู้แถบข้อความความละเอียดต่ำ · 30 ธันวาคม 2026

**สาขา `feat/layout-column-and-orphan-fixes`** (แตกจาก `e9d707a` ที่ปิดผลวิจัย `thai-pysr`; รายงานเต็ม: [layout-column-and-orphan-fixes.md](layout-column-and-orphan-fixes.md) · [JSON](../eval/layout_fixes_results.json) · [ผลรายหน้าปิดผนึก](../eval/layout_fixes_unseen_pages.jsonl) · [สคริปต์](../eval/bench_layout_fixes.py)) รวมการปรับรอบที่ 1 (`45d795b`) และรอบที่ 2 (`baecd54`) โดยไม่มีการลบตัวอักษร (`0` deleted chars ทั้ง 132 หน้า RC1; เพิ่มเฉพาะ `+58` ตัวที่กู้คืนได้จริงบน `ty_B272389D`):

1. **`assign_lines` (`aksonocr_lite/pipeline.py`)**: เพิ่ม `figure_title` เข้า `_NO_ORPHAN_ABSORB_LABELS`, กัน `HEADING_LABELS` (`paragraph_title`, `doc_title`) ไม่ให้ดึงบรรทัดเหนือขอบบน, กันการดึงบรรทัดข้ามบล็อกที่ไม่ใช่รูปภาพในคอลัมน์เดียวกัน (`>= 25%` ของความกว้างแคบกว่า), และกันการรวม orphan ข้ามศูนย์กลางแนวตั้งของบล็อกที่มีข้อความอยู่
2. **`sort_block_lines` / `_is_paired_key_value_cols` / `_cluster_rows` (`aksonocr_lite/pipeline.py`)**: รองรับการแยกคอลัมน์แบบ DPI-adaptive (`gap_thr = max(12.0, 1.35 * med_h)`) รอบแถบกว้างและหัวข้อกึ่งกลาง (`_is_single_span` แยกออกจากแถบที่ทับซ้อนด้วย padding เล็กน้อย), ละเว้นบรรทัดคู่ในตัวเอง (`_SELF_KV_RE` เช่น `แผ่นที่ : 1/1`, `วันที่ : 6 ก.พ. 2567`) เมื่อคำนวณ `r_ratio` ฝั่งขวา, ใช้ `max(len(r) for r in _cluster_rows(band, lines)) >= 4` สำหรับเกณฑ์แถวตารางกว้าง 4 ช่อง, และกันไม่ให้แยกรายการคู่ `label:` / `: value`, รายชื่อบุคคลหรือกรรมาธิการไทย 2 คอลัมน์ (`_NAME_RE`), และคอลัมน์ label สั้น `< 3` บรรทัด (median `< 25` ตัวอักษร)
3. **`finish_paired_columns` & `finish_split_masthead` (`aksonocr_lite/order.py`)**: เรียงหัว/ที่อยู่ 2 คอลัมน์ที่แยก 2 ชั้น (`[L1, R1, *extras, L2, R2] -> [*extras, L1, L2, R1, R2]`) โดยบังคับให้ `L1` และ `R1` สิ้นสุดใกล้ระดับเดียวกัน (`abs(y1_r - y1_l) <= 1.2 * line_h`) และไม่เป็นคู่ `[HEADING, body, HEADING, body]`; และรวม masthead ฝั่งซ้ายที่ถูกตัดเป็น 2 บล็อกติดกัน (`[L1, R1, L2] -> [L1, L2, R1]`) เมื่อ `R1` อยู่ขวาห่าง `>= 3.0 * line_h` และ `>= 70%` ของความกว้าง `R1` ยังพ้นขวา `L2`
4. **กู้คืนแถบข้อความเดี่ยวความละเอียดต่ำใน `_run_layout_det_rec` (`aksonocr_lite/pipeline.py`)**: เมื่อ PP-DocLayout พบบล็อกข้อความแถวเดี่ยวความมั่นใจสูง (`score >= 0.55`, `8.0 <= bh <= min(22.0, 1.45 * med_lh)`, `bw >= 6.0 * bh`) ที่ไม่มีกล่อง DBNet ทับ (`overlap/area < 0.15`) และไม่ชนตราประทับที่ลบออก ให้ส่งเข้า `_recognize_quads` เฉพาะกล่องนั้นและรับเฉพาะผลที่มั่นใจ (`char_confidence >= 0.88`, `len >= 8`)

- **Unit tests**: `.venv/bin/python -m pytest -q` ผ่าน **1,417 ข้อ** (52.58 วินาที) รวม regression tests ใน `tests/test_phase5a.py` และ `tests/test_settle_order.py`
- **ชุด RC1 (132 หน้า)**: `changed=14/132`, `char_multiset_diffs=[('ty_B272389D', 58, 0)]` (กู้เพิ่ม `+58` ตัว, ลบ `0` ตัว)
  - `modern_v1` (n=100): `89.162% → 89.932%` (**`+0.770 pp`**, 95% CI **`[+0.254, +1.422]`**, **9 ดีขึ้น / 0 แย่ลง / 91 เท่าเดิม**)
  - `receipts` (n=15): `84.784% → 87.895%` (**`+3.111 pp`**, 95% CI **`[+0.610, +6.140]`**, **4/0/11**)
  - `table` (n=32): `87.171% → 87.171%` (`+0.000 pp`, 0/0/32)
  - `all_132` (n=132): `88.679% → 89.262%` (**`+0.583 pp`**, 95% CI **`[+0.189, +1.064]`**, **9/0/123**)
  - หน้าที่ดีขึ้น: `ty_B272389D` (+16.605 pp), `ty_41C6B25C` (+14.687 pp), `ty_66F7F33B` (+12.994 pp), `ty_A336836F` (+10.405 pp), `ty_80D11A41` (+9.147 pp), `ty_C584460B` (+6.227 pp), `ws3_43382` (+3.944 pp), `ty_1F7EC6DA` (+2.685 pp), `ty_557BFDF4` (+0.315 pp) · ไม่พบหน้าถดถอยในทุก 7 หมวด
- **ชุดทางการ `OpenThaiOCR-Bench-v1` (415 หน้า, `ocrbench_score.py --ref base`)**: `missing=0`, `mean CER 0.099181 → 0.099082` (**`delta_cer = -0.0000982`**, 95% CI `[-0.0003091, +0.0000145]`, `acc 90.082% → 90.092%`); `royal_gazette` `0.046085`, `budget` `0.233543`, `old_books` `0.160426`, `ocr104` `0.013967` คงเดิม `0.0000` และ `thaiocrbench` ดีขึ้น `0.041881 → 0.041390` (`BE5569A1` **+8.769 pp**, `607413B9` **+1.514 pp**, `77009AF9` −0.706 pp, เปลี่ยนแปลงรวม 7/415 หน้า และปิดจุดถดถอยจากรอบก่อนครบ 5/5 หน้า: `gazette_p0002`, `p0010`, `p0088`, `84AE897C`, `048AEF1B`)
- **ชุดเอกสารปิดผนึก 142 หน้า (43 เอกสาร, 180,609 อักขระ; ไม่เคยเปิดดูระหว่างพัฒนา)**: ตรวจฐาน `e9d707a` ตรงแบบ bit-exact `4/4` หน้า และ `regions` ครบ `142/142` หน้า · Pooled CER `0.075877 → 0.075788` (**`+0.0089 pp`**, 95% CI `[-0.000315, 0.000000]`), Page-mean `89.490% → 89.508%` (**`+0.019 pp`**, 95% CI `[+0.000, +0.065]`, **B/W/T = `1 / 0 / 141`**; `general` 71, `tables` 5, `old_books` 54 คงเดิม, `charts` 12 ดีขึ้นจาก `ty_A448D1F5` `2.13% → 4.76%` **`+2.627 pp`**, `lines 144→144`)
- **วัดเวลา CPU แบบสลับคู่ (16 หน้า RC1 × 2 รอบกลับลำดับ = 32 คู่ / 64 ครั้ง, `AKSONOCR_THREADS=2`)**: `base mean=3,475.06 ms` (`med=3,128.64`, `p95=5,582.79`) vs `new mean=3,472.73 ms` (`med=3,120.03`, `p95=5,595.12`), ผลต่างรวม **`−0.067%`**, มัธยฐานรายคู่ **`−1.07 ms`**, deterministic `16/16` หน้า, `regions` ครบ `64/64` ครั้ง
- **ตรวจแพ็กเกจและหลายรุ่น Python (macOS ARM64)**:
  - `sdist → wheel` ผ่าน `twine check --strict` ทั้งคู่ (`aksonocr_lite/` 48 ไฟล์ ไม่มี `.onnx`/`.cache`/`.venv`/`weights`/`.img`), SHA-256 wheel `d74a7fc1d010648c9412f8fcd4d820da4f8b0ae78b99e75e71dce84e09846f15`
  - Python `3.10.19`: `1394 passed, 10 skipped, 4 deselected` (19.03 s) + `--help` ทั้ง 2 CLI
  - Python `3.13.14`: `1394 passed, 10 skipped, 4 deselected` (18.58 s) + `--help` ทั้ง 2 CLI
  - Python `3.12` (ชุดเต็มรวม E2E/Space บน `baecd54`): `1417 passed` (52.58 s)
  - ติดตั้ง wheel ใน `.cache/layout_fixes_eval/wheel_venv` + `uv pip check` (51 แพ็กเกจผ่าน) และรัน `pruksaocr` (`standard`) กับ `aksonocr --mode table` จาก `/tmp` บน `n54_38.img` ได้ `lines=145, regions=7` ทั้งคู่ (5.99 s / 5.95 s)

**สถานะสาขาและการส่งต่อข้ามทีม (Branch & PR Topology)**

- `origin/main` อยู่ที่ `b536bac` (รวม PR #26 `feat/document-modes` แล้ว)
- `main` ในเครื่องอยู่ที่ `a199e36` (นำหน้า `origin/main` 1 commit เรื่องแผนวิจัย PySR ยังไม่ได้ push)
- `research/thai-pysr` อยู่ที่ `e9d707a` (ต่อจาก `a199e36`, เพิ่มเฉพาะสคริปต์/ชุดทดสอบ/รายงานวิจัย PySR **ไม่แตะ `aksonocr_lite/`** ยังไม่ได้ push)
- `feat/layout-column-and-orphan-fixes` (สาขาปัจจุบันใน worktree หลัก) ต่อจาก `e9d707a` แก้เฉพาะ `aksonocr_lite/order.py`, `aksonocr_lite/pipeline.py`, `tests/test_phase5a.py`, `tests/test_settle_order.py` และ `docs/ENGINEERING_MEMORY.md` ยังไม่ได้ push เปิด PR หรือออก tag/PyPI
- หากทีมต้องการแยก PR ระหว่างงานวิจัย PySR กับงานแก้ layout เข้า `origin/main`: สามารถรวม `research/thai-pysr` ก่อน หรือ cherry-pick เฉพาะ commit ของ `feat/layout-column-and-orphan-fixes` ลงบน `origin/main` ได้ทันทีเพราะโค้ดไม่ทับกัน (ชนเฉพาะ `docs/ENGINEERING_MEMORY.md`) และห้ามลบ `.claude/worktrees/*` ที่สาขาอื่นใช้งานอยู่

**คำสั่งรันซ้ำและไฟล์แคชในเครื่อง (ห้าม commit `.cache/`)**

- สภาพแวดล้อม: macOS Python 3.12 ใช้ `.venv/bin/python` พร้อม `HF_HUB_OFFLINE=1 AKSONOCR_THREADS=2`
- ทดสอบทั้งหมด: `.venv/bin/python -m pytest -q` (1,417 ข้อ)
- ทวนผล PySR 142 หน้า: `HF_HUB_OFFLINE=1 AKSONOCR_THREADS=2 .venv/bin/python eval/bench_thai_pysr.py` (ใช้แคชใน `.cache/thai_pysr/`)
- ทวนผล RC1 132 หน้า: `HF_HUB_OFFLINE=1 AKSONOCR_THREADS=2 PYTHONPATH=.:.cache/openthaibench_v1 .venv/bin/python .cache/layout_fixes_eval/bench_rc1_132.py` (เทียบกับ `.cache/rc1/runs/rc/` เขียนผลลง `.cache/layout_fixes_eval/rc1_132_new.json` และ `rc1_132_summary.json`)
- ทวนผล `OpenThaiOCR-Bench-v1` 415 หน้า: ใช้ฐานสะอาดที่คำนวณไว้แล้ว `.cache/layout_fixes_eval/otb_base.jsonl` (ตรงกับโค้ดตัวอ่านของ `b536bac`/`e9d707a` ไม่ต้องรันฐานซ้ำ ~8 นาที) รันตัวใหม่ด้วย `HF_HUB_OFFLINE=1 AKSONOCR_THREADS=2 .venv/bin/python .cache/layout_fixes_eval/bench_otb_415.py --out .cache/layout_fixes_eval/otb_new3.jsonl` แล้วให้คะแนนด้วย `.venv/bin/python .cache/openthaibench_v1/ocrbench_score.py ../AksonOCR-Lite/.cache/openthaibench_v1 base=.cache/layout_fixes_eval/otb_base.jsonl new=.cache/layout_fixes_eval/otb_new3.jsonl --ref base --json .cache/layout_fixes_eval/otb_compare3.json`

**ข้อควรระวังและแนวทางที่ทดลองแล้วห้ามทำซ้ำ (Do-Not-Repeat Guardrails)**

- **ห้ามใส่ `HEADING_LABELS` (`paragraph_title`, `doc_title`) ใน `_NO_ORPHAN_ABSORB_LABELS` สำหรับบรรทัดใต้หัวข้อ**: ทำให้ `ty_F45F70C9` ตก −14.09 pp และ `ty_D0741A06` ตก −0.70 pp ให้กันเฉพาะ `"figure_title"` ใน `_NO_ORPHAN_ABSORB_LABELS` ส่วน `HEADING_LABELS` ให้กันเฉพาะการดึงบรรทัดเหนือขอบบน (`lb[3] <= r["bbox"][1] + 0.25 * lh`) **คู่กับ** `_jumped_over(r)` เสมอ มิฉะนั้นบรรทัดเหนือ `paragraph_title` จะกระโดดข้ามหัวข้อลงไปเข้าบล็อก `text` ด้านล่าง (`thaiocrbench/048AEF1B`: `อันตราย -> ขนาดบรรจุ -> 50`)
- **ห้ามคลาย `_is_paired_key_value_cols` กับรายชื่อคน 2 คอลัมน์, คอลัมน์ `:` หรือเติม `l_ratio >= 0.50` บนคอลัมน์ `>= 3` บรรทัด**:
  - รายชื่อ ส.ส./กรรมาธิการ 2 คอลัมน์ (`parliament_spec_year_64_00001465_p0010` −33.38 pp, `p0088` −14.33 pp) มีความยาวมัธยฐาน `> 20` ตัวอักษร ต้องคงอ่านทีละแถวด้วย `_NAME_RE`
  - คอลัมน์หัวข้อสั้น 2 บรรทัดที่มี `:` (`thaiocrbench/84AE897C` `ภาคเหนือ:` / `ภาคกลาง:` −1.15 pp) ต้องคงอ่านทีละแถวด้วย `endswith(":")` / `startswith(":")` และ `min(len) < 3 and min(med) < 25` (ซึ่งยังปล่อยให้คอลัมน์ข้อความยาว 2 บรรทัดบน `ty_A336836F` มัธยฐาน 69.5 ตัวอักษร แยกคอลัมน์ได้ +1.30 pp)
  - ห้ามเช็ก `l_ratio >= 0.50` กับคอลัมน์ซ้าย `>= 3` บรรทัดโดยตรง เพราะแถบย่อย 4 บรรทัดของ `ty_66F7F33B` มีป้ายสั้น `ที่อยู่`, `รับชำระจาก` 2/4 บรรทัด (0.50 พอดี) จะทำให้แถบนั้นถูกตีเป็น wide band และเสียคะแนน +12.99 pp ทั้งก้อน
- **ห้ามเปิด `finish_paired_columns` กับคู่ `[HEADING, body, HEADING, body]` หรือคู่ที่ขอบล่างชั้นบนไม่เสมอกัน (`abs(y1_r - y1_l) > 1.2 * line_h`) และห้ามรวมคอลัมน์ข้างเดียว `[L1, R1, L2]` ที่ไม่มี `R2`**: กรณีแรกทำหน้าคำนิยามราชกิจจาฯ `gazette_2026-04-27-00113465_p0002` (`สถานที่จัดเก็บ | : ห้องสมุด...`) ตก −10.37 pp ส่วนการรวมข้างเดียวโดยไม่มี `R2` ทำ `ty_F45F70C9` ตก −2.77 pp
- **หน้าที่คะแนนต่ำเพราะคำเฉลยอ้างอิงผิดรูปแบบ — ห้ามแก้ตัวอ่านให้ตามเฉลยที่เสีย**:
  - `d35_54`, `n8_11`, `n8_12` ในชุดตาราง 32 หน้า ใช้ลำดับ PDF y-stream ดิบใน `refs[k]["full"]` การปิด `order_in_frames` บนบล็อก `chart` แม้เพิ่มคะแนนเทียบ stream ดิบบน `d35_54` แต่ทำลำดับอ่านตามกล่องจริงบนผังองค์กร/กราฟพัง (`ty_92DAE2DF` −7.69 pp, `ty_3B7999CE` −3.00 pp)
  - `ty_AD0FD66E` และ `ty_30BAA813` มีเส้นประช่องว่าง (`......`) พิมพ์จริงบนเอกสารแต่ผู้ทำคำเฉลยละไว้ ห้ามลบจุดที่มีอยู่จริงบนภาพ
  - หน้า 2 คอลัมน์ในหมวด `budget` ของ `OpenThaiOCR-Bench-v1` บางหน้า (`p0349`, `p0272`, `notice2566_p0136`) มีคำเฉลยที่ดึงจาก PDF stream แบบสลับซ้าย-ขวาทีละบรรทัด ขณะที่ตัวอ่านอ่านทีละคอลัมน์ตามสิ่งพิมพ์จริง ห้ามแก้ reading order ให้สลับคอลัมน์ตาม stream ที่เสีย
  - **ห้ามใช้ `_cluster_rows` แทน `ybands` แบบกวาดทั้งบล็อกใน `sort_block_lines`**: เพราะกล่องผังองค์กร 2 บรรทัดบน `thaiocrbench/607413B9` ซ้อนทับแนวตั้ง ~11 px ข้ามชั้น ทำให้คะแนนตก −1.78 pp ให้ใช้ `_is_single_span` + `span_break` เฉพาะบรรทัดที่พาดกว้างหรืออยู่กึ่งกลางเท่านั้น
  - **สิ่งตกค้างจาก PDF layer ที่ห้ามเลียนแบบใน OCR**: ราชกิจจาฯ แทบทุกหน้าใน `royal_gazette` (CER ~0.06–0.11) มีท้ายกระดาษ 33 ตัวอักษร `Powered by TCPDF (www.tcpdf.org)` อยู่ใน PDF text layer และหน้า `budget` 4 หน้า (`parliament_spec_year_60_00001155_p0070`, `61_00001149_p0005`, `62_00001312_p0002`, `62_00001312_p0035`) มีคำเฉลย mojibake จากฟอนต์ PDF เดิม (CER ~0.98–1.00) ซึ่งไม่ใช่ความผิดของ OCR

**ขั้นตอนก่อนรวมเข้า `main` (พร้อม push / เปิด PR)**

- ยังไม่ได้ push สาขาหรือเปิด PR เพื่อรอการตัดสินใจของทีม คำสั่งพร้อมใช้งาน:
  - `git push -u origin research/thai-pysr` (แยก PR วิจัย PySR ที่ไม่แตะ `aksonocr_lite/`)
  - `git push -u origin feat/layout-column-and-orphan-fixes` (หรือ cherry-pick เฉพาะ commit ของ layout ลงบน `origin/main` หากต้องการแยก PR จาก `research/thai-pysr`)
  - หลังเปิด PR ให้ตรวจ GitHub Actions บน Ubuntu ทั้ง 3 งาน (`Python 3.10`, `Python 3.13`, `Python 3.12 E2E`) และห้ามใช้ tag `v*` ทดสอบเพราะ `release.yml` จะเผยแพร่แพ็กเกจจริง
- ผลยืนยันบนชุดปิดผนึก 142 หน้า (`1/0/141`, ไม่พบการถดถอย), วัดเวลา CPU 32 คู่ (`−0.067%`), และตรวจ wheel / `twine check --strict` / Python `3.10`, `3.12`, `3.13` ผ่านครบแล้วบน macOS ARM64

### วิจัยรุ่นถัดไป · 30 ธันวาคม 2026

**[PySR สำหรับแยกพยัญชนะไทยที่รูปคล้ายกัน](#pysr)** ทดสอบแบบจับคู่ A/B/C/D บนเอกสารใหม่ 142 หน้าแล้ว (คัดซ้ำออก 1 จาก 143 หน้า, `unprobed == probed` ครบ 142/142) ผลคือ `pysr − baseline = 0.0000` (95% CI `[0.0000, 0.0000]`, ผ่านเกณฑ์ภาพ 10 จุด ผ่าน LM 4 จุด ถูก `ThaiNameGuard` บล็อกครบ 4 จุด) และ `linear − baseline = 0.0000` ส่วน `visual_prev − baseline = +0.0033 pp` (95% CI คร่อมศูนย์) จึง **ไม่เปิดใช้และคงค่าเริ่มต้นเดิม** ดู [รายงานเต็ม](thai-pysr.md) · [JSON](../eval/thai_pysr_results.json)

### เปิดข้อมูลบริเวณและเพิ่มโหมดเอกสาร · 30 ธันวาคม 2026

**เปิด [PR #26](https://github.com/Genius-Tree/PruksaOCR/pull/26) จาก `feat/document-modes` เข้า `main` ที่ `7343e9f` แล้ว** [CI ของโค้ด `889b5b3`](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52678181420) ผ่าน 3/3 งานบน Ubuntu โดยใช้ workflow เดิม ไม่ต้องแก้โค้ดเพื่อให้ผ่าน

| งานใน PR #26 | ผลจาก GitHub Actions |
|---|---|
| [Python 3.10](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52678181420/job/163025529636) | ผ่าน 1,383 ข้อ ข้าม 10 ข้อ แยก E2E 4 ข้อไปอีกงาน ตรวจ `pruksaocr --help` และ `aksonocr --help` ผ่าน |
| [Python 3.13](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52678181420/job/163025530061) | ผ่าน 1,383 ข้อ ข้าม 10 ข้อ แยก E2E 4 ข้อไปอีกงาน ตรวจ CLI ทั้งสองคำสั่งผ่าน |
| [Python 3.12 E2E](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52678181420/job/163025529958) | ผ่านครบ 4 ข้อที่ใช้โมเดล ข้าม 2 โมดูลทดสอบ Space เพราะ CI ไม่ได้ติดตั้ง Gradio ผลทดสอบ Gradio ในเครื่องอยู่ด้านล่าง |

ณ เวลาบันทึกยังไม่ได้รวม PR หรือเผยแพร่แพ็กเกจ ตรวจ[ผล CI ของ commit ล่าสุด](https://github.com/Genius-Tree/PruksaOCR/pull/26/checks) ก่อนรวม หลังรวมให้ตรวจ CI บน `main` และ[งานซิงก์ Hugging Face Space](../.github/workflows/sync-hf-space.yml) ด้วย เพราะ PR นี้แก้ไฟล์ใน `space/` และงานซิงก์จะส่งไฟล์เมื่อมี `HF_TOKEN` ดู[วิธีใช้และวิธีวัดซ้ำ](document-modes.md)

- ก่อนเปิดเป็นค่าเริ่มต้น ใช้[สคริปต์วัดเวลา](../eval/bench_region_time.py) อ่าน 16 หน้าบน CPU สลับเปิดและปิด 32 คู่ [เวลารวมเฉลี่ย](../eval/region_time_results.json) รวมการสร้าง JSON อยู่ที่ 3,863.05 มิลลิวินาทีต่อหน้าเมื่อปิด และ 3,849.67 เมื่อเปิด มัธยฐานผลต่างรายคู่ +11.80 มิลลิวินาที เฉพาะการวิเคราะห์บริเวณใช้เฉลี่ย 19.24 มิลลิวินาทีหรือ 0.50% ของเวลารวม สูงสุด 101.16 มิลลิวินาที ตัดสินใจเปิดเพราะขั้นนี้ใช้เวลาน้อยและคงข้อความเดิม ผลยังไม่พอให้สรุปว่าเร็วขึ้น
- ตัวอ่าน CPU ใน Python และ CLI ใช้ `standard` เป็นค่าเริ่มต้น เพิ่ม `regions` ที่อ้างถึงกรอบเดิมใน JSON ขนาดเพิ่มเฉลี่ย 964 ไบต์ต่อหน้า ระบบที่ต้องการรูปแบบเดิมใช้ `--no-thai-regions` หรือ `thai_regions=False` ได้ โหมด `table` แยกตารางในกราฟด้วยกฎเดิม ส่วน `historical` รายงานตำแหน่งคู่อัญประกาศ ทั้งสองเลือกได้ผ่าน `--mode`, `load(mode=...)` และประเภทเอกสารใน Gradio ฝั่ง CPU โดยแยกการตั้งค่าแต่ละคำขอ ทั้งสามโหมดไม่เปิดการแก้คำ กู้ข้อความ หรือเรียงกรอบใหม่
- [ตรวจข้อมูลเทียบ RC1](../eval/bench_document_modes.py) ด้วยชุดเดิม [ผลตรงกัน](../eval/document_modes_results.json) ทุกฟิลด์นอกเหนือจากเวลาและข้อมูลที่เพิ่ม ทั้งชื่อเฉพาะ สระ วรรณยุกต์ ลำดับกรอบ และ Markdown คงเดิม 132/132 หน้า 8,407 กรอบ อ้างถึงแต่ละกรอบครั้งเดียว ตรวจ `table` เพิ่มในชุดย่อย 32 หน้า ได้บริเวณตรงกับ RC1 ที่เปิด `--thai-chart-tables` ทั้งหมด โดยจัด 114 กรอบใน 2 หน้าเป็นตาราง ตรวจ `historical` ในหนังสือเก่า 5 หน้าไม่พบคู่ จึงทวนด้วยหน้าที่ทราบว่ามีอัญประกาศ `ws3_51985` เพิ่ม พบพิกัดตรง 8/8 คู่ในหน้านั้น ผลทั้งหมดใช้ตรวจการทำงาน ยังสรุปความแม่นยำบนเอกสารใหม่ไม่ได้
- macOS Python 3.12 ผ่าน 1,406 ข้อรวม E2E และ Gradio ส่วน Python 3.10 และ 3.13 ผ่านรุ่นละ 1,383 ข้อ ข้าม 10 ข้อและไม่นับ E2E 4 ข้อ ตรวจแพ็กเกจด้วย `twine check --strict` และทวนทั้งสามโหมดจาก wheel ที่ติดตั้งแยกแล้ว

**งานที่เลื่อนไปรุ่นถัดไป** รอบนี้คงการอ่านข้อความในภาพถ่ายและลำดับกรอบกราฟไว้ตาม RC1 อ้างอิง[ปัญหาที่พบก่อนเปลี่ยนค่าเริ่มต้น](release-1.0.0rc1.md)

1. กราฟ `d35_54` คะแนนเต็มหน้าลดจาก 97.54% เป็น 74.95% แม้ข้อความทั้ง 85 กรอบเหมือนเดิม ให้ตรวจลำดับกรอบภายในบล็อกกราฟโดยตรึงข้อความไว้
2. ภาพถ่าย `ty_AD0FD66E` และ `ty_30BAA813` ลดลง 14.88 และ 7.28 จุดตามลำดับ ให้เทียบคำถอดกับภาพก่อนและหลังปรับภาพให้แบน แยกผลของการอ่านกับการเรียงลำดับ แล้วประเมินทั้งหน้าและรายบริเวณด้วยเอกสารใหม่ที่ไม่ได้ใช้พัฒนาก่อนปรับค่าเริ่มต้น

### รวม RC1 เข้า main แล้ว · 30 ธันวาคม 2026

**[PR #25](https://github.com/Genius-Tree/PruksaOCR/pull/25) รวมเข้า `main` เมื่อ 10:53 น. ตามเวลาไทย และ [CI หลัง merge](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52674564567) ผ่าน 3/3 งาน** GitHub สร้าง merge commit [`45295a5`](https://github.com/Genius-Tree/PruksaOCR/commit/45295a5a077b7155c78a6812f80267271469b2a6) จาก `main` ที่ `7d66952` และ `release/1.0.0rc1` ที่ [`22835cb`](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52669337216) ตรวจแล้วว่าไฟล์ที่ Git ติดตามทั้งหมดใน merge commit ตรงกับปลายสาขา RC1

| งานบน main หลัง merge | ผลจาก GitHub Actions |
|---|---|
| [Python 3.10](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52674564567/job/163013635710) | ผ่าน 1,369 ข้อ ข้าม 10 ข้อ ตรวจ `pruksaocr --help` และ `aksonocr --help` ผ่าน |
| [Python 3.13](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52674564567/job/163013635575) | ผ่าน 1,369 ข้อ ข้าม 10 ข้อ ตรวจ CLI ทั้งสองคำสั่งผ่าน |
| [Python 3.12 E2E](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52674564567/job/163013635120) | ผ่านครบ 4 ข้อที่ใช้โมเดล ข้าม 2 โมดูลของ Space ตอนรวบรวมชุดทดสอบเพราะไม่มี Gradio |

รอบนี้ไม่ต้องแก้โค้ดหรือ workflow เพิ่ม ฟีเจอร์ทดลองยังปิดไว้โดยปริยาย ผล benchmark 132 หน้าด้านล่างมาจากการเตรียม RC1 ในเครื่อง ยังไม่ได้สร้าง tag หรือเผยแพร่แพ็กเกจขึ้น PyPI ดู [CI ล่าสุดบน main](https://github.com/Genius-Tree/PruksaOCR/actions/workflows/ci.yml?query=branch%3Amain)

### ประวัติ CI ก่อน merge PR #25 · 30 ธันวาคม 2026

**CI ผ่าน 3/3 งานบน `c698b75`** หลังบันทึกผลรอบแรกใน Engineering Memory แล้ว [CI ของ PR บน `22835cb`](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52669337216) ผ่านครบทั้ง 3 งานอีกครั้งก่อน merge

[ผลการรัน 52668988450](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52668988450) ใช้ [ci.yml](../.github/workflows/ci.yml) เดิมบน `ubuntu-latest` โดยไม่แก้โค้ดหรือข้ามขั้นตอนเพื่อให้ผ่าน

| งานบน GitHub | ผลที่ตรวจจาก log |
|---|---|
| [Python 3.10](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52668988450/job/162995365015) | ผ่าน 1,369 ข้อ ข้าม 10 ข้อ แยก E2E 4 ข้อ ตรวจ CLI ทั้งสองคำสั่งผ่าน |
| [Python 3.13](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52668988450/job/162995365002) | ผ่าน 1,369 ข้อ ข้าม 10 ข้อ แยก E2E 4 ข้อ ตรวจ CLI ทั้งสองคำสั่งผ่าน |
| [Python 3.12 E2E](https://github.com/Genius-Tree/PruksaOCR/actions/runs/52668988450/job/162995364567) | ผ่านครบ 4 ข้อที่ใช้โมเดล ข้าม 2 โมดูลของ Space ตอนรวบรวมการทดสอบเพราะไม่มี Gradio |

ชุดเต็มที่ติดตั้ง Gradio ในเครื่องผ่าน 1,391 ข้อ ดูผลแยกสภาพแวดล้อมด้านล่าง ผล benchmark ด้านล่างยังอ้างอิงการทดสอบในเครื่อง

**งานดูแล CI ภายหลัง** GitHub เตือนว่า `actions/checkout@v4` และ `actions/setup-python@v5` ระบุ Node.js 20 และถูกเรียกผ่าน Node.js 24 ควรอัปเดตสอง action นี้ในงานแยก คำเตือนนี้ไม่ทำให้งานล้มเหลว

### Release Candidate 1.0.0rc1 หลังรวม main · 30 ธันวาคม 2026

**ผลการเตรียม RC1** ทดสอบบนสาขา `release/1.0.0rc1` โดยปิดตัวเลือกทดลองไว้ ดู[บันทึกรุ่น การติดตั้ง ผลทดสอบ และวิธีรันซ้ำ](release-1.0.0rc1.md) · [JSON](../eval/release_rc1_results.json) · [CSV 132 หน้า](../eval/release_rc1.csv) · [ตัวอ่าน](../eval/bench_release.py) · [ตัววัด](../eval/score_release.py)

- เก็บงานจากสาขาเดิมใน `701519a` รวม `origin/main` ที่ `7d66952` ใน `8904da0` แก้ conflict 13 จุดใน 8 ไฟล์ เก็บพฤติกรรม VLM และตัวอ่านสำรองของ main พร้อมตัวเลือกภาษาไทยใน CLI และ API คง `markdown-it-py` และ `rapidfuzz` ในชุด dev ไม่เปลี่ยน main บนเซิร์ฟเวอร์
- **ข้อผิดพลาดที่พบตอนเตรียมรุ่น** การหมุนกรอบเอียง 2 องศาทำให้ความสูงเฉียดเกณฑ์ 54 พิกเซลทั้งใน main และ RC ก่อนแก้ บน x86 วัดได้ 53.999997 เทียบกับ 54.000002 บน ARM จึงแยกเครื่องหมายออกจากบรรทัดผิดในชุดทดสอบ แก้ใน `5d4c082` เฉพาะการเปรียบเทียบโดยเผื่อ 0.0001 พิกเซล ทดสอบกรอบที่ต่าง 0.01 พิกเซลว่ายังแยกตามเดิม ไม่แก้ตัวอักษรโดยตรง
- **การตรวจแพ็กเกจ** สร้าง sdist แล้วสร้าง wheel จาก sdist ผ่าน `twine check --strict` ตรวจไฟล์ตัวอ่านครบ 48 ไฟล์ ตรวจคำสั่ง `pruksaocr` และ `aksonocr` นอกซอร์ส ทดสอบตัวอย่าง `n54_38` ได้ข้อความและกรอบเดิมครบ 145 กรอบเมื่อเปิด `--thai-chart-tables` มีข้อมูล 7 บริเวณเพิ่มใน JSON เท่านั้น เครื่องมือเรียงช่องอยู่ใน `tools/` ของ repository ต้องใช้ checkout เมื่อต้องการชุดประเมินและชุดทดสอบครบ
- **การทดสอบหลังแก้** macOS Python 3.12 ติดตั้ง wheel พร้อม Gradio ผ่าน 1,391 ข้อ Ubuntu 24.04 x86_64 ใน Docker รันตามขั้นตอน CI Python 3.10 และ 3.13 ผ่านรุ่นละ 1,369 ข้อที่ไม่ใช้โมเดล Python 3.12 ผ่าน E2E ทั้ง 4 ข้อ ส่วนที่ข้ามใน Ubuntu มาจาก Gradio ดูรายละเอียดและผล Debian ในบันทึกรุ่น
- **การทวนผล** ใช้ภาพและคำถอดเดิมที่ตรึงไว้ ส่งเฉพาะภาพเข้าตัวอ่าน รันค่าเริ่มต้นของ PruksaOCR เดิม `73c04dc` เทียบกับ main และ RC ตามลำดับ ผลเดิมตรงกับ hash ของ Markdown ที่บันทึกไว้ 132/132 หน้า และผล RC ตรงกับ main ทั้ง JSON ยกเว้นเวลา 132/132 หน้า รวม 8,407 กรอบ ไม่พบการเปลี่ยนข้อความ ชื่อเฉพาะ สระ วรรณยุกต์ หรือรหัสกรอบจาก main ในชุดนี้

| คะแนนเต็มหน้า | เดิม | main | RC |
|---|---:|---:|---:|
| Modern Thai v1 ครบ 100 หน้า | 89.113% | 89.162% | 89.162% |
| เฉพาะเอกสารสมัยใหม่ 95 หน้าในชุดแรก | 88.954% | 88.925% | 88.925% |
| ตาราง 32 หน้า จากรายงาน 16 ฉบับ | 87.647% | 87.171% | 87.171% |

**ข้อสรุปสำหรับทีมสกัดตาราง** เมื่อเปิด `--thai-chart-tables` คะแนนรายบริเวณตามช่องเพิ่ม 84.78% → 86.74% คะแนนตารางตามช่อง 76.39% → 81.40% เมื่อใช้ตัวเรียงใน repository เพิ่ม ได้ 88.96% และ 89.12% ตามลำดับ หัวตารางคงตำแหน่งครบ 365 กรอบ แต่คะแนนตารางเมื่อใช้ลำดับบรรทัด PDF ลด 92.47% → 85.30% ห้ามนำคะแนนเฉพาะการสกัดมาอ้างว่า Markdown แม่นขึ้น ผลนี้เป็นการรันข้อมูลเดิมซ้ำเพื่อเตรียมรุ่นเท่านั้น

**งานค้างที่ควรรับช่วง**

1. ก่อนเผยแพร่แพ็กเกจ ตรวจสิทธิ์ใช้ข้อมูล โมเดล และการตั้งค่า Trusted Publishing อย่าใช้ tag `v*` ในการทดสอบเพราะ [release.yml](../.github/workflows/release.yml) เริ่มเผยแพร่เมื่อ push tag
2. ตรวจลำดับในบล็อกกราฟหน้า `d35_54` ก่อน เปลี่ยนจาก 97.54% เป็น 74.95% ตั้งแต่ main ทั้งที่ข้อความรายกรอบทั้ง 85 กรอบคงเดิม ตรวจภาพถ่าย `ty_AD0FD66E` และ `ty_30BAA813` ต่อ ทวนกับเอกสารใหม่ก่อนปรับค่าเริ่มต้น ส่วนงานจับกลุ่มในช่องรอบถัดไปยังพักไว้ตาม[แผนเดิม](cell-groups.md)

### ประวัติการตรวจก่อนรวม main · 30 ธันวาคม 2026

รายการต่อไปนี้เป็นสถานะก่อนทำ RC ให้ใช้ผลด้านบนเมื่อตัดสินใจเกี่ยวกับรุ่นนี้

**หยุดเพิ่มกฎ OCR ชั่วคราว เตรียมรุ่นทดสอบภายในก่อนเผยแพร่** สถานะนี้ใช้กับงานสะสมใน `fix/vlm-omitted-numbers` บน `73c04dc` และไฟล์ในเครื่อง ณ เวลาตรวจ ยังไม่ได้รวมกับ `main` ไม่ได้เปลี่ยนเวอร์ชัน สร้าง tag หรือส่งแพ็กเกจขึ้น PyPI

**สิ่งที่ยืนยันได้**

- แก้เฉพาะการตั้งค่าทดสอบใน [pyproject.toml](../pyproject.toml) เพิ่ม `rapidfuzz>=3` ใน `dev` หลังพบการโหลดชุดทดสอบล้มเหลว 6 รายการ และเพิ่ม `pythonpath = ["."]` สำหรับ pytest เพื่อให้คำสั่งที่ใช้ใน CI โหลด `eval` และ `tools` จากต้นทางได้ ไม่แตะตัวอ่านหรือค่าเริ่มต้น
- สร้าง sdist แล้วสร้าง wheel จาก sdist ทั้งคู่ผ่าน `twine check` ติดตั้ง wheel ในสภาพแวดล้อมแยกบน macOS รันชุดทดสอบจากสำเนาต้นทางที่มีเครื่องมือและข้อมูลทดสอบครบ Python 3.10.19 และ 3.13.14 ผ่านรุ่นละ 685 ข้อโดยแยก 3 ข้อที่ใช้โมเดลออก Python 3.12.15 ผ่านครบ 688 ข้อ รวม 3 ข้อที่ใช้โมเดล ตรวจ `pruksaocr --help` และ `aksonocr --help` แล้ว ผลนี้ยังไม่ครอบคลุม Linux หรือโค้ดหลังรวมสาขา
- ตรวจภาพจริง `n54_38` ด้วย wheel นอกโฟลเดอร์ต้นทางทั้งค่าเริ่มต้นและ `--thai-chart-tables` ได้ 145 กรอบเท่ากัน ข้อความ กรอบ บล็อก และ Markdown ตรงกัน ต่างเฉพาะเวลาและ `regions` เมื่อเพิ่มชุดเครื่องมือจากต้นทาง ตัวเรียงคืนรหัสเดิมครบ 145 รายการ เป็นการตรวจการติดตั้งหนึ่งหน้า ตัวเลขประเมินความแม่นยำใช้ [รายงานเอกสารจริง](cell-groups.md) แยกต่างหาก
- ให้โหมดอ่านทีละช่องเป็นตัวเลือกสำหรับงานสกัดตาราง คะแนนตามช่อง +7.50 จุด แต่ตามบรรทัด PDF −6.96 จุด จับกลุ่มผิดหนึ่งกรณีใน `n20_27` หัวเดิม 365/365 ตำแหน่ง ห้ามอ้างว่าความแม่นยำของข้อความ Markdown เพิ่มขึ้นจากการเรียงกรอบ

**ขั้นตอนถัดไปก่อนปล่อย เรียงตามลำดับ**

1. **เก็บงานเป็นชุดที่ตรวจสอบได้** ที่เวลาตรวจยังมีไฟล์แก้ไข 7 ไฟล์และไฟล์ใหม่ที่ Git ยังไม่ติดตาม รวมโมดูล `aksonocr_lite/thai_*.py` 13 ไฟล์ เครื่องมือตาราง 8 ไฟล์ ชุดทดสอบ 22 ไฟล์ ตลอดจนเอกสารและข้อมูลประเมิน คัดไฟล์ที่ต้องใช้พร้อมตรวจสิทธิ์เผยแพร่ข้อมูลและโมเดล ให้รวมบันทึกนี้ด้วย หลีกเลี่ยงการนำ `.venv/`, `.claude/` และ `.cache/` เข้ารุ่นเผยแพร่
2. **รวมงานกับ main ในสาขาเตรียมรุ่นแยก** ตรวจ remote ที่ `7d66952` พบ 20 commit ฝั่ง main และ 1 commit ฝั่งงานนี้นับจาก `fd5ec13` การเทียบสามทางรายไฟล์โดยไม่เขียนทับต้นฉบับพบจุดขัดแย้ง 13 ช่วงใน 8 ไฟล์ ได้แก่ `README.md`, `pyproject.toml`, `tests/test_vlm.py` ส่วนไฟล์ใน `aksonocr_lite/` ที่ต้องรวมคือ `cli.py`, `pipeline.py`, `rec.py`, `schema.py`, `vlm.py` เก็บข้อกำหนด `markdown-it-py` ของ main และ `rapidfuzz` ของชุดทดสอบนี้ ตรวจรหัสล่าสุดอีกครั้งก่อนรวม
3. **กำหนดสิ่งที่ผู้ใช้ติดตั้งได้** รุ่นที่ตรวจบรรจุเฉพาะ `aksonocr_lite` ใน wheel มี `--thai-chart-tables` แต่ไม่มี `tools.thai_cell_groups` หรือเครื่องมือใน `tools/` ส่วน sdist มีชุดทดสอบที่ต้องอาศัย `eval/` และ `tools/` นอกแพ็กเกจ แนะนำให้คงเครื่องมือทดลองไว้ใน repository รอบแรก ระบุขอบเขตในคู่มือให้ชัด ถ้าจะส่งเครื่องมือเหล่านี้ให้ผู้ใช้ pip ต้องจัดให้เข้าแพ็กเกจและทดสอบจากนอก repository ก่อน
4. **ตรวจรุ่นที่รวมแล้วจาก checkout สะอาด** รัน [CI บน Ubuntu](../.github/workflows/ci.yml) Python 3.10 กับ 3.13 และ E2E 3.12 พร้อมโมเดล ตรวจว่าไม่มีการข้ามข้อที่ต้องใช้โมเดล สร้าง sdist และ wheel ใหม่ รัน `twine check` ติดตั้ง wheel นอก repository ทดสอบทั้งสอง CLI และเทียบค่าเริ่มต้นกับ main ที่รวมจริงบนชุดทวนผล ตรวจภาษาไทย ชื่อเฉพาะ และการคงรหัสกับข้อความทุกกรอบ
5. **กำหนดเลขรุ่นและตรวจช่องทางเผยแพร่เมื่อพร้อม** ขณะตรวจ `pyproject.toml` กับ `__version__` ยังเป็น `1.0.0` ทั้งคู่ ตรวจสิทธิ์ Trusted Publishing และความพร้อมของไฟล์โมเดลก่อนปล่อย [workflow เผยแพร่](../.github/workflows/release.yml) ทำงานเมื่อ push tag รูปแบบ `v*` จึงไม่ใช้ tag ลักษณะนี้เพื่อทดสอบภายใน

**ผลทดลองล่าสุด 30 ธันวาคม 2026 จับกลุ่มกรอบในช่องก่อนเรียงแถว** [รายงาน](cell-groups.md) เอกสารจริงใหม่ 16 ฉบับ 32 หน้า เทียบรุ่นตรึงหัว เมื่ออ่านทีละช่อง คะแนนตาราง 81.34 → 88.83% รายบริเวณ 86.70 → 88.86% คู่ผิด 2,335 → 848 ลด 63.68% อ่านกรอบทั้งหน้า 90.94 → 94.71% ส่วน Markdown 87.65% คงเดิม เมื่อเทียบลำดับตามบรรทัด PDF แบบรอบก่อน คะแนนตาราง 92.36 → 85.40% ให้ใช้เป็นตัวเลือกแยกสำหรับผู้ที่ต้องการข้อมูลตามช่อง พบกลุ่มผิดหนึ่งแห่งซึ่งไม่ย้ายข้อความ หัวคงเดิม 365/365 กรอบ

**30 ธันวาคม 2026 ตรึงหัวตารางหลายชั้น** [ผลและวิธีทำซ้ำ](header-rows.md) เอกสารจริงชุดใหม่ 10 ฉบับ 32 หน้า คะแนนเท่ารุ่นล่าสุดทุกหน้า ทั้งหน้า 89.79% รายบริเวณ 85.74% ตาราง 92.74% แถวข้อมูลของ 43 ตารางอยู่ในบล็อกเดียวต่อตาราง เมื่อจำลองแบ่งเฉพาะข้อมูลซ้ายขวา คะแนนตารางเพิ่ม 57.72% → 73.53% หัว 545/545 กรอบอยู่ที่เดิม คงเป็นตัวเลือก รอกรณีแบ่งบล็อกเองจาก OCR ข้อผิดพลาดจริงที่ควรแก้ต่อคือหลายกรอบในช่องเดียวกัน

**30 ธันวาคม 2026 ลำดับการอ่านตารางข้ามบล็อก** [ผลและวิธีทำซ้ำ](cross-block-order.md) เอกสารจริงชุดใหม่ 14 ฉบับ 30 หน้า คะแนนเท่ารุ่นล่าสุดทั้งหน้า 87.11% รายบริเวณ 76.74% ตาราง 87.60% ตารางที่กำกับช่อง 25 ตารางอยู่บล็อกเดียวทั้งหมด เมื่อจำลองแบ่งซ้ายขวาบนกรอบจริง คะแนนตารางเพิ่ม 53.71% → 60.70% ภาพจำลองใหม่อีก 12 หน้าพบกรณีเป้าหมายหนึ่งตาราง แก้คู่ผิด 120 → 0 ยังไม่สรุปผลดีต่อการใช้งานจริง เก็บเป็นตัวเลือกที่คืนเฉพาะลำดับรหัส

**30 ธันวาคม 2026 ตารางใต้กราฟข้ามบล็อก** ชุดใหม่ 36 หน้า 14 เอกสาร จัดกลับถูก **527/527 กรอบ** ใน 12 ตารางที่หลุดเข้าเนื้อหาหลายบล็อก รวมทุกตารางกู้ได้ 527/551 กรอบ ทั้งหน้า **87.94734%** เท่ากันสามรุ่น เทียบกับรุ่นล่าสุด คะแนนรายบริเวณ **73.48% → 77.90%** ตาราง **67.63% → 78.70%** เนื้อหา **79.74% → 86.73%** ผลดีอยู่ในสองเล่มจากชุดรายงานเดียวกัน คงเป็นตัวเลือกจนยืนยันข้ามแม่แบบได้ [รายงาน](detached-tables.md) · [ผลสามรุ่น](../eval/detached_tables_results.json) · [ตัวตรวจ](../tools/thai_detached_tables.py)

**29 ธันวาคม 2026 ตรวจตารางที่หลุดเข้ากราฟและตราประทับ** ชุดใหม่ 36 หน้า 17 เอกสารที่ 144 dpi กู้จากกราฟถูก **30/68 กรอบ** ไม่มีกรอบที่ย้ายผิด เทียบกับรุ่นล่าสุด คะแนนตาราง **69.99% → 73.54%** กราฟ **54.55% → 57.64%** รายบริเวณ **74.91% → 76.49%** ทั้งหน้า **85.10952%** เท่ากันสามรุ่น มีผลดี 27 กรอบจากหน้าเดียว ยังไม่เปิดเป็นค่าเริ่มต้น ชุดหลักไม่มีกรอบตารางที่ถูกส่งเข้าตรา ชุดตรวจตราจริงเพิ่ม 7 หน้าไม่มีการย้ายกรอบ [รายงาน](grid-recheck.md) · [ผลสามรุ่น](../eval/grid_recheck_results.json) · [ตัวตรวจ](../tools/thai_grid_recheck.py)

**29 ธันวาคม 2026 ตารางที่หลุดเข้าเนื้อหาและพิกัดขีด** ชุดใหม่ 36 หน้า 11 รายงาน รุ่นทดลองได้คะแนนเท่ารุ่นล่าสุด ทั้งหน้า **85.39%** ตาราง **79.45%** และรายบริเวณ **68.33%** ไม่พบกรอบตารางที่ถูกจัดเป็นเนื้อหาในชุดหลัก 144 dpi กฎใหม่จึงไม่ได้ย้ายกรอบ พบขีดที่อ่านตกเพิ่ม 11 จุดในข้อมูลพิกัดแยกต่างหาก รักษาข้อความและลำดับเดิมครบทุกหน้า คงกฎปิดไว้โดยปริยาย [รายงานและวิธีรัน](body-tables.md) · [ผลรวม](../eval/body_tables_results.json) · [CSV รายหน้า](../eval/body_tables.csv)

**29 ธันวาคม 2026 ตารางที่มีช่องว่างและขีด** ชุดหลัก 29 หน้า 12 รายงาน คะแนนข้อความตารางของรุ่นเดิม → ล่าสุด → ทดลอง **22.06% → 35.48% → 53.51%** กราฟ **15.49% → 25.50% → 36.43%** ทั้งหน้า **83.51652% เท่ากัน** แยกเพิ่ม 156/207 กรอบที่ติดกราฟ โดย 144 กรอบมาจากรายงานฉบับเดียว การอ่านขีดเดี่ยวตรงช่องยังอยู่ที่ 10/24 ช่อง คงตัวช่วยไว้เป็นตัวเลือก [รายงาน](sparse-tables.md) · [ผลรวม](../eval/sparse_tables_results.json) · [CSV รายหน้า](../eval/sparse_tables.csv)

**29 ธันวาคม 2026 ยืนยันบนตารางใต้กราฟจริงและทดลองลำดับอ่าน** รายงานใหม่ 12 ฉบับ 25 หน้า กฎที่ตรึงไว้ดึงกรอบตารางในกรอบผสมได้ **559/688 หรือ 81.25%** เมื่อตัดรายงานที่มีผลมากที่สุดเหลือ 52.04% การจัดลำดับตามช่องเพิ่มคะแนนข้อความตารางจาก 56.15% เป็น 56.46% ดีขึ้นหน้าเดียว ทั้งหน้า 85.84768% เท่ากันทุกระบบ ใช้เพื่อช่วยตรวจ คงค่าเริ่มต้นเดิมและห้ามนำคู่ตัวเลขไปแก้ข้อความ [รายงาน](chart-confirmation.md) · [ผลรวม](../eval/chart_confirmation_results.json) · [แยกรายงาน](../eval/chart_confirmation.csv)

**29 ธันวาคม 2026 แยกตารางในกรอบกราฟ** เอกสารจริงชุดใหม่ 46 หน้า รุ่นล่าสุดและตัวแยกได้ OCR ทั้งหน้า **77.55220% เท่ากัน** กฎที่ตรึงไว้ก่อนเห็นผลเพิ่มคะแนนข้อความตามประเภทจาก 62.89% เป็น 67.41% แต่พลาดตารางในกรอบผสมจริงทั้ง 2 กรอบ กฎเสริมแยกได้ 94/94 กรอบบรรทัดเมื่อทดสอบซ้ำ เก็บ `thai_chart_tables=True` เป็นตัวเลือกจนกว่าจะยืนยันบนกรอบผสมจริงจากเอกสารใหม่ ห้ามใช้ป้ายตารางแก้ข้อความ [รายงาน](chart-tables.md) · [ผลชุดใหม่](../eval/chart_tables_results.json) · [ผลทดสอบซ้ำ](../eval/chart_tables_replay.json)

**29 ธันวาคม 2026 แยกบริเวณและตรวจคำถอด** เอกสารสมัยใหม่ชุดใหม่ 40 หน้า ได้คะแนน OCR ทั้งหน้า **83.09403% เท่ากันทั้งสามรุ่น** เมื่อนำข้อความไปจัดตามประเภทบริเวณ คะแนนเพิ่มจาก 55.48102% เป็น 62.41696% ตัวแยกบริเวณคงข้อความและกรอบเดิมครบทุกหน้า ให้ใช้ `thai_regions=True` เพื่อวิเคราะห์เท่านั้น งานแรกคือแยกตารางออกจากกราฟที่อยู่ในกรอบใหญ่เดียวกัน [รายงานและวิธีรัน](modern-regions.md) · [ผลแยกประเภท](../eval/modern_regions.csv) · [ผลรายหน้า](../eval/modern_regions_pages.jsonl)

**29 ธันวาคม 2026 เอกสารสมัยใหม่ยังไม่ดีขึ้น** [Modern Thai OCR Benchmark v1](modern-thai-ocr.md) ได้ 88.95435% ทั้ง PruksaOCR เดิมและรุ่นล่าสุด ข้อความดิบตรงกันทุกตัวทั้ง 95 หน้า ส่วนต่าง +0.05453 จุดเปอร์เซ็นต์ของชุดครบ 100 หน้ามาจากหนังสือเก่า 2 หน้า ให้ตรวจขอบเขตคำถอดบนกราฟและภาพแทรกเป็นอันดับแรก แล้ววัดการจับคู่ยอดเงินกับรายการในใบเสร็จ คงค่าเริ่มต้นตัวอ่านไว้ก่อน

**29 ธันวาคม 2026 ตรวจเครื่องหมายเพิ่มได้โดยคงข้อความเดิม** เปิด `thai_quote_adaptive=True` เพื่อรายงานพิกัดเท่านั้น ทดสอบเอกสารราชการ พ.ศ. 2563–2568 แยก 50 หน้า ได้คะแนน OCR 97.39629% ทั้งสามรุ่น ตัวอย่าง 20 หน้าพบอัญประกาศเพิ่มจาก 31/70 เป็น 43/70 คู่ ควรทดสอบตามประเภทเอกสารที่จะใช้งานจริง คะแนนหนังสือเก่าใช้ทำนายผลกับเอกสารสมัยใหม่ไม่ได้ [รายงาน](thai-quote-adaptive.md) · [ผลสมัยใหม่](../eval/thai_quotes_modern_results.json) · [ผลคละยุค](../eval/thai_quotes_adaptive_results.json)

**29 ธันวาคม 2026 อัญประกาศคู่ควรใช้เพื่อรายงานเท่านั้น** เปิด `thai_quote_pairs=True` เมื่อต้องการตรวจพิกัดจากภาพ คงการย้ายกรอบอัตโนมัติปิดไว้ ชุดยืนยันอิสระ 58 หน้า 8 เล่มให้คะแนนเท่ารุ่นล่าสุด 89.77851% ตรวจภาพยืนยันได้ทั้ง 3 คู่ที่รายงาน แต่ในตัวอย่างที่นับคู่จากภาพล่วงหน้าพบเพียง 1 จาก 7 คู่ [รายงานและวิธีรัน](thai-quotes.md) · [ผลชุดยืนยัน](../eval/thai_quotes_final_results.json)

**28 ธันวาคม 2026 คงตัวจัดกรอบเล็กปิดไว้** การเพิ่ม `thai_small_boxes=True` หลัง Line Segmentation ให้ผลเท่าเดิมทุกหน้า ทั้งชุดสุ่ม 171 หน้าและรายงานการประชุม 64 หน้า กฎผ่านการทดสอบกับกรณีเก่า แต่ไม่ย้ายกรอบใดเลยในชุดใหม่ จึงยังไม่มีหลักฐานว่าช่วยเพิ่มความแม่นยำทั่วไป [รายงานและวิธีรัน](thai-small-boxes.md) · [ตำแหน่งที่ตรวจจากภาพ](../eval/thai_small_boxes_review.jsonl)

**การแบ่งบรรทัดยังเป็นตัวเลือกทดลอง** ผลยืนยันบนหนังสือใหม่ 141 หน้า จาก 15 เล่ม เพิ่มคะแนนจากรุ่นที่มี Reading Order แล้ว 88.21626% เป็น 88.37021% ลดระยะแก้ไข 195 จุด (1.25%) โดยไม่เปลี่ยนข้อความในกรอบเดิม ผลที่เพิ่มมาจาก 8 หน้า อีก 132 หน้าคะแนนเท่าเดิม และ 1 หน้าแย่ลง 1 จุด ประโยชน์กระจุกใน 5 เล่ม ควรทดสอบกับเอกสารรูปแบบอื่นก่อนขยายการใช้งาน

- งานที่ต้องรักษาข้อความจากตัวอ่านต้นฉบับทุกกรอบ ให้เริ่มที่ `thai_reading_order=True` และ `thai_line_segmentation=True` โดยปิดตัวแก้ข้อความและระบบกู้ข้อความ คงข้อความในกรอบรวมถึงชื่อ สระ และวรรณยุกต์ อนุญาตให้เปลี่ยนลำดับและสลับตัวคั่นช่องว่างกับการขึ้นบรรทัดระหว่างกรอบเท่านั้น
- หากต้องการทำซ้ำตัวเลข 88.37021% ให้ใช้ [การตั้งค่ารุ่นทดลองเต็ม](thai-segmentation.md#วิธีใช้และรันซ้ำ) ซึ่งเปิดการยืนยันคำ การคัดกรอบซ้อน และระบบกู้ข้อความตามรุ่นก่อนร่วมด้วย คะแนน 88.37021% วัดกับการตั้งค่านี้เท่านั้น
- สำหรับงานที่ต้องเก็บรูปแบบเดิมทั้งหมด ให้คงผล OCR ดิบไว้แยกจากข้อความจัดหน้า ใช้ `page.lines` เป็นทะเบียนกรอบเดิม อ่านตาม `page.blocks` และ `block.line_ids` เมื่อต้องการลำดับสำหรับแสดงผล รหัสกรอบและรหัสบล็อกใช้ชี้กลับต้นทาง
- การทดลองแบ่งบรรทัดรอบก่อนผ่านการทดสอบอัตโนมัติ 449 ข้อ ผลจริงจาก `Converter.document` และ PruksaOCR ต้นฉบับ `73c04dc` ตรงกับผลวัดบนชุดยืนยันทุกหน้า ไม่ได้เปลี่ยนค่าเริ่มต้นหรือฝึกน้ำหนักใหม่

## บันทึกการทดลองและเหตุผล

แต่ละแถวใช้ชุดเอกสารของการทดลองนั้น อ่านผลต่างภายในแถวเดียว ห้ามนำคะแนนจากคนละชุดมาลบกันเพื่อสรุปประโยชน์ของฟังก์ชัน

| การทดลอง | หลักฐานที่ใช้ตัดสินใจ | ข้อสรุปที่นำไปใช้ต่อ |
|---|---|---|
| [ตรวจภาพตัดจากเอกสารจริงและยืนยันด้วยภาษา](thai-visual-real.md) | 415 หน้า เฉลี่ย 5 หมวด 88.3338% → 88.3660% มี 6 หน้าแย่ลง | ตัวอ่านที่มั่นใจอาจแก้คำถูกให้ผิด เก็บผลเดิมไว้ตรวจได้เสมอ |
| [จำกัดการแก้พยัญชนะ](thai-visual-consonants.md) | 401 หน้า 91.40287% → 91.40588% | ผลต่างน้อยและยังมีหน้าแย่ลง ให้ความสำคัญกับการคงสระและเครื่องหมาย |
| [คำซ้ำ](thai-repeat.md) และ [คะแนนเสริม](thai-repeat-bonus.md) | คำซ้ำช่วยกันบางคำผิด แต่กฎบังคับตัดโอกาสแก้คำถูกออกด้วย ชุดยืนยันคะแนนเสริมเหนือรุ่นเดิมเพียง 0.00068 จุดเปอร์เซ็นต์ | ใช้หลักฐานที่เป็นอิสระจากผลแก้ไข ไม่ใช้ข้อความที่เพิ่มใหม่รับรองตัวเอง |
| [การป้องกันชื่อเฉพาะ](thai-context-names.md) | 110 หน้า 85.01100% เท่ารุ่นคะแนนเสริม | กฎชื่อช่วยบางกรณีแต่ตัดคำสามัญด้วย ต้องเก็บกรณีข้ามกรอบทดสอบแยก |
| [วิเคราะห์ข้อผิดพลาดเดิม](thai-error-analysis.md) | 2,087 หน้า อักขระเกินและขาดรวม 68.09% ของระยะแก้ไข กลุ่มพยัญชนะที่เคยทดลอง 1.13% | ตรวจการตรวจจับและการจัดหน้าก่อนขยายการเดาคำ |
| [กรอบซ้อน](thai-overlap.md) และ [อักษรละตินเกิน](thai-ornaments.md) | 143 หน้า ลดระยะแก้ไขจากรุ่นก่อน 161 จุด อีกชุด 171 หน้า ลดเพิ่ม 56 จุด | การคัดกรอบต้องมีหลักฐานภาพทั้งบรรทัด เป็นคนละขั้นกับการจัดกลุ่มที่ต้องเก็บทุกกรอบ |
| [กู้ข้อความ](thai-recovery.md) | 164 หน้า คะแนนเท่ารุ่นก่อน พบข้อความที่ดูเหมือนหาย 43 จาก 81 ช่วงอยู่ในหน้าเดิมแล้ว | ตรวจลำดับก่อนเติมคำ การซ่อนบรรทัดจำลองใช้ทดสอบกลไกเท่านั้น |
| [Reading Order](thai-order.md) | ยืนยัน 107 หน้า +1.33676 จุดเปอร์เซ็นต์จากรุ่นก่อน ระยะแก้ไขลด 13.59% | ตรวจแนวทุกคู่ก่อนย้าย ป้องกันกรอบสั้นเชื่อมบรรทัดบนกับล่าง |
| [Line Segmentation](thai-segmentation.md) | ยืนยัน 141 หน้า +0.15395 จุดเปอร์เซ็นต์จากรุ่นก่อน ช่วงความเชื่อมั่น 95% [+0.04750, +0.28502] | ได้ประโยชน์เพิ่มจาก Reading Order แต่ซ้อนทับกันบางส่วน ควรวัดการจัดแถวจากภาพด้วย |
| [กรอบขนาดเล็ก](thai-small-boxes.md) | 171 หน้า 91.43472% → 91.43472% และ 64 หน้า 86.15398% → 86.15398% | ตรวจภาพพบอัญประกาศปิด 8 จุดที่ไม่ได้ย้าย ควรหาหลักฐานจากอัญประกาศคู่ก่อนย้ายกรอบกลางแถว |
| [อัญประกาศคู่จากภาพ](thai-quotes.md) | นำร่อง 146 หน้า 89.61369% → 89.61369% ยืนยัน 58 หน้า 89.77851% → 89.77851% | ตรวจพบ 23 คู่ตรงภาพทั้ง 23 คู่ แต่ยังพลาดเครื่องหมายหลายจุด ไม่มีการย้ายกรอบเพิ่มในทั้งสองชุด |
| [แยกหมึกตามบริเวณและตรวจหลายขนาด](thai-quote-adaptive.md) | อัตราพบคู่ในตัวอย่างคละยุค 22.00% → 48.00% และสมัยใหม่ 44.29% → 61.43% | ตรวจเพิ่ม 31 ตำแหน่ง ถูก 30 ผิด 1 จุด ข้อความก่อนและหลังเปิดตัวตรวจตรงกันครบ 138 หน้า |
| [Modern Thai OCR Benchmark v1](modern-thai-ocr.md) | 100 หน้า 89.11299% → 89.16752% เฉพาะสมัยใหม่ 95 หน้า 88.95435% เท่ากัน | ตัวเลขที่อ่านได้จากกราฟอาจถูกนับเป็นส่วนเกิน ให้ตรวจคำถอดรายบริเวณก่อนปรับตัวอ่าน |
| [แยกบริเวณและตรวจคำถอด](modern-regions.md) | 40 หน้า 1,691 กรอบ จัดถูก 75.40% → 78.00% ตรวจพบหน้าที่คำถอดขาดข้อความภาพ 8/13 → 10/13 | OCR ทั้งหน้าและในขอบเขตคงที่เท่าเดิม ห้ามใช้ป้ายประเภทเป็นเหตุให้ตัดข้อความ |
| [แยกตารางในกรอบกราฟ](chart-tables.md) | 46 หน้า 4,995 กรอบ จัดถูก 77.94% → 93.47% ก่อนปรับกฎ และ 95.36% เมื่อทดสอบซ้ำ | 661/776 กรอบที่ดีขึ้นครั้งแรกมาจากสามหน้าในรายงานเดียว คงตัวเลือกปิดและวัดกรอบผสมจริงแยกต่างหาก |
| [ยืนยันบนกรอบผสมและเรียงตามช่อง](chart-confirmation.md) | 25 หน้า 2,360 กรอบ จัดถูก 57.54% → 86.74% คะแนนรายประเภท 47.46% → 60.01% → 60.08% | ผลส่วนใหญ่มาจากการแยกบริเวณ จับคู่หัวกับตัวเลขตรงทั้งช่องและข้อความ 388/578 ให้ตรวจตารางแถวเบาบางและขอบเขตกราฟก่อน |
| [ตารางที่มีช่องว่างและขีด](sparse-tables.md) | 29 หน้า 2,208 กรอบ จัดถูก 74.46% → 81.52% ข้อความรายบริเวณ 44.33% → 51.02% | ตัดรายงานที่ให้ผลมากที่สุดแล้วแยกเพิ่ม 12/41 กรอบ ตรวจกรอบตารางที่ถูกส่งเข้าเนื้อหาต่อ |
| [ตารางที่หลุดเข้าเนื้อหาและพิกัดขีด](body-tables.md) | 36 หน้า 3,812 กรอบ รุ่นล่าสุดกับทดลองจัดถูก 95.25% เท่ากัน พิกัดขีดครอบคลุมเพิ่มจาก 29/48 เป็น 40/48 ช่อง | คะแนนชุดจริงไม่เพิ่ม แยกการจำลองป้ายหายและการทวนคำกำกับออกจากคะแนนหลัก |
| [ตารางที่ถูกจัดเป็นกราฟและตราประทับ](grid-recheck.md) | จัดประเภทถูก 3,208 → 3,238 จาก 3,593 กรอบ เมื่อตัดเล่มที่มีผลมากที่สุด คะแนนรายบริเวณดีขึ้นเพียง 0.02 จุด | คงเป็นตัวเลือก แยกผลตราจริงจากตัวอย่างจำลองและหน้าอื่นในเล่มพัฒนา |
| [ตารางใต้กราฟที่แยกหลายบล็อก](detached-tables.md) | ติดป้ายกรอบถูก 4,315 → 4,842 จาก 5,104 กรอบ ไม่ย้าย 47 กรอบข้างเคียงในบล็อกผสม | ตรวจแนวเส้นและค่าข้ามบล็อกโดยเว้นป้ายแกน ตรวจลำดับอ่านกับความตรงรายช่องแยกกัน |
| [การอ่านข้ามบล็อกในตารางเดียวกัน](cross-block-order.md) | PDF จริง 30 หน้า ผลเท่าเดิมทั้งหมด กรณีจำลองแบ่งบล็อกเพิ่ม 6.99 จุดในตาราง ภาพจำลองใหม่เพิ่ม 1.56 จุด | รักษาข้อความและลำดับต้นฉบับ ใช้แยกเฉพาะมุมมองตาราง รอยืนยันกับกรณีข้ามบล็อกที่เกิดจริง |
| [ตรึงหัวหลายชั้นแล้วเรียงแถวข้อมูล](header-rows.md) | PDF จริง 32 หน้า เท่ารุ่นล่าสุดทุกตัววัด แบ่งเฉพาะข้อมูลในการจำลองเพิ่ม 15.81 จุดในตาราง | คงตำแหน่งหัวและข้อความทั้งหมด ยืนยันผลจริงบนตารางที่ OCR แยกบล็อกเองก่อนเปิดใช้ทั่วไป |
| [จับกลุ่มกรอบในช่องก่อนเรียงแถว](cell-groups.md) | เอกสารจริง 32 หน้า ตารางแบบทีละช่อง +7.50 จุด แบบบรรทัด PDF −6.96 จุด คู่ผิดลด 63.68% | คงสองมุมมองแยกกัน ตรวจแถวย่อยที่ไม่มีเส้นและแถวที่มีข้อความยาว |

## รายละเอียดรอบจับกลุ่มกรอบในช่องก่อนเรียงแถว

- **วิธีใช้** [ตัวเรียง](../tools/thai_cell_groups.py) รับภาพตั้งตรงและ JSON หน้าเดียวจาก `tools.thai_detached_tables` ต่อจาก `header_row_order` ตรวจเส้นเต็มความกว้างและแนวแบ่งที่ตรงกับแถวข้างเคียง จับคู่จำนวนกับค่าในวงเล็บหรือข้อความริมตารางที่ขึ้นหลายบรรทัดก่อนเรียงรหัส คงลำดับภายในช่อง ไม่เติมช่องว่าง เก็บ `line_order` กับ `tables` แยกออกมา `fixed_ids` รวมทั้งหัวและกรอบที่งดเรียง ห้ามตีความเป็นหัวทั้งหมด
- **ผลเอกสารจริง** [คะแนนรวม](../eval/cell_groups_results.json) · [CSV รายหน้า](../eval/cell_groups.csv) · [กรอบและลำดับ](../eval/cell_groups_pages.jsonl) เทียบ `73c04dc` → `3886bfd2dc2b` พร้อมกฎถึง `header_row_order` → จับกลุ่มในช่อง Markdown ทั้งหน้า 87.65% ทั้งหมด [อ่านกรอบทั้งหน้าตามช่อง](../eval/cell_groups_readout.json) 90.94 → 90.94 → 94.71% รายบริเวณ 111 คู่หน้าและประเภท 84.75 → 86.70 → 88.86% ตาราง 76.33 → 81.34 → 88.83% เนื้อหา 90.67% กราฟ 55.34 → 61.59 → 61.59% หัวกระดาษ 92.31% ท้ายกระดาษ 97.14% จัดประเภทถูก 3,177 → 3,291 → 3,291 จาก 3,401 กรอบ
- **ความหมายของคะแนน** [คำกำกับ](../eval/cell_groups_plan.jsonl) เก็บคำถอด PDF และคำถอดที่จัดตามช่องด้วยพิกัดต้นทาง ใช้ข้อความชุดเดียวกัน เมื่อวัดตามบรรทัด PDF แบบเดิม รายบริเวณ 87.93 → 89.88 → 87.87% ตาราง 87.35 → 92.36 → 85.40% รุ่นใหม่ดีขึ้นตามช่อง 12 หน้าใน 4 ฉบับคือ `n6`, `n33`, `n54`, `d36` แต่ลดลงตามบรรทัดทั้ง 12 หน้า อีก 20 หน้าเท่าเดิม ช่วง 95% แบบสุ่มซ้ำทั้งเล่มของผลต่างคะแนนตารางตามช่อง +0.68 ถึง +13.92 จุด ใช้เป็นตัวเลือกสำหรับงานอ่านตารางเท่านั้น
- **ตรวจความถูกต้อง** 40 ส่วนข้อมูล 2,407 กรอบ คู่ต่างช่องผิด 2,335 → 848 จาก 102,125 คู่ หัวคงตำแหน่งครบ 365 กรอบ ข้อความทุกตัวรวมชื่อเฉพาะ สระ วรรณยุกต์ และ Markdown คงเดิม ไม่มีกรอบเพิ่ม ลบ หรือซ้ำ จับกลุ่มตรงเฉลยทั้งช่อง 409/410 กลุ่ม ตัวเลขกับค่ากำกับในวงเล็บที่ติดกัน 0 → 326 จาก 454 คู่ที่ตรวจรูปแบบได้ วัดลำดับเท่านั้น `n20_27` รหัส 67 และ 68 ถูกจัดกลุ่มผิดเพราะเป็นสองแถวย่อยไม่มีเส้น ไม่เปลี่ยนตำแหน่งกรอบ ตรวจแถวย่อยบนภาพและเพิ่มช่วงกำกับก่อนวัดซ้ำทั้งสามระบบ ไม่ปรับกฎหลังเปิดชุดใหม่
- **การทำซ้ำ** [เตรียมชุด](../eval/prepare_cell_groups.py) · [วัดผล](../eval/bench_cell_groups.py) · [ตรวจทั้งหน้า](../eval/audit_cell_groups.py) · [หน้าดูผล](../eval/view_cell_groups.py) · [ทดสอบ](../tests/test_cell_groups.py) ผ่านทั้งโครงการ 688 ข้อ รวมข้อใหม่ 18 ข้อ [ทวนชุดพัฒนา](../eval/cell_groups_development.json) 32 หน้าเดิม 197 → 9 คู่ผิด สามหน้าเป้าหมายแก้ได้ 150/150 คู่ ห้ามนำมารวมผลชุดใหม่

## รายละเอียดรอบตรึงหัวตารางหลายชั้น

- **วิธีใช้** [ตัวเรียง](../tools/thai_header_rows.py) รับภาพตั้งตรงและ JSON จาก `tools.thai_detached_tables` เริ่มจาก `cross_block_order` ตรวจเฉพาะตารางที่ยังไม่ถูกเรียง แยกหัวด้วยเส้นเต็มความกว้างและความสูงแถว ตรวจแนวคอลัมน์ต่อเนื่องผ่านส่วนข้อมูลอย่างน้อย 3 แถว 4 คอลัมน์ จากอย่างน้อยสองบล็อกในตารางเดียวกัน ย้ายรหัสเฉพาะตำแหน่งแถวข้อมูล งดเมื่อมีหลายกรอบในช่องหรือขอบไม่ชัด คืน `line_order` และ `tables` แยกจากต้นฉบับ ไม่มีการเติมช่องว่างหรือแก้ข้อความ
- **ผลจริง** [ผลสามรุ่น](../eval/header_rows_results.json) · [รายหน้า](../eval/header_rows.csv) · [รหัสและคู่ผิด](../eval/header_rows_pages.jsonl) เทียบ `73c04dc` → `3886bfd2dc2b` พร้อมกฎถึง `cross_block_order` → รุ่นตรึงหัว ทั้งหน้า 89.79% ทุกรุ่น รายบริเวณ 116 คู่หน้าและประเภท 83.52 → 85.74 → 85.74% ตาราง 91.27 → 92.74 → 92.74% เนื้อหา 82.19 → 85.19 → 85.19% กราฟ 42.59 → 43.98 → 43.98% หัวกระดาษ 95.52% ทุกระบบ ท้ายกระดาษ 82.60 → 89.13 → 89.13% จัดประเภทถูก 4,200 → 4,257 → 4,257 จาก 4,315 กรอบ ชื่อเฉพาะ สระ วรรณยุกต์ ข้อความ พิกัดและ Markdown ตรงกับต้นฉบับทุกหน้า
- **ขอบเขต** [กรอบอ้างอิง](../eval/header_rows_plan.jsonl) 43 ตาราง หัว 545 กรอบ ข้อมูล 2,918 กรอบ ทุกรุ่นมีคู่ต่างช่องผิด 197/149,522 คู่ ทั้งหมดอยู่ในแถวเดียวกันและเกี่ยวข้องกับช่องที่มีหลายกรอบ ตรึงโค้ดและหน้าก่อนรัน เพิ่มพิกัดกำกับ 3 ตารางหลังตรวจการจำลองรอบแรกแล้ววัดซ้ำทั้งหมด ตัวเรียงไม่รับคำตอบอ้างอิง ไม่มีการฝึกเพิ่ม คำถอดจาก PDF อาจคลาดเคลื่อน
- **จำลองแยกจากผลจริง** [แบ่งเฉพาะแถวข้อมูล](../eval/header_rows_data_only.json) ตาราง 57.72 → 73.53% รายบริเวณ 76.08 → 80.44% หัวอยู่ตำแหน่งเดิม 545/545 คู่ผิด 33,923 → 25,221 ลด 25.65% ดีขึ้น 20 ตาราง คะแนนตารางดีขึ้น 15 หน้า เสมอ 17 หน้า ลดลง 0 หน้า [แบ่งรวมหัวแบบรอบก่อน](../eval/bench_header_rows.py) ตาราง 33.11 → 46.10% คู่ผิด 33,716 → 25,091 หัวถูกตรึงหลังแบ่ง [ทวนชุดพัฒนาเดิม](../eval/header_rows_development.json) `1seqd` สี่หน้า คู่ผิด 2,268 → 0 ห้ามรวมคะแนนกับชุดยืนยันใหม่
- **ตรวจซ้ำ** [ตัวตรวจ](../eval/audit_header_rows.py) · [สร้างหน้าดูผลออฟไลน์สามโหมด](../eval/view_header_rows.py) · [ทดสอบ](../tests/test_header_rows.py) ผ่าน 19 ข้อใหม่ รวม 670 ข้อทั้งโครงการ ตรวจ `p14_22` ในโหมดแบ่งเฉพาะข้อมูล คะแนน 53.29 → 100% คู่ผิด 756 → 0 ส่วนการอ่านจริงถูกอยู่แล้ว เก็บเป็นกรณีทดสอบเท่านั้น

## รายละเอียดรอบลำดับการอ่านตารางข้ามบล็อก

- **วิธีใช้** [ตัวเรียง](../tools/thai_cross_block_order.py) รับภาพตั้งตรงและ JSON จาก `tools.thai_detached_tables` ต่อยอดจาก `table_order` เดิม ตรวจเส้นตารางข้ามบล็อกในบริเวณเดียวกัน เรียงจากบนลงล่าง ซ้ายไปขวา คงช่องชื่อแถวทางซ้าย สลับได้เฉพาะตำแหน่งของตารางนั้น คืน `line_order` และ `tables` แยกจากต้นฉบับ งดเรียงเมื่อกริดกำกวมหรือหลายกรอบในช่อง ไม่เขียนกลับข้อความ ชื่อเฉพาะ สระ วรรณยุกต์ พิกัด บล็อก หรือ Markdown
- **หลักฐานจริง** [ผลหลัก](../eval/cross_block_real_results.json) · [รายหน้า](../eval/cross_block_real.csv) · [รหัสตามลำดับ](../eval/cross_block_real_pages.jsonl) เทียบ `73c04dc` → `3886bfd2dc2b` พร้อมกฎถึง `detached_tables` → ตัวเรียงใหม่ ทั้งหน้า 87.11% เหมือนกัน รายบริเวณ 56.95 → 76.74 → 76.74% ตาราง 43.62 → 87.60 → 87.60% ไม่พบลำดับเปลี่ยนจากรุ่นล่าสุด ตรวจครบ 2,439 กรอบ ตำแหน่งอ้างอิง 25 ตารางในบล็อกเดียว ผิด 3/18,518 คู่ในส่วนหัวของ `1projecta_378` แก้ขอบคำกำกับที่คร่อมเลขแกนและหัวซ้อนแล้วตรวจซ้ำทุกระบบ ข้อความและคะแนนตารางคงเดิม
- **จำลองแยกซ้ายขวา** ใช้โหมด `split_latest` และ `split_ordered` ใน [ตัววัด](../eval/bench_cross_block.py) คะแนนตาราง 53.71 → 60.70% ดีขึ้น 5 หน้า เสมอ 20 หน้า ลดคู่ผิด 2,717 → 2,427 คู่ (10.67%) ยังเหลือ 2,268 คู่ใน `1seqd` สี่หน้ามีหัวตารางหลายชั้น ผลจำลองต้องแยกจากคะแนนปกติ
- **ภาพจำลองจากต้นทาง** [ผล](../eval/cross_block_synthetic_results.json) 3 แบบอักษร 12 หน้า 24 ตาราง 2,007 กรอบ มีเพียง `synth2_3` ตารางแรกที่ OCR แยกเอง 52 กรอบ ลดคู่ผิด 120 → 0 ตารางเฉลี่ย 86.60 → 88.16% [ตัวเลขรายช่อง](../eval/cross_block_numeric.json) ภาพจำลอง 959/960 และส่วนที่ตรวจจากรายงานจริง 120/120 เท่ากันสามรุ่น
- **ชุดพัฒนาและการทดสอบ** [ทวน 36 หน้าเดิม](../eval/cross_block_development.json) ตรงตำแหน่ง 527/527 กรอบใน 12 ตาราง คู่ผิด 1,258 → 0 ตาราง 78.70 → 87.46% อีก 25 หน้าไม่เปลี่ยน ห้ามนำผลพัฒนามาปนชุดใหม่ [ทดสอบ](../tests/test_cross_block_order.py) ผ่านรวม 651 ข้อ คำนวณซ้ำแฮชผลแปดไฟล์ตรงกัน [สร้างตัวดูผล](../eval/view_cross_block.py) แล้วเปิด `.cache/table_order/review/index.html` เพื่อสลับรุ่นและเลือกกรอบบนภาพ

## รายละเอียดรอบตารางใต้กราฟข้ามบล็อก

- **สาเหตุและวิธีทำ** ป้ายแกนอยู่นอกตาราง ชื่อแถวอยู่ด้านซ้ายของกริด เส้นแถวยาวเท่ากันจึงไม่ผ่านกฎเดิมที่ต้องการเส้นยื่นซ้าย ใช้ `split_sparse → split_body → recheck → detached_tables` ตรวจแนวตั้งและแนวนอนใต้กราฟ มีตัวเลขหลายแถวตรงคอลัมน์และชื่อแถวชิดขอบซ้าย จัดเข้าตารางทีละ ID แม้อยู่ต่างบล็อก ห้ามย้ายทั้งบล็อกเพราะอาจมีที่มาหรือคำบรรยายปะปน [กฎที่ตรึง](../tools/thai_detached_tables.py) `002f0d48b149`
- **ข้อความต้องคงเดิม** ใช้ `--thai-chart-tables` โดยปิดตัวแก้ข้อความแล้วเรียก `python -m tools.thai_detached_tables page.png page.json` ยอมให้เปลี่ยนเพียง `body → table` ใน `regions` เทียบทุกฟิลด์นอกเวลาและบริเวณกับ `73c04dc` ทั้ง 36 หน้า 5,104 กรอบ รวมข้อความ ชื่อเฉพาะ สระ วรรณยุกต์ ลำดับและพิกัด รุ่นล่าสุดใช้ตัวอ่าน `3886bfd2dc2b` และกฎถึง `recheck` ผลแยกส่วนที่ปิดและเปิดตัวแก้คำตรงกันทุกหน้าในชุดนี้
- **[ผลรายหน้า](../eval/detached_tables.csv) · [รายกรอบ](../eval/detached_tables_pages.jsonl)** 18 หน้าเป้าหมาย 34 ตาราง 1,520 กรอบ รุ่นเดิมจัดถูก 401 ล่าสุด 955 ทดลอง 1,482 กรอบ ตารางที่ตกเป็นเนื้อหาสองบล็อก 12 ชุดจาก 11 หน้าได้คืนครบ ย้ายจาก `p3a` 395 กรอบและ `p3c` 132 กรอบ มี 14 บล็อกผสม ไม่ย้ายกรอบนอกตาราง 47 กรอบ อีก 18 หน้าจาก 12 เอกสารไม่เปลี่ยน ไม่มีคะแนนตารางลดลงเมื่อเทียบกับล่าสุด ตัด `p3a` ออกทั้งเล่มเหลือผลต่างรายบริเวณ +1.51 จุด ช่วง 95% สุ่มซ้ำทั้งเล่ม 0 ถึง +7.23 จุด
- **[ตรวจรายช่อง](../eval/detached_tables_cells.json)** เฉพาะ 12 ตารางที่ย้าย มีชื่อแถว 37 กรอบ ตัวเลข 490 กรอบ เทียบภาพ 499 ช่อง ตรงทั้งช่อง 485 (97.19%) ไม่มีกรอบ 9 ช่อง อีก 5 ช่องอ่านต่าง เช่น จุดทศนิยมหาย ห้ามเติมหรือแก้ค่า ลำดับเดิมยังมีคู่กลับลำดับ 1,258/11,417 (11.02%) จึงควรตรวจมุมมองลำดับแยกจากผล OCR
- **ทวนและทำซ้ำ** [180 หน้าเก่า](../eval/detached_tables_regression.json) แก้ได้ครบ 264 กรอบใน `red7_b50`, `red7_b71`, `red7_b79` และ `red7_b84` อีก 176 หน้าไม่เปลี่ยน แยกผลนี้จากเอกสารใหม่เสมอ ชุดทดสอบผ่าน 635 ข้อรวม [21 ข้อใหม่](../tests/test_detached_tables.py) [ตัววัด](../eval/bench_detached_tables.py) ใช้แฮชแผนแยกแคชแต่ละรอบ [หน้าดูผล](../eval/view_detached_tables.py) เก็บใน `.cache/detached_tables/review/index.html` [วิธีทำซ้ำ](detached-tables.md)

## รายละเอียดรอบตารางที่ถูกจัดเป็นกราฟและตราประทับ

- **วิธีต่อยอด** ใช้ `split_sparse → split_body → recheck` ใน [ตัวตรวจ](../tools/thai_grid_recheck.py) ที่ตรึงไว้ `fbb22e8be5a0` ตรวจเส้นต่อจากฐานกราฟ ระยะคอลัมน์ หัวตารางกับตัวเลขในคอลัมน์เดียวกัน และหัวที่เหลือในกราฟเมื่อมีตารางหนาแน่นอยู่แล้ว กรณี `stamp` ต้องมีที่มา `ink` พร้อมหลักฐานกรอบแดงสี่ด้านและคอลัมน์ท้ายสอดคล้องกับตาราง งดแตะตราที่โมเดลจัดหน้าตรวจพบโดยตรง
- **ข้อบังคับ** เฉพาะ `chart → table` และ `stamp → table` ทุก ID อยู่ที่เดียว ตรวจ Markdown กล่องข้อความ ชื่อ สระ วรรณยุกต์และลำดับเดิม รวม 4,044 กรอบ 43 หน้าเมื่อรวมหน้าตรวจตราที่ 144 dpi [ตัววัด](../eval/bench_grid_recheck.py) ตรวจทุกฟิลด์ที่ไม่ใช่ข้อมูลบริเวณและเวลาเทียบรุ่นล่าสุด ถ้าต้องคงข้อความรุ่นเดิมให้ใช้ `--thai-chart-tables` อย่างเดียวก่อนเรียกเครื่องมือแยก ไม่เปิดตัวแก้ข้อความร่วมด้วย ดู [การตรวจเทียบรุ่นเดิม](../eval/grid_recheck_preservation.json)
- **หลักฐาน** [CSV](../eval/grid_recheck.csv) · [รายหน้า](../eval/grid_recheck_pages.jsonl) ย้าย 27 กรอบใน `h3_d14` และหัวตารางใน `study_e16`, `study_e17`, `study_e23` หน้าละ 1 กรอบ คะแนนตารางดีขึ้นทั้ง 4 หน้า คะแนนกราฟลด 2 หน้าเนื่องจากชื่อกราฟถูกส่งไปเนื้อหาอยู่ก่อนแล้ว ช่วง 95% ของผลต่างรายบริเวณเมื่อสุ่มซ้ำทั้งเล่ม 0 ถึง +4.96 จุด การย้ายกรอบไม่ช่วยแก้ตัวอักษรที่อ่านผิด
- **ตราประทับ** มี 22 กรอบในพื้นที่ตราควบคุม 7 หน้า ไม่ย้ายเลย ชุดหลักไม่มีตารางหลุดเข้าตรา จึงไม่ให้อัตรากู้คืนบนเล่มใหม่ [หน้าเสริม `target162`](../eval/grid_recheck_related.json) แก้จากตรา 4/4 แต่เป็นเล่มพัฒนา [จำลองกรอบแดง](../eval/grid_recheck_stress.json) กู้ได้ 11/47 วงรีไม่ย้าย 0/47 [ทวน 137 หน้าเก่า](../eval/grid_recheck_regression.json) ย้ายจากกราฟ 105 จากตรา 16 ตรงป้ายเก่าทั้งหมด ห้ามรวมเข้าคะแนนชุดใหม่
- **ความละเอียดภาพ** [วัดซ้ำเฉพาะ 14 หน้าตารางติดกราฟ](../eval/grid_recheck_resolutions.json) ที่ 96, 144, 216 dpi ย้ายจากกราฟถูก 27/45, 30/43, 54/57 ตามลำดับ จำนวนกรอบและหน้าที่เปลี่ยนขึ้นกับความละเอียด การเปลี่ยน ต เป็น ด ที่ `h3_d17` เฉพาะ 96 dpi มีอยู่ก่อนในรุ่นล่าสุด
- **ส่งต่อ** [ชุดทดสอบ](../tests/test_grid_recheck.py) · [สร้างหน้าดูผล](../eval/view_grid_recheck.py) · [ขั้นตอนทำซ้ำ](grid-recheck.md) โหมดแยกบริเวณอย่างเดียวผ่านการตรวจทุกฟิลด์นอกเวลาและบริเวณเทียบรุ่นเดิม 43/43 หน้าที่ 144 dpi และ 14/14 หน้าทั้งที่ 96 และ 216 dpi ชุดทดสอบผ่าน 614 ข้อ ใช้ไฟล์ใน `.cache/grid_recheck` แยกผลต่างความละเอียดและหน้าเสริมออกจากผลหลักเสมอ

## รายละเอียดรอบตารางที่หลุดเข้าเนื้อหาและพิกัดขีด

- **ส่งต่องาน** ใช้ [ตัวแยก](../tools/thai_body_tables.py) กับภาพและ JSON `--thai-chart-tables` หน้าเดียว ขั้นแรกใช้ `split_sparse` แล้ว `split_body` ตรวจแนวคอลัมน์ เส้นหัวตารางที่ยื่นซ้าย แนวแกนกราฟ ชื่อแถว และตัวเลขข้ามบล็อก ย้ายเฉพาะรหัสกรอบเนื้อหาที่ผ่านเป็น `body_chart_grid` ไม่มีการแก้คำ ชื่อ สระ วรรณยุกต์ พิกัดเดิม หรือลำดับ ตัวเลือก `--review marks.json` เก็บ `dash_candidates` แยกเท่านั้น อย่าเติมขีดลง OCR
- **แยกหลักฐาน** [ทดสอบซ้ำ 55 หน้าพัฒนา](../eval/body_tables_development.json) ได้ 137/149 กรอบ รวม `bldg5`, `bldg7`, `plan22` ครบ 97/97 และ `budget14` ครบ 35/35 ส่วน [ผลรายหน้าใหม่](../eval/body_tables_pages.jsonl) ที่ 144 dpi ไม่มีกรอบให้ย้ายจริง รุ่นเดิม → ล่าสุด → ทดลอง ทั้งหน้า 85.26% → 85.39% → 85.39% ผลต่างจากเดิมมาจากลำดับกรอบ 14–15 ใน `skru15` ของรุ่นล่าสุด [การทดสอบ 96 และ 216 dpi](../eval/body_tables_resolutions.json) ไม่ย้ายกรอบเช่นกัน ตรวจพบการนับลายข้างหน้า `rice2` เป็นตารางเกินจากแถบอ้างอิงเต็มความกว้าง
- **การจำลองไม่ใช่คะแนนใช้งานจริง** [ปิดป้ายตารางทำนาย](../eval/body_tables_stress.json) กู้ได้ 674/810 กรอบ [เมื่อทวนคำกำกับ](../eval/body_tables_reviewed.json) กู้ได้ 680/816 หากปิดทั้งกราฟและตารางได้ 694/919 ย้ายหัวตารางสามมิติ `school16` และ `school19` รวม 6 กรอบจากกราฟเข้าตารางเฉพาะในคำตอบอ้างอิงที่ทวนเท่านั้น ผลทำนายคงเดิม
- **ขีด** [ตรวจ 139 ช่อง](../eval/body_tables_audit.json) บน `school15`, `ubu10`, `water39` OCR อ่านขีดล้วน 29/48 เสนอพิกัดเพิ่มถูก 11 จุด ครอบคลุม 40/48 เมื่อรวมจุดตรวจทาน ไม่ซ้ำ ไม่พบจุดเกินในช่องว่าง 35 ช่อง ยังพลาด 8 ช่อง จำนวนตัวอย่างน้อย จึงควรตรวจเพิ่มกับเครื่องหมายลบและเส้นคั่น
- **ทำซ้ำ** [ตัวเตรียม](../eval/prepare_body_tables.py) · [ตัววัด](../eval/bench_body_tables.py) · [ชุดทดสอบ](../tests/test_body_tables.py) · [ตัวดูผลในเครื่อง](../eval/view_body_tables.py) ใช้ PDF ที่ตรงกับแฮช โดย `grade.pdf`, `nkt.pdf`, `dss.pdf` และ `rice.pdf` อยู่ใน `.cache/sparse_tables` และไม่มี URL ต้นทางในคลัง ตรวจซ้ำ 3,883 หน้า รวมชุดฝึก 232 หน้าและพัฒนา 64 หน้า [รายละเอียด](../eval/body_tables_screening.json)
- **ข้อควรระวังในการรันซ้ำ** ให้ `score` เขียน JSON, JSONL และ CSV ไปยัง `output` เดียวกันเสมอ แก้กรณี CSV ของผลทวนและการทดสอบความละเอียดอื่นทับผลหลักแล้ว ชุดหลักอยู่ใน `eval` ส่วนรอบเสริมอยู่ใน `.cache/body_tables/{96,216,reviewed}` ตรวจเทียบ CSV กับผลรายหน้าครบ 108 แถวต่อรอบ และเพิ่มการทดสอบป้องกันไฟล์ปนกัน

## รายละเอียดรอบตารางที่มีช่องว่างและขีด

- **วิธีทำ** พัฒนากับ `health3` และ `chon16` ก่อนตรึง [ตัวแยก](../tools/thai_sparse_tables.py) ใช้เส้นร่วม หัวคอลัมน์ และป้ายแถวทั้งตาราง ยอมให้แถวสุดท้ายขาดตัวเลข นับขีดแยกจากตัวเลข ใช้ `python -m tools.thai_sparse_tables page.png page.json` กับ JSON จาก `--thai-chart-tables` ตรวจรหัสกรอบครบและไม่ซ้ำ คงข้อความ ชื่อ สระ วรรณยุกต์ พิกัด และลำดับเดิมทุกหน้า
- **หลักฐาน** ตรวจซ้ำกับคลัง 3,853 หน้า รวมชุดฝึก 232 และพัฒนา 64 หน้า ไม่มีการฝึกเพิ่ม เอกสารใหม่ 16 หน้าเป้าหมายมี 23 ตาราง 386 ช่อง ว่าง 166 ช่องและขีด 24 ช่อง กรอบตารางที่จัดถูกในกลุ่มนี้ 33 → 105 → 261 จาก 409 กรอบ ย้ายถูกเพิ่ม 156 กรอบใน 9 หน้า ไม่พบกรอบย้ายผิด หน้าควบคุม 10 หน้าและตารางเดี่ยว 3 หน้าไม่เปลี่ยน [ผลรายหน้า](../eval/sparse_tables_pages.jsonl) · [ตัววัด](../eval/bench_sparse_tables.py)
- **ข้อจำกัด** รายงาน `tint` ให้ 144/156 กรอบ ตัดออกแล้วคะแนนข้อความตาราง 51.26% → 56.65% ช่วงความเชื่อมั่น 95% ของผลต่างคะแนนรวมรายบริเวณทั้งชุดหลักครอบคลุมศูนย์ ชุดเสริม `fiscal5` ใช้แม่แบบใกล้ `health3` แยกได้ 25/52 กรอบ พบขีดเดี่ยวตรงช่อง 0/74 เก็บแยกจากคะแนนหลัก ห้ามตีความว่าการย้ายกรอบช่วยให้ OCR อ่านขีดที่หายไปได้ [ผลเมื่อตัดทีละรายงานและตรวจขีด](../eval/sparse_tables_audit.json)
- **การตัดสินใจ** ยังไม่เปิดเป็นค่าเริ่มต้น ตรวจบริเวณที่ต่อเนื่องจากกราฟไปยังเนื้อหาเป็นลำดับแรก วัดการย้ายย่อหน้าผิดและตรวจช่องขีดแยกจากการจำแนกกรอบ ใช้เอกสารใหม่คนละแม่แบบในการยืนยันรอบถัดไป

## รายละเอียดรอบยืนยันกรอบผสมและลำดับอ่าน

- **การคัดข้อมูล** [แผนหน้า](../eval/chart_confirmation_plan.jsonl) มีตารางใต้กราฟจริง 23 ตารางใน 19 หน้า และหน้าควบคุม 6 หน้า รวม 12 ไฟล์ PDF ใหม่ [ตรวจซ้ำ](../eval/chart_confirmation_screening.json) เทียบ 3,828 รายการรวมชุดฝึก 232 ชุดพัฒนา 64 และชุดเดิม 46 หน้า ไม่ฝึกเพิ่ม ไม่ปรับกฎตามคะแนน คำถอดจากชั้นข้อความ PDF และภาพที่ยังไม่มีผู้ตรวจอิสระทวน
- **รุ่นและผล** เดิม `73c04dc` / ก่อนเพิ่มตัวแยก `8e8cb4abaefe` / ล่าสุดที่ตรึงไว้ `3886bfd2dc2b` / ล่าสุดพร้อม [ลำดับรหัสตามช่อง](../tools/thai_table_order.py) `db5bbfe1e725` ได้คะแนนข้อความตามบริเวณ 41.71 / 47.46 / 60.01 / 60.08% ตาราง 15.80 / 19.91 / 56.15 / 56.46% กราฟ 23.23 / 27.29 / 44.51 / 44.51% ข้อความทั้งหน้าไม่เปลี่ยน ตรวจเปิดและปิดตัวแยกบนทั้งสองฐานผ่านฐานละ 25/25 หน้า ไม่มีการเพิ่ม ลบ แทนที่ หรือทำรหัสกรอบซ้ำ รวมชื่อเฉพาะ สระ และวรรณยุกต์
- **ผลตรงโจทย์** [รายหน้า](../eval/chart_confirmation_pages.jsonl) แยกบรรทัดตารางออกจากกรอบผสมครบ 9/22 ตาราง เมื่อรวมตารางประเภทอื่นเปลี่ยนป้ายกราฟเป็นตาราง 689 กรอบ ตรงป้ายอ้างอิงทุกกรอบ ไม่มีการเปลี่ยนใน 6 หน้าควบคุม รายงาน `oral` ฉบับเดียวให้ 419/559 กรอบที่แยกได้ในกรอบผสม ตัดทั้งฉบับออกเหลือ 140/269 รายบริเวณยังเพิ่ม 47.61% → 55.02% [ตรวจผลเพิ่มเติม](../eval/chart_confirmation_sensitivity.json) พบป้ายแกน 4 กรอบตรงมุมซ้ายบนที่อยู่ในขอบเขตตารางตามแผน ตัวเลขหลักคงผลก่อนทวนไว้
- **ลำดับและการจับคู่** ตัวอย่างพัฒนา `ty_3D31BF42` จากรอบเดิมดีขึ้น 30.61% → 98.54% ด้วยการเรียงหัวที่ขึ้นหลายบรรทัดตามช่อง ในชุดยืนยันดีขึ้นเพียง `cr44` จาก 49.84% เป็น 56.19% คู่กรอบเรียงผิดลด 65 → 61 จาก 21,746 คู่ [ตรวจรายช่อง](../eval/chart_confirmation_cells.json) ตัวเลข 578 ช่อง จับคู่ถูกตำแหน่ง 394 ตรงข้อความด้วย 388 อีก 48 คู่ที่ระบบเสนออยู่ในตารางอื่นนอกเป้าหมาย จึงห้ามอ้างความแม่นยำ 100% จากคู่ที่ผ่านอย่างเดียว
- **การใช้งาน** `--thai-chart-tables` เก็บข้อมูลประเภทใน JSON ใช้ `python -m tools.thai_table_order page.png page.json` เพื่อดูลำดับที่เสนอแยกจากผลดิบ [ตัววัด](../eval/bench_chart_confirmation.py) · [ทดสอบ](../tests/test_chart_confirmation.py) · [เครื่องมือสร้างหน้าตรวจผล](../eval/view_chart_confirmation.py) ผลทดสอบรวม 579 รายการผ่าน สร้างรายงานซ้ำจากแคชแล้วแฮชตรงครบ 7 ไฟล์

## รายละเอียดรอบแยกตารางในกรอบกราฟ

- **ข้อมูล** [แผน 46 หน้า](../eval/chart_tables_plan.jsonl) มี ThaiOCRBench 24 หน้า และ PDF 9 ไฟล์ 22 หน้า จัด 26 กลุ่ม [ตรวจซ้ำ](../eval/chart_tables_screening.json) กับ 3,782 รายการรวมชุดฝึกและพัฒนา ไม่ฝึกเพิ่ม ตรึงกฎแรกก่อนอ่านผล 40 หน้าแล้วเพิ่มอีก 6 หน้าโดยไม่เปลี่ยนกฎ คำถอดมีทั้งต้นฉบับ ชั้นข้อความ PDF และการถอดจากภาพ ยังไม่มีผู้ตรวจอิสระทวน
- **เปรียบเทียบเดิม / ล่าสุด / กฎแรก** [ผลรายประเภท](../eval/chart_tables.csv) คะแนนทั้งหน้า 77.55119 / 77.55220 / 77.55220% ความต่างจากรุ่นเดิมอยู่ที่ `fpo14` ก่อนมีตัวแยก คะแนนข้อความตามประเภท 62.54 / 62.89 / 67.41% ตาราง 61.73 / 63.82 / 77.87% กราฟ 48.54 / 48.07 / 53.81% จัดกรอบถูก 3,867 / 3,893 / 4,669 จาก 4,995 กรอบ เมื่อตัด FPO ทั้งเล่มออก คะแนนข้อความตามประเภทยังเพิ่มจาก 68.10% เป็น 70.08%
- **ข้อค้นพบ** [ตรวจรายหน้า](../eval/chart_tables_pages.jsonl) พบ 30 หน้าที่มีทั้งสองประเภท แต่มีเพียง 2 จาก 54 บริเวณกราฟที่รวมตารางจริง กฎแรกใช้แนวเซลล์ซ้ำหลายแถว แก้ป้ายตารางได้ 776 กรอบใน 7 หน้าโดยไม่ย้ายข้อความกราฟผิด แต่พลาดทั้ง 94 กรอบบรรทัดในสองกรอบผสม ระวังการบังคับรวมทั้งหน้าก่อนแยก เพราะ [การทดสอบจำลองการรวม](../eval/chart_tables_forced.json) ดึงข้อความกราฟผิด 74/1,155 กรอบ
- **แก้หลังเห็นผล** ตรวจจุดตัดเส้นตั้งกับเส้นขอบใต้แกนกราฟ ยืนยันด้วยหัวคอลัมน์และตัวเลขแถวล่าง รองรับหัวหลายบรรทัด ข้อมูล 1–2 แถว [ทดสอบซ้ำ](../eval/chart_tables_replay_pages.jsonl) ได้ 49/49 บน `ty_3D31BF42` กับ 45/45 บน `ty_D3FFFBB0` รวมทั้งชุดจัดถูก 4,763 กรอบ คะแนนข้อความตามประเภท 68.81% แต่ข้อความตารางหน้าแรกยังได้เพียง 30.61% ต้องตรวจลำดับหัวตารางกับคำถอด [ภาพจำลองใหม่ 12 ภาพ](../eval/chart_tables_probe.json) พบ 224/224 ไม่ย้ายผิดใน 4 ภาพควบคุม แยกผลนี้จากหลักฐานบนภาพจริงเสมอ
- **สัญญาการใช้งาน** [โค้ด](../aksonocr_lite/thai_chart_tables.py) และ [การทดสอบ](../tests/test_chart_tables.py) เปิด `--thai-chart-tables` เมื่อต้องการข้อมูล `regions` ยึด `line_ids` เพราะกรอบใหญ่ยังล้อมตารางได้ ไม่มีรหัสบรรทัดซ้ำหรือหาย ตรวจผลดิบเมื่อเปิดและปิดทั้งสองกฎบนฐานเดิมและฐานล่าสุดตรงกันฐานละ 46/46 หน้า เว้นเวลาและข้อมูลบริเวณ รักษาอักขระทุกตัวรวมชื่อเฉพาะ สระ วรรณยุกต์ พิกัดและลำดับเดิม

## รายละเอียดรอบแยกบริเวณเอกสารสมัยใหม่

- **ขอบเขต** คัดหน้าที่มีกราฟ ภาพ ตารางและงานราชการ ตรวจซ้ำกับข้อมูลก่อนหน้า 3,707 รายการรวมชุดฝึกและพัฒนา ไม่ฝึกเพิ่ม ใช้รุ่นเดิม `73c04dc` และสำเนารุ่นล่าสุดตรงกับลายนิ้วมือของรอบ v1 ตรวจเปิดและปิดตัวแยกทั้งสองฐานได้ผลดิบตรงกันฐานละ 40/40 หน้าเมื่อไม่นับเวลาและข้อมูลบริเวณที่เพิ่ม แต่สองฐานต่างกันอยู่ก่อนแล้ว 1 หน้า
- **สิ่งที่วัดได้** เมื่อใช้ขอบเขตอ้างอิงเดียวกันได้ 87.15627% ทั้งสามรุ่น เมื่อใช้ป้ายของระบบเองได้เพิ่ม 6.93594 จุดเปอร์เซ็นต์ใน 106 คู่หน้าและประเภท ช่วงความเชื่อมั่น 95% อยู่ที่ +2.49 ถึง +11.49 จุด ส่วนสัดส่วนกรอบที่จำแนกถูกเพิ่ม 44 กรอบ ดีขึ้น 8 หน้า แย่ลง 9 หน้า เท่าเดิม 23 หน้า ช่วงความเชื่อมั่น −3.07 ถึง +7.89 จุด จึงยังสรุปผลกับเอกสารทั่วไปไม่ได้
- **ข้อผิดพลาดสำคัญ** ตารางที่ตรวจถูกเพิ่มจาก 255 เป็น 345 จาก 535 กรอบ แต่ยังมี 109 กรอบตกไปอยู่ในกราฟและอีก 81 อยู่ในเนื้อหา ข้อความในภาพถูก 0/24 กรอบ ข้อความที่ถูกส่งไปยังประเภทที่ไม่มีคำถอดในหน้านั้นเพิ่มจาก 440 เป็น 2,230 อักขระ ระวังการนำผลไปแยกเอกสารอัตโนมัติ
- **คำถอด** ตรวจส่วนภาพได้ 35 หน้า พบถูก 10 จาก 13 พลาด 3 เตือนเกิน 3 งดตัดสินอีก 5 หน้า [หน้า 42656](https://th.wikisource.org/?curid=42656) มีช่วงที่คำถอดหยุดกลางย่อหน้า แต่ภาพยังมีเนื้อหาต่อ ระบบนับส่วนต่างติดกัน 1,042 อักขระ เก็บคะแนนทั้งหน้าตามเดิม กฎเตือนเนื้อหายาว `audit_body` ทำหลังเห็นเคสนี้ ต้องยืนยันด้วยชุดใหม่
- **การส่งต่อ** ใช้ [ผล JSON](../eval/modern_regions_results.json) และ [ชุดพิกัดอ้างอิง](../eval/modern_regions_labels.jsonl) ร่วมกับหน้าตรวจผลที่สร้างในเครื่อง เก็บรูปและคำถอดเต็มในแคช ผู้ตรวจคนที่สองควรทวนป้ายและข้อความที่ถอดแยกจากภาพก่อนใช้ตัดสินการออกเวอร์ชัน

## รายละเอียดรอบ Modern Thai OCR Benchmark v1

**คำถามที่ต้องตอบ** ผลที่ดีขึ้นจากหนังสือเก่าถ่ายโอนมาสู่งานปัจจุบันหรือไม่ ทดสอบ CPU จากภาพเดียวกันกับ `73c04dc` และรุ่นเปิดตัวเลือกครบถึง `thai_quote_adaptive` ไม่ฝึกหรือแก้ OCR เพิ่ม เทียบกับคลังโครงการ 3,607 รายการ รวมชุดฝึกตัวตรวจ 232 หน้าและชุดพัฒนา 64 หน้า แยกเล่มวิกิซอร์ซ ตรวจรหัส ภาพจริงและคำถอด พบตัวอย่างคำถอดซ้ำ 99.12% ข้ามโจทย์จึงเปลี่ยนออกก่อนรัน ยังรับรองประวัติฝึกของโมเดลภายนอกหรือแม่แบบทุกแบบไม่ได้

| กลุ่ม | หน้า | เดิม | ล่าสุด | จุดแก้ไขล่าสุด | ปัญหาที่เด่นตามสัดส่วนของความต่างในกลุ่ม |
|---|---:|---:|---:|---:|---|
| ราชการ | 30 | 95.43586% | 95.43586% | 1,566 | เกิน 56.58% รวมตราประทับที่คำถอดข้าม |
| ธุรกิจและสัญญา | 20 | 78.59488% | 78.59488% | 5,869 | เกิน 55.63% ตรวจกราฟและภาพแทรก |
| แบบฟอร์มและตาราง | 20 | 90.73179% | 90.73179% | 2,319 | เกิน 49.63% ขาด 20.83% |
| ใบเสร็จและใบกำกับภาษี | 15 | 84.76236% | 84.76236% | 1,991 | ขาด 37.37% ลำดับ 13.26% |
| ภาพถ่ายเอกสารและประกาศ | 10 | 92.96191% | 92.96191% | 1,101 | ลำดับ 23.16% สูงสุดในหกหมวด ไม่มี EXIF รุ่นกล้องยืนยันมือถือ |
| หนังสือเก่า | 5 | 92.12698% | 93.21764% | 418 | แทนพยัญชนะ 27.75% |

**การตัดสินใจ** ทั้งชุดมี 137,382 อักขระ ระยะแก้ไขลด 13,330 → 13,264 จุด เฉพาะ [หน้า 40639](https://th.wikisource.org/?curid=40639) และ [หน้า 56976](https://th.wikisource.org/?curid=56976) ดีขึ้น ไม่มีหน้าแย่ลง ช่วง 95% แบบจับคู่ของส่วนต่างทั้งชุดอยู่ที่ 0 ถึง +0.13261 จุดเปอร์เซ็นต์ เอกสารสมัยใหม่มีความต่าง 12,846 จุด เกิน 48.57% ขาด 26.01% ลำดับ 8.95% แทนพยัญชนะ 5.94% สระ 2.27% วรรณยุกต์ 0.54% ตัวเลข 2.55% และอื่น ๆ 5.17% แบ่งลำดับจากการทดลองสลับตามคำถอดหลังให้คะแนน ห้ามใช้คำถอดช่วยตอนอ่านภาพ

**ลำดับงาน** ธุรกิจทำให้เสียคะแนนรวม 4.281 จุด ใบเสร็จ 2.286 จุด แบบฟอร์มและตาราง 1.854 จุด ในหน้าธุรกิจที่คำถอดมีแท็กภาพ 15 หน้าได้ 72.77% เทียบกับ 96.07% ในอีก 5 หน้า มีส่วนเกิน 3,247 จาก 3,265 จุดของหมวดกระจุกในกลุ่มแรก ตรวจ `ty_CF96EBCD` และ `ty_6956A4B2` พบตัวเลขในกราฟที่ OCR อ่านแต่คำถอดเว้นไว้ ให้กำกับขอบเขตเนื้อหาแยกจากกราฟและตราเป็นงานแรก เก็บผลทุกกรอบ ห้ามลบข้อความเพื่อไล่คะแนน

**งานตัวอ่านถัดไป** ใบเสร็จพบเลขตรงลำดับ 415/491 ชุด และตรงโดยไม่สนลำดับ 446/491 ชุด ให้จับคู่แถวสินค้าและยอดเงินด้วยพิกัดแล้ววัดความตรงรายช่องก่อนเติมข้อความ จากช่วงที่ดูเหมือนขาดยาวอย่างน้อย 20 ตัวทั้งชุด 34 ช่วง พบข้อความย่อย 10 ตัวในผล OCR อยู่แล้ว 394/798 หน้าต่าง ระวังเติมซ้ำ รักษาชื่อ สระ วรรณยุกต์และตัวเลขตามภาพเสมอ

**การส่งต่อ** [วิธีรันและข้อจำกัด](modern-thai-ocr.md) · [รายการภาพ](../eval/modern_thai_v1_plan.jsonl) · [ผลรายหน้า](../eval/modern_thai_v1_pages.jsonl) · [ผลรวม](../eval/modern_thai_v1_results.json) · [ข้อผิดพลาดแยกหมวดและรุ่น](../eval/modern_thai_v1_errors.csv) · [ชุดทดสอบ](../tests/test_modern_thai.py) ตรวจซ้ำจากแคชได้ผลตรงครบสามไฟล์ ผ่าน 559 ข้อ เก็บข้อมูลดิบภายในเครื่อง

## รายละเอียดรอบตรวจหลายขนาด

**พัฒนาและตรึงกฎ** ใช้ตัวอย่างรอบอัญประกาศเดิม 17 หน้า 41 คู่ ตรวจได้เพิ่มจาก 15 เป็น 31 คู่ รวมถึง 4 จาก 5 คู่ที่เคยพลาดในหน้า 58557 และ 55656 ใช้การแยกหมึกด้วยเกณฑ์เฉพาะบริเวณแบบ Gaussian ร่วมกับ Otsu ที่สองขนาดภาพ รวมตำแหน่งซ้ำและห้ามหลักฐานใหม่ใช้ย้ายกรอบ ตรึงโค้ดก่อนดูผลชุดใหม่ ไม่มีการฝึกเพิ่ม

| ชุดทดสอบ | PruksaOCR เดิม | รุ่นล่าสุด | เพิ่มตัวตรวจใหม่ | ตรวจภาพทุกตำแหน่งที่แจ้ง รุ่นล่าสุด → รุ่นใหม่ |
|---|---:|---:|---:|---:|
| คละยุค 88 หน้า 15 เล่ม | 81.33873% | 82.01764% | 82.01764% | ถูก 15/16 → 32/34 |
| ราชการ พ.ศ. 2563–2568 รวม 50 หน้า 10 ฉบับ | 97.39629% | 97.39629% | 97.39629% | ถูก 34/36 → 47/49 |

**ข้อควรระวัง** อัตราตรวจพบวัดกับคู่ที่เปิดและปิดในบรรทัดเดียวกันจากภาพที่กำกับพิกัดล่วงหน้า เลือกสองหน้าที่มีเครื่องหมายในคำถอดมากที่สุดของแต่ละเล่ม รวม 30 หน้าในชุดคละยุคและ 20 หน้าในชุดสมัยใหม่ ส่วนจำนวนคู่ที่แจ้งถูกในตารางตรวจจากทุกหน้าของแต่ละชุด การตรวจคู่ที่แม่นขึ้นไม่ทำให้คะแนน OCR เปลี่ยน เพราะตัวตรวจเพิ่มเฉพาะข้อมูลตรวจสอบ การเปิดเฉพาะตัวตรวจบนผลดิบและการเปิดต่อจากรุ่นล่าสุดต่างคงข้อความเดิมทุกหน้า ชุดทดสอบโค้ดผ่าน 554 ข้อ

**กรณีที่ต้องเก็บไว้** [หน้า 87562](https://th.wikisource.org/?curid=87562) พบ 10/10 คู่ ส่วน [หน้า 73281](https://th.wikisource.org/?curid=73281) กับ [หน้า 73363](https://th.wikisource.org/?curid=73363) พลาดทั้ง 9 คู่แม้คะแนนอ่านข้อความแต่ละหน้าเกิน 95% ทั้งหมดเป็นเอกสารสมัยใหม่ ยังมีกรณีจับเครื่องหมายเปิดชั้นนอกคู่กับปิดชั้นใน 2 จุด จับข้ามวลี 1 จุด และมองตัวพิมพ์เป็นเครื่องหมายเพิ่ม 1 จุด ห้ามใช้คู่ที่แจ้งเติมอัญประกาศในข้อความ

## รายละเอียดรอบอัญประกาศคู่

**ผลย้อนหลัง** ทดสอบกับ 235 หน้าที่ใช้พัฒนากฎ พบครบทั้ง 8 จุดจากรอบก่อน เมื่อเปิดการย้ายกรอบในการทดลอง ย้ายได้ 7 จุดกลางบรรทัดและอีก 1 จุดที่พบเพิ่ม คงกรณี “อารยประเทศ” ไว้ตามกฎป้องกันชื่อ ดีขึ้น 5 หน้า เท่าเดิม 230 หน้า ลดระยะแก้ไขรวม 16 จุด [ผลพัฒนา](../eval/thai_quotes_dev_results.json)

**เหตุผลที่ต้องแยกชุดยืนยัน** ชุดนำร่อง 146 หน้า 16 เล่มพบกรอบปิดแยก 3 จุด กฎแรกย้าย `99` ที่อยู่ใกล้ชื่อพระที่นั่งใน [หน้า 69286](https://th.wikisource.org/?curid=69286) ได้คะแนนเพิ่ม 0.00286 จุดเปอร์เซ็นต์ แต่เสี่ยงกระทบชื่อที่ OCR อ่านวรรณยุกต์ตก เพิ่มข้อห้ามเมื่อเจอรูปอ่านคลาดเคลื่อนของ “พระที่นั่ง” และคำเกริ่นอย่าง “เรียกว่า” แล้วรันซ้ำ ได้ข้อความตรงรุ่นล่าสุดทุกหน้า จึงจัดชุดนี้เป็นข้อมูลพัฒนาและตรึงกฎก่อนวัดอีก 58 หน้า

**ผลอิสระ** PruksaOCR เดิม 88.89970% รุ่นล่าสุด 89.77851% รุ่นเพิ่มอัญประกาศ 89.77851% ผลที่ดีขึ้น 0.87881 จุดเปอร์เซ็นต์มาจากขั้นก่อนหน้า คู่ที่พบทั้ง 3 คู่ไม่มีกรอบปิดแยกให้ย้าย จึงยังประเมินความแม่นของการย้ายบนเอกสารใหม่ไม่ได้ เมื่อเปิดเฉพาะกฎอัญประกาศบนผลดิบ ข้อความตรงกับต้นฉบับทั้ง 204 หน้า ตรวจเทียบผลจริงกับตัวอ่านเดิมและ `Converter.document` ทุกหน้า การทดสอบอัตโนมัติผ่าน 540 ข้อ

**จุดที่พลาด** ตัวอย่างนำร่อง 10 หน้าพบ 14/34 คู่ ตัวอย่างยืนยัน 7 หน้าพบ 1/7 คู่ รวมที่พลาด 26 คู่ แยกเป็นขาดเครื่องหมายด้านเดียว 15 คู่ ขาดทั้งสองด้าน 6 คู่ และมีทั้งสองด้านแต่จับคู่หรือผูกกับกรอบไทยไม่ได้ 5 คู่ เลือกหน้าที่มีเครื่องหมายในคำถอดมาก จึงใช้ชี้สาเหตุและไม่ควรนำอัตรานี้ไปประมาณทั้งคลัง

## รายละเอียดรอบกรอบขนาดเล็ก

**เป้าหมายและข้อจำกัด** ย้ายเฉพาะกรอบเครื่องหมายหรือตัวเลขสั้นไปหลังข้อความเมื่อมีหลักฐานตำแหน่งด้านขวาชัดเจน คงข้อความ พิกัด จำนวนช่องว่างและการขึ้นบรรทัดทั้งหมด ห้ามแตะชื่อ สระ วรรณยุกต์ หรือแปลงเลขที่อ่านผิดเป็นเครื่องหมายโดยเดา กฎแยกเปิดได้ด้วย `--thai-small-boxes` โดยไม่เปิดระบบแก้หรือลบข้อความตามไปด้วย

**ข้อค้นพบจากชุดพัฒนา** จาก 415 หน้า กฎแรกจัดอัญประกาศได้ 8 จุด เมื่อตัดกรณีเสี่ยงแทรกระหว่างกรอบไทยที่ติดกันและเพิ่มการตรวจชื่อ เหลือ 6 จุดที่ย้ายได้ รุ่นล่าสุดร่วมกับกฎใหม่ดีขึ้น 5 หน้า แย่ลง 1 หน้า ลดระยะแก้ไขรวม 6 จุด [กรณี 52806](https://th.wikisource.org/?curid=52806) ลดจาก 253 เป็น 252 เมื่อย้าย `29` ไปหลังวลีโดยเก็บเลขเดิมไว้ [กรณี 52811](https://th.wikisource.org/?curid=52811) วางอัญประกาศปิดที่อ่านเป็น `99` ตรงภาพขึ้น แต่คะแนนแย่ลง 2 จุด เมื่อลองเปิดเฉพาะกฎกรอบเล็กบนตัวอ่านต้นฉบับในชุดพัฒนานี้ ระยะแก้ไขรวมเพิ่ม 4 จุด

**ผลยืนยัน** ใช้กฎชุดเดียวกันกับเอกสารใหม่ 25 เล่มหรือฉบับ 246,144 อักขระอ้างอิง แยกทั้งเล่มจากข้อมูลฝึกและข้อมูลประเมินเดิมของโครงการ ไม่ฝึกเพิ่ม ตรวจสอบข้อมูลฝึกโมเดลฐานภายนอกทั้งหมดไม่ได้

| ชุดใหม่ | PruksaOCR เดิม | เฉพาะกรอบเล็กบนรุ่นเดิม | รุ่นล่าสุด | รุ่นล่าสุด + กรอบเล็ก | ผลต่างจากรุ่นล่าสุด |
|---|---:|---:|---:|---:|---:|
| [สุ่ม 171 หน้า](../eval/thai_small_boxes_results.json) | 90.61797% | 90.61797% | 91.43472% | 91.43472% | 0 จุดเปอร์เซ็นต์ |
| [ประชุม 64 หน้า](../eval/thai_small_minutes_results.json) | 85.63459% | 85.63459% | 86.15398% | 86.15398% | 0 จุดเปอร์เซ็นต์ |

ตรวจเทียบตัวอ่านจริงครบทุกหน้า ผลต่างจากรุ่นเดิมเกิดจากการปรับปรุงรอบก่อนทั้งหมด เมื่อเพิ่มเฉพาะกฎใหม่กับรุ่นล่าสุด ไม่มีกล่องหรือข้อความเปลี่ยนใน 8,289 กรอบจาก 2,042 บล็อก รวมสระ 70,871 ตัวและวรรณยุกต์ 18,033 ตัว ทดสอบอัตโนมัติรอบนี้ผ่าน 496 ข้อ การทดสอบจำนวนคอร์บน Apple ต้องอ่าน `sysctl` ได้

**สาเหตุที่ไม่ย้าย** พบคู่ที่เข้าเกณฑ์ตำแหน่ง 8 คู่ใน 5 หน้า ตรวจภาพพบอัญประกาศปิดทั้งหมด 7 คู่มีข้อความต่อท้ายในแถวเดียวกัน อีก 1 คู่มีคำว่า “อารยประเทศ” ติดกฎป้องกันชื่อ จึงยังวัดความแม่นของการย้ายจริงในเอกสารใหม่ไม่ได้ ไม่พบเชิงอรรถจริงในกลุ่มนี้ การวัดครั้งต่อไปควรแยกการตรวจพบ ตำแหน่ง และการรู้จำสัญลักษณ์ออกจากกัน

## รายละเอียดรอบแบ่งบรรทัด

**สมมติฐาน** กรอบที่จับเฉพาะยอดตัวอักษรอาจแทรกกลางวลี และกล่องย่อยจากบรรทัดเดียวกันอาจถูกแบ่งไปอยู่คนละแถว แม้ลำดับกรอบหลักถูกแล้ว การจัดกลุ่มใหม่โดยใช้พิกัดจะช่วยทั้งความต่อเนื่องของข้อความและการอ่านตามลำดับ

**กลไก** ใช้ความสูงมัธยฐาน ระดับขอบล่าง ระยะกึ่งกลาง และพื้นที่ทับซ้อนตรวจความสอดคล้องของทุกคู่ในกลุ่ม จัดกลุ่มภายในบล็อกที่จับคู่กับ Markdown ได้แน่นอน รักษากรอบเล็กไว้ แยกตัวคั่นของกรอบเล็กที่ทับอยู่เหนือข้อความหลัก ตรวจรอยต่อที่เสี่ยงแยกชื่อ สระ และวรรณยุกต์ ข้ามตารางและกรณีคอลัมน์กำกวม ใช้หลังการยืนยันคำและ Reading Order เพื่อป้องกันการป้อนผลจัดกลุ่มกลับไปเปลี่ยนการอ่านคำ

| รุ่นบนชุดยืนยันเดียวกัน | ความแม่นยำเฉลี่ยรายหน้า | CER รวม | ระยะแก้ไขรวม |
|---|---:|---:|---:|
| PruksaOCR เดิม | 86.80928% | 12.17999% | 17,575 |
| รุ่นเดิม + แบ่งบรรทัดอย่างเดียว | 88.05599% | 10.93185% | 15,774 |
| รุ่นล่าสุดที่มี Reading Order | 88.21626% | 10.76968% | 15,540 |
| รุ่นล่าสุด + แบ่งบรรทัด | 88.37021% | 10.63454% | 15,345 |

**สิ่งที่ CER ไม่บอก** รูปแบบเปลี่ยน 58 หน้า มี 36 หน้าที่เปลี่ยนเฉพาะช่องว่างกับการขึ้นบรรทัดและคะแนนเท่าเดิมทั้ง 36 หน้า มี 22 หน้าที่กรอบเปลี่ยนตำแหน่ง ผลตรวจภาพเฉพาะคู่กรอบที่เปลี่ยนกลุ่ม 186 คู่ พบว่ารวมถูก 155 คู่ แยกผิด 1 คู่ อีก 30 คู่เป็นกรอบส่วนบนที่ตัดสินไม่ได้ ตัวเลขนี้มีการคัดเลือกเฉพาะจุดเปลี่ยน และไม่มีคำกำกับครบทุกบรรทัด จึงไม่ใช่ความแม่นยำการแบ่งบรรทัดทั้งคลัง

**ข้อจำกัดด้านชื่อ** ข้อความและพิกัดในกรอบ 6,451 กรอบตรงก่อนและหลังจัดกลุ่มทุกตัว การตรวจนี้ครอบคลุมสระ 41,523 ตัว วรรณยุกต์ 12,049 ตัว และเครื่องหมายอื่น 2,036 ตัว หากชื่อถูกแบ่งหลายกรอบตั้งแต่แรก การรักษาความต่อเนื่องของชื่อยังขึ้นกับบริบทและตัวตรวจรอยต่อ ต้องวัดชื่อข้ามกรอบแยกจากการคงข้อความรายกรอบ

## คิวงานที่แนะนำ

พักคิววิจัยนี้ไว้จนจบ[ขั้นตอนเตรียมรุ่น](#สถานะส่งต่องาน) เมื่อต่อยอดให้เริ่มจากข้อ 1 และกันเอกสารที่ใช้พัฒนาออกจากชุดยืนยันครั้งใหม่

1. **แยกแถวย่อยที่ไม่มีเส้นคั่น แล้วจัดกลุ่มเฉพาะช่องที่ยืนยันได้** ใช้ตำแหน่งตัวเลขหลายคอลัมน์ตรวจว่าเป็นคนละรายการก่อนจับกลุ่ม ป้องกันกรณี `n20_27` แล้วลองงดเฉพาะช่องที่ไม่แน่ใจเมื่อชื่อแถวยาวเกินสามกรอบหรือค่าตัวเลขกับคำแปลผลอยู่ช่องเดียวกัน ใช้ `n33` และ `n46` เป็นชุดพัฒนาเท่านั้น มีคู่ผิดคงเหลือ 627/848 (73.94%) ตรึงหัว คงลำดับในช่องและข้อความทุกตัว ยืนยันกับเอกสารใหม่ต่างแม่แบบ วัดทั้งลำดับรายช่อง แบบบรรทัด PDF อัตราจับกลุ่มผิด และผลอ่านทั้งหน้าแยกกัน
   - **ทวนกรณีเดิม** เก็บ `target`, `dss`, `h3_d14`, `study_e16`, `study_e23`, ชุดตรวจตราจริง, `bldg5`, `bldg7`, `plan22`, `budget14`, `veg29`, `health3`, `chon16`, `ty_3D31BF42`, `ty_D3FFFBB0` และ `cr44` ไว้ตรวจการถดถอย
   - **กำกับขอบเขตหน้าธุรกิจและช่องเงินในใบเสร็จ** แยกเนื้อหาหลัก ตาราง กราฟ ภาพแทรกและตราประทับ ทดสอบลำดับแถวโดยไม่เปลี่ยนข้อความ ตรวจยอดรวม ภาษี วันที่และเลขเอกสารตรงทั้งช่อง แยกเอกสารใหม่ตามแม่แบบ วิธีสร้างภาพและอุปกรณ์ที่ยืนยันได้ วัดชื่อ สระ วรรณยุกต์และอัญประกาศแยกกัน
2. **ตรวจกรอบเล็กคั่นกลางที่มีอักษรผสม** ใช้ [หน้า 55214](https://th.wikisource.org/?curid=55214) กรอบ 60 และ 61 เป็นกรณีทดสอบลบ ทั้งสองอยู่บรรทัดเดียวกันแต่ถูกแยกเพราะกรอบ 58 คั่นอยู่ ใช้ [หน้า 60542](https://th.wikisource.org/?curid=60542) และ [หน้า 52796](https://th.wikisource.org/?curid=52796) เป็นตัวอย่างที่ต้องยังจัดถูก
3. **สร้างคำกำกับบรรทัดที่ครอบคลุมกรณีไม่เปลี่ยนด้วย** เลือกหน้าก่อนรัน OCR ให้ผู้ตรวจสองคนระบุแถวจริงจากภาพ รวมทั้งกรอบซ้อน ชื่อหลายกรอบ เชิงอรรถ ตาราง และหลายคอลัมน์ วัดความแม่นยำและการตรวจพบคู่กรอบบรรทัดเดียวกัน พร้อมแยกอัตรารวมผิดกับแยกผิด
4. **ยืนยันบนเอกสารใหม่โดยแยกหนังสือทั้งเล่ม** รวม `.cache/thai_segmentation` 141 หน้า, `.cache/thai_small_boxes` 172 หน้า, `.cache/thai_small_minutes` 64 หน้า, `.cache/thai_quotes` 157 หน้า, `.cache/thai_quotes_final` 58 หน้า, `.cache/thai_quotes_adaptive` 100 หน้าและ `.cache/thai_quotes_modern` 50 หน้าในรายการตัดข้อมูลซ้ำรอบต่อไป นับหน้าที่คัดออกด้วย ตรวจชื่อเล่ม รหัสหน้า SHA-256 และความคล้ายคำถอด 98% ตรวจข้อความและกรอบดิบก่อนปรับรูปเพื่อคิดคะแนนทุกครั้ง ตัดภาพและคำถอดทั้ง 100 หน้าใน [Modern Thai v1](../eval/modern_thai_v1_plan.jsonl) รวมถึงเล่มวิกิซอร์ซที่เกี่ยวข้องและภาพซ้ำข้ามโจทย์ ThaiOCRBench ออกจากชุดยืนยันถัดไป รวม [40 หน้าที่วัดบริเวณ](../eval/modern_regions_labels.jsonl) และ [35 หน้าสำรองที่เปิดคัดเลือก](../eval/modern_regions_unused.jsonl) ตัดทั้งเล่มเมื่อทราบชื่อเล่ม และตรวจภาพกับความคล้ายคำถอดที่เกณฑ์ 90% ตาม [บันทึกการคัดซ้ำ](../eval/modern_regions_screening.json) ตัด [46 หน้ารอบตารางในกราฟ](../eval/chart_tables_plan.jsonl) รวมทั้งรายงานต้นทางออกจากชุดยืนยันถัดไป ใช้ [รายการตรวจซ้ำ](../eval/chart_tables_screening.json) ประกอบ รวม [25 หน้ารอบยืนยันพร้อมรายงานต้นทาง 12 ฉบับ](../eval/chart_confirmation_plan.jsonl) ในรายการตัดซ้ำครั้งต่อไป เพิ่ม [ชุดตาราง 30 หน้าและรายงานทั้ง 13 ฉบับรวมชุดเสริม](../eval/sparse_tables_plan.jsonl) ใช้ [ประวัติการตรวจซ้ำ](../eval/sparse_tables_screening.json) ร่วมด้วย ตัด [36 หน้าจาก 11 รายงานรอบตารางในเนื้อหา](../eval/body_tables_plan.jsonl) ทั้งเล่ม รวมภาพต่างความละเอียดจากรายงานเดียวกันด้วย ตัด [43 หน้าจาก 21 เอกสารรอบกราฟและตราประทับ](../eval/grid_recheck_plan.jsonl) ทั้งเล่ม รวมชุดตรวจตรา 7 หน้า ใช้ [ประวัติการคัดซ้ำ](../eval/grid_recheck_screening.json) และ [หน้าเสริมจากเล่มเดิม](../eval/grid_recheck_related.json) ประกอบ ตัด [36 หน้าและ 14 เอกสารรอบตารางใต้กราฟข้ามบล็อก](../eval/detached_tables_plan.jsonl) ทั้งเล่ม รวมฉบับซ้ำต่างความละเอียด ใช้ [ประวัติคัดซ้ำ](../eval/detached_tables_screening.json) และแยกผลตามตระกูลแม่แบบ กัน [14 ฉบับรอบลำดับตาราง](../eval/cross_block_inputs.jsonl) รวมทุกหน้าของแต่ละเล่มและภาพต่างความละเอียดออกด้วย ใช้ [ผลคัดซ้ำ](../eval/cross_block_screening.json) และแยก [ภาพจำลอง 12 หน้า](../eval/cross_block_synthetic.jsonl) ไว้สำหรับทวนผล กัน [32 หน้าและต้นทางทั้ง 10 ฉบับรอบตรึงหัวหลายชั้น](../eval/header_rows_inputs.jsonl) ออกจากชุดยืนยันถัดไปทั้งเล่ม รวมฉบับต่างความละเอียด ใช้ [ประวัติคัดซ้ำ](../eval/header_rows_screening.json) ร่วมด้วย ตัด [32 หน้ากับเอกสารต้นทาง 16 ฉบับรอบจับกลุ่มในช่อง](../eval/cell_groups_inputs.jsonl) ออกทั้งเล่มและทุกความละเอียด รวมใน [ประวัติการตรวจซ้ำ](../eval/cell_groups_screening.json) ของรอบต่อไป และกัน `.cache/thai_pysr` (143 หน้า: 142 หน้าประเมิน + 1 หน้าคัดซ้ำ ตาม [thai_pysr_split.json](../eval/thai_pysr_split.json) และ [thai_pysr_pages.jsonl](../eval/thai_pysr_pages.jsonl)) รวมถึงหมายเหตุว่าชุด `OpenThaiOCR-Bench-v1` 415 หน้าถูกเปิดดูรายหน้าเฉพาะหน้าที่มีการเปลี่ยนแปลง/error-gap สูงรอบปรับ layout (รอบ 1: 9 หน้า, รอบ 2: เพิ่ม `BE5569A1`, `B1D44CA8`, `178F2951`, `230D44A3`, `FECFF8A0`, `908E11C8`, `D6DA33BA`) แล้ว เพื่อป้องกันข้อมูลรั่วไหลในรอบวัดผลถัดไป

## PySR

### คำถามวิจัยและหลักฐานเดิม

สมการสั้น ๆ จากลายเส้นจะบอกได้หรือไม่ว่าเมื่อใดควรเชื่อพยัญชนะอันดับสองของ CTC มากกว่าอันดับแรก เช่น แยก **ด** กับ **ต** จากภาพที่มีสระและวรรณยุกต์เหมือนกัน ใช้ [PySR](https://github.com/astroautomata/PySR) ค้นหาสมการให้คะแนนที่ตรวจสอบย้อนหลังได้ ดู[หลักการ symbolic regression ของ Miles Cranmer](https://arxiv.org/abs/2305.01582)

[ตัวตรวจภาพเดิม](thai-visual-verifier.md) ใช้ Fourier และอนุพันธ์ของภาพกับโครงข่ายประสาทขนาดเล็ก ยังไม่เคยใช้ PySR [การทดลองเฉพาะพยัญชนะ 401 หน้า](thai-visual-consonants.md) เพิ่มเพียง 0.003018 จุดเปอร์เซ็นต์เทียบกับฐานในรอบนั้น ช่วงความเชื่อมั่น 95% คร่อมศูนย์ จึงต้องรันฐานล่าสุดใหม่บนภาพเดียวกันทุกครั้ง

### วิธีทดลองตามลำดับ

1. **ตรึงตัวอ่านและข้อมูล** ตอนเขียนแผน `main` อยู่ที่ [`b536bac`](https://github.com/Genius-Tree/PruksaOCR/commit/b536bac685a5531996095469f559355d8a31664d) หลังรวม PR #26 เมื่อเริ่มงานให้ตรึง SHA ล่าสุดของ `main` พร้อม hash น้ำหนัก OCR และโมเดลภาษา เวอร์ชันไลบรารี และค่า Config ใช้ `standard` ค่าเริ่มต้นบน CPU เป็นฐาน อ้างอิง [การตรวจความคงเดิม](../eval/bench_document_modes.py) เวลาตรวจว่าการเก็บตัวอย่างไม่เปลี่ยนผล
2. **แยกเอกสารก่อนตัดภาพ** แบ่งตามเล่ม ฉบับ และตระกูลแม่แบบเป็นชุดฝึก ชุดเลือกสมการ และชุดทดสอบปิดผนึก เก็บรหัสแหล่งที่มา SHA-256 และเหตุผลที่คัดออก ตรวจภาพซ้ำต่างความละเอียดและคำถอดคล้ายกันตาม[คิวงานข้อ 4](#คิวงานที่แนะนำ) กันเอกสารที่เคยใช้ฝึก ปรับกฎ หรือวัดผล รวม [132 หน้า RC1](../eval/release_rc1.csv) ออกจากชุดทดสอบใหม่ เลือกหน้าโดยไม่ดูผล OCR และตรึงจำนวนฉบับต่อหมวดก่อนเปิดผลทดสอบ
3. **นับโอกาสแก้บนชุดพัฒนา** ใช้ `Capture` และ `labels_for` ใน [train_thai_real.py](../eval/train_thai_real.py) จับคู่ภาพตัดสูง 48 กว้าง 24 พิกเซลกับคำถอด ตรวจด้วยคนเมื่อจับคู่กำกวม เก็บทั้งตำแหน่งที่อ่านถูกและผิด แยกรายคู่ในกลุ่ม ดตค / นบข / ชซ / สล นับว่าจากพยัญชนะที่ผิดทั้งหมด มีกี่จุดที่อันดับสองถูกและผ่านข้อจำกัดด้านล่าง รายงานสัดส่วนนี้เป็นเพดานการกู้คืนของวิธีนี้ ถ้าไม่มีตัวอย่างบวกให้เก็บข้อมูลพัฒนาเพิ่มก่อนฝึก
4. **ค้นหาสมการ** ใช้ `windows` และ `features` จาก [thai_visual.py](../aksonocr_lite/thai_visual.py) กำหนด `pair = alternatives(first, second)` และรับเฉพาะ `pair is not None and pair[0] == 0` ฝึกแยกตามทิศทาง เช่น ด→ต และ ต→ด ให้เป้าหมายเป็น 1 เมื่ออันดับสองตรงคำถอดทั้งกลุ่มอักษร และ 0 ในกรณีอื่นที่มีฉลากชัดเจน คัดตัวแปรจาก Fourier และความเข้มขอบแนวนอนกับแนวตั้งด้วยชุดฝึกเท่านั้น ทดลองแยกแต่ละกลุ่มและรวมกัน
5. **เลือกแล้วตรึง** เริ่มทดลอง `PySRRegressor` ในสภาพแวดล้อมวิจัยแยก ใช้ `+`, `-`, `*`, `maxsize=15` และ seed 3 ค่า เลือกสมการและเกณฑ์งดแก้จากชุดเลือกสมการ โดยให้ความสำคัญกับจำนวนที่แก้ถูกหักจำนวนที่ทำให้ผิด เมื่อผลเท่ากันเลือกสมการสั้นกว่า เก็บสูตร ลำดับตัวแปร ค่าปรับสเกล เกณฑ์ และเวอร์ชัน PySR/Julia ก่อนเปิดชุดทดสอบ ถ้าคะแนนไม่เป็นจำนวนจำกัดหรือหลักฐานไม่พอให้คงตัวเดิม

### ข้อจำกัดของการทดลอง

เก็บข้อเสนอแยกจากผล OCR จริงตามแนวทาง `Probe` ใน [bench_thai_consonants.py](../eval/bench_thai_consonants.py) จำลองการแทนที่ในสำเนาเพื่อคิดคะแนนเท่านั้น ยอมให้เปลี่ยนพยัญชนะหนึ่งตัวต่อข้อเสนอเมื่อโมเดลภาษายืนยันและผ่าน[การป้องกันชื่อเฉพาะ](thai-context-names.md) งดทั้งคำหากไม่แน่ใจว่าเป็นชื่อ ห้ามใช้คำเฉลยหรือป้ายชื่อจากชุดทดสอบในการตัดสินใจ

ตรวจ Unicode ดิบก่อนปรับรูปด้วย `consonant_edits` และตรวจช่วงชื่อที่ผู้ตรวจทำไว้แยกต่างหาก รวมชื่อที่ข้ามกรอบ ห้ามเพิ่มหรือลบอักขระ ห้ามแตะชื่อ สระ วรรณยุกต์ ตัวเลข ช่องว่าง และเครื่องหมาย คงรหัส พิกัด และลำดับกรอบทั้งหมด ตรวจผลที่ส่งออกจริงเทียบฐานทุกหน้าโดยยกเว้นเวลาเท่านั้น

### Benchmark เทียบ PruksaOCR ล่าสุด

| ชุดเปรียบเทียบ | วิธีวัดบนเอกสารชุดเดียวกัน |
|---|---|
| A · PruksaOCR ล่าสุด | ใช้ผลจริงจาก `standard` ที่ตรึงไว้ เก็บข้อความดิบ Markdown กรอบ และบริเวณ |
| B · ตัวตรวจภาพเดิม | ใช้[น้ำหนักภาพจริง](../eval/thai_visual_real.npz) แบบเฉพาะพยัญชนะเพื่อเทียบกับตัวตรวจที่มีอยู่ |
| C · PySR | ใช้สมการที่ตรึงไว้ วัด C−A เป็นผลหลักและ C−B เป็นผลเทียบกับตัวตรวจเดิม |
| D · ตัวควบคุมข้อมูลฝึก | ฝึกตัวจำแนกเชิงเส้นด้วยภาพ ฉลาก ตัวแปร และน้ำหนักตัวอย่างเดียวกับ C เพื่อดูว่าสมการให้ประโยชน์เพิ่มจากตัวจำแนกอย่างง่ายเพียงใด |

ใช้ตัวเลือก CTC ชุดเดียวกันใน B/C/D ร่วมกับโมเดลภาษาและกฎป้องกันเดียวกัน เลือกเกณฑ์คะแนนภาพของแต่ละวิธีบนชุดเลือกสมการด้วยเป้าหมายเดียวกัน วัดทั้งสามวิธีบนทุกหน้าด้วยข้อมูลที่จับจาก A ห้ามนำคำที่แก้แล้วมาเป็นหลักฐานยืนยันคำอื่น

- **ความแม่นยำ** ใช้เอกสารจริงชุดใหม่ที่มีคำถอดตรวจแล้ว แยกเอกสารทั่วไป ตาราง หนังสือเก่า ภาพถ่าย และหน้าที่มีกราฟ รายงานจำนวนฉบับ หน้า และอักขระ วัด CER จากผลรวมระยะ Levenshtein หารด้วยจำนวนอักขระอ้างอิงทั้งหมด ทั้งหน้าและรายบริเวณโดยตรึงกรอบอ้างอิงเดียวกัน รวมหน้าที่ไม่มีข้อเสนอด้วย รายงานคะแนน Markdown ตาม[วิธีเดิม](../eval/bench_thai_consonants.py) แยกต่างหาก
- **ข้อผิดพลาด** นับผิด→ถูก ถูก→ผิด ผิด→ผิด และงดแก้ แยกตามคู่พยัญชนะ รายงานจำนวนผิด→ถูกหารด้วยจำนวนที่เสนอแก้ทั้งหมด และหารด้วยจำนวนพยัญชนะที่ A อ่านผิดทั้งหมดอีกครั้ง พร้อมจำนวนหน้าดีขึ้น/เท่าเดิม/แย่ลง ตรวจกรณีที่แย่ลงทุกหน้า
- **ความน่าเชื่อถือและเวลา** คำนวณช่วงความเชื่อมั่น 95% ของผลต่าง CER ด้วย paired bootstrap โดยสุ่มทั้งฉบับ ตรวจว่าผลขึ้นกับฉบับเดียวหรือไม่ วัดเวลา CPU หลังอุ่นเครื่องโดยสลับลำดับบนภาพเดียวกัน ใช้จำนวนเธรดเท่ากัน รายงานมัธยฐานและ p95 ต่อหน้า แยกเวลาให้คะแนนออกจากเวลารวม ดู[ตัวอย่างวัดเวลา](../eval/bench_region_time.py)
- **เกณฑ์เสนอทดลองต่อ** ต้องไม่มีการละเมิดข้อห้าม ขอบบนของช่วงความเชื่อมั่น CER ของ C−A ต้องต่ำกว่า 0 และต้องอธิบายผลเทียบ B กับต้นทุนเวลาที่เพิ่มได้ หากช่วงคร่อมศูนย์ให้รายงานว่ายังสรุปไม่ได้ คงค่าเริ่มต้นเดิม หากปรับสมการหลังเห็นผลให้ใช้เอกสารยืนยันชุดใหม่

**ผลที่ปิดงานแล้ว (30 ธันวาคม 2026)** สร้าง [train_thai_pysr.py](../eval/train_thai_pysr.py), [bench_thai_pysr.py](../eval/bench_thai_pysr.py), [ชุดทดสอบ](../tests/test_thai_pysr.py), [สมการที่ตรึงไว้](../eval/thai_pysr_models.json), [รายการแบ่งชุดข้อมูล](../eval/thai_pysr_split.json), [ผลรวม](../eval/thai_pysr_results.json), [ผลรายหน้า](../eval/thai_pysr_pages.jsonl) และ[รายงานฉบับเต็ม](thai-pysr.md) แล้ว เก็บไฟล์ภาพตัดและผลกลางใน `.cache/thai_pysr/` (ไม่ commit) จาก 142 หน้าใหม่ที่ไม่ซ้ำ (`unprobed == probed` ครบ 142/142): มีเพียง 2 จาก 15 คู่ (`ขบ`, `คต`) ที่ได้จุดตัดไม่ว่างบนชุดพัฒนา, `pysr − baseline = 0.0000` (CI95 `[0.0000, 0.0000]`), `linear − baseline = 0.0000` และ `visual_prev − baseline = +0.0033 pp` (CI95 `[-0.0005, +0.0080] pp`, คร่อมศูนย์) สรุปไม่ผ่านเกณฑ์เสนอทดลองต่อ คงค่าเริ่มต้นเดิม และไม่เปิดใช้ PySR

## จุดเริ่มต้นสำหรับทีม

- [ตัวตรวจหลายขนาด](../aksonocr_lite/thai_quote_adaptive.py) · [โปรแกรมวัดผล](../eval/bench_thai_quote_adaptive.py) · [ผลรายหน้าสมัยใหม่](../eval/thai_quotes_modern_pages.jsonl) · [ผลรายหน้าคละยุค](../eval/thai_quotes_adaptive_pages.jsonl)
- [ตัวตรวจอัญประกาศ](../aksonocr_lite/thai_quotes.py) · [โปรแกรมประเมินคู่](../eval/bench_thai_quotes.py) · [ชุดทดสอบ](../tests/test_thai_quotes.py) · [ผลนำร่อง](../eval/thai_quotes_results.json) · [ผลยืนยันรายหน้า](../eval/thai_quotes_final_pages.jsonl)
- [ตัวจัดกรอบเล็ก](../aksonocr_lite/thai_small_boxes.py) · [โปรแกรมประเมิน](../eval/bench_thai_small_boxes.py) · [ชุดทดสอบ](../tests/test_thai_small_boxes.py)
- [ผลรายหน้าชุดสุ่ม](../eval/thai_small_boxes_pages.jsonl) · [ผลรายหน้ารายงานการประชุม](../eval/thai_small_minutes_pages.jsonl) · [รายงานพร้อมรหัสกรอบ](thai-small-boxes.md)

- [ตัวจัดกลุ่ม](../aksonocr_lite/thai_segmentation.py) · [การเรียงกรอบ](../aksonocr_lite/thai_order.py) · [ลำดับการทำงานใน Converter](../aksonocr_lite/pipeline.py)
- [โปรแกรม benchmark](../eval/bench_thai_segmentation.py) · [คำสั่งรันซ้ำ](thai-segmentation.md#วิธีใช้และรันซ้ำ) · [ชุดทดสอบ](../tests/test_thai_segmentation.py)
- [สถิติและรายการเปลี่ยนแปลง](../eval/thai_segmentation_results.json) · [ที่มาและผลรายหน้า](../eval/thai_segmentation_pages.jsonl) · [คำตัดสินรายคู่](../eval/thai_segmentation_labels.jsonl)

ไฟล์ประเมินเผยแพร่รหัสหน้า ลิงก์แหล่งที่มา และผลวัด ภาพและคำถอดฉบับเต็มอยู่ในแคชพื้นที่ทำงาน ผู้รันจากเครื่องอื่นต้องมีคลังต้นทางและตัวให้คะแนนตามรายงาน คำถอดจากผู้ร่วมเขียน Thai Wikisource ใช้ CC BY-SA 4.0 การตรวจข้อมูลซ้ำครอบคลุมคลังโครงการที่เข้าถึงได้ ประวัติการฝึกทั้งหมดของโมเดลฐานภายนอกไม่ปรากฏในคลังนี้
