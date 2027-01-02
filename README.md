<h1 align="center">🌿 PruksaOCR</h1>

<p align="center">
  <strong>Verifiable, Zero-Hallucination Thai Document OCR on CPU ONNX</strong><br/>
  <sub>Built by <a href="https://github.com/Genius-Tree">Genius-Tree</a> on top of <a href="https://github.com/Remtir/AksonOCR-Lite">AksonOCR-Lite</a> (Apache-2.0)</sub>
</p>

<p align="center">
  <a href="https://pruksaocr.geniustree.io"><img src="https://img.shields.io/badge/▶_Try_Live_Demo-pruksaocr.geniustree.io_(Python_CPU)-059669?style=for-the-badge" alt="Try Live Python Demo at pruksaocr.geniustree.io"></a>
  <a href="https://genius-tree.github.io/PruksaOCR/wasm.html"><img src="https://img.shields.io/badge/Offline_WASM-No_Upload_Browser_Mode-0f766e?style=for-the-badge" alt="Offline WebAssembly Demo"></a>
</p>

<p align="center">
  <a href="https://github.com/Genius-Tree/PruksaOCR/actions/workflows/ci.yml"><img src="https://github.com/Genius-Tree/PruksaOCR/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Genius-Tree/PruksaOCR/actions/workflows/pages.yml"><img src="https://github.com/Genius-Tree/PruksaOCR/actions/workflows/pages.yml/badge.svg" alt="GitHub Pages"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square" alt="Apache-2.0"></a>
  <a href="BENCHMARKS.md"><img src="https://img.shields.io/badge/OpenThaiOCR--Bench--v1-90.0%25%20(%236%2F37)-059669?style=flat-square" alt="90.0% #6/37"></a>
  <a href="BENCHMARKS.md"><img src="https://img.shields.io/badge/CPU%20%2F%20System%20OCR-%231%20(+6.89pp%20vs%20OneOCR)-059669?style=flat-square" alt="#1 CPU OCR"></a>
  <a href="BENCHMARKS.md"><img src="https://img.shields.io/badge/Budget%20PDFs-%231%20(79.75%25%2C%20rows%20mode)-059669?style=flat-square" alt="#1 Budget PDFs with --reading-order rows"></a>
  <img src="https://img.shields.io/badge/speed-about%201.6%20s%2Fpage%20CPU-374151?style=flat-square" alt="about 1.6 s/page CPU">
  <img src="https://img.shields.io/badge/API%20cost-%240%20offline-374151?style=flat-square" alt="$0 offline">
</p>

> **▶ Live Demo (Full Python CPU ONNX Engine):** **[https://pruksaocr.geniustree.io](https://pruksaocr.geniustree.io)** — runs the same Python engine as the benchmark, with its own recognizer weights, table and reading-order settings (`PP-DocLayoutV4` D²RO, Hybrid Wired+TATR Tables, `--mobile-preprocess`, `zxing-cpp` BOT Mini-QR CRC16, 5-layer `--audit`), plus a [100% Offline WebAssembly mode](https://genius-tree.github.io/PruksaOCR/wasm.html) for zero-upload local testing.
> The site counts its use without text, file names or IP addresses. While the box "ร่วมพัฒนา" is ticked, as it is at first, it also keeps the page read and its text to improve the reading; pages recognized as cards, samples and pages read through the API are not kept. Uploads are otherwise deleted after an hour. A server of your own keeps nothing unless you set `PRUKSAOCR_DATA_DIR`.

> **#1 CPU / System OCR on Thai documents — no GPU, no PyTorch, `$0` API, Zero Hallucination.**
> On [`iapp/OpenThaiOCR-Bench-v1`](https://huggingface.co/datasets/iapp/OpenThaiOCR-Bench-v1) (`415` real Thai pages, official `ocrbench_score.py` vs 36 published models), **PruksaOCR** reaches **`90.0%` (#6/37)** at **about `1.6 s/page` on CPU** — statistically tying **`GPT-6.1 Terra` (`90.14%`)** and **`Muse Spark 1.3` (`89.69%`)**, and significantly outperforming every open VLM on the board, among them **`Gemma 4 31B` (`+1.60 pp`)** and **`Typhoon OCR V2 2B` (`+2.89 pp`)**, as well as **`Gemini 3.1 Pro` (`+2.00 pp`)**, **`OneOCR` (`+6.89 pp`)**, **`Apple Vision` (`+8.01 pp`)**, and **`Google Cloud Vision` (`+9.50 pp`)**. The five engines ahead of it are paid APIs; the best, `GPT-6.2 Sol`, reaches `90.63%`.

```bash
pip install git+https://github.com/Genius-Tree/PruksaOCR
pruksaocr report.pdf --audit -f json -o out/
```

---

## Why PruksaOCR?

Most modern Thai OCR benchmarks are dominated by multi-billion-parameter VLMs that require expensive GPUs, leak data to paid APIs, lack line-level bounding boxes, and silently hallucinate numbers. **PruksaOCR** is engineered for **high-stakes Thai production workflows** where a single wrong decimal point or tampered bank slip is unacceptable:

| Capability | **PruksaOCR (CPU ONNX)** | Open VLM OCR | Paid Cloud API |
|---|---|---|---|
| **Overall Thai Accuracy (415 pages)** | **`90.0%`** (#6/37, ties GPT-6.1 Terra & Muse Spark 1.3) | up to `88.6%` | `80.5% – 90.6%` |
| **Thai Parliament Budget PDFs** | **`79.75%` (#1/37)** • Num **`87.32%` (#2/37)** with `--reading-order rows` | up to `77.0%` | `56.6% – 77.8%` |
| **Hardware & Cost** | **CPU only** (about `1.6 s/page`, a photo about `2.7 s`), **`$0`**, runs air-gapped | GPU (`8–48 GB VRAM`) | Per-page billing + cloud upload |
| **Hallucination Risk** | **Zero Hallucination** — grounded to pixel `bbox` | Can invent/alter digits | Can invent/alter digits |
| **Built-in Error Detection (`--audit`)** | **5-layer audit** (CTC margins, table math, Thai ID Mod-11, BOT Mini-QR CRC16, glare) | None | None |
| **License** | **100% Commercial-Open (Apache-2.0 / MIT)** | Varies | Proprietary |

---

## Benchmarks at a Glance

Evaluated end-to-end on all **415 real Thai pages** of [`iapp/OpenThaiOCR-Bench-v1`](https://huggingface.co/datasets/iapp/OpenThaiOCR-Bench-v1) using the official `ocrbench_score.py` scorer. **[See full charts, per-category breakdowns & paired bootstrap 95% CIs → `BENCHMARKS.md`](BENCHMARKS.md)**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/overall_dark.png">
  <img alt="OpenThaiOCR-Bench-v1 Overall Thai OCR Accuracy (415 Pages)" src="assets/charts/overall_light.png" width="100%">
</picture>

### #1 on Thai Parliament Budget PDFs & #2 on Their Numbers (ahead of GPT-6.2 & Gemini 4)

With `--reading-order rows`, PruksaOCR leads the entire 37-model leaderboard on dense Thai Parliament Budget PDFs (**`79.75%`**) and achieves **`87.32%`** strict numeric accuracy (`0-9`, `๐-๙`, `.`, `,`) on the same pages, behind OneOCR (`87.56%`) and ahead of every LLM and VLM:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/budget_dark.png">
  <img alt="Thai Parliament Budget PDFs Overall and Numeric Accuracy" src="assets/charts/budget_light.png" width="100%">
</picture>

### Engineering Progression (`+7.48 pp` Accuracy on CPU)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/progression_dark.png">
  <img alt="PruksaOCR Engineering Progression" src="assets/charts/progression_light.png" width="100%">
</picture>

---

## Key Capabilities

### 1. PP-DocLayoutV4 (D²RO) + Thai Reading-Order & Orientation Engine
- **PP-DocLayoutV4 (`layout_v4.onnx`, Apache-2.0):** `1.5×` faster on CPU than V3 (`290 ms` vs `436 ms`) with direct quadrilateral regression and native **D²RO** dual-relation reading order (`--layout-model v4 --reading-order layout`; `--layout-model v3` and `--reading-order rows` remain one flag away).
- **Thai Floating-Diacritic Absorption (`det.py`):** Absorbs DBNet-detached Thai vowels and tone marks (`ิ ี ึ ื ั ่ ้ ุ ู`) and expands parent line boxes (`+11.11 pp` on vintage Thai books, together with the orphan-block fix) while `_protruding_ink_height()` protects dense adjacent lines on Thai ID cards and forms.
- **Thai Language-Model Rescoring (on by default):** uncertain Thai clusters are re-read against a bundled character 6-gram model and word list (`ยอตสุทธิ` → `ยอดสุทธิ`, `เลช` → `เลข`), and uncertain letters of common document English words are settled the same way (`UAT` → `VAT`, `ldentification` → `Identification`). Only candidates the recognizer itself produced are chosen from; digits and punctuation are never changed. With `--audit`, every line the model changed is reported as `lm_rescored` with the recognizer's own reading beside it. `--no-lm` restores the plain greedy decode; `--lm-path` uses a model built from your own text (`python -m aksonocr_lite.lm build corpus.txt model.npz`). No extra dependency: the model and word list ship in `aksonocr_lite/data/` (3.5 MB; the model loads in about 40 ms and takes about 30 MB of memory).
- **Rows as Printed:** detector segments that sit side by side on one printed row (a receipt's quantity, item and price; a form's label and value) come out on one line, left to right (`1 กล้วยหอมทอง 9.00N`). On a photo held 1.5 degrees or more off level, rows are matched in the frame where the text lines are level (the tilt is read from the detector's line quads), so a price stays with its own item. When the layout model leaves at least half of a page's lines outside every region it found (receipts and slips photographed in the hand), the page is read as lines, row by row, instead of through those regions (`--no-line-fallback` keeps the regions).
- **Boxes and Sums:** when a page draws boxes around groups of lines (a flow chart, a form, a poster), each box is read to its end before the next one (`--no-frame-order` turns this off); columns that stand on the same rows, as in a table ruled only from top to bottom, still come out row by row. A sum of money the layout model boxed on its own goes back to the row of its item (`--no-row-amounts`).
- **Dotted Blanks of Forms:** the rows of dots a form leaves to write on (`วันที่ ........ เดือน ................`) are found in the picture, counted, and printed as that many full stops, so it stays visible where something is to be filled in (`--no-dotted-blanks` leaves them out). The dots that lead to a page number in a table of contents are printed the same way. Only dots are added or counted: letters, digits and signs stay as they were read, also those written into a blank. Dotted rules close under a line of text (less than about half a line height), dotted lines of drawings and squared paper are not taken for blanks.
- **Raised Numbers:** a small number set above the line, the mark of a footnote or a power, is kept apart from what it stands beside: article 93 with footnote 16 came out as `ข้อ ๙๓๑๖` before and is `ข้อ ๙๓<sup>๑๖</sup>` now (`ข้อ ๙๓[๑๖]` in plain text). Arabic digits are printed as `10³`. The size and height of the digits in the picture decide, not the text, and a number is only cut where both parts read as they should on their own; otherwise the line stays as it was read. A Thai number that the line was read without is added when it is clear enough. With `--audit`, each line changed is reported as `raised_number` (`--no-raised-numbers` turns it off).
- **Round Stamps:** the words of a round ink stamp are left out of the text, and the print it was put on is kept. A stamp in coloured ink (red, blue, purple) is taken out of the picture before the page is read: `อธิบดีกรมการค้าภายใน` under a red seal was read as `อธิบดีกรตภายใน` before. A stamp in the colour of the print (black on black, blue on blue) cannot be told from it that way; there only lines that lie in the stamp and were read with little confidence are left out, so some of its words may still come out, and a black stamp is only known by its two rings. Circles of diagrams and a form's drawn place for a stamp are not taken for one; a round logo in colour with writing along its rim looks the same as a stamp and is left out too. With `--audit`, each stamp taken out is reported as `stamp` (`--keep-stamps` reads stamps like any other print).
- **Watermarks:** a phrase printed in pale ink all over the page behind the text, such as `สำนักงานคณะกรรมการกฤษฎีกา` on laws from the Council of State, is left out. One copy that stands clear shows where the others are, also under print; their strokes are taken out of the picture and the page is read again, so words that were mixed up with it come out right (`หมวด ๑` was read as `สำนักงานครหมวด'ดารกฤษฎีกา`). Such a page takes about twice as long. The same words in full ink stay, and so does other pale print: a watermark has at least 8 copies in 3 rows or more, most of them beside no line of print, and print runs over some of them (or there is hardly anything else on the page). On a page bent by a slanted photo, or a very grainy scan, not all copies are found. With `--audit` it is reported as `watermark` (`--keep-watermark` reads it like any other print).
- **Tax Letters after Prices:** the V a till prints right after a price (`27.00V`) looks like a 0 in its narrow type, and came out as `27.000`. It is now put back where both the recognizer and the shape of the character in the picture say so, and an N read as an H likewise. True three-decimal numbers (`1.250`) stay: none of 5,974 test numbers was changed. With `--audit`, the first reading is kept in the line's audit as `tax_letter`, and a line that is not certain is marked for review. On 51 real receipts, amounts exactly as printed went from 68% to 92% ([Phase 6 report](docs/phase6-thai-accuracy-report.md)).
- **Narrow Print:** a line whose characters are narrower than 13 pixels at the recognizer's height (till receipts, crowded tables) is stretched to 15 and read again. The recognizer gives at most one character per 8 pixels, so `5,327.00` could come out as `5,27.0`.
- **Second Recognizer (`--second-rec MODEL.onnx`, off by default):** lines the recognizer is unsure of, and lines with digits, are read again by a larger model with the same characters. Where the two readings differ, every mix of them (up to six differing places) is scored by both models on the picture and by the language model, so each word can come from the model that saw it best. A number is taken whole from one of them, and the language model has no say in it. With `--audit`, each changed line is reported as `second_reader`, and a line in which the two disagree about a number is marked for review, whichever reading is kept. The weights are not published yet; numbers are in the [Phase 7 report](docs/phase7-accuracy-report.md).
- **Sheets Lying Sideways or Slanted:** a page whose text lines lean 5 degrees or more is turned by the direction of those lines, by the exact angle, and a few lines are read to find which way is up. A table with headings set on end, or a chart with vertical labels, stays as it is. `Page.rotation` and `Page.deskew` hold the two turns, and `converter.picture(image, page)` returns the picture that the page's coordinates refer to (`--no-rotate` turns this off).
- **Photos of Curved Pages (on by default, `--no-dewarp` turns it off):** a page is flattened when its text lines lean by more than 1.5 degrees or by different amounts in different places, as on a phone photo. A scan is left alone, also one fed in askew, because its sheet fills the picture. On 60 real phone photos kept aside for the final test, block error went from `9.7` to `5.5` ([Phase 6 report](docs/phase6-thai-accuracy-report.md)). The first such page fetches about 290 MB of weights; each photo then takes about 1.2 s longer on a recent Mac (about 4 s on 2 threads) and up to 2 GB more memory (4.2 GB at the peak for a 16-megapixel photo). Where the weights cannot be fetched, the page is read as it lies, with a warning. Only one sheet comes out flat, so a photo is left as it is when readable text beside that sheet would be lost, such as a slip beside an invoice, or, with `--audit`, a QR code. `--dewarp` flattens every page it can.
- **Reading-Order Guard:** D²RO occasionally returns an order that runs against the page (a letter read from the signature up to the letterhead). When at least half of the block pairs stacked in one column are read lower block first, that page falls back to `rows` order (`--no-order-guard` keeps the model's order).
- **Reading-Order Repairs:** three smaller mistakes of D²RO are put right where the printed lines leave no doubt: of two neighbouring paragraphs in one column the lower is read first; one of two columns of running text is left half-way for the other and taken up again later; the headings printed in the margin of an old book are read in one go instead of each with its paragraph. Everything else keeps the model's order (`--no-settle-order` turns this off).
- **Line Images:** an input that is itself one text line (a small strip in which the detector finds at most one line) is also read whole, and the more confident of the two readings is kept; the detector's box on a line crop is a second, usually worse, crop (`--no-line-image` turns this off).
- **Self-Verifying Orientation & Tilted Photos:** Skips full-page rotation on tiny snippets, auto-corrects `180°` upside-down pages when `>= 70%` of substantial lines flip, sorts tilted phone-photo lines via vertical centers + horizontal non-overlap (`CE8213EE`: `43.1% → 95.8%`), and splits multi-column diagram blocks while preserving row-paired item/amount tables.
- **Detector Tiers (`--det-model`):** Text detection over the full page is the slowest stage. `small` and `tiny` (PP-OCRv6, `9.9 MB` and `1.8 MB` against `62 MB`) run that pass in about 30% and 20% of the time, for roughly one point of accuracy on OpenThaiOCR-Bench-v1 (measured on version 1.0: `87.4%` → `86.3%` / `86.2%`, at `0.94` → `0.68` / `0.65 s/page`). `small` loses nearly all of it on old books (CER `0.215` → `0.265`) and is level or better on clean print; `tiny` holds up on old books (`0.224`) and loses on the other sets. Neither boxes a lone `-` in a table cell, so table and chart crops are still re-detected with the medium model. `medium` stays the default.

### 2. Verifiable 5-Layer Zero-Halu Audit Engine (`--audit`)
Instead of silently guessing when OCR is uncertain, `--audit` pinpoints the exact pixel `bbox`, severity (`high` / `medium` / `low`), reason, and safe `suggested_fix` so humans or downstream validators only review ~8–10% of flagged lines:
1. **Token-Level CTC Margins:** Catches numeric confusions (`5↔6`, `0↔8`, `.↔,`) and near-dropped decimals (`blank_dotcomma_drop`). A `.`/`,` whose only rival would make the figure malformed (`160,861.42` against `160,861,42`) is not flagged; `1,234` against `1.234` still is.
2. **Deterministic Thai Syntax & Checksums:** Flags malformed commas/decimals (`12,34`), invalid 13-digit Thai National ID / Tax ID Mod-11 checksums (`invalid_thai_id_checksum`), and bilingual BE/CE date mismatches (`date_be_ce_mismatch`).
3. **Ink-Loss & Specular Glare Detection:** Flags un-boxed dark ink clusters (`ink_loss`), empty detections (`empty_recognition`), and flash/hologram glare occluding glossy ID cards (`glare_occlusion`).
4. **2D Table Math & Cryptographic BOT Mini-QR Verification:**
   - Cross-checks financial table column/row totals, 7% VAT, `qty × price`, and multi-page table carry-over (`table_math_mismatch`). A sum is only held against a printed total once it is established: every figure in it was read, and a derived column (`ร้อยละ`, `เฉลี่ย`) has been shown to add up elsewhere in the table. When a row identity (`คงเหลือ = งบประมาณ − ค่าใช้จ่าย`) pins the fault to one cell, that cell is reported (`table_cell_math_triangulated`); if it was read without doubt the message says the printed figures themselves disagree and its text is left alone.
   - Decodes **BOT Slip-Verify Mini-QR** & **PromptPay EMVCo QR (CRC16)** on Thai mobile bank slips to cross-verify `transRef`, sending bank, and date (`slip_qr_ref_mismatch` — detects both OCR errors and tampered slips).
5. **Optional Dual-Engine Verifier (`--verifier`):** Cross-checks numeric lines with a second Apache-2.0 engine (`openthai22`, `akson_num_h64`, or `triple`) and supports audited opt-in `--numeric-rescue`.

### 3. Hybrid Tables & Mobile Preprocessing
- **Hybrid Table Structure (`--table-model`):** Choose `tatr` (default), `wired` (pixel-exact OpenCV wired grid → TATR fallback), or Apache-2.0 `PP-TableMagic` (`slanet_plus`, `slanet_det`, `slanext`) with `--cell-recovery` (recovers missed `-` / `0` / short numbers in empty cells) and bar/pie chart disambiguation.
- **Dash Cells:** A lone `-` that the detector boxed inside a table but the recognizer left blank (or guessed a glyph for at `p < 0.5`) is read from its shape (one short, solid, horizontal bar); any other mark is left as it was read. This is always on. A lone dash that the detector passed over is also put back when it stands alone in a column of figures, level with the text of its row (`--no-table-dashes` turns that off). `--cell-recovery` goes further and searches every empty cell for ink the detector missed.
- **Markdown That Shows as Printed:** in a Markdown viewer every printed line stays on its own line, text after a table stays text, and characters that Markdown takes for commands (`2*3*4`, a dash alone on a line, `9.` followed by `5.`) are shown as they were read; where that needs it, a backslash stands before the character. Tables are HTML, one printed row on one line. `aksonocr_lite.mdtext.pipe_tables(page.markdown)` turns those without merged cells into pipe tables, as the live demo does.
- **Text Inside Pictures (`--figure-text`):** `keep` (default) emits it, which suits slides, screenshots and infographics. `confident` emits it only when it reads like print, and `drop` never does — use one of these when pages carry product or site photographs, whose packaging and signage otherwise come out as noise.
- **Mobile Photo Rectification (`--mobile-preprocess`):** 4-point card/slip perspective rectification + chroma-preserving CIE L\*a\*b\* shadow flattening that keeps colored ink on Thai ID cards and pastel bank slips crisp. Nothing is cut out where text that can be read lies beside it.

---

## Quick Start

### Production Recipes (CLI: `pruksaocr` or `aksonocr`)

```bash
# 1. General Thai documents & multi-column PDFs (default: PP-DocLayoutV4 + D2RO)
pruksaocr report.pdf --out out/

# 2. Financial / Accounting PDFs with 5-layer Zero-Halu Audit + Hybrid Tables
pruksaocr financial.pdf -f json -o out/ --table-model wired --cell-recovery --audit

# 3. Thai Budget / Ledger PDFs (row-major order across columns -> #1 on Budget benchmark)
pruksaocr budget.pdf --reading-order rows --audit

# 4. Photographed Thai National ID card (rectify + shadow flatten + glare & Mod-11/BE-CE audit)
pruksaocr id_card.jpg -f json -o out/ --mobile-preprocess --audit

# 5. Thai Mobile Bank Transfer Slip (BOT Mini-QR & PromptPay CRC16 cross-verification)
pruksaocr bank_slip.png -f json -o out/ --audit

# 6. Visual HTML Audit Overlay (draws color-coded bounding boxes & issue details on page PNGs)
python tools/audit_preview.py financial.pdf:1-3 --out preview/ --verifier none
```

### Python API

```python
import aksonocr_lite

conv = aksonocr_lite.load(
    layout_model="v4",       # "v4" (PP-DocLayoutV4 D2RO, default) | "v3"
    reading_order="layout",  # "layout" | "rows" | "xycut"
    table_model="wired",     # "tatr" | "wired" | "slanext" | "slanet_det"
    table_cell_recovery=True,  # CLI: --cell-recovery (re-read empty table cells that hold ink)
    figure_text="confident", # "keep" (default) | "confident" | "drop": text found inside pictures
    audit=True,              # 5-layer zero-halu audit telemetry
)

for page in conv.convert("financial_report.pdf"):
    print(page.markdown)
    print(page.audit_summary)
    for issue in page.audit_issues:
        print(issue.severity, issue.kind, issue.bbox, issue.message)
```

Keyword arguments are the fields of `aksonocr_lite.Config`. Most CLI flags share the field's name; the ones that
do not are `--cell-recovery` → `table_cell_recovery` (`cell_recovery=True` is accepted as well), `--no-table-cell-det` →
`table_cell_det=False`, `--no-rotate` → `rotate=False`, `--no-tables` → `tables=False` (`tables="sure"`, for photos: a table only where its rows stand as they are printed, or where the page is running text),
`--no-order-guard` → `order_guard=False`, `--no-settle-order` → `settle_order=False`, `--no-frame-order` → `frame_order=False`,
`--no-row-amounts` → `row_amounts=False`, `--no-dotted-blanks` → `dotted_blanks=False`, `--no-raised-numbers` → `raised_numbers=False`,
`--keep-stamps` → `skip_stamps=False`, `--keep-watermark` → `skip_watermark=False`,
`--no-table-dashes` → `table_dashes=False`, `--no-line-image` → `line_image=False`,
`--no-line-fallback` → `line_fallback=False`, `--no-dewarp` → `dewarp=False`, `--dewarp` → `dewarp=True`,
`--second-rec` → `second_rec_path`, `--no-lm` → `lm=False` and
`--line-flip on|off|auto` → `line_flip=True|False|"auto"` (`auto` is the default: a line is read upside down as well only when its upright reading is unsure).
A name `load()` does not know raises `TypeError` naming the closest field.

### Document modes

The CPU page reader now includes `regions` by default. Each region has a `kind`, `bbox`, `basis`
and `line_ids` pointing to `page.lines`. The modes preserve recognized text, block order and
Markdown. Use JSON to see the annotations.

| Mode | What the reader reports |
|---|---|
| `standard` (default) | Body, headers, footers, tables, charts, images, stamps and watermarks |
| `table` | Standard regions plus grids found inside chart regions |
| `historical` | Standard regions plus possible quotation pairs in `audit_issues` on scanned pages |

```bash
pruksaocr report.pdf -f json
pruksaocr report.pdf --mode table -f json
pruksaocr scan.jpg --mode historical -f json
pruksaocr report.pdf --no-thai-regions -f json
```

```python
import aksonocr_lite

reader = aksonocr_lite.load(mode="table")
for page in reader.convert("report.pdf"):
    for region in page.regions:
        if region["kind"] == "table":
            print([page.lines[i].text for i in region["line_ids"]])
```

Use `thai_regions=False` or `--no-thai-regions` with standard mode for the compact RC1 JSON schema.
Table mode, `--thai-chart-tables` and `--region-reference` require regions. Text correction,
recovery and reordering stay off unless explicitly requested. Experimental cell ordering
still requires the repository tools. See [measurements and limits (Thai)](docs/document-modes.md),
the [1.0.0 release report (Thai)](docs/release-1.0.0.md),
and the [RC1 test report (Thai)](docs/release-1.0.0rc1.md).

---

## Documentation & Engineering Reports

- **[Full Benchmarks & Charts (`BENCHMARKS.md`)](BENCHMARKS.md)** — all 5 chart suites, paired bootstrap 95% CIs, and Top-25 leaderboard
- [Commercial-Open License Matrix](docs/commercial-open-license-matrix.md)
- [Training Data Manifest](docs/training-data-manifest.md) — what may be trained on, how much there is, and what the benchmark was sampled from
- [Phase 1: 5-Layer Zero-Halu Audit Engine](docs/phase1-verifiable-ocr-report.md)
- [Phase 2 & 2.5: Hybrid Tables & PP-TableMagic](docs/phase2.5-pp-tablemagic-report.md)
- [Phase 4B: BOT Mini-QR, Mobile Rectification & Glare](docs/phase4b-qr-mobile-table-report.md)
- [Phase 5A: AksonNum-H64 v4 Specialist Verifier](docs/phase5a-akson-num-h64-v4-report.md)
- [Phase 5B-1: PP-DocLayoutV4 (D²RO) & OpenThaiOCR-Bench-v1 Report](docs/phase5b-layout-v4-and-leaderboard-report.md)
- [Phase 6: Thai Accuracy (Page Rules, Second Recognizer, Automatic Dewarping)](docs/phase6-thai-accuracy-report.md)
- [Phase 7: Trained Recognizers, Two Readings Joined, More Page Rules](docs/phase7-accuracy-report.md)
- [Thai visual verification with gradients and Fourier features (experiment, Thai)](docs/thai-visual-verifier.md)
- [Thai visual substitutions on 296 Wikisource pages (follow-up, Thai)](docs/thai-visual-substitutions.md)
- [Learning from Thai OCR errors on real scans with language model confirmation (Thai)](docs/thai-visual-real.md)
- [Consonant-only Thai corrections on 401 government document pages (Thai)](docs/thai-visual-consonants.md)
- [Confirming Thai consonants using repeated words in the same document (Thai)](docs/thai-repeat.md)
- [Testing repeated words as optional support for Thai consonant corrections (Thai)](docs/thai-repeat-bonus.md)
- [Checking proper names, book titles and compound boundaries in Thai OCR (Thai)](docs/thai-context-names.md)
- [PruksaOCR baseline error analysis across 2,087 real pages (Thai)](docs/thai-error-analysis.md)
- [Verifying overlapping boxes by re-reading full Thai lines on 143 new pages (Thai)](docs/thai-overlap.md)
- [Checking Latin fragments and decorative rules on 171 new Thai pages (Thai)](docs/thai-ornaments.md)
- [Recovering missed Thai text on 164 new pages and a separate missing-line test (Thai)](docs/thai-recovery.md)
- [Reordering intact Thai OCR boxes by their positions on the page (Thai)](docs/thai-order.md)
- [Thai line segmentation and visual checks of changed box pairs (Thai)](docs/thai-segmentation.md)
- [Placing small right-edge markers on Thai scans, including two held-out tests (Thai)](docs/thai-small-boxes.md)
- [Detecting paired quotation marks on Thai scans and measuring missed pairs (Thai)](docs/thai-quotes.md)
- [Grouping table-cell fragments with frozen headings, 32 real Thai pages and two reference orders (Thai)](docs/cell-groups.md)
- [Frozen multi-level table headings and data-row order across OCR blocks, 32 real Thai pages (Thai)](docs/header-rows.md)
- [Reading order across blocks within a table, 30 real Thai pages and 12 synthetic pages (Thai)](docs/cross-block-order.md)
- [Grouping table cells across OCR blocks below charts, 36 new Thai pages (Thai)](docs/detached-tables.md)
- [Recovering tables assigned to charts or stamps, 36 Thai pages and 7 stamp controls (Thai)](docs/grid-recheck.md)
- [Tables misclassified as body text and dash review coordinates, 36 new Thai pages (Thai)](docs/body-tables.md)
- [Sparse tables with blank cells and dashes, 29 new Thai pages and one separate template check (Thai)](docs/sparse-tables.md)
- [Independent chart-table confirmation and reading order, 25 pages from 12 Thai reports (Thai)](docs/chart-confirmation.md)
- [Separating tables inside charts, 46 modern Thai pages and a separate post-review replay (Thai)](docs/chart-tables.md)
- [Modern Thai OCR region benchmark and transcript audit, 40 new pages (Thai)](docs/modern-regions.md)
- [Modern Thai OCR Benchmark v1, 100 pages across six categories (Thai)](docs/modern-thai-ocr.md)
- [Adaptive quote detection on mixed-era scans and modern Thai official documents (Thai)](docs/thai-quote-adaptive.md)
- [PruksaOCR engineering memory, decisions and handoff notes (Thai)](docs/ENGINEERING_MEMORY.md)

---

## Credits & Attribution

PruksaOCR stands on the shoulders of generous open-source work from the Thai and global OCR communities. All components are used under **Apache-2.0 / MIT** licenses (see [LICENSE](LICENSE), [NOTICE](NOTICE), and [Commercial-Open License Matrix](docs/commercial-open-license-matrix.md)):

| Upstream Project / Author | Role in PruksaOCR | License |
|---|---|---|
| **[AksonOCR-Lite](https://github.com/Remtir/AksonOCR-Lite)** by **Teetouch Jaknamon** | Core upstream codebase, ONNX Runtime pipeline architecture, and Thai grapheme-cluster CTC recognizer (`rec.onnx`) | Apache-2.0 |
| **[PaddlePaddle / PaddleOCR / PaddleX](https://github.com/PaddlePaddle/PaddleOCR)** | `PP-DocLayoutV4` (D²RO), `PP-DocLayoutV3`, `PP-OCRv6_medium_det` (plus the optional `small` / `tiny` detector tiers), `PP-LCNet` page/line orientation, `PP-TableMagic` (`SLANeXt`, `SLANet_plus`, `RT-DETR-L` cell det), and PaddleX post-processing | Apache-2.0 |
| **[Microsoft Table Transformer (TATR)](https://huggingface.co/microsoft/table-transformer-structure-recognition-v1.1-all)** | Table structure recognition (`tatr.onnx`) | MIT |
| **[MonkeyOCRv2](https://github.com/Yuliang-Liu/MonkeyOCRv2)** | Flattening of photographed pages (`dewarp_mask.onnx`, `dewarp_grid.onnx`) | Apache-2.0 |
| **[iApp Technology](https://huggingface.co/iapp)** | [`OpenThaiOCR-Bench-v1`](https://huggingface.co/datasets/iapp/OpenThaiOCR-Bench-v1) public Thai OCR leaderboard benchmark (`CC-BY-SA-4.0`, read-only evaluation) and optional `OpenThai2.2-OCR-Text` verifier (`Apache-2.0`) | CC-BY-SA-4.0 / Apache-2.0 |

General bug fixes discovered during development (Thai floating-diacritic absorption, column-aware `fill_missing_order`, orphan-block ordering, tilted-photo line sorting, and `180°` orientation guards) have been contributed back upstream in [`Remtir/AksonOCR-Lite#2`](https://github.com/Remtir/AksonOCR-Lite/pull/2).

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
