# Training Data Manifest

> Surveyed `2026-12-11` through the Hugging Face API, the benchmark's own metadata and the Thai Wikisource API.
> Companion to the [Commercial-Open License Matrix](commercial-open-license-matrix.md) (§3–4), which sets the policy;
> this page says what data exists, how much, and what may be done with it.

Phase 3 trains a larger Thai line recognizer. Four earlier attempts to fine-tune the 1.5M `rec.onnx` failed on data,
not on the training recipe: each overfitted the fonts or scans it saw. So the data is laid out here before any
training starts, with the sources that must stay out of it.

Sizes and licences below were read from each source on the survey date. Anything not checked is marked **unverified**.

---

## 1. Rules

1. **Released weights are trained on commercial-open data only** (Apache-2.0, MIT, CC-BY, CC0, public domain).
2. **Private customer text is evaluation-only.** No weights trained on it are published (License Matrix §4).
3. **A benchmark is never trained on, and neither are its source documents.** OpenThaiOCR-Bench-v1 was sampled from
   public collections that are otherwise good training data (§5). Training on those collections without removing the
   benchmark's documents would inflate every later score.
4. **Hold out by document, not by page.** A book or a PDF is either training data or evaluation data. The failed
   fine-tunes looked fine on held-out pages of books they had seen.
5. **ShareAlike sources need a decision before use** (§4). CC-BY-SA text used as training labels may bind what is
   released; that is a call for the maintainers, not for a training script.

---

## 2. Real page images with labels (train-eligible)

| Source | Licence | Volume | Labels | Status |
|---|---|---|---|---|
| [`narawit16/thai-govern-test-ocr`](https://huggingface.co/datasets/narawit16/thai-govern-test-ocr), train splits `dla_bulk`, `lawgoth`, `intern_soda_krut`, `rajakitcha` | ODC-BY, CC-BY-4.0 | 1.6K + 2.0K + 446 + 87 ≈ 4.1K pages (4.1 GB) | Page text; the `default` configuration's schema has `ground_truth_text`, `gt_status` and `has_embedded_text`, and the train configurations have their own column sets (**unverified** per column) | **In use.** Phase 5A mined 11,397 line crops from these splits, keeping a crop only when three independent recognizers agreed. Its `default`, `google_docs` and `saraban_6types` splits are test splits: evaluation only. |
| [`open-law-data-thailand/soc-ratchakitcha`](https://huggingface.co/datasets/open-law-data-thailand/soc-ratchakitcha) (Royal Gazette) | CC-BY-4.0; official gazette | PDFs under `pdf/YYYY/YYYY-MM/`, indexed by 461.7K metadata rows | PDF text layer (born-digital issues) | **Not used yet.** The largest clean source of modern government print. 35 of its PDFs are in the benchmark and must be excluded (§5). Sample across years; do not take it whole. |
| Thai Parliament budget documents | Official documents | **Unverified.** No ready dataset found; the benchmark's 54 pages come from "iApp collection of the published budget PDFs" (`year_61/00001077.pdf`, `spec_year_68/00001937.PDF`, …) | PDF text layer | **Not collected.** Worth it for dense numeric tables. If collected, exclude the benchmark's 28 files (§5). |

The benchmark's own licence notes cite the Thai Copyright Act B.E. 2537, s.7 (no copyright in official documents) for
the gazette and the budget documents. That is the benchmark authors' reading, recorded here, not legal advice.

---

## 3. Synthetic data and text to render

### 3.1 Synthetic page and line sets

| Source | Licence | Volume | Notes |
|---|---|---|---|
| In-house generator (`train/synth_financial.py`, synth v4) | Apache-2.0 code, OFL fonts, CC0 text | Unlimited | **Primary source for digits, `.` and `,`** with exact ground truth. Already models tight crops, neighbour-line bleed, table rulings, 1-bit scans. |
| [`DuckerMaster/Thai-Synth-Receipts`](https://huggingface.co/datasets/DuckerMaster/Thai-Synth-Receipts) | MIT | 14,976 images (receipts, tax invoices, thermal slips, quotations) in three degradation variants | Train-eligible. |
| [`mekpro/ocr_th`](https://huggingface.co/datasets/mekpro/ocr_th) | Apache-2.0 | 4,000 pages: 1,000 text, 1,000 tables, 2,000 official documents (339 MB) | Train-eligible. Built for VLM fine-tuning; quality not reviewed. |

### 3.2 Text corpora for rendering lines (all CC0 or CC-BY)

| Source | Licence | Volume | Use |
|---|---|---|---|
| [`pythainlp/thailaw`](https://huggingface.co/datasets/pythainlp/thailaw) | CC0-1.0 | 42.8K acts (190.6 MB) | In use (30,000 lines in synth v4). |
| [`pythainlp/thailaw-v1.0`](https://huggingface.co/datasets/pythainlp/thailaw-v1.0) | CC0-1.0 | 52.6K acts (212.1 MB) | Newer, larger edition of the same. |
| [`pythainlp/thaigov-v2-corpus-22032023`](https://huggingface.co/datasets/pythainlp/thaigov-v2-corpus-22032023) | CC0-1.0 | 30.4K government news items (85.3 MB) | Modern administrative prose. |
| [`pythainlp/thai-oldbooks`](https://huggingface.co/datasets/pythainlp/thai-oldbooks) | CC0-1.0 | 75 out-of-copyright books from the Vajirayana library (34.7 MB) | **Old spelling and vocabulary** for synthetic old-book lines and for the character language model. Text only, no scans. |
| [`open-law-data-thailand/ocs-krisdika`](https://huggingface.co/datasets/open-law-data-thailand/ocs-krisdika) | CC-BY-4.0 | JSONL by month; size **unverified** | Council of State law texts. |

### 3.3 Fonts

- **Cleared** (License Matrix): Sarabun, Noto Sans Thai, IBM Plex Sans Thai, Prompt, Kanit, Tlwg, plus Trirong,
  Thasadith and Srisakdi added in Phase 5A. All OFL, Apache-2.0 or GPL with the font exception.
- **What real Thai PDFs use** (8,000 sampled pages, arXiv 2609.03595, character-weighted): Cordia New 18.6%,
  Angsana New 15.3%, TH Sarabun PSK 14.7%, TH Sarabun New 14.2%, Browallia New 6.9%, TH Sarabun IT๙ 4.7%; the top
  ten cover 80.9%. Three of the top five are Microsoft fonts and cannot be redistributed, so the generator has to
  approximate that mix with look-alike free families.
  The licence terms of the TH Sarabun national fonts are **unverified** here.
- In that study (fine-tuning VLMs, not CTC recognizers), dropping font diversity raised median CER by 0.56–2.15
  points on printed pages and by 6.7–13.4 on handwriting sets. Sample the font per line from a distribution.

---

## 4. Sources that need a decision first

| Source | Licence | Volume | Why it matters | What blocks it |
|---|---|---|---|---|
| **Thai Wikisource** proofread pages (`th.wikisource.org`, namespaces Page 250 / Index 252) | Text CC-BY-SA-4.0; scans on Wikimedia Commons, per-file licence **unverified** | **20,987** proofread pages (level 3) and **2,172** validated pages (level 4); the first 30 indexes listed carry print years from B.E. 2436 to 2550, most of them before 2520 | The only open source of **old printed Thai books with human-checked transcriptions**. Old books are the benchmark set where PruksaOCR trails most (CER 0.2151 against about 0.144 for the best system). | ShareAlike on the labels. **Decided: evaluation only** (below). The benchmark's `old_books` set is 61 of these validated pages from 32 books. |
| [`botnick/Netra-Thai-Accounting-Synth`](https://huggingface.co/datasets/botnick/Netra-Thai-Accounting-Synth) | CC-BY-SA-4.0 | 40.2K synthetic accounting pages in 8 configurations (about 10 GB), exact Markdown and KIE labels | Large, exact, in-domain for receipts and invoices. | ShareAlike. The matrix already says: prefer it for evaluation. |
| `fwgpiyawudk/Thai_Insurance_Docs_OCR`, `fwgpiyawudk/Thai_Name-Addr_OCR`, `fwgpiyawudk/thai_handwriting_trio` | Gated, no licence stated | Unknown | Previously fetched for local experiments. | No licence. Do not train on them. (`Thai_e-Government_Procurement_OCR` no longer exists.) |
| `Inoriqq/deepseek-ocr2-thai-data-clean`, `finema-lab/thai-ocr-corrected-test-progress`, `thanaphatt1/thai-formal-document-tst`, `notewee/thai-road-ocr` | No licence stated | Small | Turned up in search. | No licence. |

Not useful for this purpose: `pepder/thai-ocr-text-images` (CC-BY-4.0, 13 rows) and `iapp/thai_handwriting_dataset`
(Apache-2.0, handwriting rather than print).

---

### Decision on Thai Wikisource (2026-12-11)

> **Update, 2026-12-25.** This decision holds for the weights published so far. Phase 7 has since trained on proofread
> Wikisource text: 49,772 lines ([report, section 4](phase7-accuracy-report.md)). Those weights are not published, and
> whether they can be released under Apache-2.0 is open. The development set below is still unseen by them: none of the
> 49,772 lines stands on its 300 pages (5 short passages of another training set do).

**Evaluation only.** Its proofread pages are not used as training labels. The transcription text is CC-BY-SA-4.0,
BY-SA is not compatible with Apache-2.0 (only the Free Art License 1.3 and GPLv3 are listed as compatible), and
whether trained weights count as an adaptation of their training text is unsettled. Keeping it out of training
leaves every released weight file under Apache-2.0 / MIT with nothing to argue about.

What that means in practice:

- Wikisource pages from books **outside** the benchmark become a development set for old print, scored per book
  (`eval/wikisource_oldbooks.py`). The benchmark's 61 pages stay the final test.
- Old-print training data is synthetic: lines rendered from `pythainlp/thai-oldbooks` (CC0) in period-looking type,
  with the scan degradations the generator already has.
- If the development set shows synthetic data is not enough, the fallback is a separate old-print weight file
  released under CC-BY-SA, never mixed into the default weights. That is a later decision.

Open point a lawyer could settle: Thai Wikisource only accepts works already in the public domain, so the book text
itself carries no copyright. Whether a faithful transcription adds any is what the ShareAlike question turns on.

---

## 5. Evaluation-only, and the benchmark's sources

**Never train on:** `iapp/OpenThaiOCR-Bench-v1`, `typhoon-ai/ThaiOCRBench`, `openthaigpt/thai-ocr-evaluation`,
`Buni111i/thai-ocr-test`, MDPBench, SEA-DocBench, the test splits of `narawit16/thai-govern-test-ocr`, private
customer text, and the weights or output of any model whose licence forbids derivatives (OCRia) or is AGPL.

Where OpenThaiOCR-Bench-v1's 415 pages come from, read from its `source_dataset` / `source_ref` columns and stored
in [`eval/openthaibench_v1_sources.json`](../eval/openthaibench_v1_sources.json):

| Benchmark set | Pages | Sampled from | Exclude from training |
|---|---:|---|---|
| `royal_gazette` | 47 | `open-law-data-thailand/soc-ratchakitcha` | 35 gazette PDFs |
| `budget` | 54 | Thai Parliament budget PDFs | 28 budget files |
| `old_books` | 61 | Thai Wikisource validated pages | 32 books (whole Index, not just the page) |
| `thaiocrbench` | 195 | `typhoon-ai/ThaiOCRBench` test split | the whole dataset |
| `ocr104` | 58 | `openthaigpt/thai-ocr-evaluation` test split | the whole dataset |

Any miner or sampler that touches the gazette, budget documents or Wikisource has to load that file and skip what it
lists. `narawit16`'s `rajakitcha` train split (87 pages) is gazette material from another route and should be checked
against the same list before it is used again.

---

## 6. What is missing

- **Old-book scans with labels that carry no ShareAlike condition.** Wikisource is the only source found. Without it,
  old print can only be approached with synthetic lines rendered from `pythainlp/thai-oldbooks` in period-looking
  type. The synthetic-data study above (on VLMs) found that this closes most of the median gap but leaves a tail of
  severe errors that only real pages removed.
- **Old spelling in the language model.** The bundled character model is built from today's word list and from
  legislation text, so it has never seen the spelling old print uses. On the old-books development set it lowers CER
  (0.1154 → 0.1067) and at the same time rewrites what the page says: `เปน` is printed 551 times on 96 pages, the
  recognizer alone writes it as printed 457 times, and with the model on 224 times, with `เป็น` in 285 places.
  `eval/wikisource_oldbooks.py score` prints this count. `pythainlp/thai-oldbooks` (CC0, section 3.2) is the text to
  add to the model so that both spellings have support.
- **`ฃ` in the recognizer's training lines.** Printed 38 times on 8 pages of the same set and read 3 times, with or
  without the model. Synthetic old-print lines have to contain it.
- **Dense numeric tables from real scans.** Budget PDFs would supply them; nobody has collected the set.
- **Hard lines.** Consensus mining keeps a line only when three small recognizers agree, so it keeps the easy ones.
  A fourth, stronger reader (an Apache-2.0 VLM such as Typhoon OCR, allowed as a teacher by the matrix) is the way to
  admit lines the small models disagree on.
- **Negative examples for the detector**: photographs, halftones and barcodes pasted into blank areas, so that text
  inside product photos stops being detected as document text.

---

## 7. Fetching

```python
from datasets import load_dataset   # one configuration at a time; these are large

lawgoth = load_dataset("narawit16/thai-govern-test-ocr", "lawgoth", split="train")      # 2.0K pages, 1.6 GB
oldbooks = load_dataset("pythainlp/thai-oldbooks", split="train")                       # 75 books, text only
```

Thai Wikisource, one proofread page (namespace 250) at a time:

```text
https://th.wikisource.org/w/api.php?action=query&list=categorymembers&cmtitle=หมวดหมู่:ตรวจสอบแล้ว&cmlimit=500&format=json
https://th.wikisource.org/w/api.php?action=parse&page=<Page title>&prop=wikitext&format=json
```

`.cache/` is git-ignored. Nothing fetched for training is committed.
