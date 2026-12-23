# Phase 6 Report: Thai Accuracy (Page Rules, a Second Recognizer Trained on Real Lines, Real Photos)

Date: 2026-12-22; real photos added, and flattening of photos turned on by default, 2026-12-23. All error rates are character error rates (CER, lower is better), computed per page with the benchmark's own `ocrbench_score.py` and averaged. Ranges in brackets are 95% paired bootstrap intervals over pages.

## 1. Result

| Test set | Pages | Before | Page rules | + second recognizer | Total gain |
|---|---:|---:|---:|---:|---:|
| OpenThaiOCR-Bench-v1 | 415 | 11.67 | 10.63 | **10.48** | 1.19 [0.88, 1.52] |
| Old books outside the benchmark | 180 | 10.76 | 9.41 | **8.92** | 1.84 [1.43, 2.29] |
| Verified government pages | 258 | 9.63 | 9.54 | **9.46** | 0.17 [0.10, 0.25] |

**Real phone photos** (120 photos of 40 Thai pages from MDPBench): block error 11.18 → **6.05** by default, 5.81 with the second recognizer as well. Section 3 has the details.

- Benchmark accuracy goes from 88.33% to **89.52%** (page rules alone: 89.37%): **7th of 37** on the published board and first among the models that can run locally.
- 60 of the 180 old-book pages were looked at while the rules were written. On the 120 that were not: 9.98 → 8.56 → **8.13**.
- **On by default:** the page rules, turning a photo by the direction of its text lines, and flattening it. **Off by default:** the second recognizer (`--second-rec`).
- "Before" is the code on `main` at `fd5ec13`, not the 87.45% still quoted in the README and `BENCHMARKS.md`, which is older.

### Against the other models

| Model | CER | Difference to ours |
|---|---:|---|
| GPT-6.2 Sol | 9.37 | better by 1.11 [0.53, 1.72] |
| Gemini 4 Argon | 9.43 | better by 1.04 [0.44, 1.66] |
| Gemini 3.8 Flash | 9.43 | better by 1.05 [0.53, 1.59] |
| GPT-6.2 Astra | 9.44 | better by 1.04 [0.45, 1.66] |
| GPT-6.1 Terra | 9.86 | tie: 0.62 [-0.09, 1.30] in its favour |
| Muse Spark 1.3 | 10.31 | tie: 0.17 [-0.54, 0.85] in its favour |
| **PruksaOCR, rules + second recognizer** | **10.48** | |
| OpenThai2.2-OCR-Markdown | 11.40 | worse by 0.93 [0.07, 1.92] |
| Gemma 4 31B | 11.61 | worse by 1.14 [0.45, 1.89] |
| Gemini 3.1 Pro (preview) | 12.01 | worse by 1.54 [0.27, 2.87] |
| Typhoon OCR V2 2B | 12.90 | worse by 2.42 [1.39, 3.62] |

The lead over OpenThai2.2-Markdown is only just significant, and some rule thresholds were chosen after looking at benchmark pages. "Most accurate in Thailand" is not shown by this.

### Numbers

Share of the number tokens in the reference that were found, before and after:

| Set | Before | After |
|---|---:|---:|
| Benchmark | 90.74% | 91.39% |
| Old books (120 fresh pages) | 75.48% | 79.57% |
| Government pages | 90.37% | 91.23% |
| Real photos | 76.9% | 86.0% |

## 2. What changed

### Page rules (`det.py`, `table.py`, `frames.py`, `pipeline.py`), on by default
- A detector box that holds only the tone marks and upper vowels of a line is merged into that line.
- Table rows are cut at the lines drawn across the table, and a printed row the model missed is added.
- Drawn boxes are read one at a time (`--no-frame-order`); columns standing on the same rows stay row by row.
- An amount boxed on its own returns to the row of its item (`--no-row-amounts`).
- On pages in Thai numerals, stray marks above or below a line are dropped, and `66`/`99` read from raised quotation marks become quotation marks. Every such change is in the audit trail as `stray_mark`.

### Second recognizer (`--second-rec MODEL.onnx`), optional
PP-OCRv6 *small* (13.3 MB) with the same 2,455 Thai clusters as the first one. It re-reads lines the first recognizer is less than 98% sure of and every line with a digit (59% of benchmark lines), and one reading is kept whole:
- the second reading must be at least 80% sure (below that, on handwriting, both are guessing);
- if the digits differ, the surer reading wins; the language model has no say in digits;
- otherwise recognizer score + 0.1 × language-model score decides. This stopped `จำกัด` being replaced by `จากัด`.

Lines read exactly right, on held-out labelled lines:

| Lines | First alone | Surer line wins | With the language model |
|---|---:|---:|---:|
| Scanned colour book (1,011) | 90.50% | 91.69% | **94.26%** |
| Photographed text (1,011) | 78.04% | 87.73% | **88.03%** |
| Government documents (1,841) | 92.56% | 94.62% | **94.89%** |

These rows read every line twice, without the 98% gate. The weight 0.1 was picked on these same lines, so the independent check is on 120 fresh old-book pages: 8.27 → 8.16, gain 0.11 [0.07, 0.16].

### Flattening of photos, on by default (`--no-dewarp`)
The page is flattened only if it had to be levelled or its text lines lean differently in different places, as on a photo. On flat pages it changes next to nothing: 6 of 415 benchmark pages (0.01 in total), none of the 258 government pages and none of the 180 old-book pages.

- **Weights:** about 290 MB, fetched the first time a photo is met. Where they cannot be had, the page is read as it lies and a warning says so; they are asked for again after ten minutes.
- **Memory:** the peak for a 16-megapixel photo goes from 2.2 GB to 4.2 GB. It was 6.0 GB before the two nets were told to hand their working memory back; the output is the same.
- **Something beside the sheet:** only one sheet comes out flat, and at first a slip lying beside an invoice was cut off without a word. A photo is now left as it is when
  - text that would be lost lies on another sheet, is a sure line of Thai, or reads surely in at least a third of its boxes (a receipt in English);
  - a line would be cut at the edge (`30/04/2569` had become `30/04/256`);
  - a QR code that could be read before cannot be read afterwards;
  - the text covers less than a fifth of the "sheet", because the net took the desk or the floor for a page that lies far away.

  None of the 120 real photos is held back by these rules: what 16 of them lose is print on packages and other things around the page. In 146 scenes put together by computer no slip, card or ticket is lost any more. In the 63 of them that are still flattened, 755 printed numbers are read right, against 763 without flattening; the difference is single points, commas and spaces.
- **When flattening fails** while running, for want of memory for example, the page is read as it lies, with a warning.
- **With `--no-rotate`:** a sheet that lies slanted is not flattened, because it would come out bent. Block error on the 120 photos: 16.19 without flattening, 13.95 with it.

### Time per page
Apple Silicon CPU with other programs running.

| | `--no-dewarp` | Default | and `--second-rec` |
|---|---:|---:|---:|
| 16 benchmark pages | 1.58 s | 1.60 s | 1.79 s (without dewarping) |
| 12 real photos | 1.45 s | 2.66 s | 3.04 s |

On 2 threads one 16-megapixel photo takes 7.5 s instead of 3.2 s.

## 3. Real photos

[MDPBench](https://huggingface.co/datasets/Delores-Lin/MDPBench) has 40 Thai pages, each as a digital image and as three phone photos: creased, bent, slanted, lying on their side, upside down, in the dark, with flash. It was used for testing only, never for training. It holds books, reports, magazines, newspapers, exams and slides, but **no receipts, slips or ID cards**.

The pages were split in half by document before any result was seen. The code was written against one half; the other was scored once, after the code was frozen.

**Block error** (main measure) compares each labelled block with its best match in the output, so reading order does not count. Many references leave out text inside figures or list blocks in an unusual order, which page CER punishes. This measure was chosen after seeing the open half and before opening the sealed one.

| 60 sealed photos, 20 documents | Block error | Page CER | Strict error | Numbers found |
|---|---:|---:|---:|---:|
| Code on `main` | 9.65 | 30.22 | 26.89 | 83.1% |
| Before turning, not flattened | 9.58 | 29.86 | 26.76 | 82.9% |
| Before turning, flattened | 8.40 | 28.27 | 25.01 | 88.9% |
| Now, `--no-dewarp` | 9.67 | 28.45 | 26.44 | 84.5% |
| **Now, default** | **5.45** | **24.16** | **20.67** | **90.9%** |
| Now, default and second recognizer | 5.23 | 23.88 | 20.30 | 92.1% |

- **Turning and flattening together** lower block error, against the code on `main`, by 4.20 [2.55, 6.14] on the sealed half (41 photos better, 9 worse) and by 6.07 [3.41, 8.97] on the open half.
- **Against flattening before turning**, as first built: 2.95 [0.50, 6.13].
- **Turning alone (`--no-dewarp`)** gained 2.36 on the open half and nothing on the sealed half (-0.02 [-1.10, 0.91]). Over all 120 photos: 1.17 [0.22, 2.32]. Most of the benefit comes from flattening.
- **The second recognizer** adds 0.24 [0.06, 0.44] over all 120 photos.
- **The 40 digital pages do not change** with turning or dewarping: 3.18.
- *Strict error* lets each stretch of output serve one block and counts leftover text as an error. The order of the versions stays the same.

Intervals are bootstrapped by document. Some pages of the two halves may come from the same publication.

### What was wrong

- **Sideways and slanted sheets.** The page classifier also sees the desk, and called several sideways sheets upright. The page is now turned by the direction of its text lines, by the exact angle, and a few lines are read to find which way is up.
- **Flattening before turning** bent sheets that lay sideways or upside down (one page went from 1% to 75% error). Turning now comes first, and the picture is cut to the sheet before it is flattened.
- **A slowdown from this same work.** The tone-mark rule blurred the full picture and took up to minutes on 16-megapixel photos. One such page went from 24.3 s to 1.4 s with the same result.

### Slanted slips and invoices

The three sample pages of the demo app (invoice, bank slip, two-column page), turned to nine angles from 8 to 300 degrees. These are clean digital pages on a plain background, not photos. Share of the upright page's numbers found again:

| | Worst angle | Mean over angles |
|---|---:|---:|
| Invoice, code on `main` | 41% | 80% |
| Invoice, now | 100% | 100% |
| Bank slip, code on `main` | 88% | 96% |
| Bank slip, now | 100% | 100% |

### Independent review

Three reviewers looked for ways to break the change, and three others checked their findings. All were confirmed, and these are fixed:

- tables with headings set on end, charts with vertical labels, and two receipts in one photo were turned by mistake: of the 30 pages made to show this, 28 are now left exactly as before, one slanted slip is levelled with its numbers and QR code intact, and one page of Japanese vertical text is still turned (this recognizer cannot read Japanese);
- the QR code of a slanted slip was cut off, which silenced the check of its amount;
- the demo app drew its boxes in the wrong place on a levelled photo;
- levelling made white paper look like glare, and made hybrid mode skip its comparison of numbers with the VLM.

Not fixed: on a slanted photo that was read well before, levelling can merge two lines into one. Keeping the first boxes instead was better on some photos and worse on others.

One older weakness remains: a pure white sheet that fills less than 35% of a photo is reported as glare on nearly every line in `--audit`.

### Simulated photos

120 pages, none used for tuning: 10.10 without turning or flattening, 9.57 with turning alone, 8.99 by default, 8.93 with the second recognizer as well (gain 1.17 [0.12, 2.26]). The version before turning scored 8.61 there. Nearly all of the difference is one page, where the layout model now sees two columns of a list as separate blocks (0.9 → 39.8).

## 4. Training data

| Source | Lines | Licence | Labels |
|---|---:|---|---|
| Scans of 225 old Thai books, Wikimedia Commons | 12,734 | public domain | our own readings: sure ones as read, unsure ones only when both recognizers agree; Wikisource text not used |
| `narawit16/thai-govern-test-ocr` | 37,215 | ODC-BY + CC-BY-4.0, uneven | 7,174 from verified text, 30,041 by agreement |
| TEMS photographed text (Mendeley `ntdmgksh9w`) | 3,864 | CC BY 4.0 | as published |
| Earlier consensus lines | 6,072 | as in Phase 5A | agreement of independent readers |
| Synthetic lines | rendered on the fly | CC0 text (PyThaiNLP `thailaw`, `thai-tnhc2-books`, `prd_news_30112023`), OFL fonts | exact |

Training ran on this Mac: 1.2 million line views, then 600,000 more at a lower rate with 45% real lines.

- **Kept out:** the benchmark, other Thai OCR test sets, the 21 books and the gazette issues the benchmark uses, and private customer text (used only for local evaluation, in aggregate).
- **Leaks found and removed:** the same document under several ids, and 15 to 97 short texts per set shared with a test set. Separation is now by content, and old books also by title: no training book is in the benchmark or in the old-book test.
- **Before commercial release of the weights:** the `intern_soda_krut` and `google_docs` parts of the government set have no clear licence and the first holds personal names. Retrain without them, or clear them first.

## 5. What did not help

| Tried | Outcome |
|---|---|
| Second recognizer trained without real old-book lines (150k) | benchmark 89.4% → 89.2%; old books worse. Real lines turned it around |
| New recognizer alone instead of the pair | 89.2%, against 89.5% for the pair |
| Reading every line twice | 10.53 against 10.54: no gain for more time |
| 3 px side padding on line crops | old books worse by 0.10 [0.01, 0.19] |
| `--mobile-preprocess` on simulated photos | 7.68 → 8.09 |
| Blending old and new weights | no clear win at any ratio |
| Choosing whole pages between engines | better CER, but 183 correct numbers lost |
| Finer text detection on real photos (1,920 or 2,560 px instead of 1,280) | block error 6.67 → 6.59 and 6.74: no gain |

## 6. Papers and models this draws on

- [PP-OCRv6](https://arxiv.org/html/2606.13108): the recognizer family and its *small* size.
- [OpenThai2.2-OCR-Text](https://huggingface.co/iapp/OpenThai2.2-OCR-Text-20261127) and [-Markdown](https://huggingface.co/iapp/OpenThai2.2-OCR-Markdown-20261127): gated second reader, tone-mark repair, flattening of photos.
- [Korean PP-OCRv6 small](https://huggingface.co/Beeam9/korean-ppocrv6-small-rec): fine-tuning this size for another script.
- [Anti-forgetting for CTC models](https://arxiv.org/pdf/2210.15282): replay of old data matters more than the anchor loss.
- [KL-anchored repair of one confusion](https://huggingface.co/dojojin/hippocraft-thai-ocr-rec): not tried here; useful for a single named error.
- [MDPBench](https://huggingface.co/datasets/Delores-Lin/MDPBench): 120 real photographs of Thai pages, used for testing only.

## 7. Limits

- **No real photos of receipts, slips or ID cards were tested.** The real photos are of books, reports and newspapers.
- The rules that leave a photo unflattened were set on the same 120 photos and on scenes put together by computer. No real photo of two sheets was tested.
- Newspaper photos stay poor: up to half of the text is wrong on the worst ones, where the print is too small in the picture.
- The simulated photos come from government pages, and the second recognizer was trained on some of the same documents.
- On the 73 government pages from unseen documents the gain is 0.12 [0.03, 0.25].
- The benchmark has errors of its own: 31 of 415 references look suspect, and 4 budget pages are garbled. The official score is reported unchanged.
- Remaining losses are mostly reading order (budget tables, charts, multi-column pages), not misread characters.

## 8. Next steps, by expected value

1. Measure on 50 to 100 real photos of receipts, slips and ID cards with typed-in amounts.
2. Add 40,000 to 60,000 real lines with exact labels: proofread Wikisource pages (CC BY-SA) and Royal Gazette text layers (CC-BY-4.0, not 2026).
3. Let check digits and column sums choose between two readings of an ID number or total.
4. Reading order for charts and multi-column pages.

## 9. Reproduce

Weights, scripts and the list of old-book pages are in `runs/second_rec/` (git-ignored, on this machine only; scripts hold absolute paths). The model used is `s3_600k.onnx`, SHA-256 `71952592273452b22a4ca1a7da6b67793445c985136a770c726ad2fc93403a12`.

The photos, their labels and the scoring scripts are in `runs/mdpbench/` (also git-ignored; `SOURCE.txt` names the dataset revision, Apache-2.0).
