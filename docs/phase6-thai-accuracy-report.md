# Phase 6 Report: Thai Accuracy (Page Rules, a Second Recognizer Trained on Real Lines, Real Photos)

Date: 2026-12-22; real photos and receipts added, and flattening of photos turned on by default, 2026-12-23; tax letters after prices, 2026-12-24. All error rates are character error rates (CER, lower is better), computed per page with the benchmark's own `ocrbench_score.py` and averaged. Ranges in brackets are 95% paired bootstrap intervals over pages.

## 1. Result

| Test set | Pages | Before | Page rules | + second recognizer | Total gain |
|---|---:|---:|---:|---:|---:|
| OpenThaiOCR-Bench-v1 | 415 | 11.67 | 10.63 | **10.44** | 1.23 [0.93, 1.55] |
| Old books outside the benchmark | 180 | 10.76 | 9.41 | **8.93** | 1.83 [1.42, 2.29] |
| Verified government pages | 258 | 9.63 | 9.56 | **9.48** | 0.15 [0.09, 0.23] |

**Real phone photos** (120 photos of 40 Thai pages from MDPBench): block error 11.18 → **6.03** by default, 5.82 with the second recognizer as well. Section 3 has the details.

**Real receipts** (51 held back): amounts exactly as printed go from 68.6% to **91.9%** by default, and to **93.5%** with the second recognizer. Nearly all of the gain comes from reading the tax letter after a price as a letter (section 3).

- Benchmark accuracy goes from 88.33% to **89.56%** (page rules alone: 89.37%): **7th of 37** on the published board and first among the models that can run locally.
- 60 of the 180 old-book pages were looked at while the rules were written. On the 120 that were not: 9.98 → 8.56 → **8.14**.
- **On by default:** the page rules, turning a photo by the direction of its text lines, and flattening it. **Off by default:** the second recognizer (`--second-rec`).
- "Before" is the code on `main` at `fd5ec13`, not the 87.45% still quoted in the README and `BENCHMARKS.md`, which is older.

### Against the other models

| Model | CER | Difference to ours |
|---|---:|---|
| GPT-6.2 Sol | 9.37 | better by 1.07 [0.49, 1.68] |
| Gemini 4 Argon | 9.43 | better by 1.01 [0.41, 1.63] |
| Gemini 3.8 Flash | 9.43 | better by 1.01 [0.51, 1.56] |
| GPT-6.2 Astra | 9.44 | better by 1.00 [0.40, 1.63] |
| GPT-6.1 Terra | 9.86 | tie: 0.58 [-0.09, 1.28] in its favour |
| Muse Spark 1.3 | 10.31 | tie: 0.13 [-0.60, 0.81] in its favour |
| **PruksaOCR, rules + second recognizer** | **10.44** | |
| OpenThai2.2-OCR-Markdown | 11.40 | worse by 0.96 [0.14, 1.98] |
| Gemma 4 31B | 11.61 | worse by 1.17 [0.49, 1.90] |
| Gemini 3.1 Pro (preview) | 12.01 | worse by 1.57 [0.33, 2.90] |
| Typhoon OCR V2 2B | 12.90 | worse by 2.46 [1.45, 3.69] |

The lead over OpenThai2.2-Markdown is only just significant, and some rule thresholds were chosen after looking at benchmark pages. "Most accurate in Thailand" is not shown by this.

### Numbers

Share of the number tokens in the reference that were found, before and after:

| Set | Before | After |
|---|---:|---:|
| Benchmark | 90.74% | 91.53% |
| Old books (120 fresh pages) | 75.48% | 79.57% |
| Government pages | 90.37% | 91.44% |
| Real photos | 76.9% | 86.0% |

## 2. What changed

### Page rules (`det.py`, `table.py`, `frames.py`, `pipeline.py`), on by default
- A detector box that holds only the tone marks and upper vowels of a line is merged into that line. A box that reads as a word, as two characters with a letter in them (`A4`), or as a number of three digits or more, and one that is far too low for marks of that line, stays a line of its own.
- Table rows are cut at the lines drawn across the table, and a printed row the model missed is added.
- Drawn boxes are read one at a time (`--no-frame-order`); columns standing on the same rows stay row by row.
- An amount boxed on its own returns to the row of its item (`--no-row-amounts`).
- On pages in Thai numerals, stray marks above or below a line are dropped, and `66`/`99` read from raised quotation marks become quotation marks. Every such change is in the audit trail as `stray_mark`.

### Second recognizer (`--second-rec MODEL.onnx`), optional
PP-OCRv6 *small* (13.3 MB) with the same 2,455 Thai clusters as the first one. It re-reads lines the first recognizer is less than 98% sure of and every line with a digit (59% of benchmark lines), and one reading is kept whole:
- the second reading must be at least 80% sure (below that, on handwriting, both are guessing);
- if the numbers differ, their points, commas and signs included, the surer reading wins, the language model has no say, and the line is marked for review whichever wins;
- otherwise recognizer score + 0.1 × language-model score decides. This stopped `จำกัด` being replaced by `จากัด`.

Lines read exactly right, on held-out labelled lines:

| Lines | First alone | Surer line wins | With the language model |
|---|---:|---:|---:|
| Scanned colour book (1,011) | 90.50% | 91.69% | **94.26%** |
| Photographed text (1,011) | 78.04% | 87.73% | **88.03%** |
| Government documents (1,841) | 92.56% | 94.62% | **94.89%** |

These rows read every line twice, without the 98% gate. The weight 0.1 was picked on these same lines, so the independent check is on 120 fresh old-book pages: 8.27 → 8.16, gain 0.11 [0.07, 0.16].

### Flattening of photos, on by default (`--no-dewarp`)
A page is flattened only if its text lines lean by more than 1.5 degrees or by different amounts in different places, as on a photo, and the sheet does not fill the picture. A scan fed in askew by more than that loads the weights but stays as it is. On flat pages it changes next to nothing: 6 of 415 benchmark pages (0.01 in total), none of the 258 government pages and none of the 180 old-book pages.

- **Weights:** about 290 MB, fetched the first time a photo is met. Where they cannot be had, the page is read as it lies and a warning says so; they are asked for again after ten minutes.
- **Memory:** the peak for a 16-megapixel photo goes from 2.2 GB to 4.2 GB. It was 6.0 GB before the two nets were told to hand their working memory back; the output is the same.
- **Something beside the sheet:** only one sheet comes out flat, and at first a slip lying beside an invoice was cut off without a word. A photo is now left as it is when
  - text that would be lost lies on another sheet, is a sure line of Thai, or reads surely in at least a third of its boxes (a receipt in English);
  - a line would be cut at the edge (`30/04/2569` had become `30/04/256`);
  - with `--audit`, which checks QR codes, a code that could be read before cannot be read afterwards;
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

[MDPBench](https://huggingface.co/datasets/Delores-Lin/MDPBench) has 40 Thai pages, each as a digital image and as three phone photos: creased, bent, slanted, lying on their side, upside down, in the dark, with flash. It was used for testing only, never for training. It holds books, reports, magazines, newspapers, exams and slides, but no receipts (tested separately, below), slips or ID cards.

The pages were split in half by document before any result was seen. The code was written against one half; the other was scored once, after the code was frozen.

**Block error** (main measure) compares each labelled block with its best match in the output, so reading order does not count. Many references leave out text inside figures or list blocks in an unusual order, which page CER punishes. This measure was chosen after seeing the open half and before opening the sealed one.

| 60 sealed photos, 20 documents | Block error | Page CER | Strict error | Numbers found |
|---|---:|---:|---:|---:|
| Code on `main` | 9.65 | 30.22 | 26.89 | 83.1% |
| Before turning, not flattened | 9.58 | 29.86 | 26.76 | 82.9% |
| Before turning, flattened | 8.40 | 28.27 | 25.01 | 88.9% |
| Now, `--no-dewarp` | 9.67 | 28.45 | 26.44 | 84.5% |
| **Now, default** | **5.45** | **24.16** | **20.67** | **90.9%** |
| Now, default and second recognizer | 5.27 | 23.93 | 20.28 | 92.1% |

- **Turning and flattening together** lower block error, against the code on `main`, by 4.20 [2.55, 6.14] on the sealed half (41 photos better, 9 worse) and by 6.07 [3.41, 8.97] on the open half.
- **Against flattening before turning**, as first built: 2.95 [0.50, 6.13].
- **Turning alone (`--no-dewarp`)** gained 2.36 on the open half and nothing on the sealed half (-0.02 [-1.10, 0.91]). Over all 120 photos: 1.17 [0.22, 2.32]. Most of the benefit comes from flattening.
- **The second recognizer** adds 0.22 [0.05, 0.42] over all 120 photos.
- **The 40 digital pages do not change** with turning or dewarping: 3.12.
- **After the review** (below) all figures of the finished code were taken again: the default is unchanged on the sealed half and 0.02 better over all 120 photos. The last row of the table is the finished code.
- *Strict error* lets each stretch of output serve one block and counts leftover text as an error. The order of the versions stays the same.

Intervals are bootstrapped by document. Some pages of the two halves may come from the same publication.

### Receipts

109 pictures of real receipts, from one supermarket and one convenience-store chain, with typed labels ([receipt_th_combined_3](https://huggingface.co/datasets/suthawadee/receipt_th_combined_3), no licence stated: used for local testing only, never for training, and not in this repository). Errors were looked at on 58 of them. The other 51 (754 amounts, 533 items) were scored at the end of the first round, and again after each version of the tax-letter rule, whose limits were set on the 58 only; 7 more were left out because the same receipt is among the 58:

| 51 held-back receipts | Amounts right | Amounts exactly as printed | Item and amount on one row | Item-name CER | Tax, phone and receipt numbers |
|---|---:|---:|---:|---:|---:|
| Code before this work | 93.5% | 68.6% | 84.8% | 5.68 | 95.3% |
| Default, without the tax-letter rule | 93.6% | 68.3% | 87.6% | 5.20 | 96.1% |
| Default, now | 93.8% | **91.9%** | 87.6% | 5.20 | 96.1% |
| Second recognizer, without the tax-letter rule | 94.3% | 74.4% | 88.7% | 5.46 | 98.4% |
| Second recognizer, now | 95.0% | **93.5%** | 89.3% | 5.46 | 98.4% |

- **The tax-letter rule** adds 23.6 [16.6, 30.5] to the amounts read exactly as printed: 29 receipts have more of them right, none has fewer.
- **Without it the default changes nothing beyond chance:** amounts 0.13 [-0.77, 1.12], item names 0.48 [-0.10, 1.09]. On the 58 open receipts item names gained 0.69 [0.23, 1.20]. 24 of the 51 were flattened.
- **The second recognizer** adds 1.59 [0.42, 2.92] to the amounts read exactly as printed.
- *Amounts right* also accepts an amount with a zero too many (`27.000` for `27.00V`). *Exactly as printed* does not. The labels do not hold the tax letters, so the letter itself is not scored.
- **Correction, 2026-12-24.** *Item and amount on one row* was first given as 73.9% to 77.5%. The scoring script counted every cell of an HTML table as a line of its own, so rows that were right in a table counted as wrong. The other columns were not affected.

### The tax letter after a price

The supermarket prints a V or an N right after the price of an item. In its narrow type the V looks like a 0: on the 58 open receipts 201 prices came out as `27.000`, and 9 as `27.00V`. The letter is now put back where two independent signs agree:

1. **The recognizer's own doubt.** V and U get a small part of the probability under the letter (median 0.12 together). Under an intact last 0 they get none.
2. **The shape in the picture.** The last character is measured against the 0s printed right before it in the same price. A V is wider at the top and narrower at the foot. A 0 that has lost its top still has the foot of a 0.

| Picture | Recognizer | Result |
|---|---|---|
| A V | Sees one | V |
| A V | Hardly sees one, or sees no more than a trace under a 4, a U or a `บ` | V, up for review |
| Cannot tell | Clearly sees one | V, up for review |
| Cannot tell | Sees a trace | Left as read; up for review if the picture could not be measured at all |
| Not a V | Whatever it sees | Left as read; up for review if it clearly saw one |
| A V | Sees none | Left as read |

An N read as an H is put right in the same way, by its diagonal. Every line is judged by itself, and nothing goes in without a mark on one sign alone.

- **True numbers.** 5,974 three-decimal numbers (`1.250`), made after the rule was finished, from a pool of some 1,100 fonts and in the till's own type, many of them blurred, worn or damaged on purpose: none was changed. The version before this one changed 29 of 691 damaged numbers beside prices with a V; now it is none.
- **Other endings.** Of 720 made-up prices in baht (`27.00บ`) none was changed. Of 3,650 other endings 5 that were right became wrong: 4 times a U became a V, once a damaged H became an N, the last without a mark. The amount was right in all five.
- **Review.** Lines marked for review in the 58 held-back pictures go from 1,276 to 1,064, and in the 58 open ones from 1,229 to 1,037.
- **Nothing else moved.** All 1,013 pages of the other sets (415 benchmark, 258 government, 180 old-book and 160 MDPBench pages) come out the same to the letter, with and without the second recognizer. On the receipts, item names and tax, phone and receipt numbers are unchanged.
- **After the reading.** A price with its letter counts as an amount in table sums and when sums are joined to their items. Only V and N do, and H, which is how an N is often misread, so `5.50A` and `2.35B` are left alone. With `--audit`, the line's own audit keeps the first reading as `tax_letter`.
- **Table sums.** Some receipts are taken for a table, and their columns hold cash, change and discounts too, which do not add up. Once `27.00V` counted as a number, false alarms about sums went from 9 to 18 on the 58 open receipts. A column with tax letters and more than one total must now be shown to add up before it can raise an alarm: 5 are left.
- **Earlier versions** went by the recognizer alone, first line by line (60 of the 691 damaged numbers changed, 58 without a mark), then with the other prices of the page as support. Three rounds of independent review found what they broke, also in the rule as it stands: the open 4 of a seven-segment display was taken for a V, a verifier could clear the mark of an unsure letter, and print too faint to measure went without one.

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

Before the merge the whole change was reviewed again, in three rounds, on frozen copies. What could be shown by running the code is fixed, apart from the limits named in section 7:

- small print touching a headline was dropped as if it were the tone marks of that line (`det.py`);
- rows of short tables ruled only from top to bottom were read column by column, and a large price was pulled away from the name above it;
- a photo found to be upside down was flattened again without the checks for lost text, and a sheet still lying on its side was flattened too;
- a difference in points, commas or signs between the two recognizers was not treated as a different number, and a disagreement was not always marked for review;
- the demo app did not start with the previous version of the library.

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

- **Kept out:** the benchmark, other Thai OCR test sets, the 21 books and the gazette issues the benchmark uses, and private documents.
- **Leaks found and removed:** the same document under several ids, and 15 to 97 short texts per set shared with a test set. Separation is now by content, and old books also by title: no training book is in the benchmark or in the old-book test.
- **Before commercial release of the weights:** the `intern_soda_krut` and `google_docs` parts of the government set have no clear licence and the first holds personal names. Retrain without them, or clear them first.

## 5. What did not help

| Tried | Outcome |
|---|---|
| Second recognizer trained without real old-book lines (150k) | benchmark 89.4% → 89.2%; old books worse. Real lines turned it around |
| New recognizer alone instead of the pair | 89.2%, against 89.6% for the pair |
| Reading every line twice | 10.53 against 10.54: no gain for more time |
| 3 px side padding on line crops | old books worse by 0.10 [0.01, 0.19] |
| `--mobile-preprocess` on simulated photos | 7.68 → 8.09 |
| Blending old and new weights | no clear win at any ratio |
| Choosing whole pages between engines | better CER, but 183 correct numbers lost |
| Sharper resampling when a receipt is flattened (cubic, Lanczos, enlarging first) | amounts the same within chance; item names worse by 0.50 [0.08, 1.02] with Lanczos |
| Finer text detection on real photos (1,920 or 2,560 px instead of 1,280) | block error 6.67 → 6.59 and 6.74: no gain |

## 6. Papers and models this draws on

- [PP-OCRv6](https://arxiv.org/html/2606.13108): the recognizer family and its *small* size.
- [OpenThai2.2-OCR-Text](https://huggingface.co/iapp/OpenThai2.2-OCR-Text-20261127) and [-Markdown](https://huggingface.co/iapp/OpenThai2.2-OCR-Markdown-20261127): gated second reader, tone-mark repair, flattening of photos.
- [Korean PP-OCRv6 small](https://huggingface.co/Beeam9/korean-ppocrv6-small-rec): fine-tuning this size for another script.
- [Anti-forgetting for CTC models](https://arxiv.org/pdf/2210.15282): replay of old data matters more than the anchor loss.
- [KL-anchored repair of one confusion](https://huggingface.co/dojojin/hippocraft-thai-ocr-rec): not tried here; useful for a single named error.
- [MDPBench](https://huggingface.co/datasets/Delores-Lin/MDPBench): 120 real photographs of Thai pages, used for testing only.

## 7. Limits

- **No real photos of bank slips or ID cards were tested,** and the real receipts come from two chains only.
- About 7% of the tax letters are still missed on the held-back receipts (19 lines, 17 of them marked for review), and a fifth to a third on photos shrunk or blurred as by a messenger.
- The shape of the V was learned from one supermarket's type. In other narrow types it is often read as `บ` or `ม`, and stays so.
- With the tax letter put right, a price with a misread digit can lose the mark that its odd third decimal gave it. That happened on 1 of 745 changed lines, on a shrunk photo.
- A single digit printed close above very large print can still be lost.
- Two drawn boxes that share a line are read row by row unless each clearly holds a paragraph, so short texts side by side can be mixed, as on `main`.
- The rules that leave a photo unflattened were set on the same 120 photos and on scenes put together by computer. No real photo of two sheets was tested.
- Newspaper photos stay poor: up to half of the text is wrong on the worst ones, where the print is too small in the picture.
- The simulated photos come from government pages, and the second recognizer was trained on some of the same documents.
- On the 73 government pages from unseen documents the gain is 0.12 [0.03, 0.25] (measured before the last review, like the line counts in section 2).
- The benchmark has errors of its own: 31 of 415 references look suspect, and 4 budget pages are garbled. The official score is reported unchanged.
- Remaining losses are mostly reading order (budget tables, charts, multi-column pages), not misread characters.

## 8. Next steps, by expected value

1. Measure on 50 to 100 real photos of bank slips and ID cards with typed-in amounts.
2. Add 40,000 to 60,000 real lines with exact labels: proofread Wikisource pages (CC BY-SA) and Royal Gazette text layers (CC-BY-4.0, not 2026).
3. Let check digits and column sums choose between two readings of an ID number or total.
4. Reading order for charts and multi-column pages.

## 9. Reproduce

Weights, scripts and the list of old-book pages are in `runs/second_rec/` (git-ignored, on this machine only; scripts hold absolute paths). The model used is `s3_600k.onnx`, SHA-256 `71952592273452b22a4ca1a7da6b67793445c985136a770c726ad2fc93403a12`.

The photos, their labels and the scoring scripts are in `runs/mdpbench/` (also git-ignored; `SOURCE.txt` names the dataset revision, Apache-2.0).
