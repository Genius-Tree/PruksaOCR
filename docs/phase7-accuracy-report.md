# Phase 7 Report: Trained Recognizers, Two Readings Joined Word by Word, More Page Rules

Date: 2026-12-24. All error rates are character error rates (CER, lower is better), computed per page with the benchmark's own `ocrbench_score.py` and averaged over its five sets. Ranges in brackets are 95% paired bootstrap intervals over pages; for photos over the 40 documents, for receipts over receipts.

## 1. Result

"Released" is the default of `main` at `bcfe366`. Every column to its right adds one thing to the one before it.

| Test set | Pages | Released | New rules | + first recognizer trained again | + second recognizer | Total gain |
|---|---:|---:|---:|---:|---:|---:|
| OpenThaiOCR-Bench-v1 | 415 | 10.63 | 10.00 | 9.58 | **9.54** | 1.08 [0.71, 1.52] |
| its half A (pages opened) | 199 | 10.31 | 9.35 | 8.91 | **8.90** | 1.41 [0.82, 2.17] |
| its half B (scores only) | 216 | 10.67 | 10.34 | 9.95 | **9.89** | 0.78 [0.43, 1.20] |
| Government pages that share no line with the training data | 50 | 3.82 | 3.81 | 3.54 | **3.42** | 0.40 [0.23, 0.65] |
| Government pages kept out of training as pages | 73 | 4.13 | 3.83 | 3.63 | **3.54** | 0.59 [0.21, 1.13] |
| Old books outside the benchmark | 180 | 9.41 | 9.23 | 8.28 | **8.07** | 1.34 [0.92, 1.71] |
| of these, never looked at | 120 | 8.56 | 8.40 | 7.45 | **7.24** | 1.32 [1.02, 1.64] |

By set of the benchmark:

| | Royal Gazette | Budget | Old books | ThaiOCRBench | OCR104 |
|---|---:|---:|---:|---:|---:|
| Released | 5.07 | 24.39 | 16.71 | 5.29 | 1.68 |
| New rules | 4.61 | 23.38 | 16.22 | 4.39 | 1.40 |
| **Rules + both recognizers** | **4.60** | **23.35** | **15.18** | **4.27** | **0.34** |
| GPT-6.2 Sol | 4.55 | 22.44 | 16.53 | 3.31 | 0.00 |
| Gemini 4 Argon | 4.52 | 22.85 | 16.33 | 3.47 | 0.00 |

- **Benchmark accuracy: 89.37% → 90.46%.** With the published recognizer, which is all a fresh installation can get today: 90.00%.
- **Real receipts** (51 held back): amounts exactly as printed 91.9% → **95.5%**, and **98.5%** with the larger second recognizer (section 3). Items whose name and amount stand on one line: 85.9% → **91.7%**.
- **Real phone photos** (120): block error 6.03 → **5.10**. Section 3 has the details.
- On the benchmark the page rules give most of the gain (0.63 of 1.08), the first recognizer 0.42. On old books and receipts the first recognizer gives most of it. The second one adds most on photos (0.58 [0.26, 0.95]) and on old books (0.21 [0.10, 0.31]); on the benchmark it adds 0.04 [-0.02, 0.08].
- **On by default:** all the new page rules. **Not on by default, and not published:** both trained recognizers.

### Numbers

Share of the numbers of two or more digits in the reference that were found:

| Set | Released | Rules + both recognizers |
|---|---:|---:|
| Benchmark | 90.87% | **91.92%** |
| Old books (120 pages never looked at) | 75.60% | **87.02%** |
| Government pages held out | 90.98% | **93.20%** |
| Real photos | 85.1% | **87.3%** |

### Against the other models

| Model | CER | Difference to ours, all pages | Difference on half B only |
|---|---:|---|---|
| GPT-6.2 Sol | 9.37 | tie: 0.18 [-0.37, 0.73] in its favour | **better by 0.76 [0.14, 1.48]** |
| Gemini 3.8 Flash | 9.43 | tie: 0.12 [-0.36, 0.59] in its favour | tie: 0.46 [-0.19, 1.16] in its favour |
| Gemini 4 Argon | 9.43 | tie: 0.11 [-0.36, 0.57] in its favour | tie: 0.27 [-0.39, 0.88] in its favour |
| GPT-6.2 Astra | 9.44 | tie: 0.11 [-0.42, 0.63] in its favour | tie: 0.63 [-0.03, 1.33] in its favour |
| **PruksaOCR, rules + both recognizers** | **9.54** | | |
| GPT-6.1 Terra | 9.86 | tie: 0.31 [-0.33, 1.01] in our favour | tie: 0.13 [-0.82, 1.11] in our favour |
| **PruksaOCR, new rules, published recognizer** | **10.00** | | |
| Muse Spark 1.3 | 10.31 | worse by 0.77 [0.19, 1.38] | tie: 0.90 [-0.03, 1.93] in our favour |
| OpenThai2.2-OCR-Markdown | 11.40 | worse by 1.86 [1.02, 2.82] | worse by 1.98 [0.76, 3.74] |
| Gemma 4 31B | 11.61 | worse by 2.07 [1.32, 2.88] | worse by 1.51 [0.55, 2.51] |
| Typhoon OCR V2 2B | 12.90 | worse by 3.35 [2.31, 4.62] | worse by 2.47 [1.03, 4.39] |
| P220 ThaiOCR 9B | 13.49 | worse by 3.95 [2.96, 5.04] | worse by 3.12 [1.83, 4.53] |
| Pathumma Vision 3.0.0 (preview) | 15.03 | worse by 5.48 [3.96, 7.23] | worse by 5.21 [3.20, 7.64] |

**5th of 37.** The four in front are large commercial models. Over all pages none of them is ahead beyond chance; on half B, GPT-6.2 Sol is. We do not beat the leaders.

The lead over every Thai-made model on this board holds on half B too. That is a statement about this board, not about every kind of Thai document.

### How far these numbers can be trusted

- The benchmark was split in two before this work. Pages of **half A** were opened to find faults, pages of **half B** were only scored. Part of the gain on half A therefore comes from pages that were looked at; half B is the cleaner measure.
- 185 of the 258 government pages have given training lines to the recognizers at some time. The other 73 were kept out as pages, but 21 of them hold a line of 25 characters or more that also stands in the training data, and the text of one or two of them (two laws) was in the training as another print. The 50 pages without either are the fair test.
- The 51 held-back receipts, the 60 sealed photos and the 120 fresh old-book pages were never opened. Their scores were seen several times while the work went on, and so were those of half B.
- 64 of the 180 old-book pages hold at least one line of 25 characters or more that also stands in the training data. The gain does not come from them: on the 116 pages without such a line the error goes from 9.44 to 7.79 (gain 1.65), on the other 64 from 9.34 to 8.58.
- 112 of the 180 old-book pages carry the running head of the Royal Gazette, and their references give it in the order left, right, centre. We print it as it stands on the page, row by row. That costs about 2.5 points on such a page on average, before and after this work alike. Without the running heads the 180 pages go from 7.52 to 6.03.

## 2. What changed

### The first recognizer was trained again (`rec_model_path`)
Same network, same 2,455 Thai clusters, same size (4.5 MB) and speed as the published `rec.onnx`. Lines read exactly right on development lines that were held out of training:

| Lines | Published | Trained again |
|---|---:|---:|
| Old books | 60.2% | **74.5%** |
| Till print | 37.1% | **60.4%** |
| Photos, English | 83.3% | **88.6%** |
| Photos, mixed | 61.7% | **65.2%** |
| Photos, Thai | 77.1% | 77.1% |
| Government letters | 93.4% | **94.7%** |
| Drawn numbers | 82.7% | **89.3%** |
| Drawn Thai text | 64.5% | **73.5%** |

 Some of our own earlier labels for old books had `๕` where the print shows `๙`; those lines were found by two other readers, checked by eye and put right before training. More training no longer helps: another 700,000 lines moved real lines by less than 0.02. A network of this size (1.1 million parameters) is full.

### Two recognizers, joined word by word (`--second-rec`)
Until now one of the two readings was kept whole. Now the places where they differ are found, and every mix of the two (up to six places) is scored by both networks on the picture and by the language model.

- **Numbers are taken whole from one reading**, and so are the groups of an ID number (`1 2345 67890 12 1`). Which one is decided by the two networks alone. The language model has no say.
- A word of Thai and Latin letters (`IWศ`) counts against a reading but does not rule it out: `ตึกG12` stays where it was clearly seen.
- With `--audit`, both readings are kept, and a disagreement about a number is marked for review.

### Narrow print
The recognizer gives at most one character per 8 pixels, so `5,327.00` in a till's type could come out as `5,27.0`. A line with less than 13 pixels per character is stretched to 15 and read again. If the dots of a blank are lost or turned into dashes that way, the surer of the two readings is kept.

### Dotted blanks of forms (`--no-dotted-blanks`)
`วันที่ ........ เดือน ................` came out as `วันที่ เดือน`. The dots are now found in the picture and counted. Only dots are added: letters, digits and signs stay as they were read. A dotted line close under a text is its rule, not a blank.

### Page rules
- **Tables without drawn lines:** a row edge that runs through a printed row moves to its side, and a row with two sums under each other is cut between them.
- **Lone dashes** in a column of figures are put back (`--no-table-dashes` turns it off).
- **A pattern behind the text** (a logo repeated over the page) is left out: many pale marks on no line of the text that read badly, or that outnumber everything else on the page four to one. Scraps boxed inside a line that was read whole go too. Pale Thai words stay unless their own reading is a guess (confidence below 0.6), numbers of three digits or more always stay, and every removal is in the audit trail.
- **A box across two columns** is cut at the gap before it is read.
- **A running head** boxed in several pieces is read as printed, row by row. So is a list of people set in two columns (`นาย`, `นาง`, `นางสาว`), unless the right column has a heading of its own, the names are numbered or in alphabetical order down the columns, or a third column stands beside them.
- **Tone marks stacked on one or two letters** return to their line. Marks stand on Thai letters only, so a column of small numbers set solid stays as it is.
- **A second look:** a box that takes in the lines above and below is read again from a lower cut; empty brackets and a letter alone in its box are read again from wider cuts.

### Markdown that shows as printed

The text was right and the page looked wrong: all blank lines were taken out of the Markdown, so a viewer ran the lines of a page together (5,579 of the 10,812 lines of the benchmark pages) and showed the headings after a table as `##` (125 of them). Now blocks stand apart, printed lines end with a hard break, and a character that Markdown takes for a command is written with a backslash where it would otherwise disappear: `2*3*4`, a dash alone on a line, `9.` followed by `5.`.

- **Checked with a real renderer** (markdown-it): the 1,013 saved pages and 60,000 random mixes of such characters show every line and every character as it was read.
- **What it does to the scores:** the benchmark's scorer counts a backslash as a letter. Page error goes from 9.54 to 9.55 with the small second recognizer, block error on photos from 5.10 to 5.12. The tables in this report were measured before this change. The receipt numbers do not change.
- **The live demo** shows tables in its Markdown tab as pipe tables (merged cells stay HTML), keeps the pieces of a printed row on one row, and sets figures to the right. It also uses the language model that comes with the library now, not an older one it built itself: with the new code that one left `ราคาตอหน่วย` uncorrected on the demo's own sample invoice.

## 3. Real photos and receipts

### Phone photos (MDPBench, 120 photos of 40 Thai pages)

| | Released | New rules | + first recognizer trained again | + second recognizer | Total gain |
|---|---:|---:|---:|---:|---:|
| Block error, all 120 | 6.03 | 5.92 | 5.68 | **5.10** | 0.93 [0.37, 1.66] |
| Block error, 60 sealed photos | 5.45 | 5.19 | 4.61 | **4.08** | 1.37 [0.43, 2.64] |
| Block error, 60 open photos | 6.62 | 6.65 | 6.75 | **6.12** | 0.49 [-0.04, 1.18] |
| Block error, the 40 pages as digital files | 3.12 | 2.93 | 2.93 | **2.63** | 0.49 [0.12, 1.02] |
| Numbers found, all 120 | 85.1% | 85.4% | 86.2% | **87.3%** | |
| Page error, all 120 | 23.06 | 22.90 | 23.59 | 23.09 | -0.03 [-1.81, 1.10] |

Block error compares each block of the reference with the text found for it. Page error did not move: it also counts text that the reference leaves out, and one sealed page alone goes from 7 to 100 because its reference holds 437 of about 1,100 characters. The new rules by themselves are no better on photos beyond chance.

### Real receipts

Held-back receipts (51, never opened):

| | Released | New rules | + first recognizer trained again | + second recognizer | Total gain |
|---|---:|---:|---:|---:|---:|
| Amounts exactly as printed | 91.91% | 91.91% | 95.23% | **95.49%** | 3.58 [1.32, 6.45] |
| Items whose name and amount stand on one line | 85.93% | 86.87% | 90.81% | **91.74%** | 5.82 [1.33, 9.99] |
| Error in item names (CER) | 5.20 | 5.14 | 4.37 | **3.94** | 1.26 [0.55, 1.88] |
| Tax, telephone and receipt numbers right | 96.09% | 96.09% | 96.09% | **97.66%** | 1.56 [-2.29, 5.38] |

Open receipts (58):

| | Released | New rules | + first recognizer trained again | + second recognizer | Total gain |
|---|---:|---:|---:|---:|---:|
| Amounts exactly as printed | 94.44% | 94.44% | 95.77% | **96.30%** | 1.85 [0.44, 3.58] |
| Items whose name and amount stand on one line | 85.66% | 87.02% | 91.86% | **93.80%** | 8.14 [5.18, 11.61] |
| Error in item names (CER) | 4.98 | 4.81 | 4.14 | **3.37** | 1.61 [1.08, 2.21] |
| Tax, telephone and receipt numbers right | 94.48% | 96.55% | 96.55% | **97.93%** | 3.45 [0.00, 7.69] |

With the small second recognizer most of the gain in amounts comes from training the first one again (3.32 of 3.58 points held back, 1.32 of 1.85 open), which costs no extra time. *One line* also takes an amount on the next line where the shop prints quantity and price there (`2 @ 27.00 54.00`), and the amount must be exactly as printed; the Phase 6 report counted `27.000` for `27.00V` as right in that column, which gives 87.6% for the released version.

### The larger second recognizer (PP-OCRv6 *medium*)

| | Second, small | Second, large | Large against small |
|---|---:|---:|---:|
| **Held-back receipts, amounts exactly as printed** | 95.49% | **98.54%** | 3.05 [1.27, 5.11] |
| Held-back receipts, items on one line | 91.74% | 92.68% | 0.94 [-1.05, 3.28] |
| Held-back receipts, error in item names | 3.94 | 3.61 | 0.33 [0.01, 0.70] |
| Open receipts, amounts exactly as printed | 96.30% | 97.75% | 1.46 [0.38, 2.80] |
| Open receipts, items on one line | 93.80% | 93.22% | -0.58 [-1.70, 0.37] |
| Photos, block error, all 120 | 5.10 | 4.96 | 0.14 [0.07, 0.21] |
| Photos, block error, 60 sealed | 4.08 | 3.94 | 0.14 [0.06, 0.23] |
| Benchmark | 9.54 | 9.53 | 0.01 [-0.04, 0.06] |
| Old books, 180 pages | 8.07 | 7.98 | 0.09 [0.02, 0.16] |
| Government pages held out, 73 | 3.54 | 3.52 | 0.02 [-0.00, 0.03] |
| Size | 13 MB | 64 MB | |
| Processor seconds per page | 5.72 | 7.91 | +38% |

**For receipts and other papers with sums the large one is the better choice**; on whole pages of text the difference is small or none. On the held-back receipts it raises the amounts read exactly as printed from 91.91% (released) to 98.54%: 6.63 [3.77, 9.52], with more amounts right on 18 receipts and fewer on 2.

### Speed

Processor seconds per page, one thread, 24 benchmark pages:

| Released | New rules | + first recognizer trained again | + second, small | + second, large |
|---:|---:|---:|---:|---:|
| 5.44 | 5.32 | 5.29 | 5.72 | 7.91 |

## 4. Training data

Nothing from the benchmark, MDPBench, the receipts or private documents was used.

**Do not publish the new weights yet.** The government lines come from `narawit16/thai-govern-test-ocr`, already used in Phase 6. Two of its parts (`intern_soda_krut`, `google_docs`) have no clear licence, and the first holds personal names. The lines of those parts can no longer be told from the others: the page pictures were deleted to free disk space, and only about 2% of the lines are found in the Royal Gazette part. Before publishing, either clear those parts or train again without the government set.

| Source | Lines | Licence | Labels |
|---|---:|---|---|
| Royal Gazette scans, text from the Council of State | 31,035 | CC-BY-4.0 | official law text, aligned to the lines |
| Older Royal Gazette print | 28,908 | CC-BY-4.0 | official law text, aligned to the lines |
| Thai Wikisource books | 49,772 | page text CC BY-SA 4.0, scans public domain | proofread text, aligned to the lines |
| Old Thai books, Wikimedia Commons | 12,016 | public domain | our own readings, agreed or corrected |
| Lines of those books the earlier readers disagreed on | 2,018 | public domain | kept where both new recognizers agree |
| `narawit16/thai-govern-test-ocr` | 21,172 | uneven, see above | 7,172 from verified text, 14,000 by agreement |
| TEMS photographed text (Mendeley `ntdmgksh9w`) | 3,864 | CC BY 4.0 | as published |
| Earlier consensus lines | 6,072 | as in Phase 5A | agreement of independent readers |
| One to three words cut out of the lines above | 17,336 | as their source | as their source |
| Till print, small print, labels | rendered on the fly | CC0 text, free fonts | exact |

**Fetched from the network:**

| What | Size | Licence |
|---|---:|---|
| Thai Wikisource, proofread page texts (4,447 pages listed) | small | CC BY-SA 4.0 |
| Scans of those pages from Wikimedia Commons: 2,123 pages of 161 books and about 550 single pictures | 5.0 GB (books not kept) | public domain |
| Royal Gazette issues, `open-law-data-thailand/soc-ratchakitcha` (4,691 PDF files) | 2.6 GB | CC-BY-4.0 |
| Fonts: `tlwg/thaixfonts`, `kengggg/thai-tile-studio`, Courier Prime | 13 MB | free font licences, the last two OFL |

**One leak, found late:** 90 lines of a law whose text is also on a government test page were in the training of the small second recognizer and of the first recognizer, from another print of it. The page is one of the 73, so the 50 pages of section 1 leave out both laws that come into question.

**Training** ran on one laptop GPU (Apple M3 Max). Half of each batch is real lines from the table; the rest is rendered text, till print and short lines.

| Model | Started from | Lines shown | Time |
|---|---|---:|---:|
| First recognizer (`f2_600k`) | the published `rec.onnx` | 0.9 million | 1.6 h |
| Second, small (`m2_800k`) | the second recognizer of Phase 6 | 2.0 million | 2.9 h |
| Second, large (`b2_1200k`) | PP-OCRv6 *medium* | 1.4 million | 4.8 h |

## 5. What did not help

| Tried | Outcome |
|---|---|
| Training the first recognizer further (700,000 lines more) | real lines 0.79 → 0.79 (half A), 0.89 → 0.88 (half B); old books 7.27 → 7.34 |
| Three recognizers together | real lines 0.69 → 0.67 and 0.74 → 0.73, for a third model |
| Filled colour boxes as reading units | 3 pages better, 2 worse, 0.25 s per page |
| Contrast stretching before reading | no gain |
| Rules for labels stacked in a chart, and for a column of labels beside its texts | better on the page they were made for, worse elsewhere |
| A larger input for the text detector | no gain |
| Squeezing wide lines | no gain |
| Averaging the weights of two training runs | no gain |

## 6. Papers and models this draws on

- [PP-OCRv6](https://arxiv.org/html/2606.13108): the recognizer family.
- [ROVER-style voting between OCR engines](https://arxiv.org/abs/2504.11101): joining readings place by place instead of choosing a whole line.
- [Anti-forgetting for CTC models](https://arxiv.org/pdf/2210.15282): old data is mixed in with the new at every step.
- [Wayu-Paxa OCR](https://arxiv.org/abs/2609.03595): a survey of the fonts of 8,000 Thai PDF pages, and labels taken from proofread text.
- [Crop margins in training](https://arxiv.org/html/2611.00078): lines are cut with random margins, as a detector cuts them.

## 7. Independent review

Independent reviewers tried to break the change, each in one part of it, and a second set of reviewers tried to refute what they had found. This was done three times: four parts at first, then three for the fixes, then two for the fixes of the fixes. One finding was refuted, in the third round: it needs a page layout that could not be produced from any drawn page. Everything below is fixed and has a test.

First round:

- a digit written into a dotted blank (`ภายใน ......7...... วัน`) was erased with the dots, and `..1,250.75` became `.1,250.75`;
- pale grey words and numbers (`ผ่าน` in a table) were dropped as if they were a watermark, and on a scan 2.5 degrees askew sure numbers were dropped as scraps;
- a two-column programme lost its times to the other column, and a two-column index was read across instead of down;
- quantities set solid, one right under the other, were swallowed as tone marks (`30` and `18` became `38`);
- with a verifier, a page with a dotted line of its own stopped with an error;
- the language model could tip the choice against a number that one recognizer had seen;
- a scan full of grain took up to half a minute and grew dots of its own.

Second round, faults of the fixes:

- pale print that reads well (`DD / MM / YYYY` in the boxes of a form, `THB` beside each price, the scale of a chart) was dropped as a pattern;
- one shaded box on a black-and-white scan hid all the blanks of the page, and on a page tilted by one degree up to half of the rows to write on were lost;
- a price that begins with its decimal point, after a row of dots, lost the point (`.75` became `75`);
- names numbered down two columns were read across (1, 41, 2, 42).

Third round:

- the last dot of a blank was taken for a decimal point (`ราคา......1,250` became `.1,250`), a fault of the second round's fix;
- a blank that had been read right was replaced by a shorter one when only part of its dots was found, and the slash of a date (`....../....../2567`) moved;
- on level pages the feet of Thai letters were taken for the dots of a rule, so that date and address rows lost their blanks;
- light grey zeros of a table by months were dropped as a pattern;
- a table row with two sums in one cell (`15,000` over `- 18,000`) was cut in two;
- on a page 1.2 to 1.4 degrees askew, sums could move to the item above their own;
- a phone number with an extension (`0 2123 4567-9`) could be put together from two readings.

Found while measuring, not by the reviewers. Both come from one cause: a line read by two recognizers carries a higher confidence, but the bars in the page rules had been set with one.

- a scrap beside the sheet (`ONX`, 0.68 with one recognizer, 0.92 with two) kept a photo from being flattened;
- on a certificate with seals behind the text, the larger second recognizer was so sure of the seals that they came out as text.

The first recognizer now judges both cases alone.

## 8. Limits

- No real photos of bank slips or ID cards have been tested, and the real receipts come from two chains only.
- The new weights are on this machine only. Until they are published, a fresh installation runs the new rules with the published recognizer.
- The large second recognizer was picked as the better one for receipts after seeing its scores on both receipt sets. The two sets agree, but both come from the same two chains.
- Newspaper photos stay poor: the 6 among the 60 open photos hold half of the remaining block error, in part because the print is too small to be found.
- Very light grey zeros on a blurred copy are still dropped where their own reading is a guess (5 of 9 in one drawn case).
- Script type of old title pages is still read badly.
- Diagrams whose boxes hold two or three lines each are read across the boxes, not box by box.
- 31 of the 415 references of the benchmark look suspect. The official score is reported unchanged.

## 9. Next steps, by expected value

1. **Clear or replace the government lines**, so that the weights can be published. Without this, users get only the new rules (benchmark 10.00 instead of 9.54).
2. **Real photos of bank slips, ID cards and small shops' receipts with typed amounts.** Nothing here measures them.
3. **Text that is left out, above all in budget tables.** Of the 0.76 points to GPT-6.2 Sol on half B, about 0.5 are missing or extra text and about 0.3 misread letters. Reading order no longer costs anything there.
4. **Small print on photos** (newspapers): the text detector does not find it.

## 10. Reproduce

Weights, scripts and the training lines are in `runs/phase7/` (git-ignored, on this machine only; the scripts hold absolute paths).

| File | What it is | SHA-256 |
|---|---|---|
| `f2_600k.onnx` | first recognizer, 4.5 MB | `bb4eb8d36aba8f005cbe33b1b97af6a8a341c5c44559edd8b373b92be83d71f0` |
| `m2_800k.onnx` | second recognizer, small, 13 MB | `84694b1eecc8f6cce9000c208606c16ad9aa6e8a1f4172ca34a1f086ceb76dbb` |
| `b2_1200k.onnx` | second recognizer, large, 64 MB | `a124c6284a1fb74eb033721a93ca220c6e4afc61a5a5d82ed2346d52ea0f17cb` |

```python
import aksonocr_lite
ocr = aksonocr_lite.load(rec_model_path="runs/phase7/f2_600k.onnx", second_rec_path="runs/phase7/m2_800k.onnx")
```

`scripts/pages.sh` reads and scores the page sets, `scripts/rc1.sh` the receipts, `scripts/speed.py` measures the time, and `scripts/mutate.py` takes one step at a time out of the code to see whether the tests notice.
