"""The Wikisource old-books development set: selection, text clean-up and scoring (no network, no weights)."""
import json

from eval.wikisource_oldbooks import (
    choose_pages, html_to_text, join_for_batch_render, norm, old_spelling_kept, page_cer, page_thumb_url, score_runs,
    shared_text,
    split_batch_text, split_page_wikitext, thai_ratio,
)


def test_page_wikitext_splits_into_header_body_footer_without_the_quality_tag():
    raw = '<noinclude><pagequality level="4" user="X" />{{ก|๒}}</noinclude>เนื้อความ\n\nย่อหน้าสอง<noinclude>เชิงอรรถ</noinclude>'
    assert split_page_wikitext(raw) == ("{{ก|๒}}", "เนื้อความ\n\nย่อหน้าสอง", "เชิงอรรถ")
    assert split_page_wikitext("ข้อความล้วน") == ("", "ข้อความล้วน", "")
    assert split_page_wikitext("") == ("", "", "")


def test_rendered_html_becomes_one_block_per_line_without_footnote_markers():
    rendered = ('<div class="mw-parser-output"><style>.x{color:red}</style><div class="center"><p>๒</p></div>'
                '<p>บรรทัดแรก<sup id="cite_ref-1" class="reference"><a href="#n">[1]</a></sup> ต่อ<br />บรรทัดสอง &amp; สาม</p></div>')
    assert html_to_text(rendered) == "๒\nบรรทัดแรก ต่อ\nบรรทัดสอง & สาม"
    head = "<table><tbody><tr><td>เล่ม 39</td><td>ราชกิจจานุเบกษา</td><td>น่า 449</td></tr></tbody></table><p>เนื้อความ</p>"
    assert html_to_text(head) == "เล่ม 39 ราชกิจจานุเบกษา น่า 449\nเนื้อความ"


def test_thai_ratio_separates_thai_books_from_english_ones():
    assert thai_ratio("พงศาวดาร ๒๔๕๕") == 1.0
    assert thai_ratio("Aladdin and the Wonderful Lamp") == 0.0
    assert 0.4 < thai_ratio("กฎหมาย Law") < 0.8
    assert thai_ratio("12345 --") == 0.0


def test_pages_are_chosen_per_book_and_benchmark_books_never_appear():
    titles = [f"หน้า:เล่ม ก.pdf/{n}" for n in range(1, 21)] + [f"หน้า:เล่ม ข.djvu/{n}" for n in (3, 4)] + \
             [f"หน้า:เล่มในเบนช์มาร์ก.pdf/{n}" for n in range(1, 10)] + ["ดัชนี:ไม่ใช่หน้า"]
    got = choose_pages(titles, {"เล่มในเบนช์มาร์ก.pdf"}, per_book=4, seed=7)
    books = [b for b, _, _ in got]
    assert books.count("เล่ม ก.pdf") == 4 and books.count("เล่ม ข.djvu") == 2
    assert "เล่มในเบนช์มาร์ก.pdf" not in books
    assert all(t == f"หน้า:{b}/{n}" for b, n, t in got)
    assert got == choose_pages(list(reversed(titles)), {"เล่มในเบนช์มาร์ก.pdf"}, per_book=4, seed=7)   # order of the API does not matter
    assert got != choose_pages(titles, {"เล่มในเบนช์มาร์ก.pdf"}, per_book=4, seed=8)


def test_scores_ignore_markup_and_spacing_but_not_characters():
    ref = "๒\nกระทำปราบปราม เสีย"
    assert norm("## ๒\n\nกระทำ ปราบปราม   เสีย") == norm(ref)
    assert norm("<table><tr><td>กระทำ</td></tr></table>") == "กระทำ"
    assert page_cer(ref, "## ๒\nกระทำปราบปรามเสีย") == 0.0
    assert 0.0 < page_cer(ref, "๒ กระทำปราบปรามเสีบ") < 0.1          # one wrong character
    assert page_cer(ref, "") == 1.0                                    # a lost page costs a whole page, no more
    assert page_cer("สั้น", "ยาวกว่ามากมายหลายเท่าตัวเลยทีเดียว") == 1.0


def test_headline_is_the_mean_over_books_with_a_paired_comparison(tmp_path):
    pages = [{"id": f"a{n}", "book": "เล่มยาว", "reference": "กขคงจ" * 4} for n in range(8)] + \
            [{"id": "b0", "book": "เล่มสั้น", "reference": "กขคงจ" * 4}]
    perfect = {p["id"]: p["reference"] for p in pages}
    broken_short_book = dict(perfect, b0="")                          # loses the one page of the short book
    rep = score_runs(pages, {"base": perfect, "new": broken_short_book}, ref="base", n_boot=200)
    assert rep["pages"] == 9 and rep["books"] == 2
    assert rep["runs"]["base"]["cer_by_book_mean"] == 0.0
    assert rep["runs"]["new"]["cer_by_book_mean"] == 0.5              # one of two books lost
    assert abs(rep["runs"]["new"]["cer_by_page_mean"] - 1 / 9) < 1e-9  # the long book would have hidden it
    v = rep["runs"]["new"]["vs_ref"]
    assert v["books_worse"] == 1 and v["books_better"] == 0 and v["delta"] == 0.5
    assert rep["by_book"]["เล่มสั้น"]["pages"] == 1
    json.dumps(rep, ensure_ascii=False)                               # the report is plain JSON


def test_missing_predictions_count_as_empty_pages():
    pages = [{"id": "x", "book": "ก", "reference": "ข้อความ"}]
    rep = score_runs(pages, {"run": {}})
    assert rep["runs"]["run"]["missing"] == 1 and rep["runs"]["run"]["cer_by_book_mean"] == 1.0


def test_pages_rendered_in_one_request_split_back_or_report_that_they_did_not():
    joined = join_for_batch_render(["หน้าแรก", "หน้าสอง\n\nย่อหน้า"])
    assert joined.count("@@PAGESEP") == 2
    rendered = "@@PAGESEP0@@\nหน้าแรก\n@@PAGESEP1@@\nหน้าสอง\nย่อหน้า"       # what html_to_text gives back
    assert split_batch_text(rendered, 2) == ["หน้าแรก", "หน้าสอง\nย่อหน้า"]
    assert split_batch_text("@@PAGESEP0@@\nหน้าแรก หน้าสอง", 2) is None        # a marker was swallowed by an open table
    assert split_batch_text("@@PAGESEP1@@\nก\n@@PAGESEP0@@\nข", 2) is None
    assert split_batch_text("ข้อความหลุด\n@@PAGESEP0@@\nก", 1) is None


def test_scan_url_of_another_page_of_the_same_file():
    url = "https://thumb.wikimedia.org/wikipedia/commons/thumb/a/aa/Book_%281%29.djvu/page64-1280px-Book_%281%29.djvu.jpg?utm_source=x"
    assert page_thumb_url(url, 64, 7) == "https://thumb.wikimedia.org/wikipedia/commons/thumb/a/aa/Book_%281%29.djvu/page7-1280px-Book_%281%29.djvu.jpg"
    import pytest
    with pytest.raises(ValueError):
        page_thumb_url("https://example.org/Book.djvu.jpg", 64, 7)


def test_a_translation_set_beside_a_foreign_scan_is_left_out_but_a_badly_read_page_is_not():
    thai = "ผู้พิมพ์เจ้าเดียวกันนี้จะส่งกฤษฎีกาของสมัชชาแห่งชาติฉบับสมบูรณ์ซึ่งจัดแบ่งตามลำดับเนื้อหา"
    french = "le meme imprimeur va livrer a l impression une edition complette des decrets de l Assemblee nationale"
    garbled = thai.replace("ก", "ถ").replace("ส", "ล")                  # the right page, read badly
    assert shared_text(thai, french) < 0.05
    assert shared_text(thai, garbled) > 0.3
    assert shared_text("", "อะไรก็ได้") == 0.0

    pages = [{"id": "tr", "book": "Constitution", "reference": thai},
             {"id": "ok", "book": "พงศาวดาร", "reference": thai},
             {"id": "lost", "book": "กฎหมาย", "reference": thai}]
    rep = score_runs(pages, {"run": {"tr": french, "ok": garbled}})    # "lost" was not produced at all
    assert rep["unrelated"] == ["tr"]
    assert rep["pages"] == 2 and rep["books"] == 2
    assert rep["by_book"]["กฎหมาย"]["run"] == 1.0                       # a lost page still counts in full
    assert 0.0 < rep["by_book"]["พงศาวดาร"]["run"] < 0.5


def test_a_reader_that_modernises_old_spelling_is_counted_even_when_its_cer_is_better():
    ref = "ประกาศมาณวันที่ ๑๓ ธันวาคม พระพุทธศักราช ๒๔๖๕ เปนปีที่ ๑๓ ในรัชกาลปัตยุบันนี้ ให้เปนไปตามนั้น"
    faithful = ref.replace("ธันวาคม", "ธันนาคม").replace("รัชกาล", "รัชถาล")     # two wrong letters, spelling kept
    modernised = ref.replace("เปน", "เป็น")                                       # every letter "right", twice not what is printed
    pages = [{"id": "a", "book": "ราชกิจจา", "reference": ref},
             {"id": "b", "book": "ประกาศ ๒๕๖๓", "reference": "ประกาศนี้ให้เป็นไปตามกฎหมาย"}]   # modern page: not counted
    runs = {"greedy": {"a": faithful, "b": "ประกาศนี้ให้เป็นไปตามกฎหมาย"}, "lm": {"a": modernised, "b": "ประกาศนี้ให้เป็นไปตามกฎหมาย"}}
    kept = old_spelling_kept(pages, runs)["เปน"]
    assert kept["pages"] == 1
    assert kept["counts"]["reference"] == {"old": 2, "modern": 0}
    assert kept["counts"]["greedy"] == {"old": 2, "modern": 0}
    assert kept["counts"]["lm"] == {"old": 0, "modern": 2}
    rep = score_runs(pages, runs)
    assert rep["old_spelling"]["เปน"] == kept
    assert rep["old_spelling"]["ฃ"]["pages"] == 0

