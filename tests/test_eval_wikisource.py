"""The Wikisource old-books development set: selection, text clean-up and scoring (no network, no weights)."""
import json

from eval.wikisource_oldbooks import choose_pages, html_to_text, norm, page_cer, score_runs, split_page_wikitext, thai_ratio


def test_page_wikitext_splits_into_header_body_footer_without_the_quality_tag():
    raw = '<noinclude><pagequality level="4" user="X" />{{ก|๒}}</noinclude>เนื้อความ\n\nย่อหน้าสอง<noinclude>เชิงอรรถ</noinclude>'
    assert split_page_wikitext(raw) == ("{{ก|๒}}", "เนื้อความ\n\nย่อหน้าสอง", "เชิงอรรถ")
    assert split_page_wikitext("ข้อความล้วน") == ("", "ข้อความล้วน", "")
    assert split_page_wikitext("") == ("", "", "")


def test_rendered_html_becomes_one_block_per_line_without_footnote_markers():
    rendered = ('<div class="mw-parser-output"><style>.x{color:red}</style><div class="center"><p>๒</p></div>'
                '<p>บรรทัดแรก<sup id="cite_ref-1" class="reference"><a href="#n">[1]</a></sup> ต่อ<br />บรรทัดสอง &amp; สาม</p></div>')
    assert html_to_text(rendered) == "๒\nบรรทัดแรก ต่อ\nบรรทัดสอง & สาม"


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
