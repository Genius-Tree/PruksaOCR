"""Repairs of the layout model's reading order (`Config.settle_order`, see order.py).

The layouts follow pages on which the model went wrong. Pure-python: no model weights needed."""
import copy

import pytest

from aksonocr_lite.cli import main
from aksonocr_lite.order import settle_order
from aksonocr_lite.pipeline import Config


def page(*blocks):
    """Blocks (name, label, line boxes) in the order the model read them -> what settle_order takes."""
    lines, seq = [], []
    for name, label, boxes in blocks:
        ids = list(range(len(lines), len(lines) + len(boxes)))
        lines += [[float(v) for v in b] for b in boxes]
        q = boxes or [(0, 0, 10, 10)]
        seq.append(dict(name=name, label=label, _lines=ids, bbox=[min(b[0] for b in q), min(b[1] for b in q), max(b[2] for b in q), max(b[3] for b in q)]))
    return seq, lines


def column(x0, x1, y0, n, pitch=22, h=18, last=0.6):
    """`n` lines of a paragraph, all but the last across the whole column."""
    return [(x0, y0 + k * pitch, x1 if k < n - 1 or n == 1 else x0 + last * (x1 - x0), y0 + k * pitch + h) for k in range(n)]


def names(seq):
    return [b["name"] for b in seq]


def settled(*blocks):
    seq, lines = page(*blocks)
    settle_order(seq, lambda i: lines[i])
    return names(seq)


# ---------------------------------------------------------------- the lower of two neighbours read first
def test_a_heading_read_after_its_text_goes_before_it():
    assert settled(("text", "text", column(324, 569, 200, 9)), ("head", "paragraph_title", [(392, 181, 503, 199)])) == ["head", "text"]


def test_words_of_a_list_read_out_of_turn_go_top_down():
    word = lambda n, y: (n, "text", [(35, y, 140 + 10 * int(n), y + 40)])
    assert settled(word("1", 0), word("4", 150), word("3", 100), word("2", 50), word("5", 200)) == list("12345")


def test_paragraphs_read_from_the_bottom_up_go_top_down():
    par = lambda n: (str(n), "text", column(80, 320, 100 * n, 4))          # 84 high, 16 apart
    assert settled(par(3), par(2), par(1)) == list("123")
    assert settled(par(4), par(3), par(2), par(1)) == list("1234")


@pytest.mark.parametrize("below, above", [
    (("a", "text", column(80, 320, 400, 4)), ("b", "text", column(330, 570, 100, 4))),               # another column
    (("a", "text", column(80, 320, 400, 4)), ("b", "text", column(80, 320, 100, 4))),                # far apart
    (("a", "text", column(80, 320, 190, 4)), ("b", "text", column(270, 330, 166, 1))),               # a scrap at the edge
    (("a", "text", [(40, 60, 90, 78)]), ("b", "text", [(20, 36, 60, 54)])),                          # steps of a stair
    (("a", "text", column(80, 320, 190, 4)), ("b", "aside_text", column(80, 320, 166, 1))),          # not body text
    (("a", "table", column(80, 320, 190, 4)), ("b", "text", column(80, 320, 166, 1))),               # a title above its table
])
def test_what_is_not_the_line_above_in_the_same_column_stays(below, above):
    assert settled(below, above) == ["a", "b"]


# ---------------------------------------------------------------- a column left half-way
def two_columns(gap=26, right_x0=324, right_x1=569, n=(8, 8, 8, 8), wide=None):
    left, right = (77, 322), (right_x0, right_x1)
    foot = 100 + 22 * (max(n[:2]) - 1) + 18
    blocks = [("L1", "text", column(*left, 100, n[0])), ("R1", "text", column(*right, 100, n[1])),
              ("L2", "text", column(*left, foot + gap, n[2])), ("R2", "text", column(*right, foot + gap, n[3]))]
    return blocks[:2] + ([wide] if wide else []) + blocks[2:]


def test_columns_of_running_text_are_read_one_after_the_other():
    assert settled(*two_columns()) == ["L1", "L2", "R1", "R2"]


def test_columns_with_headings_keep_them_with_their_text():
    left, right = (77, 322), (324, 569)
    blocks = [("L1", "text", column(*left, 88, 13)), ("hR1", "paragraph_title", [(331, 102, 561, 120)]), ("R1", "text", column(*right, 124, 11)),
              ("hL2", "paragraph_title", [(86, 386, 308, 404)]), ("L2", "text", column(*left, 418, 8)),
              ("hR2", "paragraph_title", [(344, 386, 516, 404)]), ("R2", "text", column(*right, 410, 16))]
    assert settled(*blocks) == ["L1", "hL2", "L2", "hR1", "R1", "hR2", "R2"]


@pytest.mark.parametrize("blocks", [
    two_columns(gap=60),                                                        # a wide space: two rows of the page
    two_columns(n=(4, 4, 4, 4)),                                                # short pieces: cards or a form
    two_columns(n=(8, 3, 8, 3)),                                                # the right one ends long before the left
    two_columns(right_x1=420),                                                  # a narrow column: notes beside the text
    two_columns(gap=60, wide=("head", "paragraph_title", [(77, 290, 569, 310)])),
    two_columns(wide=("fig", "chart", [(324, 280, 569, 290)])),
])
def test_columns_stay_where_the_page_reads_in_rows(blocks):
    assert settled(*blocks) == [b[0] for b in blocks]


def test_two_narrow_columns_beside_a_wide_one_are_not_one_column():
    foot = 100 + 22 * 7 + 18
    blocks = [("L1", "text", column(77, 322, 100, 8)), ("R1", "text", column(330, 440, 100, 8)), ("L2", "text", column(77, 322, foot + 26, 8)),
              ("R2", "text", column(450, 560, foot + 26, 8))]
    assert settled(*blocks) == ["L1", "R1", "L2", "R2"]


def test_columns_already_read_to_their_end_stay():
    a, b, c, d = two_columns()
    assert settled(a, c, b, d) == ["L1", "L2", "R1", "R2"]


# ---------------------------------------------------------------- headings in the margin
def margin_page(label="aside_text", tall=False):
    note = lambda n, y, x1=130: (n, label, [(0, y, 12, y + 120) if tall else (0, y, x1, y + 30)])
    return [note("n1", 142), note("n2", 306), note("n2b", 340), ("p0", "text", column(133, 555, 20, 3, 40, 30)),
            ("p1", "text", column(133, 555, 145, 4, 40, 30)), ("p2", "text", column(133, 555, 308, 4, 40, 30))]


def test_margin_headings_go_before_their_paragraphs():
    assert settled(*margin_page()) == ["p0", "n1", "p1", "n2", "n2b", "p2"]


@pytest.mark.parametrize("blocks", [
    margin_page(tall=True)[:2] + margin_page()[3:],                              # printed up the side of the page
    margin_page()[:1] + [("n2", "aside_text", [(0, 700, 130, 730)])] + margin_page()[3:],     # level with nothing
    margin_page()[:1] + margin_page()[3:],                                       # a single note says nothing of a habit
    margin_page() + [(f"q{x}", "text", column(x, x + 200, 342, 4, 40, 30)) for x in (600, 900)],   # level with two
])
def test_margin_text_whose_paragraphs_are_not_clear_stays(blocks):
    assert settled(*blocks) == [b[0] for b in blocks]


# ---------------------------------------------------------------- two-tier paired header/address blocks
def paired_header_blocks():
    return [
        ("L1", "text", [(40, 200, 340, 240)]),
        ("R1", "text", [(620, 200, 920, 240)]),
        ("Date", "text", [(1000, 190, 1200, 230)]),
        ("L2", "text", [(40, 290, 420, 340)]),
        ("R2", "text", [(620, 290, 1020, 330)]),
    ]


def test_paired_header_columns_are_finished_before_right_column():
    seq, lines = page(*paired_header_blocks())
    assert settle_order(seq, lambda i: lines[i]) > 0
    assert names(seq) == ["Date", "L1", "L2", "R1", "R2"]
    assert settle_order(seq, lambda i: lines[i]) == 0


def test_paired_header_columns_without_r2_or_with_numeric_block_stay():
    seq, lines = page(*paired_header_blocks()[:-1])
    assert settle_order(seq, lambda i: lines[i]) == 0
    assert names(seq) == ["L1", "R1", "Date", "L2"]

    seq2, lines2 = page(*paired_header_blocks())
    assert settle_order(seq2, lambda i: lines2[i], figure_block=lambda b: b["name"] == "R1") == 0
    assert names(seq2) == ["L1", "R1", "Date", "L2", "R2"]


def test_paired_heading_value_rows_stay_in_reading_order():
    kv_rows = [
        ("K1", "paragraph_title", [(190, 140, 330, 180)]),
        ("V1", "text", [(410, 140, 1050, 260)]),
        ("K2", "paragraph_title", [(190, 280, 345, 315)]),
        ("V2", "text", [(410, 280, 820, 395)]),
    ]
    seq, lines = page(*kv_rows)
    assert settle_order(seq, lambda i: lines[i]) == 0
    assert names(seq) == ["K1", "V1", "K2", "V2"]


def test_split_masthead_rejoins_left_header_and_vision_footnote_before_far_right_box():
    masthead = [
        ("L1", "header", [(185, 232, 1332, 367)]),
        ("R1", "header", [(2084, 230, 2784, 395)]),
        ("L2", "vision_footnote", [(170, 374, 2246, 476)]),
    ]
    seq, lines = page(*masthead)
    assert settle_order(seq, lambda i: lines[i]) > 0
    assert names(seq) == ["L1", "L2", "R1"]
    assert settle_order(seq, lambda i: lines[i]) == 0

    # A full-width footer below R1 must NOT be pulled ahead of R1
    non_masthead = [
        ("L1", "header", [(185, 232, 1332, 367)]),
        ("R1", "header", [(2084, 230, 2784, 395)]),
        ("Below", "vision_footnote", [(170, 420, 2600, 490)]),
    ]
    seq2, lines2 = page(*non_masthead)
    assert settle_order(seq2, lambda i: lines2[i]) == 0
    assert names(seq2) == ["L1", "R1", "Below"]


def test_attach_table_footnotes_reattaches_source_under_left_table():
    blocks = [
        ("T", "table", [(107, 430, 481, 560)]),
        ("R", "paragraph_title", [(652, 47, 1067, 81)]),
        ("F", "vision_footnote", [(114, 565, 267, 582)]),
    ]
    seq, lines = page(*blocks)
    assert settle_order(seq, lambda i: lines[i]) == 1
    assert names(seq) == ["T", "F", "R"]
    assert settle_order(seq, lambda i: lines[i]) == 0

    # Negative test: intervening block overlapping horizontally with T must stay between T and F
    overlapping = [
        ("T", "table", [(107, 430, 481, 560)]),
        ("Mid", "paragraph_title", [(200, 561, 600, 575)]),
        ("F", "vision_footnote", [(114, 580, 267, 597)]),
    ]
    seq2, lines2 = page(*overlapping)
    assert settle_order(seq2, lambda i: lines2[i]) == 0
    assert names(seq2) == ["T", "Mid", "F"]

    # Negative test: full-width shared footnote spanning two side-by-side charts must NOT move between them
    shared_fn = [
        ("C1", "chart", [(26, 120, 356, 369)]),
        ("C2", "chart", [(381, 118, 726, 371)]),
        ("FN", "vision_footnote", [(24, 385, 766, 458)]),
    ]
    seq3, lines3 = page(*shared_fn)
    assert settle_order(seq3, lambda i: lines3[i]) == 0
    assert names(seq3) == ["C1", "C2", "FN"]

    # Idempotency regression (Carbon review): attach_table_footnotes runs before finish_paired_columns
    idemp = [
        ("T", "table", [(40, 100, 300, 280)]),
        ("R1", "text", [(360, 295, 620, 325)]),
        ("F1", "vision_footnote", [(45, 295, 280, 325)]),
        ("L2", "text", [(45, 340, 280, 380)]),
        ("R2", "text", [(360, 340, 620, 380)]),
    ]
    seq4, lines4 = page(*idemp)
    assert settle_order(seq4, lambda i: lines4[i]) > 0
    assert names(seq4) == ["T", "F1", "L2", "R1", "R2"]
    assert settle_order(seq4, lambda i: lines4[i]) == 0


def test_promote_top_title_moves_late_top_band_doc_title_beside_top_block():
    blocks = [
        ("TopL", "vision_footnote", [(60, 115, 800, 260)]),
        ("Img1", "image", [(55, 290, 800, 1120)]),
        ("Mid1", "vision_footnote", [(260, 1160, 580, 1430)]),
        ("Img2", "image", [(840, 100, 1770, 845)]),
        ("Mid2", "paragraph_title", [(40, 1475, 775, 1655)]),
        ("Title", "doc_title", [(1800, 85, 2600, 250)]),
        ("Body", "text", [(35, 1705, 1585, 1940)]),
    ]
    seq, lines = page(*blocks)
    assert settle_order(seq, lambda i: lines[i]) == 1
    assert names(seq) == ["TopL", "Title", "Img1", "Mid1", "Img2", "Mid2", "Body"]
    assert settle_order(seq, lambda i: lines[i]) == 0

    # Negative: Title to the left of TopL places before TopL
    left_blocks = [
        ("TopR", "vision_footnote", [(1800, 115, 2600, 260)]),
        ("Img1", "image", [(55, 290, 800, 1120)]),
        ("Mid1", "text", [(260, 1160, 580, 1430)]),
        ("Title", "doc_title", [(60, 85, 800, 250)]),
    ]
    seq_l, lines_l = page(*left_blocks)
    assert settle_order(seq_l, lambda i: lines_l[i]) == 1
    assert names(seq_l) == ["Title", "TopR", "Img1", "Mid1"]
    assert settle_order(seq_l, lambda i: lines_l[i]) == 0

    # Negative: mid-page doc_title (not at top) stays
    mid_page = [
        ("Head", "header", [(60, 20, 800, 70)]),
        ("TopL", "text", [(60, 500, 800, 620)]),
        ("Mid1", "text", [(60, 1200, 800, 1320)]),
        ("Title", "doc_title", [(1800, 500, 2600, 620)]),
    ]
    seq2, lines2 = page(*mid_page)
    assert settle_order(seq2, lambda i: lines2[i]) == 0
    assert names(seq2) == ["Head", "TopL", "Mid1", "Title"]

    # Negative: no deep jump in between -> stays
    no_jump = [
        ("TopL", "vision_footnote", [(60, 115, 800, 260)]),
        ("Img1", "image", [(840, 100, 1770, 845)]),
        ("Title", "doc_title", [(1800, 85, 2600, 250)]),
    ]
    seq3, lines3 = page(*no_jump)
    assert settle_order(seq3, lambda i: lines3[i]) == 0
    assert names(seq3) == ["TopL", "Img1", "Title"]

    # Negative: regular text block (not doc_title) stays
    not_title = [(n, "text" if n == "Title" else lbl, bx) for n, lbl, bx in blocks]
    seq4, lines4 = page(*not_title)
    assert settle_order(seq4, lambda i: lines4[i]) == 0
    assert names(seq4) == [b[0] for b in not_title]

    # Negative: right-column doc_title with text directly underneath stays with its column
    two_col_r = [
        ("L_title", "text", [(60, 100, 400, 140)]),
        ("L_p1", "text", [(60, 200, 400, 320)]),
        ("L_p2", "text", [(60, 350, 400, 500)]),
        ("R_title", "doc_title", [(460, 100, 800, 140)]),
        ("R_p1", "text", [(460, 160, 800, 320)]),
    ]
    seq5, lines5 = page(*two_col_r)
    assert settle_order(seq5, lambda i: lines5[i]) == 0
    assert names(seq5) == [b[0] for b in two_col_r]

    # Idempotency regression (Carbon review): table + footnote + far-right top doc_title
    tbl_fn = [
        ("T", "table", [(40, 100, 500, 500)]),
        ("F", "vision_footnote", [(45, 515, 480, 555)]),
        ("Title", "doc_title", [(900, 100, 1600, 200)]),
    ]
    seq6, lines6 = page(*tbl_fn)
    assert settle_order(seq6, lambda i: lines6[i]) == 0
    assert names(seq6) == ["T", "F", "Title"]

    # Idempotency regression (Carbon review): paired columns with R1 doc_title
    paired_dt = [
        ("L1", "text", [(40, 100, 300, 182)]),
        ("R1", "doc_title", [(420, 100, 700, 138)]),
        ("L2", "text", [(40, 310, 300, 350)]),
        ("R2", "text", [(420, 275, 700, 315)]),
    ]
    seq7, lines7 = page(*paired_dt)
    assert settle_order(seq7, lambda i: lines7[i]) >= 1
    assert settle_order(seq7, lambda i: lines7[i]) == 0

    # Idempotency regression (Carbon review): UnderTitle + TopR + Deep + Title
    under_t = [
        ("UnderTitle", "text", [(60, 150, 300, 190)]),
        ("TopR", "header", [(600, 100, 900, 140)]),
        ("Deep", "text", [(60, 400, 300, 440)]),
        ("Title", "doc_title", [(60, 100, 300, 140)]),
    ]
    seq8, lines8 = page(*under_t)
    settle_order(seq8, lambda i: lines8[i])
    assert settle_order(seq8, lambda i: lines8[i]) == 0


# ---------------------------------------------------------------- in general
def test_no_block_is_lost_and_a_second_pass_changes_nothing():
    for blocks in (two_columns(), margin_page(), two_columns(gap=60)):
        seq, lines = page(*blocks)
        before = copy.deepcopy(seq)
        settle_order(seq, lambda i: lines[i])
        once = names(seq)
        assert sorted(once) == sorted(names(before)) and all(b in before for b in seq)
        assert settle_order(seq, lambda i: lines[i]) == 0 and names(seq) == once


def test_pages_without_text_lines():
    for blocks in ([], [("fig", "image", [])], [("fig", "image", []), ("t", "text", [(0, 0, 50, 10)])]):
        seq, lines = page(*blocks)
        assert settle_order(seq, lambda i: lines[i]) == 0 and names(seq) == [b[0] for b in blocks]


def test_option_is_on_by_default_and_the_command_line_turns_it_off(monkeypatch, tmp_path):
    import aksonocr_lite

    assert Config().settle_order
    seen = {}

    class Stop(Exception):
        pass

    def load(**kw):
        seen.update(kw)
        raise Stop

    monkeypatch.setattr(aksonocr_lite, "load", load)
    for args, want in (([], True), (["--no-settle-order"], False)):
        with pytest.raises(Stop):
            main([str(tmp_path / "x.png"), "-o", str(tmp_path), *args])
        assert seen["settle_order"] is want
