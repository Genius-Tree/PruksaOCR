"""Ink evidence and invariants for detached closing quotation boxes."""
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from aksonocr_lite import Config, Converter
from aksonocr_lite.schema import Block, Line, Page
from aksonocr_lite.thai_quotes import QuotePair, apply_pairs, detect
from eval.bench_thai_quotes import check_quotes, verified_pairs

HOST = "ข้อความทดสอบ"
TAIL = "หลังจากนั้น"
OPEN = (20, 17, 33, 26)
CLOSE = (146, 17, 159, 26)


def sample(token="99", host=HOST, tail=TAIL, single=False):
    page_text = token+("\n" if single else " ")+host+" "+tail
    lines = [Line(token, .92, [144, 14, 162, 30], []), Line(host, .94, [31, 12, 148, 50], []),
             Line(tail, .94, [172, 12, 320, 50], [])]
    block = Block(0, "text", [12, 10, 340, 55], .98, 0, page_text, line_ids=[0, 1, 2])
    return Page(0, 350, 76, 0, False, page_text, lines, [block], {})


def ink():
    # Two identical comma strokes, rotated for the other side of the pair.
    page = np.full((76, 350), 255, np.uint8)
    hook = np.full((9, 5), 255, np.uint8)
    hook[:6, 1:3] = 0
    hook[5:, :] = 0
    for x in (20, 28):
        page[17:26, x:x+5] = hook
    for x in (146, 154):
        page[17:26, x:x+5] = hook[::-1, ::-1]
    for x in range(40, 136, 10):
        page[25:44, x:x+6] = 0
    return page


def test_report_mode_is_read_only_and_auditable():
    p = sample()
    p.audit_summary = {"total_issues": 0}
    old = deepcopy(p)
    pairs = detect(p, ink())
    assert pairs == [QuotePair(OPEN, CLOSE, 1, 0)]
    assert not apply_pairs(p, pairs)
    assert (p.lines, p.blocks, p.markdown) == (old.lines, old.blocks, old.markdown)
    assert p.audit_issues[0].kind == "thai_quote_pair"
    assert p.audit_issues[0].line_id == 1
    assert p.audit_issues[0].bbox == [20, 17, 159, 26]
    assert p.audit_summary["issues_by_kind"]["thai_quote_pair"] == 1


@pytest.mark.parametrize("token", ["1", "99", "๒", "”", "’"])
@pytest.mark.parametrize("single", [True, False])
def test_move_only_the_intact_closing_marker(token, single):
    p = sample(token, single=single)
    old = deepcopy(p)
    pairs = detect(p, np.repeat(ink()[:, :, None], 3, axis=2))
    edits = apply_pairs(p, pairs, reorder=True)
    check_quotes(old, p, edits, pairs)
    assert p.blocks[0].line_ids == [1, 0, 2]
    assert p.text == HOST+" "+token+("\n" if single else " ")+TAIL
    assert Counter(old.markdown) == Counter(p.markdown)
    assert old.lines == p.lines
    assert not apply_pairs(p, pairs, reorder=True)
    assert len(p.audit_issues) == 1


@pytest.mark.parametrize("mode", ["left", "right", "opposite", "body", "single", "buried", "previous"])
def test_two_hooks_and_body_ink_are_required(mode):
    im = ink()
    if mode == "left":
        im[:, :35] = 255
    if mode == "right":
        im[:, 145:162] = 255
    if mode == "opposite":
        im[:, 146:159] = im[:, 20:33]
    if mode == "body":
        im[:, 37:144] = 255
    if mode == "single":
        im[:, 153:160] = 255
    if mode == "buried":
        im[28:38, 146:160] = 0
    if mode == "previous":
        im[:26, :] = 255
        im[0:9, :] = ink()[17:26, :]
    assert not detect(sample(), im)


@pytest.mark.parametrize("token", ["ก", "่", "ิ", "นาง", "Thai", "๐ก", "9๎", "99๙๙"])
def test_never_relocate_text_or_marks_even_with_matching_ink(token):
    p = sample(token)
    old = deepcopy(p)
    pairs = detect(p, ink())
    assert pairs and pairs[0].marker is None
    assert not apply_pairs(p, pairs, reorder=True)
    assert p.lines == old.lines and p.markdown == old.markdown


@pytest.mark.parametrize("host,tail", [("อารยประเทศ", TAIL), ("นายสมชาย", "ใจดี"),
                                        ("พระที่นังทรงปืนซ้ายขวา", TAIL), ("พระทันงใหม่", TAIL),
                                        ("พระที่ทรงปืนซ้ายขวา", TAIL),
                                        ("จังหวัด", "นครนายก"), ("แยกเ", "ป็น"), (HOST, "้ข้อความ")])
def test_preserve_possible_names_and_split_vowels(host, tail):
    p = sample(host=host, tail=tail)
    old = deepcopy(p)
    pairs = detect(p, ink())
    assert pairs and not apply_pairs(p, pairs, reorder=True)
    assert p.markdown == old.markdown and p.blocks == old.blocks


def test_naming_cue_separated_by_other_boxes_still_vetoes_movement():
    p = sample()
    p.lines.extend([Line("เรียกว่า", .9, [0, 0, 15, 30], []), Line("66", .9, [18, 15, 34, 27], [])])
    p.blocks[0].line_ids[:0] = [3, 4]
    p.markdown = p.blocks[0].text = "เรียกว่า 66 "+p.markdown
    old = deepcopy(p)
    pairs = detect(p, ink())
    assert pairs == [QuotePair(OPEN, CLOSE, 1, 0)]
    assert not apply_pairs(p, pairs, reorder=True)
    assert p.blocks == old.blocks and p.lines == old.lines


@pytest.mark.parametrize("case", ["duplicate", "table", "shared", "header", "overlap", "repeat"])
def test_ambiguous_boxes_are_only_observed(case):
    p = sample()
    if case == "duplicate":
        p.lines.append(deepcopy(p.lines[0]))
    if case == "table":
        p.blocks[0].label = "table"
    if case == "shared":
        p.blocks.append(Block(1, "title", [0, 0, 44, 30], .99, 1, "99", line_ids=[0]))
    if case == "header":
        p.markdown = "นาย\n"+p.markdown
    if case == "overlap":
        p.lines[2].bbox[0] = 148
    if case == "repeat":
        p.markdown += "\n"+p.markdown
    before = deepcopy(p)
    pairs = detect(p, ink())
    assert not apply_pairs(p, pairs, reorder=True)
    assert p.blocks == before.blocks and p.lines == before.lines


def test_coordinates_must_match_and_junk_cannot_move():
    with pytest.raises(ValueError):
        detect(sample(), ink().T)
    p = sample()
    p.lines[0].bbox[0] = float("nan")
    assert not apply_pairs(p, detect(p, ink()), reorder=True)


def test_config_and_buffered_document_keep_each_pages_evidence(monkeypatch):
    reader = object.__new__(Converter)
    reader.cfg = Config()
    reader._repeat_words = None

    def fake(image, *a, _quote_pages=None, _recoveries=None, **kw):
        p = sample()
        if _quote_pages is not None:
            _quote_pages.append(detect(p, image))
        if _recoveries is not None:
            _recoveries.append([])
        return p

    monkeypatch.setattr(reader, "_page", fake)
    assert not reader.page(ink()).audit_issues
    reader.cfg = Config(thai_quote_pairs=True)
    assert reader.page(ink()).markdown == sample().markdown
    assert reader.page(ink()).audit_issues
    reader.cfg = Config(thai_quote_order=True)
    assert reader.cfg.thai_quote_pairs
    assert not any((reader.cfg.thai_small_boxes, reader.cfg.thai_reading_order, reader.cfg.thai_ornaments,
                    reader.cfg.thai_context_names, reader.cfg.thai_recovery, reader.cfg.thai_line_segmentation))
    assert reader.page(ink()).blocks[0].line_ids == [1, 0, 2]
    reader.cfg.thai_recovery = True
    p, q = reader.document([np.full_like(ink(), 255), ink()])
    assert p.markdown == sample().markdown and q.blocks[0].line_ids == [1, 0, 2]


def test_measurement_requires_unique_pairs_and_matching_evidence():
    pair = dict(id="doc", host=1, marker=0, opening=OPEN, closing=CLOSE)
    assert verified_pairs([pair], [dict(pair, matched=True)])["correct"] == 1
    with pytest.raises(ValueError):
        verified_pairs([pair], [dict(pair, matched=True, host=2)])
    p = sample()
    old = deepcopy(p)
    edits = apply_pairs(p, detect(p, ink()), reorder=True)
    with pytest.raises(ValueError):
        check_quotes(old, p, edits, [])


@pytest.mark.parametrize("options", [{"thai_quote_adaptive": True}, {"mode": "historical"}])
def test_adaptive_is_opt_in_and_does_not_enable_reordering(options):
    assert not Config().thai_quote_adaptive
    cfg = Config(**options)
    assert cfg.thai_quote_adaptive and cfg.thai_quote_pairs and not cfg.thai_quote_order
    assert cfg.thai_regions and not cfg.thai_chart_tables
    assert not (cfg.thai_visual_path or cfg.thai_reading_order or cfg.thai_line_segmentation or cfg.thai_overlap)
    assert not (cfg.thai_ornaments or cfg.thai_small_boxes or cfg.thai_repeat or cfg.thai_recovery)


@pytest.mark.parametrize("light, dark", [(20, 33), (146, 159)])
@pytest.mark.parametrize("color", [False, True])
def test_adaptive_finds_faint_hook_without_moving_even_a_numeric_marker(light, dark, color):
    from aksonocr_lite.thai_quote_adaptive import detect_adaptive
    p = sample("99", host="คุณกุ้งอยู่ที่เชียงใหม่")
    before = deepcopy(p)
    im = ink()
    patch = im[:, light:dark]
    patch[patch == 0] = 190
    if color:
        im = np.repeat(im[:, :, None], 3, axis=2)
    original = im.copy()
    assert not detect(p, im)
    pairs = detect_adaptive(p, im)
    assert pairs == [QuotePair(OPEN, CLOSE, 1, None)]
    assert not apply_pairs(p, pairs, reorder=True)
    assert not apply_pairs(p, pairs)
    assert len(p.audit_issues) == 1
    assert (p.lines, p.blocks, p.markdown) == (before.lines, before.blocks, before.markdown)
    assert np.array_equal(im, original)


def test_adaptive_multiple_views_do_not_double_count_or_change_old_order():
    from aksonocr_lite.thai_quote_adaptive import detect_adaptive
    p = sample()
    before = deepcopy(p)
    pairs = detect_adaptive(p, ink())
    assert pairs == detect(p, ink()) == [QuotePair(OPEN, CLOSE, 1, 0)]
    assert apply_pairs(p, pairs, reorder=True) == apply_pairs(before, detect(before, ink()), reorder=True)
    assert p == before


@pytest.mark.parametrize("part", ["opening", "closing", "body", "blank"])
def test_adaptive_requires_both_quotes_and_text(part):
    from aksonocr_lite.thai_quote_adaptive import detect_adaptive
    im = ink()
    bounds = dict(opening=(0, 35), closing=(145, 165), body=(36, 140), blank=(0, 350))
    a, b = bounds[part]
    im[:, a:b] = 255
    assert not detect_adaptive(sample(), im)


def test_adaptive_wrong_orientation_and_empty_page():
    from aksonocr_lite.thai_quote_adaptive import detect_adaptive
    p = sample()
    with pytest.raises(ValueError):
        detect_adaptive(p, ink().T)
    p.lines.clear()
    assert not detect_adaptive(p, ink())


def test_pair_metric_requires_both_ends_and_one_to_one_matches():
    from eval.bench_thai_quote_adaptive import matched_indices
    p = dict(opening=OPEN, closing=CLOSE)
    assert matched_indices([[26, 152, 22]], [p, p], 840) == {0}
    assert not matched_indices([[26, 250, 22]], [p], 840)
    assert not matched_indices([[26, 152, 40]], [p], 840)
    with pytest.raises(ValueError):
        matched_indices([[26, 152, 22]]*2, [p], 840)


def test_review_distinguishes_inherited_and_additional_matches():
    from eval.bench_thai_quote_adaptive import review
    pairs = [dict(id="a", previous=True, opening=OPEN, closing=CLOSE, host=1, marker=0),
             dict(id="b", previous=False, opening=OPEN, closing=CLOSE, host=1, marker=None)]
    labels = [dict(p, matched=p["previous"]) for p in pairs]
    result = review(pairs, labels)
    assert result["latest"]["precision_pct"] == 100
    assert result["adaptive"]["precision_pct"] == 50
    assert result["additional"]["wrong"] == 1
    with pytest.raises(ValueError):
        review(pairs, labels[:1])


def test_benchmark_rejects_text_changes_before_normalization():
    from eval.bench_thai_quote_adaptive import verify
    row = dict(id="a", markdown="น้ำ", lines=["น้ำ"], order=[[0]], audit=[], pairs=[], width=840, rotation=0)
    args = ([dict(id="a")], {"a": "น้ำ"}, [row], [row])
    verify(*args, [row])
    for change in ({"markdown": "น้้ำ"}, {"lines": ["นำ"]}, {"order": []}):
        with pytest.raises(ValueError):
            verify(*args, [dict(row, **change)])
