"""Exercise name protection without requiring downloads or optional Thai data."""
from types import SimpleNamespace

import pytest

from aksonocr_lite import Config
from aksonocr_lite.thai_names import ContextThaiWords


def words(ner=None, names=()):
    w = ContextThaiWords.__new__(ContextThaiWords)
    w.function_words = {"แต่", "ก่อน", "แล้ว", "นั้น"}
    w.names = set(names)
    w.max_name = 41
    w.ner = SimpleNamespace(get_ner=ner or (lambda t: [(t, "NN", "O")]))
    return w


def test_configuration_requires_visual_and_lm_and_keeps_default_off():
    assert not Config().thai_context_names
    cfg = Config(thai_context_names=True, thai_visual_path="weights")
    assert cfg.thai_repeat_bonus and cfg.thai_consonants_only and cfg.lm
    for args in ({}, dict(thai_visual_path="weights", lm=False), dict(thai_visual_path="w", thai_repeat=True)):
        with pytest.raises(ValueError):
            Config(thai_context_names=True, **args)


def test_pronoun_is_not_a_title_but_does_not_hide_another_title():
    w = words()
    assert not w.blocks_edit("ขดีใด", "บดีใด", 0, 3, "ข้าพเจ้ามอบให้เสนา")
    for prefix in ("เจ้า", "ข้าพเจ้าพบเจ้า", "ข้าพเจ้าพบพระครู", "ข้าพเจ้าอยู่ที่สถานี", "ในคลอง"):
        assert w.blocks_edit("เจ็คตน", "เจ็ดตน", 0, 4, prefix)


@pytest.mark.parametrize("cue", ["แซ่", "พระนาม", "กรมหมื่น", "โรงแรม", "ม.ร.ว.", "นคร", "สำนักพิมพ์"])
def test_other_titles_and_location_cues_block_edits_and_witnesses(cue):
    w = words()
    assert w.blocks_edit("แลงทอง", "แสงทอง", 0, 3, cue)
    assert w.protected("แสงทอง", 0, 3, cue)


@pytest.mark.parametrize("name", ["แลงทอง", "แสงทอง"])
def test_dictionary_name_covering_part_of_a_line_or_two_lines(name):
    w = words(names=[name])
    assert w.blocks_edit("แลงทอง", "แสงทอง", 0, 3)
    assert w.protected("ทองดี", 0, 3, name[:3])


OLD = "หลักฐาน แค่ ก่อน แล้ว นั้น"
NEW = OLD.replace("แค่", "แต่")
START = OLD.index("แค่")


def broad(text):
    if " " not in text:
        return [(text, "NN", "O")]
    return [(t, "NN", "B-PERSON" if not i else "I-PERSON")
            for i, t in enumerate(["หลักฐาน", " ", text[START:START + 3], " ", "ก่อน", " ", "แล้ว", " ", "นั้น"])]


def test_only_an_overlong_person_tag_with_a_clean_second_view_can_be_reconsidered():
    w = words(broad)
    assert not w.blocks_edit(OLD, NEW, START, START + 3)
    assert w.protected(NEW, START, START + 3)  # cannot certify a second line
    assert w.blocks_edit(OLD, NEW, START, START + 3, "นาย")
    assert w.blocks_edit(OLD, NEW.replace("แต่", "แด่"), START, START + 3)
    assert words(broad, ["แค่"]).blocks_edit(OLD, NEW, START, START + 3)


@pytest.mark.parametrize("tag", ["B-PERSON", "I-LOCATION", "I-ORGANIZATION", "B-TIME"])
def test_never_discount_a_specific_tag_or_a_broken_alignment(tag):
    def ner(text):
        result = broad(text)
        if text == NEW:
            result[2] = ("แต่", "NN", tag)
        return result

    assert words(ner).blocks_edit(OLD, NEW, START, START + 3)
    assert words(lambda t: [(t[1:], "NN", "O")]).blocks_edit(OLD, NEW, START, START + 3)


def test_compact_view_requires_a_clean_tag_on_both_spellings():
    for text in (OLD, NEW):
        def ner(t):
            return [(t, "NN", "B-PERSON")] if t == text.replace(" ", "") else broad(t)
        assert words(ner).blocks_edit(OLD, NEW, START, START + 3)


def guard():
    from aksonocr_lite.thai_names import ThaiNameGuard
    w = ThaiNameGuard.__new__(ThaiNameGuard)
    w.__dict__.update(words().__dict__)
    w.common = {"ประคับประคอง", "ประดับ", "วัตถุดิบ"}
    w.spans = lambda text: [(0, len(text), text)]
    return w


def test_heading_and_number_are_protected_even_when_the_ner_is_silent():
    w = guard()
    assert w.protected("ข้างหลังภาพ", 0, 4, "๒๘")
    assert w.protected("28\nข้างหลังภาพ\nเนื้อเรื่อง", 3, 7)
    assert w.protected("หนังสือเรื่องแสงดาว", 13, 16)
    assert not w.protected("แสงดาว", 0, 3)


def test_running_heads_are_frozen_per_document_and_cannot_be_witnesses():
    def page(text, label="text"):
        return (SimpleNamespace(lines=[SimpleNamespace(text=text, bbox=[1, 2, 3, 4])],
                                blocks=[SimpleNamespace(text=text, label=label, html=None, line_ids=[0])]), {})
    w = guard()
    heading = "ความเป็นมาของแสงดาว"
    first = page(heading)
    assert not w.for_document([first]).protected(heading, 13, 16)
    scoped = w.for_document([first, page(heading)])
    assert scoped.protected(heading, 13, 16)
    assert scoped.blocks_edit(heading.replace("แสง", "แลง"), heading, 13, 16)
    assert w.for_document([page(heading, "doc_title")]).protected(heading, 13, 16)
    assert not w.for_document([page("คนละเรื่อง")]).protected(heading, 13, 16)
    assert not w.headings


def test_preserve_an_existing_compound_when_trial_segmentation_changes():
    w = guard()
    assert w.splits_word("ประคับประคอง", "ประดับประคอง", 0, len("ประดับ"))
    assert not w.splits_word("วัตถุดิน", "วัตถุดิบ", 0, len("วัตถุดิบ"))
    w.spans = lambda text: []
    assert w.splits_word("ประคับประคอง", "ประดับประคอง", 0, len("ประดับ"))


def test_clause_boundary_cannot_override_a_local_name_or_tag():
    w = guard()
    assert not w.protected("นายสุภาพ ดังนั้นควรใช้วัตถุดิบ", 22, 30)
    assert w.protected("วัตถุดิบ", 0, 8, "นายสุภาพ ดังนั้นจึงพบคุณ")
    w.ner.get_ner = lambda t: [(t, "NN", "B-LOCATION")]
    assert w.protected("วัตถุดิบ", 0, 8, "นายสุภาพ ดังนั้น")


@pytest.mark.parametrize("site", ["พระเจดีย์", "อนุสาวรีย์", "พระตำหนัก", "ปราสาท", "สะพาน"])
def test_protect_site_names_across_layout_blocks_and_noise(site):
    w = guard()
    lines = [SimpleNamespace(text=t, bbox=[1, i, 4, i + 1])
             for i, t in enumerate(["จึงได้สร้าง" + site + "ยุทธ-", "8", "•", "หัดถีขึ้นตรงที่ชนช้าง"])]
    blocks = [SimpleNamespace(label="text", text="", line_ids=ids, html=None)
              for ids in ([0], [1, 2, 3])]
    scoped = w.for_document([(SimpleNamespace(lines=lines, blocks=blocks), {})])
    assert scoped.blocks_edit(lines[3].text, "หัตถีขึ้นตรงที่ชนช้าง", 0, 5, "•")
    assert scoped.protected(lines[3].text, 0, 5)
    assert w.protected("ยุทธหัตถี", 4, 7, "ยังไม่รู้ว่า" + site)
    assert not w.protected(lines[3].text, 0, 5)
