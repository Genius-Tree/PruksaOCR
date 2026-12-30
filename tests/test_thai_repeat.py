"""Named entities and marks must never be rescued by repeated observations."""
from types import SimpleNamespace

import numpy as np
import pytest

from aksonocr_lite import Config, Converter
from aksonocr_lite.schema import Block, Line, Page
from aksonocr_lite.thai_repeat import Capture, Observation, ThaiWords, confirm

OLD = "ต้องเตรียมวัตถุดินก่อนเริ่ม"
NEW = "ต้องเตรียมวัตถุดิบก่อนเริ่ม"
PROOF = "ให้ตรวจวัตถุดิบทุกครั้ง"


class _Words(ThaiWords):
    def __init__(self):
        self.common = {"วัตถุดิบ"}
        self.names = set()
        self.ner = SimpleNamespace(get_ner=lambda t: [(t, "NN", "O")])

    def spans(self, text):
        if "วัตถุดิบ" in text:
            i = text.index("วัตถุดิบ")
            yield i, i + len("วัตถุดิบ"), "วัตถุดิบ"


def _page(*values, index=0, confidence=.99):
    lines = [Line(text, 1, [0, 0, 50, 10], [], confidence) for text, _ in values]
    text = "\n".join(line.text for line in lines)
    block = Block(0, "text", [], 1., 0., text, line_ids=list(range(len(lines))))
    page = Page(index, 64, 48, 0, False, text, lines, [block], {})
    observations = {t: Observation(new, (confidence,) * len(t)) for t, new in values}
    return page, observations


def test_requires_a_distinct_confident_original_word_even_on_later_pages():
    candidate = _page((OLD, NEW))
    assert confirm([candidate], _Words())["no_witness"] == 1
    weak = _page((PROOF, None), index=1, confidence=.94)
    assert confirm([candidate, weak], _Words())["accepted"] == 0
    proof = _page((PROOF, None), index=1)
    candidate[0].lines[0].audit = SimpleNamespace(spans=[])
    stats = confirm([candidate, proof], _Words())
    assert stats["other_page"] == stats["accepted"] == 1
    result = candidate[0]
    assert result.markdown == result.lines[0].text == result.blocks[0].text == NEW
    assert proof[0].markdown == PROOF
    assert result.audit_issues[0].candidates[0][0] == OLD
    assert "page 2" in result.audit_issues[0].message


def test_same_page_is_valid_but_self_confirmation_and_cascades_are_not():
    good = _page((OLD, NEW), (PROOF, None))
    assert confirm([good], _Words())["same_page"] == 1
    circular = _page((OLD, NEW), (PROOF, "ให้ตรวจวัตถุดินทุกครั้ง"))
    assert confirm([circular], _Words())["accepted"] == 0
    assert circular[0].lines[0].text == OLD
    duplicate = _page((OLD, NEW), (OLD, NEW), (PROOF, None))
    assert confirm([duplicate], _Words())["accepted"] == 0


@pytest.mark.parametrize("cue", ["นาย", "จังหวัด", "บริษัท", "โรงเรียน", "ตำบล", "ถนน", "สมเด็จ"])
def test_skip_person_place_and_organization_context_even_with_a_witness(cue):
    candidate = _page((cue + "วัตถุดิน", cue + "วัตถุดิบ"), (PROOF, None))
    assert confirm([candidate], _Words())["protected"] == 1
    assert candidate[0].lines[0].text == cue + "วัตถุดิน"


@pytest.mark.parametrize("bonus", [False, True])
@pytest.mark.parametrize("cue", ["เจ้า", "พระครู", "พญา", "ท่านผู้หญิง"])
def test_honorific_vetoes_even_a_high_margin_common_word_across_lines(cue, bonus):
    for candidate in (
        _page((cue + OLD, cue + NEW), (PROOF, None)),
        _page(("เรื่องของ" + cue, None), (OLD, NEW), (PROOF, None)),
    ):
        page, records = candidate
        original = page.markdown
        for obs in records.values():
            obs.margin = 100.
        assert confirm([candidate], _Words(), bonus=bonus)["protected"] == 1
        assert page.markdown == original


def test_honorific_on_another_page_cannot_certify_a_low_margin_edit():
    candidate = _page((OLD, NEW))
    candidate[1][OLD].margin = .5
    proof = _page(("เจ้า" + PROOF, None), index=1)
    assert confirm([candidate, proof], _Words(), bonus=True)["accepted"] == 0
    assert candidate[0].markdown == OLD


@pytest.mark.parametrize("protected", [OLD, NEW, PROOF])
def test_entity_at_source_target_or_evidence_vetoes_a_change(protected):
    words = _Words()
    words.ner.get_ner = lambda t: [(t, "NN", "B-LOCATION" if t == protected else "O")]
    candidate = _page((OLD, NEW), (PROOF, None))
    assert confirm([candidate], words)["accepted"] == 0
    assert candidate[0].lines[0].text == OLD


def test_final_filter_rejects_vowels_tones_reordering_and_insertions():
    for bad in ("วัตถุดีบ", "วัตถุดิ่บ", "วัตถุดบ", "วัตถุดิบ่", "วัตถุคิน", "วัตถุิดบ"):
        old, new = "ใช้" + bad, "ใช้วัตถุดิบ"
        p = _page((old, new), (PROOF, None))
        assert confirm([p], _Words())["accepted"] == 0


def test_capture_never_writes_the_proposal_or_counts_duplicate_crops():
    obs = Capture(SimpleNamespace(propose=lambda *args, with_margin: ("ดั้", 1.25)))
    args = (None, 8, 3, None, np.array([0, 1, 1]), np.array([1., .7, .98]), ["", "ตั้"])
    assert obs.propose(*args) is None
    assert obs.observations["ตั้"] == Observation("ดั้", (.98,) * 3, 1.25)
    obs.propose(*args)
    assert obs.observations["ตั้"] is None


def test_document_state_is_scoped_per_call_and_restored_after_failure():
    conv = Converter.__new__(Converter)
    conv._repeat_words = _Words()
    verifier = object()
    conv.rec = SimpleNamespace(visual=verifier)

    def read(value, index, _table_carry):
        if value == "fail":
            raise ValueError("bad page")
        page, observations = _page(value, index=index)
        conv.rec.visual.observations = observations
        return page

    conv._page = read
    doc = list(conv.document([(OLD, NEW), (PROOF, None)]))
    assert doc[0].markdown == NEW
    assert next(conv.document([(OLD, NEW)])).markdown == OLD
    assert conv.page((OLD, NEW)).markdown == OLD
    with pytest.raises(ValueError, match="bad page"):
        list(conv.document(["fail"]))
    assert conv.rec.visual is verifier


def test_repeat_config_implies_consonant_only_and_requires_lm_and_weights():
    assert Config(thai_repeat=True, thai_visual_path="weights").thai_consonants_only
    with pytest.raises(ValueError):
        Config(thai_repeat=True, lm=False, thai_visual_path="weights")
    with pytest.raises(ValueError):
        Config(thai_repeat=True)


def test_bonus_optional_and_cannot_disable_language_or_consonant_guards():
    assert not Config().thai_repeat_bonus
    assert Config(thai_repeat_bonus=True, thai_visual_path="weights").thai_consonants_only
    with pytest.raises(ValueError):
        Config(thai_repeat_bonus=True, thai_repeat=True, thai_visual_path="weights")
    with pytest.raises(ValueError):
        Config(thai_repeat_bonus=True, lm=False, thai_visual_path="weights")
    with pytest.raises(ValueError):
        Config(thai_repeat_bonus=True)


@pytest.mark.parametrize("margin,accepted", [(0., False), (.99, False), (1., False), (1.01, True)])
def test_bonus_needs_two_strong_signals_without_witness(margin, accepted):
    p, records = _page((OLD, NEW))
    records[OLD].margin = margin
    p.lines[0].audit = SimpleNamespace(spans=[])
    result = confirm([(p, records)], _Words(), bonus=True)
    assert result["without_witness"] == int(accepted)
    assert p.markdown == (NEW if accepted else OLD)
    if accepted:
        assert "without a repeated word" in p.audit_issues[0].message
        assert p.audit_issues[0].candidates[0][0] == OLD


def test_bonus_help_requires_independent_intact_evidence():
    p, records = _page((OLD, NEW))
    records[OLD].margin = .5
    weak = _page((PROOF, None), index=1, confidence=.94)
    assert confirm([(p, records), weak], _Words(), bonus=True)["accepted"] == 0
    proof = _page((PROOF, None), index=1)
    words = _Words()
    words.ner.get_ner = lambda t: [(t, "NN", "B-PERSON" if t == PROOF else "O")]
    assert confirm([(p, records), proof], words, bonus=True)["accepted"] == 0
    result = confirm([(p, records), proof], _Words(), bonus=True)
    assert result["accepted"] == result["other_page"] == result["needed_bonus"] == 1
    assert p.markdown == NEW


def test_bonus_never_overrides_protected_words_or_mark_changes():
    for a, b in ((OLD, NEW), ("บริษัท" + OLD, "บริษัท" + NEW),
                 ("ใช้วัตถุดีบ", "ใช้วัตถุดิบ"), ("ใช้วัตถุดิ่บ", "ใช้วัตถุดิบ")):
        words = _Words()
        if a == OLD:
            words.ner.get_ner = lambda t: [(t, "NN", "B-LOCATION" if t == NEW else "O")]
        p, records = _page((a, b), (PROOF, None))
        records[a].margin = 100.
        assert confirm([(p, records)], words, bonus=True)["accepted"] == 0
        assert p.lines[0].text == a
