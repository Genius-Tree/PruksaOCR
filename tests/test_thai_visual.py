"""The optional visual verifier may only select supported, uncertain CTC runner-ups."""
from pathlib import Path

import numpy as np
import pytest

from aksonocr_lite import Config
from aksonocr_lite.audit import CTCAnalyzer, materialize_line_audit
from aksonocr_lite.rec import Recognizer
from aksonocr_lite.thai_visual import BASES, MARKS, ThaiVisual, alternatives, features, peaks, windows

MODEL = Path(__file__).resolve().parents[1] / "eval" / "thai_visual_v1.npz"


def test_shape_and_finite_features_even_at_padded_edges():
    assert Config().thai_visual_path is None
    x = np.broadcast_to(np.arange(12, dtype=np.float32), (3, 48, 12))
    crops = windows(x, [0, 2], 16, 4)
    assert crops.shape == (2, 48, 24)
    assert crops[:, 0, 12].tolist() == [2, 10]
    assert crops.min() == 0 and crops.max() == 11
    blank = np.zeros_like(crops)
    assert features(blank).shape == (2, 264)
    assert np.isfinite(features(blank)).all()
    assert np.allclose(features(crops[:1]), features(crops)[:1])
    bases, marks = ThaiVisual(MODEL).logits(crops)
    assert bases.shape == (2, len(BASES))
    assert marks.shape == (2, len(MARKS))


def test_cluster_pairs_and_ctc_peaks():
    assert alternatives("ติ", "ดิ") == (0, BASES.index("ต"), BASES.index("ด"))
    assert alternatives("ก่", "ก้") == (1, MARKS.index("่"), MARKS.index("้"))
    for pair in (("ติ", "ด้"), ("ด", "น"), ("", "่"), ("ก", "ก"), ("๙", "๔"), ("1", "I"), (",", ".")):
        assert alternatives(*pair) is None
    ids = np.array([0, 1, 1, 0, 1, 2, 2])
    assert list(peaks(ids, np.array([1, .7, .9, 1, .8, .8, .5]))) == [2, 4, 5]
    assert list(peaks(ids[:0], ids[:0])) == []


def test_preserve_mark_roles_and_stacked_marks():
    for first, second in (("กุ", "กู"), ("กิ", "กี"), ("กี่", "กี้"), ("กั้", "กี้")):
        assert alternatives(first, second) == (1, MARKS.index(first[1:]), MARKS.index(second[1:]))
    assert alternatives("ตั้", "ดั้")[0] == 0
    for first, second in (("ก", "กิ"), ("ก", "ก้"), ("กิ", "ก่"), ("กั", "ก็"),
                          ("กี่", "กี"), ("กี้", "ก้"), ("กั่", "กี้"), ("ก์", "ก่"),
                          ("กิ", "กา"), ("ก", "กำ"), ("เก", "แก"), ("ดั้", "ตี่")):
        assert alternatives(first, second) is None
        assert alternatives(second, first) is None


def test_all_supported_suffix_pairs_change_only_one_existing_vowel_or_tone():
    for left in MARKS:
        for right in MARKS:
            proposal = alternatives("ก" + left, "ก" + right)
            differences = [(a, b) for a, b in zip(left, right) if a != b]
            allowed = (len(left) == len(right) and len(differences) == 1
                       and any(set(differences[0]) <= group
                               for group in (set("ัิีึืุู"), set("่้๊๋"))))
            assert bool(proposal) == allowed, (left, right)


def test_bad_weights_rejected(tmp_path):
    path = tmp_path / "wrong.npz"
    np.savez(path, bases="bad", marks=MARKS)
    with pytest.raises(ValueError, match="alphabet"):
        ThaiVisual(path)


class _Evidence(ThaiVisual):
    def __init__(self, evidence=10.0):
        self.evidence = evidence

    def logits(self, patches):
        base = np.zeros((len(patches), len(BASES)))
        base[:, BASES.index("ด")] = self.evidence
        marks = np.zeros((len(patches), len(MARKS)))
        marks[:, MARKS.index("้")] = self.evidence
        return base, marks


def test_even_strong_evidence_cannot_introduce_or_drop_marks_in_a_mixed_line():
    # The last substitution is valid. Other tokens must stay intact, even
    # when they have confident visual support for an unsupported runner-up.
    chars = ["", "ก", "ก้", "กี", "กี้", "ก่", "ต", "ด"]
    p = np.zeros((5, len(chars)), dtype=np.float32)
    for row, (first, second) in enumerate([(1, 2), (4, 2), (3, 2), (5, 2), (6, 7)]):
        p[row, first], p[row, second] = .51, .49
    x = np.zeros((3, 48, 32), dtype=np.float32)
    result = _Evidence(1000).propose(x, 32, 5, p, p.argmax(1), p.max(1), chars)
    assert result == "กกี้กีก้ด"


def test_wikisource_raw_output_check_rejects_role_changes():
    from eval.bench_thai_wikisource import check_substitutions

    assert check_substitutions("ติ น่ กิ ๑", "ดิ น้ กี ๑") == {"base": 1, "tone": 1, "vowel": 1}
    for a, b in (("กุ", "ก"), ("ก", "กิ"), ("กี่", "กี"), ("กิ", "ก่"),
                 ("กิด", "กดิ"), ("กุ๊", "กู์"), ("๙", "9")):
        with pytest.raises(ValueError):
            check_substitutions(a, b)


def test_wikisource_bootstrap_keeps_pages_of_a_book_together():
    from eval.bench_thai_wikisource import compare

    a = np.array([.1, .2, .5])
    b = np.array([.2, .2, .3])
    result = compare(a, b, np.array([0, 0, 1]), 2)
    assert result["better"] == result["worse"] == result["same_cer"] == 1
    assert result["delta_pp"] == pytest.approx(10 / 3)
    assert result["equal_book_delta_pp"] == pytest.approx(7.5)
    assert result["ci95_pp"] == pytest.approx([-5, 20])


def test_only_runner_up_can_win_and_scores_stay_intact():
    chars = ["", "ต", "ด", "ค", "ก่", "ก้", "๑", "1"]
    p = np.zeros((7, len(chars)), dtype=np.float32)
    for row, (a, b, prob) in enumerate([(1, 2, .6), (0, 1, 1), (1, 2, .95), (4, 5, .51),
                                          (6, 7, .55), (1, 3, .52), (0, 2, .51)]):
        p[row, a], p[row, b] = prob, 1 - prob
    p[5, 2], p[5, 3] = .20, .28
    before = p.copy()
    args = (np.zeros((3, 48, 28), np.float32), 28, 7, p, p.argmax(1), p.max(1), chars)
    assert _Evidence().propose(*args) == "ดตก้๑ต"
    assert _Evidence(1).propose(*args) is None
    np.testing.assert_array_equal(p, before)


class _Session:
    def run(self, _, feed):
        return [np.array([[[0., .6, .4, 0.]]], dtype=np.float32)]


class _LM:
    def __init__(self, change=None, penalty=False):
        self.change = change
        self.penalty = penalty

    def __call__(self, p):
        return self.change

    def oov(self, text):
        return int(self.penalty and text == "ด")


def test_visual_audit_and_language_guards():
    rec = Recognizer.__new__(Recognizer)
    rec.sess, rec.input, rec.chars = _Session(), "x", ["", "ต", "ด", "ค"]
    rec.gpu, rec.bucket, rec.budget = False, 1, 3000000
    rec.rescorer, rec.analyzer = _LM(), CTCAnalyzer(rec.chars)
    crops = [np.zeros((48, 48), np.uint8)]
    assert rec._run(crops)[0][0] == "ต"
    rec.visual = _Evidence()
    text, _, conf, raw = rec._run(crops, want_audit=True)[0]
    assert text == "ด" and conf == pytest.approx(.6)
    audit = materialize_line_audit(raw, [[0, 0], [48, 0], [48, 48], [0, 48]], 0)
    span = next(s for s in audit.spans if s.kind == "visual_rescored")
    assert span.text == "ด" and span.candidates[0][0] == "ต"
    rec.rescorer = _LM("ค")
    assert rec._run(crops)[0][0] == "ค"
    rec.rescorer = _LM(penalty=True)
    assert rec._run(crops)[0][0] == "ต"


class _Context:
    start = ""
    min_thai = 4

    def __init__(self, scores, blocked=()):
        self.lm = self
        self.scores, self.blocked = scores, blocked

    def logp(self, history, text):
        return self.scores.get(text, 0.), history

    def oov(self, text):
        return int(text in self.blocked)


def test_real_weights_cannot_run_without_language_confirmation():
    real = MODEL.with_name("thai_visual_real.npz")
    with pytest.raises(ValueError, match="language model"):
        ThaiVisual(real)
    assert ThaiVisual(real, _Context({})).require_lm
    assert not ThaiVisual(MODEL, _Context({})).require_lm


def _propose_with_context(scores, blocked=(), evidence=20., consonants_only=False, with_margin=False):
    # Only ต -> ด and ก่ -> ก้ are valid. Never add ้ or remove ี.
    chars = ["", "ก", "ก้", "กี้", "ต", "ด", "ก่"]
    p = np.zeros((4, len(chars)), dtype=np.float32)
    for row, (a, b) in enumerate([(1, 2), (3, 2), (4, 5), (6, 2)]):
        p[row, a], p[row, b] = .9, .1
    verifier = _Evidence(evidence)
    verifier.consonants_only = consonants_only
    verifier.require_lm = True
    verifier.rescorer = _Context(scores, blocked)
    x = np.zeros((3, 48, 32), np.float32)
    return verifier.propose(x, 32, 4, p, p.argmax(1), p.max(1), chars, with_margin=with_margin)


def test_repeat_margin_uses_weaker_surplus_on_the_winning_candidate():
    base, tone = "กกี้ดก่", "กกี้ตก้"
    for lm_gain, image_gain in ((8, 3), (3, 8)):
        trial, margin = _propose_with_context({base: lm_gain, tone: 30}, evidence=image_gain,
                                              consonants_only=True, with_margin=True)
        assert trial == base
        assert margin == pytest.approx(3 - np.log(9))
    assert _propose_with_context({base: 1}, with_margin=True) is None


def test_real_mode_needs_both_signals_and_selects_one_best_supported_edit():
    base, tone = "กกี้ดก่", "กกี้ตก้"
    scores = {base: 5, tone: 8, "ก้กี้ตก่": 100, "กก้ตก่": 200}
    assert _propose_with_context(scores) == tone
    assert _propose_with_context(scores, blocked=[tone]) == base
    assert _propose_with_context(scores, blocked=[base, tone]) is None
    assert _propose_with_context(scores, evidence=1.) is None
    assert _propose_with_context({base: 2.1, tone: -10.}) is None  # below log(.9/.1)
    assert _propose_with_context({}) is None


def test_consonant_only_filters_marks_before_lm_ranking():
    base, tone = "กกี้ดก่", "กกี้ตก้"
    scores = {base: 5, tone: 8}
    assert _propose_with_context(scores) == tone
    assert _propose_with_context(scores, consonants_only=True) == base
    assert _propose_with_context(scores, blocked=[base], consonants_only=True) is None
    assert _propose_with_context({tone: 100}, consonants_only=True) is None


def test_consonant_only_keeps_even_stacked_marks_and_vetoes_vowel_changes():
    verifier = ThaiVisual(MODEL.with_name("thai_visual_real.npz"),
                          _Context({"ดั้กีณา": 10, "ตั้กิณา": 20}), consonants_only=True)
    chars = ["", "ตั้", "ดั้", "กี", "กิ", "ณ", "า"]
    p = np.zeros((4, len(chars)), np.float32)
    p[0, 1:3] = p[1, 3:5] = [.6, .4]
    p[2, 5] = p[3, 6] = 1.

    def logits(patches):
        assert len(patches) == 1  # the vowel proposal must not reach the visual classifier
        return _Evidence().logits(patches)

    verifier.logits = logits
    args = (np.zeros((3, 48, 32), np.float32), 32, 4, p, p.argmax(1), p.max(1), chars)
    assert verifier.propose(*args) == "ดั้กีณา"


def test_consonant_config_requires_model_and_preserves_default():
    assert not Config().thai_consonants_only
    with pytest.raises(ValueError, match="thai_visual_path"):
        Config(thai_consonants_only=True)


def test_consonant_raw_check_rejects_even_same_length_marks():
    from eval.bench_thai_consonants import consonant_edits

    assert consonant_edits("ตั้ เลข ๓", "ดั้ เลข ๓") == 1
    for source, changed in (("กี", "กิ"), ("กี่", "กี้"), ("บุ", "บู"), ("เก", "แก"),
                            ("ตา", "ด"), ("ดำ", "ดา"), ("กุข", "กขุ"), ("ก่", "ข่")):
        with pytest.raises(ValueError):
            consonant_edits(source, changed)


def test_real_alignment_needs_six_unique_neighbors_and_preserves_clusters():
    from eval.train_thai_real import indexed_reference, labels_for, reference_clusters

    assert reference_clusters("กำ กี้ น่ำ") == ["กำ", "กี้", "น่ำ"]
    tokens = reference_clusters("กขค ซื่ อจฉ")
    reference = "กขคชื่อจฉ"
    assert labels_for(tokens, indexed_reference(reference))[3] == "ชื่"
    for ambiguous in (reference * 2, "กขคชื่อจย", "กขคชื่อจฉ กขคซื่อจฉ"):
        assert labels_for(tokens, indexed_reference(ambiguous))[3] is None
    assert not any(labels_for(tokens[:6], indexed_reference(reference)))


def test_real_book_partitions_reject_duplicate_transcripts():
    from eval.train_thai_real import split_books

    rows = [{"book": f"Book {i}.pdf", "reference": str(i)} for i in range(10)]
    rows.append({"book": "Book 0 (2).pdf", "reference": "more"})
    parts = split_books(rows)
    assert all((rows[0] in group) == (rows[-1] in group) for group in parts.values())
    parts["train"][0]["reference"] = " " + parts["dev"][0]["reference"]
    with pytest.raises(ValueError, match="transcription"):
        split_books(rows)
