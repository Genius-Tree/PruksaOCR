"""Regression checks for the offline PySR experiment and paired benchmark."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from eval.bench_thai_consonants import consonant_edits
from eval.bench_thai_pysr import apply_line_edit_in_page_dict, score_candidate_matrix, select_line_edit
from eval.train_thai_pysr import choose_cutoff, equation


def test_only_exported_pysr_arithmetic_is_replayed():
    x = np.array([[1., 2.], [4., -3.]])
    assert np.allclose(equation("(x1 - 0.5) * x0 + -2", x), [-.5, -16])
    for e in ("call(x1)", "x0 / x1", "x2", "x0 ** 2", "x0.foo", "x1[0]"):
        with pytest.raises(ValueError):
            equation(e, x)


def test_abstain_on_ties_and_nonfinite_scores():
    assert choose_cutoff([1, 1], [True, False])[0] is None
    assert choose_cutoff([float("inf"), 0.8, 0.2], [True, True, False])[0] == 0.8
    assert choose_cutoff([0.5, 0.4], [False, False])[0] is None


def test_pysr_and_linear_abstain_when_cutoff_is_none_or_nonfinite():
    models = {
        "variant": "fourier",
        "previous": {"cutoff": None},
        "pairs": {
            "คต": {
                "variants": {
                    "fourier": {
                        "columns": [0, 1],
                        "mean": [0.0, 0.0],
                        "std": [1.0, 1.0],
                        "symbolic": {"expression": "x0 + x1", "cutoff": None},
                        "linear": {"coef": [0.0, 1.0, 1.0], "cutoff": 1.0},
                    }
                }
            }
        },
    }
    ctx = {"models": models, "variant": "fourier", "visual": None}
    cand = {"a": 0, "b": 1, "cost": 0.5}
    feat = np.array([1.0, 1.0], dtype=np.float32)
    patch = np.zeros((48, 24, 3), dtype=np.float32)
    assert score_candidate_matrix("pysr", "คต", feat, patch, cand, ctx)[0] is False
    assert score_candidate_matrix("linear", "คต", feat, patch, cand, ctx)[0] is True
    bad_feat = np.array([float("nan"), 1.0], dtype=np.float32)
    assert score_candidate_matrix("linear", "คต", bad_feat, patch, cand, ctx)[0] is False
    assert score_candidate_matrix("pysr", "ดต", feat, patch, cand, ctx)[0] is False


def test_select_line_edit_enforces_name_guard_and_single_consonant():
    class FakeLM:
        start = ""

        def logp(self, _state, text):
            # Strongly favor "ต" over "ค"
            return (5.0 if "ต" in text else 0.0), ""

    class FakeRescorer:
        min_thai = 4
        lm = FakeLM()

        def oov(self, _text):
            return 0

    class BlockingGuard:
        def spans(self, text):
            yield 0, len(text), text

        common = frozenset({"ตดสอบ", "คดสอบ"})

        def blocks_edit(self, *_args):
            return True

        def splits_word(self, *_args):
            return False

    class AllowingGuard(BlockingGuard):
        def blocks_edit(self, *_args):
            return False

    models = {
        "variant": "fourier",
        "previous": {"cutoff": None},
        "pairs": {
            "คต": {
                "variants": {
                    "fourier": {
                        "columns": [0],
                        "mean": [0.0],
                        "std": [1.0],
                        "symbolic": {"expression": "x0", "cutoff": 0.5},
                        "linear": {"coef": [0.0, 1.0], "cutoff": 0.5},
                    }
                }
            }
        },
    }
    rec = {
        "text": "คดสอบ",
        "tokens": list("คดสอบ"),
        "candidates": [
            {"pos": 0, "char_pos": 0, "first": "ค", "second": "ต", "key": "คต", "a": 2, "b": 1, "cost": 0.5, "p1": 0.6, "p2": 0.36}
        ],
        "features": np.array([[1.0]], dtype=np.float32),
        "patches": np.zeros((1, 48, 24, 3), dtype=np.float32),
    }
    ctx = {"models": models, "variant": "fourier", "rescorer": FakeRescorer(), "visual": None}
    # Name guard blocks edit
    trial, _, meta = select_line_edit(rec, "pysr", ctx, BlockingGuard(), "")
    assert trial is None and meta["guard_blocked"] == 1
    # Allowed edit passes, only alters one consonant
    allow = AllowingGuard()
    allow.common = frozenset({"ตดสอบ"})
    trial, _, meta = select_line_edit(rec, "pysr", ctx, allow, "")
    assert trial == "ตดสอบ"
    assert consonant_edits("คดสอบ", trial) == 1
    # Page dict apply preserves exact coordinates/order and validates raw codepoints
    pd = {
        "markdown": "คดสอบ 123\nบรรทัดสอง",
        "lines": [{"text": "คดสอบ", "bbox": [1, 2, 3, 4]}],
        "blocks": [{"id": 0, "label": "text", "text": "คดสอบ 123", "line_ids": [0]}],
    }
    assert apply_line_edit_in_page_dict(pd, 0, "คดสอบ", "ตดสอบ") is True
    assert pd["markdown"] == "ตดสอบ 123\nบรรทัดสอง"
    assert pd["lines"][0]["bbox"] == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        consonant_edits("คำ", "คำ้")
    with pytest.raises(ValueError):
        consonant_edits("คด", "คด1")
