"""Checks for the paired Modern Thai OCR v1 report. No image or model dependencies."""
from collections import Counter
import json

import pytest

from eval.bench_modern_thai import (PLAN, REPORT, SIZES, STEM, bootstrap, evaluate, read,
                                    sha, summarize)


def measure(ref, text):
    return evaluate({"id": "sample", "category": "business", "sha": "test", "reference": ref},
                    {"output": text, "rotation": 0}, str)


def test_categories_keep_edit_direction_and_share_denominator():
    a = measure("กข12", "กข12ข")
    b = measure("กข12", "กข1")
    assert a["raw"]["insert"] == {"consonant": 1}
    assert b["raw"]["delete"] == {"digit": 1}
    report = summarize([a, b])
    assert report["classes"]["insert"] == {"share_pct": 50, "loss_pp": 12.5, "count": 1}
    assert report["accuracy_pct"] == 75
    assert report["digit_cer_pct"] == 25


def test_macro_page_cap_and_uncapped_micro_are_distinct():
    rows = [measure("ก", "กกกกกก"), measure("123456789", "123456789")]
    s = summarize(rows)
    assert s["accuracy_pct"] == 50
    assert s["micro_cer_pct"] == 50
    assert s["classes"]["insert"]["loss_pp"] == 50
    assert s["capped_pages"] == 1
    assert summarize(rows[:1])["micro_cer_pct"] == 500
    assert summarize(rows[:1])["digit_cer_pct"] is None
    with pytest.raises(ValueError):
        measure("", "123")


def test_number_matching_respects_script_duplicates_and_order():
    r = measure("๑ 10.40 ๑ 2", "2 10.40 ๑ 1")
    assert (r["reference_numbers"], r["matched_numbers"], r["ordered_numbers"]) == (4, 3, 2)
    assert r["digit_distance"] > 0


def test_resample_whole_documents_with_fixed_mix():
    rows = [{"document": doc, "category": group, "delta_pp": d}
            for doc, group, d in [("a", "x", 1), ("a", "x", 3), ("b", "y", -1)]]
    assert bootstrap(rows, 100) == pytest.approx([1, 1])


def test_frozen_paired_results():
    plan = read(PLAN)
    rows = read(REPORT / f"{STEM}_pages.jsonl")
    data = json.loads((REPORT / f"{STEM}_results.json").read_text())
    assert sha(PLAN.read_bytes()) == data["plan_sha256"]
    assert Counter(r["category"] for r in rows) == SIZES
    assert len({r["sha"] for r in plan}) == len({r["id"] for r in rows}) == 100
    assert all(r["min_phash_distance"] > 0 and r["max_text_similarity"] < 98 for r in plan)
    for p, r in zip(plan, rows, strict=True):
        assert (p["id"], p["category"]) == (r["id"], r["category"])
        assert r["baseline"]["reference_chars"] == r["latest"]["reference_chars"]
        assert r["delta_pp"] == pytest.approx(r["latest"]["accuracy_pct"] - r["baseline"]["accuracy_pct"])
    for group, subset in [("overall", rows), ("modern", [r for r in rows if r["category"] != "old_books"])]:
        for mode in ("baseline", "latest"):
            assert summarize([r[mode] for r in subset]) == data[group][mode]
