"""Unit tests for the Verifiable Thai OCR evaluation metrics."""
from eval import run_openthaibench
from eval.metrics import (
    classify_numeric_errors,
    evaluate_predictions,
    expected_calibration_error,
    has_numeric_format_anomaly,
    selective_prediction_metrics,
)


def test_dot_comma_and_digit_taxonomy():
    # Dot -> Comma swap
    d = classify_numeric_errors("1,250.00", "1,250,00")
    assert not d["strict_num_exact"]
    assert d["counts"]["dot_to_comma"] == 1

    # Comma -> Dot swap
    d2 = classify_numeric_errors("1,250.00", "1.250.00")
    assert d2["counts"]["comma_to_dot"] == 1

    # Dropped decimal point (classic CTC blank swallow)
    d3 = classify_numeric_errors("1,000.50", "1,00050")
    assert d3["counts"]["drop_dot"] == 1

    # Dropped comma + substituted digit
    d4 = classify_numeric_errors("10,800.00", "10300.00")
    assert d4["counts"]["drop_comma"] == 1
    assert d4["counts"]["digit_sub"] == 1
    assert d4["digit_pairs"]["8->3"] == 1

    # Phantom hallucinated digits
    d5 = classify_numeric_errors("10,800.00", "10,10800.00")
    assert d5["counts"]["digit_ins"] == 2

    # Thai vs Arabic digit swap
    d6 = classify_numeric_errors("๒๕๖๙", "2569")
    assert d6["counts"]["thai_arabic_digit_swap"] == 4


def test_numeric_format_anomaly():
    assert has_numeric_format_anomaly("1,250.00")[0] is False
    assert has_numeric_format_anomaly("10,800,000.50")[0] is False
    assert has_numeric_format_anomaly("08.12.2569")[0] is False
    assert has_numeric_format_anomaly("1.2.3")[0] is False

    assert has_numeric_format_anomaly("1,250,00")[0] is True
    assert has_numeric_format_anomaly("1,23.00")[0] is True
    assert has_numeric_format_anomaly("1,2345.00")[0] is True
    assert has_numeric_format_anomaly("12..50")[0] is True
    assert has_numeric_format_anomaly("1.250,00")[0] is True
    assert has_numeric_format_anomaly("1.250")[0] is True  # possible comma misread as dot
    assert has_numeric_format_anomaly("687.105.61")[0] is True  # comma misread as dot in amount
    assert has_numeric_format_anomaly("43.122.994.44")[0] is True
    assert has_numeric_format_anomaly("๒๕๖9")[0] is True  # mixed Thai + Arabic digits in one token


def test_selective_prediction_and_calibration():
    # Perfect ranker: all errors have higher risk than all correct items
    risks = [0.95, 0.90, 0.20, 0.15, 0.10, 0.05, 0.04, 0.03, 0.02, 0.01]
    errs = [True, True, False, False, False, False, False, False, False, False]
    sp = selective_prediction_metrics(risks, errs, budgets=(0.20,), target_recalls=(1.0,))
    assert sp["auroc"] == 1.0
    assert sp["auprc"] == 1.0
    assert sp["excess_aurc_pct"] == 0.0
    assert sp["recall_at_review_budget"]["20%"] == 100.0
    assert sp["residual_error_at_review_budget"]["20%"] == 0.0
    assert sp["review_rate_for_recall"]["100%"] == 20.0

    # Calibration check
    ece = expected_calibration_error([0.9, 0.9, 0.1, 0.1], [True, True, False, False])
    assert abs(ece - 10.0) < 1e-6


def test_evaluate_predictions_hallucination():
    refs = ["ยอดรวม 1,250.00 บาท", "ไม่มีตัวเลข", "ปกติ"]
    hyps = ["ยอดรวม 1,250,00 บาท", "ไม่มีตัวเลข", "ปกติ" + "ซ้ำวนลูป" * 10]
    ev = evaluate_predictions(refs, hyps)
    assert ev["n_lines"] == 3
    assert ev["n_num_lines"] == 1
    assert ev["num_stream_em_pct"] == 0.0
    assert ev["numeric_error_breakdown"]["dot_to_comma"] == 1
    assert ev["loop_count"] == 1
    assert ev["hallucination_rate_pct"] > 0


def test_benchmark_runner_starts(capsys):
    """BENCHMARKS.md tells readers to run it; an import of a removed function once kept it from starting."""
    try:
        run_openthaibench.main(["--help"])
    except SystemExit as e:
        assert e.code == 0
    assert "--verifier" in capsys.readouterr().out
