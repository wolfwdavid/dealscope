"""Tests for `src.evaluation.plots` (plot rendering) and
`src.evaluation.report` (D-04 output assembly: metrics.json, EVALUATION.md,
plot images) — EVAL-04.
"""

import json

import numpy as np

from src.data.clean import clean
from src.data.load import _normalize
from src.evaluation.plots import plot_calibration_curve, plot_confusion_matrix, plot_roc_ks
from src.evaluation.report import (
    _sanitize,
    _scenario_thresholds,
    build_report,
    evaluate_on_test,
    write_metrics_json,
)
from src.training.run import build_full_artifact
from tests.fixtures.synthetic_lc import make_synthetic_lc

TINY = {
    "max_depth": [2],
    "learning_rate": [0.3],
    "n_estimators": [20],
    "min_child_weight": [1],
    "subsample": [1.0],
    "colsample_bytree": [1.0],
}


def _clean_fixture():
    return clean(_normalize(make_synthetic_lc()))


def _build_bundle():
    clean_df = _clean_fixture()
    pipeline, calibrator, meta = build_full_artifact(clean_df, search_space=TINY)
    bundle = {"pipeline": pipeline, "calibrator": calibrator, "metadata": meta}
    return clean_df, bundle


# --- Task 1: plots.py ---


def test_plot_calibration_curve_saves_nonempty_png(tmp_path):
    points = {"prob_pred": [0.1, 0.5, 0.9], "prob_true": [0.05, 0.4, 0.8], "counts": [3, 3, 3]}
    out = tmp_path / "cal.png"
    result = plot_calibration_curve(points, out)
    assert result == out
    assert out.exists() and out.stat().st_size > 0


def test_plot_calibration_curve_empty_input_does_not_raise(tmp_path):
    out = tmp_path / "cal_empty.png"
    result = plot_calibration_curve({"prob_pred": [], "prob_true": [], "counts": []}, out)
    assert result.exists() and result.stat().st_size > 0


def test_plot_confusion_matrix_saves_nonempty_png(tmp_path):
    out = tmp_path / "cm.png"
    result = plot_confusion_matrix({"tn": 10, "fp": 2, "fn": 3, "tp": 5}, out)
    assert result == out
    assert out.exists() and out.stat().st_size > 0


def test_plot_roc_ks_saves_nonempty_png(tmp_path):
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    out = tmp_path / "roc.png"
    result = plot_roc_ks(y, p, out)
    assert result == out
    assert out.exists() and out.stat().st_size > 0


def test_plot_roc_ks_single_class_does_not_raise(tmp_path):
    y = np.array([0, 0, 0, 0])
    p = np.array([0.1, 0.2, 0.3, 0.4])
    out = tmp_path / "roc_single.png"
    result = plot_roc_ks(y, p, out)
    assert result.exists() and result.stat().st_size > 0


# --- Task 2: report.py ---


def test_sanitize_replaces_nan_and_inf_with_none():
    payload = {
        "a": float("nan"),
        "b": float("inf"),
        "c": 1.0,
        "d": [float("nan"), 2],
        "e": {"f": float("-inf")},
    }
    sanitized = _sanitize(payload)
    assert sanitized["a"] is None
    assert sanitized["b"] is None
    assert sanitized["c"] == 1.0
    assert sanitized["d"] == [None, 2]
    assert sanitized["e"]["f"] is None
    json.dumps(sanitized)  # must not raise


def test_scenario_thresholds_includes_chosen_threshold_and_is_sorted():
    thresholds = _scenario_thresholds(0.23)
    assert 0.23 in thresholds
    assert thresholds == sorted(thresholds)
    assert all(0 < t < 1 for t in thresholds)


def test_evaluate_on_test_stable_keys_and_business_fairness_nesting():
    clean_df, bundle = _build_bundle()
    report = evaluate_on_test(bundle, clean_df)

    for key in (
        "auc",
        "ks",
        "brier",
        "threshold",
        "precision",
        "recall",
        "confusion_matrix",
        "calibration_curve",
        "business",
        "fairness",
    ):
        assert key in report

    assert "expected_loss_reduction_abs" in report["business"]
    assert isinstance(report["business"]["scenarios"], list)
    assert len(report["business"]["scenarios"]) > 0

    assert report["fairness"]["clean"] is True
    assert isinstance(report["fairness"]["segments"], dict)


def test_build_report_writes_metrics_json_valid_with_stable_keys(tmp_path):
    clean_df, bundle = _build_bundle()
    result = build_report(clean_df=clean_df, bundle=bundle, out_dir=tmp_path)

    assert result["metrics_json"].exists()
    data = json.loads(result["metrics_json"].read_text(encoding="utf-8"))

    for key in (
        "auc",
        "ks",
        "brier",
        "threshold",
        "precision",
        "recall",
        "confusion_matrix",
        "calibration_curve",
        "business",
        "fairness",
    ):
        assert key in data

    assert "expected_loss_reduction_abs" in data["business"]
    assert isinstance(data["business"]["scenarios"], list)
    assert len(data["business"]["scenarios"]) > 0

    assert data["fairness"]["clean"] is True
    assert isinstance(data["fairness"]["segments"], dict)
    assert "_raw" not in data


def test_build_report_writes_evaluation_md_disclosure_before_parity_table(tmp_path):
    clean_df, bundle = _build_bundle()
    result = build_report(clean_df=clean_df, bundle=bundle, out_dir=tmp_path)

    text = result["evaluation_md"].read_text(encoding="utf-8")
    assert "four-fifths" in text
    assert "no race, ethnicity, or sex fields" in text
    assert "TEST slice" in text

    ecoa_idx = text.index("Fair-Lending & ECOA/Reg B Posture")
    parity_idx = text.index("Geographic Approval-Rate Parity")
    assert ecoa_idx < parity_idx


def test_build_report_writes_three_figures(tmp_path):
    clean_df, bundle = _build_bundle()
    result = build_report(clean_df=clean_df, bundle=bundle, out_dir=tmp_path)

    assert set(result["figures"].keys()) == {"calibration", "confusion_matrix", "roc_ks"}
    for path in result["figures"].values():
        assert path.exists() and path.stat().st_size > 0


def test_metrics_json_handles_single_class_nan_gracefully(tmp_path):
    # Directly exercise the NaN-sanitize path (single-class slice -> auc/ks NaN).
    report = {
        "auc": float("nan"),
        "ks": float("nan"),
        "brier": 0.1,
        "threshold": 0.2,
        "precision": 0.0,
        "recall": 0.0,
        "confusion_matrix": {"tn": 1, "fp": 0, "fn": 0, "tp": 0},
        "calibration_curve": {"prob_pred": [], "prob_true": [], "counts": []},
        "n_test": 1,
        "test_bad_rate": 0.0,
        "business": {"scenarios": []},
        "fairness": {"segments": {}, "flagged_segments": []},
    }
    path = write_metrics_json(report, path=tmp_path / "metrics.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["auc"] is None
    assert data["ks"] is None


def test_report_module_does_not_reference_train_calibration_validation_slices():
    import inspect

    import src.evaluation.report as report_module

    source = inspect.getsource(report_module)
    assert '["train"]' not in source
    assert '["calibration"]' not in source
    assert '["validation"]' not in source
