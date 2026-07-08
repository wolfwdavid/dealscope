"""Behavioral tests for `src.evaluation.metrics` (EVAL-01/EVAL-02, D-05).

Small deterministic hand-built arrays (no model needed) prove the metric
contracts, plus one pass on the synthetic fixture's tiny test slice to prove
the whole `compute_metrics` dict assembles without a real CSV.
"""

import numpy as np
from sklearn.metrics import brier_score_loss

from src.evaluation.metrics import (
    brier_score,
    calibration_curve_points,
    compute_auc,
    compute_metrics,
    confusion_at_threshold,
    ks_statistic,
    precision_recall_at_threshold,
)

Y_SEP = np.array([0, 0, 1, 1])
P_SEP = np.array([0.1, 0.2, 0.8, 0.9])

Y_SINGLE = np.array([0, 0, 0, 0])
P_SINGLE = np.array([0.1, 0.2, 0.3, 0.4])


def test_ks_statistic_perfect_separation():
    assert ks_statistic(Y_SEP, P_SEP) == 1.0


def test_ks_statistic_nan_on_single_class():
    ks = ks_statistic(Y_SINGLE, P_SINGLE)
    assert ks != ks  # NaN != NaN


def test_compute_auc_single_class_nan_and_separable_one():
    assert compute_auc(Y_SINGLE, P_SINGLE) != compute_auc(Y_SINGLE, P_SINGLE)  # nan
    assert compute_auc(Y_SEP, P_SEP) == 1.0


def test_confusion_at_threshold_direction_and_sum():
    # APPROVE if p_bad <= t; predicted bad = p_bad > t.
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    c = confusion_at_threshold(y, p, 0.5)
    assert c["tn"] + c["fp"] + c["fn"] + c["tp"] == len(y)
    # threshold 0.5: predicted_bad = p>0.5 -> [F, T, F, T]
    # y=0,p=0.1 -> pred good -> tn; y=0,p=0.6 -> pred bad -> fp
    # y=1,p=0.4 -> pred good -> fn; y=1,p=0.9 -> pred bad -> tp
    assert c == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}


def test_precision_recall_zero_predicted_positives_no_crash():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.01, 0.02, 0.03, 0.04])
    pr = precision_recall_at_threshold(y, p, 0.99)  # nobody predicted bad
    assert pr["precision"] == 0.0
    assert pr["recall"] == 0.0


def test_calibration_curve_points_shapes_and_no_crash_on_tiny_input():
    y = np.array([0, 1])
    p = np.array([0.05, 0.95])
    cal = calibration_curve_points(y, p, n_bins=10)
    assert len(cal["prob_pred"]) == len(cal["prob_true"]) == len(cal["counts"])
    assert sum(cal["counts"]) == len(y)
    # empty input must not crash either
    cal_empty = calibration_curve_points(np.array([]), np.array([]), n_bins=10)
    assert cal_empty == {"prob_pred": [], "prob_true": [], "counts": []}


def test_brier_score_matches_sklearn():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    assert brier_score(y, p) == float(brier_score_loss(y, p))


def test_compute_metrics_returns_all_stable_keys():
    m = compute_metrics(Y_SEP, P_SEP, threshold=0.5)
    expected_keys = {
        "auc",
        "ks",
        "brier",
        "threshold",
        "precision",
        "recall",
        "confusion_matrix",
        "calibration_curve",
        "n_test",
        "test_bad_rate",
    }
    assert set(m.keys()) == expected_keys
    assert set(m["confusion_matrix"].keys()) == {"tn", "fp", "fn", "tp"}
    assert set(m["calibration_curve"].keys()) == {"prob_pred", "prob_true", "counts"}
    assert m["n_test"] == 4
    assert m["test_bad_rate"] == 0.5


def test_compute_metrics_single_class_does_not_raise():
    m = compute_metrics(Y_SINGLE, P_SINGLE, threshold=0.5)
    assert m["auc"] != m["auc"]  # nan
    assert m["ks"] != m["ks"]  # nan
    assert m["n_test"] == 4


_TINY_SEARCH = {
    "max_depth": [2],
    "learning_rate": [0.3],
    "n_estimators": [20],
    "min_child_weight": [1],
    "subsample": [1.0],
    "colsample_bytree": [1.0],
}


def test_compute_metrics_on_synthetic_fixture_test_slice():
    """No real CSV needed: build a tiny model on the synthetic fixture and
    compute metrics on its test slice, proving the whole pipeline wires up."""
    from src.data.clean import clean
    from src.data.load import _normalize
    from src.features.select import select_features
    from src.training.run import build_full_artifact
    from src.training.split import time_aware_split
    from tests.fixtures.synthetic_lc import make_synthetic_lc

    clean_df = clean(_normalize(make_synthetic_lc()))
    pipeline, calibrator, meta = build_full_artifact(clean_df, search_space=_TINY_SEARCH)

    test_df = time_aware_split(clean_df)["test"]
    X_test, _ = select_features(test_df)
    y_test = test_df["bad"].to_numpy()
    p_test = calibrator.predict_proba(X_test)[:, 1]

    m = compute_metrics(y_test, p_test, threshold=meta["threshold"])
    assert m["n_test"] == len(y_test)
    assert 0.0 <= m["brier"] <= 1.0
