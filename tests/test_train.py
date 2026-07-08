"""Behavioral proof of `src.training.train` (MODL-01/MODL-03).

Proves, on the synthetic fixture with a tiny model (fast CI, no real CSV):
  - the raw XGBoost booster is addressable from the fitted pipeline (load-
    bearing for Phase 4 SHAP, which must never wrap the booster);
  - the trained booster's own config records non-trivial monotone
    constraints (D-03, config-level proof);
  - sweeping a monotone-constrained feature produces a non-decreasing (or
    non-increasing, per direction) P(bad) response (D-03, behavioral proof);
  - two independent `train_model` runs are reproducible (identical
    test-slice predict_proba);
  - `scale_pos_weight` matches the train-slice class ratio (D-05) and no
    resampling utility is imported anywhere in `src.training.train`.
"""

import json

import numpy as np

from src.data.clean import clean
from src.data.load import _normalize
from src.training.train import compute_scale_pos_weight, train_model
from tests.fixtures.synthetic_lc import make_synthetic_lc

TINY = {
    "max_depth": [2],
    "learning_rate": [0.3],
    "n_estimators": [20],
    "min_child_weight": [1],
    "subsample": [1.0],
    "colsample_bytree": [1.0],
}


def _df():
    return clean(_normalize(make_synthetic_lc()))


def _sweep_proba(pipeline, base_row, column, values):
    """Copy `base_row` (a 1-row allowlist DataFrame) across `values` for a
    single `column`, holding every other column fixed, and return the
    resulting P(bad) array in sweep order."""
    sweep = base_row.loc[base_row.index.repeat(len(values))].reset_index(drop=True)
    sweep[column] = values
    return pipeline.predict_proba(sweep)[:, 1]


def test_raw_booster_addressable():
    """Test A: the fitted classifier's raw booster is reachable — required
    so Phase 4 can build a TreeExplainer directly against it."""
    r = train_model(_df(), search_space=TINY)
    clf = r["pipeline"].named_steps["classifier"]
    assert clf.get_booster() is not None


def test_booster_config_records_monotone_constraints():
    """Test B: the trained booster's own saved config contains a non-trivial
    monotone-constraint string (D-03, config-level proof)."""
    r = train_model(_df(), search_space=TINY)
    clf = r["pipeline"].named_steps["classifier"]
    cfg = json.loads(clf.get_booster().save_config())
    mc = json.dumps(cfg)
    assert ("-1" in mc) or (",1" in mc) or ("(1" in mc)


def test_behavioral_monotonicity_dti_fico_delinq():
    """Test C: behavioral monotonicity for the three sweepable numeric
    monotone-constrained features (D-03). A flat (all-equal) response on the
    tiny fixture does not violate a monotone constraint, so tolerant
    non-strict asserts are used deliberately (see plan notes)."""
    r = train_model(_df(), search_space=TINY)
    pipeline = r["pipeline"]
    base_row = r["slices_xy"]["test"][0].iloc[[0]]

    p_dti = _sweep_proba(pipeline, base_row, "dti", [5, 15, 25, 35])
    assert np.all(np.diff(p_dti) >= -1e-9)

    p_fico = _sweep_proba(pipeline, base_row, "fico_range_low", [600, 660, 720, 780])
    assert np.all(np.diff(p_fico) <= 1e-9)

    p_delinq = _sweep_proba(pipeline, base_row, "delinq_2yrs", [0, 1, 2, 3])
    assert np.all(np.diff(p_delinq) >= -1e-9)


def test_reproducibility_identical_test_predictions():
    """Test D: two independent `train_model` calls on identical inputs
    produce byte-identical test-slice predict_proba."""
    r1 = train_model(_df(), search_space=TINY)
    r2 = train_model(_df(), search_space=TINY)
    p1 = r1["pipeline"].predict_proba(r1["slices_xy"]["test"][0])[:, 1]
    p2 = r2["pipeline"].predict_proba(r2["slices_xy"]["test"][0])[:, 1]
    assert np.array_equal(p1, p2)


def test_scale_pos_weight_matches_train_class_ratio():
    """Test E: scale_pos_weight equals (#neg/#pos) on the train slice
    (D-05); no resampling utility is imported by src.training.train (see
    tests/test_train_no_resampling.py-style grep in the plan's acceptance
    criteria against src/training/train.py directly)."""
    r = train_model(_df(), search_space=TINY)
    X_tr, y_tr = r["slices_xy"]["train"]
    expected = np.sum(y_tr == 0) / max(1, np.sum(y_tr == 1))
    assert abs(r["scale_pos_weight"] - expected) < 1e-9
    assert abs(r["scale_pos_weight"] - compute_scale_pos_weight(y_tr)) < 1e-9
