"""Behavioral tests for `src.training.calibrate.calibrate` (D-06 / MODL-02).

Trains a tiny model on the synthetic fixture, calibrates it with
`cv="prefit"`, and asserts the calibration CONTRACT: calibrated
probabilities land in [0, 1], the raw booster stays addressable after
calibration (SHAP-safe), and exactly one calibrated classifier is fit
internally (proving `cv="prefit"`, not a k-fold ensemble).
"""

import numpy as np

from src.data.clean import clean
from src.data.load import _normalize
from src.training.calibrate import calibrate
from src.training.train import train_model
from tests.fixtures.synthetic_lc import make_synthetic_lc

TINY = {
    "max_depth": [2],
    "learning_rate": [0.3],
    "n_estimators": [20],
    "min_child_weight": [1],
    "subsample": [1.0],
    "colsample_bytree": [1.0],
}


def _fit_tiny_model():
    return train_model(clean(_normalize(make_synthetic_lc())), search_space=TINY)


def _calibration_xy(result):
    """Return a 2-class (X, y) calibration set.

    On this fixture the Phase 1 chronological calibration slice already
    contains both classes (see slices_xy["calibration"]: 1 bad / 6 good out
    of 7 rows), so it is used directly. IMPORTANT fallback (documented per
    plan 02-03): if a future fixture change ever makes the calibration
    slice single-class, build a 2-class calibration set instead by
    stratified-sampling ~40% of the concatenated train+calibration
    allowlist rows (both classes are guaranteed present there by the
    balanced 48-row fixture core) -- the point of this test is the
    calibration CONTRACT (cv="prefit", [0,1] probabilities, addressable
    booster), not the exact slice provenance.
    """
    X_cal, y_cal = result["slices_xy"]["calibration"]
    if len(np.unique(y_cal)) >= 2:
        return X_cal, y_cal

    import pandas as pd

    X_tr, y_tr = result["slices_xy"]["train"]
    X_all = pd.concat([X_tr, X_cal], axis=0)
    y_all = np.concatenate([y_tr, y_cal])
    rng = np.random.RandomState(42)
    idx_pos = np.flatnonzero(y_all == 1)
    idx_neg = np.flatnonzero(y_all == 0)
    n_pos = max(1, int(round(0.4 * len(idx_pos))))
    n_neg = max(1, int(round(0.4 * len(idx_neg))))
    take = np.concatenate(
        [
            rng.choice(idx_pos, size=n_pos, replace=False),
            rng.choice(idx_neg, size=n_neg, replace=False),
        ]
    )
    return X_all.iloc[take], y_all[take]


def test_calibrate_returns_valid_probabilities():
    r = _fit_tiny_model()
    base = r["pipeline"]
    X_cal, y_cal = _calibration_xy(r)
    X_test, _y_test = r["slices_xy"]["test"]

    cal = calibrate(base, X_cal, y_cal)
    p = cal.predict_proba(X_test)[:, 1]

    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()


def test_raw_booster_still_addressable_after_calibration():
    r = _fit_tiny_model()
    base = r["pipeline"]
    X_cal, y_cal = _calibration_xy(r)

    calibrate(base, X_cal, y_cal)

    # SHAP-safe (D-06): calibration must not disturb the base pipeline's
    # own fitted booster -- Phase 4's shap.TreeExplainer needs this.
    booster = base.named_steps["classifier"].get_booster()
    assert booster is not None


def test_calibrate_uses_cv_prefit_single_calibrated_classifier():
    r = _fit_tiny_model()
    base = r["pipeline"]
    X_cal, y_cal = _calibration_xy(r)

    cal = calibrate(base, X_cal, y_cal)

    # cv="prefit" calibrates the SAME fitted estimator in place, producing
    # exactly one calibrated_classifiers_ entry (not a k-fold ensemble).
    assert len(cal.calibrated_classifiers_) == 1
