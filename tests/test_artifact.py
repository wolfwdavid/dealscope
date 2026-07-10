"""Behavioral tests for `src.training.artifact` (D-07 / MODL-05).

Builds a tiny model + calibrator on the synthetic fixture, then proves the
artifact CONTRACT: save -> load round-trips calibrated predictions EXACTLY,
the loaded bundle carries the required keys, `build_metadata` assembles the
full metadata contract (threshold + cost assumptions + params + feature
list + train vintages), and a malformed/partial bundle fails loud.
"""

import numpy as np

from src import config
from src.data.clean import clean
from src.data.load import _normalize
from src.training.artifact import build_metadata, load_artifact, save_artifact
from src.training.calibrate import calibrate
from src.training.threshold import expected_loss_threshold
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
    """Return a 2-class (X, y) calibration set (mirrors tests/test_calibrate.py).

    On this fixture the Phase 1 chronological calibration slice already
    contains both classes, so it is used directly. Documented fallback (see
    plan 02-03/02-04): if a future fixture change ever makes the calibration
    slice single-class, build a 2-class set via stratified sampling of the
    concatenated train+calibration allowlist rows.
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


def _build_bundle():
    """Train + calibrate + threshold + metadata, returning everything a test
    might need without re-deriving it.

    Calibrates on the train+calibration union: the TINY model's raw score is
    anti-correlated with the labels on the bare ~7-row calibration slice, so
    Platt scaling there fits an INVERTED map that `save_artifact` now refuses
    to ship (05-02 guard). These tests prove the save/load round-trip
    contract, not calibration-slice provenance, so they need a bundle that
    is legal to save."""
    import pandas as pd

    r = _fit_tiny_model()
    base = r["pipeline"]
    X_cal_slice, y_cal_slice = _calibration_xy(r)
    X_tr, y_tr = r["slices_xy"]["train"]
    X_cal = pd.concat([X_tr, X_cal_slice], axis=0)
    y_cal = np.concatenate([np.asarray(y_tr), np.asarray(y_cal_slice)])
    calibrator = calibrate(base, X_cal, y_cal)

    X_val, y_val = r["slices_xy"]["validation"]
    p_val = calibrator.predict_proba(X_val)[:, 1]
    thr = expected_loss_threshold(y_val, p_val)

    train_vintages = {"min": "2012-01-01", "max": "2015-06-01"}
    meta = build_metadata(
        r["chosen_params"],
        thr,
        train_vintages,
        val_auc=r["val_auc"],
        scale_pos_weight=r["scale_pos_weight"],
    )
    X_test, _y_test = r["slices_xy"]["test"]
    return base, calibrator, meta, X_test


def test_round_trip_identical_predictions(tmp_path):
    pipeline, calibrator, meta, X_test = _build_bundle()

    path = save_artifact(pipeline, calibrator, meta, path=tmp_path / "pipeline.joblib")
    bundle = load_artifact(path)

    original = calibrator.predict_proba(X_test)[:, 1]
    reloaded = bundle["calibrator"].predict_proba(X_test)[:, 1]

    assert np.array_equal(original, reloaded)


def test_load_artifact_returns_required_keys(tmp_path):
    pipeline, calibrator, meta, _X_test = _build_bundle()

    path = save_artifact(pipeline, calibrator, meta, path=tmp_path / "pipeline.joblib")
    bundle = load_artifact(path)

    assert set(bundle.keys()) == {"pipeline", "calibrator", "metadata"}


def test_metadata_carries_full_contract():
    _pipeline, _calibrator, meta, _X_test = _build_bundle()

    assert 0.0 < meta["threshold"] < 1.0
    assert "lgd" in meta["cost_assumptions"]
    assert "margin" in meta["cost_assumptions"]
    assert isinstance(meta["chosen_params"], dict) and len(meta["chosen_params"]) > 0
    assert meta["feature_list"] == list(config.FEATURE_ALLOWLIST)
    assert meta["train_vintages"]["min"] <= meta["train_vintages"]["max"]


def test_load_artifact_missing_key_raises(tmp_path):
    import joblib

    partial = {"pipeline": object(), "calibrator": object()}  # missing "metadata"
    path = tmp_path / "partial.joblib"
    joblib.dump(partial, path)

    try:
        load_artifact(path)
        raised = False
    except KeyError:
        raised = True

    assert raised
