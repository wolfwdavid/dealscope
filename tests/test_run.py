"""Integration tests for `src.training.run.build_full_artifact` (MODL-05).

Exercises the FULL train -> calibrate -> threshold -> metadata -> save ->
load -> predict flow end-to-end on the synthetic fixture, with no dependency
on the real Lending Club CSV. Confirms the orchestrator never reads the test
slice directly (Phase 3 owns test-slice evaluation exclusively).
"""

from src import config
from src.data.clean import clean
from src.data.load import _normalize
from src.training.artifact import load_artifact, save_artifact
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


# The TINY model's raw score is anti-correlated with the labels on the
# fixture's ~7-row chronological calibration slice, so the default
# calibration_slices fit an INVERTED sigmoid map that save_artifact refuses
# to ship (see test_inverted_calibration_fails_loud). These plumbing/metadata
# tests use the train+calibration union — a valid calibration config on this
# fixture — because they prove the orchestration contract, not slice
# provenance (same rationale as tests/test_calibrate.py's _calibration_xy).
_FIXTURE_CAL_SLICES = ("train", "calibration")


def test_build_full_artifact_end_to_end_save_load_predict(tmp_path):
    pipeline, calibrator, meta = build_full_artifact(
        _clean_fixture(), search_space=TINY, calibration_slices=_FIXTURE_CAL_SLICES
    )

    path = save_artifact(pipeline, calibrator, meta, path=tmp_path / "pipeline.joblib")
    bundle = load_artifact(path)

    # Use the model's own train slice as a stand-in scoring set here -- this
    # test proves the save/load/predict plumbing, not held-out performance
    # (Phase 3 owns held-out evaluation on the test slice).
    from src.training.train import split_xy

    X_train, _y_train = split_xy(_clean_fixture())["train"]
    p = bundle["calibrator"].predict_proba(X_train)[:, 1]

    assert ((p >= 0) & (p <= 1)).all()


def test_metadata_contract_defaults_and_vintages():
    pipeline, calibrator, meta = build_full_artifact(
        _clean_fixture(), search_space=TINY, calibration_slices=_FIXTURE_CAL_SLICES
    )

    assert 0.0 < meta["threshold"] < 1.0
    assert meta["cost_assumptions"]["lgd"] == config.DEFAULT_LGD
    assert meta["cost_assumptions"]["margin"] == config.DEFAULT_MARGIN
    assert isinstance(meta["chosen_params"], dict) and len(meta["chosen_params"]) > 0
    assert meta["train_vintages"]["min"] <= meta["train_vintages"]["max"]


def test_inverted_calibration_fails_loud(tmp_path):
    """Regression for the inverted-placeholder-calibration defect (05-02):
    Platt scaling fit on the TINY model's anti-correlated ~7-row calibration
    slice produces a DECREASING probability map (fitted slope a_ >= 0) —
    riskier raw score, lower displayed P(bad). save_artifact (the sole
    crossing point into serving) must refuse to ship that instead of
    silently reversing every SHAP direction and monotone constraint
    downstream."""
    import pytest

    pipeline, calibrator, meta = build_full_artifact(_clean_fixture(), search_space=TINY)
    with pytest.raises(ValueError, match="[Ii]nverted"):
        save_artifact(pipeline, calibrator, meta, path=tmp_path / "inverted.joblib")


def test_calibration_slices_restricted_to_train_and_calibration():
    import pytest

    with pytest.raises(ValueError, match="validation"):
        build_full_artifact(
            _clean_fixture(), search_space=TINY, calibration_slices=("validation",)
        )


def test_run_module_does_not_reference_test_slice():
    import inspect

    import src.training.run as run_module

    source = inspect.getsource(run_module)
    assert '"test"' not in source
