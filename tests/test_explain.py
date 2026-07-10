"""Tests for the SHAP explanation engine (EXPL-01, D-03, D-04).

Built on the tiny synthetic-fixture artifact (same pattern as
tests/test_run.py) — no dependency on the real 1.6GB CSV. Proves:

- every sanitized model column maps to exactly one original allowlist
  feature and all 18 originals are covered (group-map completeness, D-04),
- aggregated per-row SHAP values + base value reconstruct the raw booster's
  margin (additivity — the explainer targets the ACTUAL deployed booster,
  not a surrogate),
- global_importance returns the structured mean-|SHAP| contract (EXPL-01),
- the explainer is structurally built on get_booster(), never on the
  CalibratedClassifierCV wrapper (D-03, shap/shap#899),
- degenerate single-row input works.
"""

import inspect

import numpy as np
import pytest

import src.explainability.explain as explain_module
from src import config
from src.data.clean import clean
from src.data.load import _normalize
from src.explainability.explain import (
    aggregate_shap,
    build_explainer,
    explain_decision,
    feature_group_map,
    global_importance,
    preprocess_for_shap,
)
from src.explainability.reason_codes import REASON_CODES
from src.training.run import build_full_artifact
from src.training.train import split_xy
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


@pytest.fixture(scope="module")
def bundle():
    """Build the tiny artifact ONCE per module (seconds on the fixture)."""
    return build_full_artifact(_clean_fixture(), search_space=TINY)


@pytest.fixture(scope="module")
def X_train():
    X, _y = split_xy(_clean_fixture())["train"]
    return X


def test_feature_group_map_covers_every_model_column_and_all_originals(bundle, X_train):
    pipeline, _calibrator, _meta = bundle
    group_map = feature_group_map(pipeline)
    X_trans = preprocess_for_shap(pipeline, X_train)

    # Every sanitized model column maps to exactly one original feature...
    assert set(group_map.keys()) == set(X_trans.columns)
    # ...and all 18 original allowlist features are covered.
    assert set(group_map.values()) == set(config.FEATURE_ALLOWLIST)


def test_aggregated_shap_plus_base_reconstructs_booster_margin(bundle, X_train):
    """Additivity: SHAP explains the ACTUAL deployed booster's raw margin."""
    pipeline, _calibrator, _meta = bundle
    X_trans = preprocess_for_shap(pipeline, X_train)

    explainer = build_explainer(pipeline)
    sv = np.asarray(explainer.shap_values(X_trans))
    base = float(np.ravel(explainer.expected_value)[0])

    aggregated = aggregate_shap(sv, list(X_trans.columns), feature_group_map(pipeline))
    reconstructed = aggregated.sum(axis=1).to_numpy() + base

    margins = pipeline.named_steps["classifier"].predict(X_trans, output_margin=True)
    assert np.allclose(reconstructed, margins, atol=1e-3)


def test_global_importance_structured_contract(bundle, X_train):
    pipeline, _calibrator, _meta = bundle
    result = global_importance(pipeline, X_train)

    assert set(result.keys()) == {"importances", "n_rows", "base_value"}
    assert result["n_rows"] == len(X_train)
    assert isinstance(result["base_value"], float)

    importances = result["importances"]
    assert len(importances) == 18
    assert {row["feature"] for row in importances} == set(config.FEATURE_ALLOWLIST)
    values = [row["mean_abs_shap"] for row in importances]
    assert all(v >= 0.0 for v in values)
    assert values == sorted(values, reverse=True)


def test_explainer_built_on_raw_booster_never_calibrated_wrapper():
    """D-03 source guard (mirrors tests/test_run.py's inspection pattern)."""
    source = inspect.getsource(explain_module)
    assert "get_booster()" in source
    assert "CalibratedClassifierCV" not in source


def test_global_importance_single_row_degenerate_input(bundle, X_train):
    pipeline, _calibrator, _meta = bundle
    result = global_importance(pipeline, X_train.head(1))
    assert result["n_rows"] == 1
    assert len(result["importances"]) == 18


# --- explain_decision (EXPL-02, D-01, D-03, D-04) -------------------------


def _bundle_dict(bundle, threshold=None):
    """Assemble the {pipeline, calibrator, metadata} bundle dict that
    explain_decision consumes (same shape as artifact.load_artifact),
    optionally forcing a deterministic threshold (plan 04-02 pattern)."""
    pipeline, calibrator, meta = bundle
    metadata = meta if threshold is None else {**meta, "threshold": threshold}
    return {"pipeline": pipeline, "calibrator": calibrator, "metadata": metadata}


def test_explain_decision_frozen_return_shape(bundle, X_train):
    """Test 1: EXACT key set, score in [0,1], decision follows the single
    `score <= threshold` rule from src/training/threshold.py."""
    result = explain_decision(X_train.head(1), _bundle_dict(bundle))

    assert set(result.keys()) == {
        "score",
        "threshold",
        "decision",
        "base_value",
        "drivers",
        "top_reasons",
    }
    assert isinstance(result["score"], float)
    assert 0.0 <= result["score"] <= 1.0
    assert result["decision"] in {"approve", "decline"}
    expected = "approve" if result["score"] <= result["threshold"] else "decline"
    assert result["decision"] == expected


def test_explain_decision_score_is_calibrated_probability(bundle, X_train):
    """Test 2: score is the CALIBRATED probability (D-03), never the raw
    booster sigmoid."""
    _pipeline, calibrator, _meta = bundle
    applicant = X_train.head(1)

    result = explain_decision(applicant, _bundle_dict(bundle))

    assert result["score"] == float(calibrator.predict_proba(applicant)[:, 1][0])


def test_explain_decision_drivers_cover_all_18_sorted_by_magnitude(bundle, X_train):
    """Test 3: drivers = all 18 originals, sorted by |shap| desc, with the
    non-causal direction convention (positive SHAP == increases_risk)."""
    result = explain_decision(X_train.head(1), _bundle_dict(bundle))
    drivers = result["drivers"]

    assert len(drivers) == 18
    assert {d["feature"] for d in drivers} == set(config.FEATURE_ALLOWLIST)
    for d in drivers:
        assert set(d.keys()) == {"feature", "shap_value", "direction"}
        assert d["direction"] == (
            "increases_risk" if d["shap_value"] > 0 else "decreases_risk"
        )
    magnitudes = [abs(d["shap_value"]) for d in drivers]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_explain_decision_top_reasons_adverse_top4_with_reason_codes(bundle, X_train):
    """Test 4 (D-01): top_reasons = up to 4 positive-SHAP (toward-decline)
    drivers, sorted desc, each carrying its REASON_CODES label."""
    result = explain_decision(X_train.head(1), _bundle_dict(bundle))
    top = result["top_reasons"]

    assert len(top) <= 4
    for entry in top:
        assert entry["shap_value"] > 0
        assert entry["direction"] == "increases_risk"
        assert entry["reason_code"] == REASON_CODES[entry["feature"]]
    values = [e["shap_value"] for e in top]
    assert values == sorted(values, reverse=True)

    adverse = sorted(
        (d for d in result["drivers"] if d["shap_value"] > 0),
        key=lambda d: d["shap_value"],
        reverse=True,
    )
    assert [e["feature"] for e in top] == [d["feature"] for d in adverse[:4]]


def test_explain_decision_guards_multirow_and_forced_approve(bundle, X_train):
    """Test 5: multi-row input raises ValueError; a forced-approve bundle
    (threshold=1.0) still returns top_reasons — the NOTICE layer gates on
    decline, not the explanation layer."""
    with pytest.raises(ValueError):
        explain_decision(X_train.head(2), _bundle_dict(bundle))

    result = explain_decision(X_train.head(1), _bundle_dict(bundle, threshold=1.0))
    assert result["decision"] == "approve"
    assert "top_reasons" in result
    assert isinstance(result["top_reasons"], list)
