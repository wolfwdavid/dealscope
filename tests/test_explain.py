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
    feature_group_map,
    global_importance,
    preprocess_for_shap,
)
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
