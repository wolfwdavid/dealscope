"""Tests for the single serving choke-point (D-04, DEMO-05).

src/serving/inference.py is the ONE function both the Gradio app and this
suite call — no reimplemented preprocessing anywhere in the serving path.
Pinned against the COMMITTED placeholder artifact (the exact live-demo
model), proving:

- the structured score() contract (frozen explain_decision keys + notice
  markdown + provenance + honest model label),
- fail-loud payload validation (missing feature -> ValueError naming it),
- D-02 application-date anchoring reaches the fitted pipeline on every call,
- the prefit calibrator wraps the SAME pipeline object after the joblib
  round-trip (so re-anchoring affects the CALIBRATED score the demo shows),
- the bundle loads ONCE per process and the SHAP TreeExplainer is memoized
  (Phase 4 checker carry-over: never rebuilt per request),
- a source guard that no preprocessing is reimplemented here (D-04).
"""

import inspect

import pandas as pd
import pytest

import src.serving.inference as inference
from src import config
from src.serving.inference import (
    get_state,
    model_label,
    reset_state,
    resolve_artifact_path,
    score,
    score_with_bundle,
)
from src.training.artifact import load_artifact

# Valid payload: all 18 allowlist features in the post-loader-normalized
# formats the fitted pipeline expects (term WITHOUT leading space, etc.).
PAYLOAD = {
    "loan_amnt": 18000,
    "annual_inc": 62000,
    "dti": 18.0,
    "delinq_2yrs": 1,
    "inq_last_6mths": 2,
    "open_acc": 11,
    "pub_rec": 0,
    "revol_bal": 15000,
    "revol_util": 55.0,
    "total_acc": 18,
    "fico_range_low": 690,
    "fico_range_high": 694,
    "term": "36 months",
    "purpose": "debt_consolidation",
    "emp_length": "3 years",
    "home_ownership": "RENT",
    "verification_status": "Verified",
    "earliest_cr_line": "Mar-2010",
}

EXPECTED_KEYS = {
    "score",
    "threshold",
    "decision",
    "base_value",
    "drivers",
    "top_reasons",
    "notice_markdown",
    "model_provenance",
    "model_label",
}


@pytest.fixture(scope="module")
def bundle():
    """The committed placeholder bundle — the exact shipped-demo model."""
    return load_artifact(config.PLACEHOLDER_ARTIFACT_PATH)


def test_contract_keys(bundle):
    result = score_with_bundle(PAYLOAD, bundle)
    assert set(result.keys()) == EXPECTED_KEYS


def test_score_semantics(bundle):
    result = score_with_bundle(PAYLOAD, bundle)
    assert 0.0 <= result["score"] <= 1.0
    if result["score"] <= result["threshold"]:
        assert result["decision"] == "approve"
    else:
        assert result["decision"] == "decline"
    assert len(result["drivers"]) == 18


def test_notice_consistency(bundle):
    result = score_with_bundle(PAYLOAD, bundle)
    if result["decision"] == "decline":
        assert "Adverse Action Notice (Preview)" in result["notice_markdown"]
    else:
        assert "No adverse action" in result["notice_markdown"]


def test_missing_feature_fails_loud_and_extra_keys_ignored(bundle):
    incomplete = {k: v for k, v in PAYLOAD.items() if k != "dti"}
    with pytest.raises(ValueError, match="dti"):
        score_with_bundle(incomplete, bundle)
    # Extra unknown keys are ignored, never an error.
    result = score_with_bundle({**PAYLOAD, "totally_unknown_key": 42}, bundle)
    assert set(result.keys()) == EXPECTED_KEYS


def test_serving_anchor_applied(bundle):
    """D-02: every call re-anchors credit history on the application date."""
    score_with_bundle(PAYLOAD, bundle, asof="2026-01-01")
    ft = (
        bundle["pipeline"]
        .named_steps["preprocessor"]
        .named_transformers_["age"]
        .named_steps["age"]
    )
    assert ft.kw_args == {"asof": pd.Timestamp("2026-01-01")}


def test_calibrator_wraps_same_pipeline_object(bundle):
    """D-02 calibrated-path identity guard: the prefit calibrator must wrap
    the SAME pipeline object after the joblib round-trip (cv="prefit" does
    not clone; pickle memoizes shared refs within one dump). This is what
    makes set_serving_anchor affect the CALIBRATED score the demo shows —
    not just the SHAP path. If artifact serialization ever splits pipeline
    and calibrator into separate dumps (or a FrozenEstimator migration
    clones), this fails loudly instead of the demo score silently reverting
    to the 2018-12-31 training anchor."""
    assert bundle["calibrator"].calibrated_classifiers_[0].estimator is bundle["pipeline"]


def test_one_time_load_and_memoized_explainer(monkeypatch):
    """Bundle loads ONCE per process; TreeExplainer built ONCE alongside it."""
    calls = {"load": 0, "build": 0}
    real_load = inference.load_artifact
    real_build = inference.build_explainer

    def counting_load(path=None):
        calls["load"] += 1
        return real_load(path)

    def counting_build(pipeline):
        calls["build"] += 1
        return real_build(pipeline)

    monkeypatch.setattr(inference, "load_artifact", counting_load)
    monkeypatch.setattr(inference, "build_explainer", counting_build)
    reset_state()
    try:
        score(PAYLOAD)
        explainer_first = get_state()["explainer"]
        score(PAYLOAD)
        explainer_second = get_state()["explainer"]
        assert calls["load"] == 1
        assert calls["build"] == 1
        assert explainer_first is explainer_second
    finally:
        reset_state()  # never leak monkeypatched state to other tests


def test_no_reimplemented_preprocessing_source_guard():
    """D-04: score() delegates everything to the artifact's own pipeline —
    no preprocessing construct may appear in the serving module's source."""
    source = inspect.getsource(inference)
    for forbidden in (
        "build_preprocessor",
        "OneHotEncoder",
        "SimpleImputer",
        "ColumnTransformer",
        "predict_proba(",
    ):
        assert forbidden not in source, f"forbidden preprocessing construct: {forbidden}"


def test_provenance_and_placeholder_label(bundle):
    result = score_with_bundle(PAYLOAD, bundle)
    assert result["model_provenance"] == bundle["metadata"]["provenance"]
    assert "Placeholder" in result["model_label"]


def test_resolve_artifact_path_fallback_order():
    """ARTIFACT_PATH preferred when present, committed placeholder otherwise."""
    resolved = resolve_artifact_path()
    if config.ARTIFACT_PATH.exists():
        assert resolved == config.ARTIFACT_PATH
    else:
        assert resolved == config.PLACEHOLDER_ARTIFACT_PATH


def test_model_label_real_data_branch():
    label = model_label({"provenance": "real-data (Lending Club CSV)", "val_auc": 0.71})
    assert "Real-data model" in label
    assert "0.71" in label
