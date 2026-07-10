"""Tests for the adverse-action-notice preview (EXPL-04, D-01, D-02, D-04).

Built on the tiny synthetic-fixture artifact (same pattern as
tests/test_run.py / tests/test_explain.py) — no real-CSV dependency. Proves:

- a declined applicant yields up to 4 principal plain-language reasons
  sourced from REASON_CODES, ordered by adverse SHAP magnitude,
- duplicate reason categories (fico_range_low/high both map to "Credit
  score too low") collapse to ONE principal-reason slot keeping the
  higher-magnitude occurrence,
- an approved applicant is NOT eligible for a notice,
- a decline with zero adverse drivers still renders without crashing,
- all language stays non-causal (D-04): the disclosure says "not causal"
  and nothing under the module ever claims a factor "caused default".

Hand-built explanation dicts in Tests 2 and 4 deliberately pin the
cross-module explain_decision -> adverse_action_notice contract shape.
"""

import inspect

import pytest

import src.explainability.adverse_action as adverse_action_module
from src.data.clean import clean
from src.data.load import _normalize
from src.explainability.adverse_action import adverse_action_notice, format_notice
from src.explainability.explain import explain_decision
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
def applicant():
    X, _y = split_xy(_clean_fixture())["train"]
    return X.head(1)


def _bundle_dict(bundle, threshold):
    """Deterministic decline/approve via a copied-metadata threshold
    (plan 04-02 pattern: 0.0 forces decline, 1.0 forces approve)."""
    pipeline, calibrator, meta = bundle
    return {
        "pipeline": pipeline,
        "calibrator": calibrator,
        "metadata": {**meta, "threshold": threshold},
    }


def _hand_built_explanation(drivers, decision="decline", score=0.9, threshold=0.5):
    """Minimal dict matching the documented explain_decision return shape —
    pins the cross-module contract."""
    return {
        "score": score,
        "threshold": threshold,
        "decision": decision,
        "base_value": 0.0,
        "drivers": drivers,
        "top_reasons": [],
    }


def test_declined_applicant_gets_ordered_reason_code_notice(bundle, applicant):
    """Test 1: forced decline -> eligible notice, 1..4 reasons, all from
    REASON_CODES, ordered by shap_value descending."""
    explanation = explain_decision(applicant, _bundle_dict(bundle, threshold=0.0))
    assert explanation["decision"] == "decline"

    notice = adverse_action_notice(explanation)

    assert notice["eligible"] is True
    assert notice["decision"] == "decline"
    reasons = notice["principal_reasons"]
    assert 1 <= len(reasons) <= 4
    valid_reason_strings = set(REASON_CODES.values())
    for entry in reasons:
        assert entry["reason"] in valid_reason_strings
    shap_values = [entry["shap_value"] for entry in reasons]
    assert shap_values == sorted(shap_values, reverse=True)


def test_duplicate_reason_categories_occupy_one_slot(bundle):
    """Test 2 (dedup): fico_range_low + fico_range_high both say "Credit
    score too low" — one principal-reason slot, keeping the
    higher-magnitude occurrence."""
    explanation = _hand_built_explanation(
        drivers=[
            {"feature": "fico_range_low", "shap_value": 0.80, "direction": "increases_risk"},
            {"feature": "fico_range_high", "shap_value": 0.50, "direction": "increases_risk"},
            {"feature": "dti", "shap_value": 0.30, "direction": "increases_risk"},
            {"feature": "annual_inc", "shap_value": -0.20, "direction": "decreases_risk"},
        ]
    )

    notice = adverse_action_notice(explanation)
    reasons = [entry["reason"] for entry in notice["principal_reasons"]]

    assert len(reasons) == len(set(reasons)), "duplicate reason strings in notice"
    assert reasons.count("Credit score too low") == 1
    kept = next(
        entry
        for entry in notice["principal_reasons"]
        if entry["reason"] == "Credit score too low"
    )
    assert kept["feature"] == "fico_range_low"
    assert kept["shap_value"] == 0.80


def test_approved_applicant_is_not_eligible_for_notice(bundle, applicant):
    """Test 3: forced approve -> ineligible, zero reasons, "No adverse
    action" rendering."""
    explanation = explain_decision(applicant, _bundle_dict(bundle, threshold=1.0))
    assert explanation["decision"] == "approve"

    notice = adverse_action_notice(explanation)

    assert notice["eligible"] is False
    assert notice["principal_reasons"] == []
    assert "No adverse action" in format_notice(notice)


def test_decline_with_zero_adverse_drivers_renders_without_crashing():
    """Test 4: decline where NO driver has positive SHAP -> eligible notice
    with empty reasons, still renders."""
    explanation = _hand_built_explanation(
        drivers=[
            {"feature": "dti", "shap_value": -0.30, "direction": "decreases_risk"},
            {"feature": "annual_inc", "shap_value": 0.0, "direction": "decreases_risk"},
        ]
    )

    notice = adverse_action_notice(explanation)

    assert notice["eligible"] is True
    assert notice["principal_reasons"] == []
    rendered = format_notice(notice)
    assert "Adverse Action Notice (Preview)" in rendered


def test_disclosure_is_non_causal_everywhere(bundle):
    """Test 5 (D-04): disclosure present in the notice dict AND the rendered
    output; neither the module source nor the rendering claims causation."""
    explanation = _hand_built_explanation(
        drivers=[
            {"feature": "dti", "shap_value": 0.30, "direction": "increases_risk"},
        ]
    )
    notice = adverse_action_notice(explanation)

    assert "not causal" in notice["disclosure"]
    rendered = format_notice(notice)
    assert notice["disclosure"] in rendered

    source = inspect.getsource(adverse_action_module)
    assert "caused default" not in source
    assert "caused default" not in rendered
