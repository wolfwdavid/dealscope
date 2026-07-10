"""Unit tests for the gradio-free callback layer (DEMO-01/02).

Every demo behavior — verdict, waterfall path, reasons, notice, model
banner, example loading, dropdown choices — is exercised by PLAIN function
calls. NO gradio import, NO server, NO browser: this file is the testability
guarantee that app.py is thin wiring over an independently verified layer.
"""

import os

import pytest

from src import config
from src.serving import inference, ui
from src.serving.examples import EXAMPLE_APPLICANTS


def test_field_order_is_the_allowlist():
    """Single ordering source: FIELD_ORDER mirrors config.FEATURE_ALLOWLIST."""
    assert ui.FIELD_ORDER == list(config.FEATURE_ALLOWLIST)
    assert len(ui.FIELD_ORDER) == 18


def test_field_labels_are_plain_language():
    """Every field has a label that is NOT the raw column name (DEMO-01)."""
    for feature in ui.FIELD_ORDER:
        assert feature in ui.FIELD_LABELS, f"missing label for {feature}"
        label = ui.FIELD_LABELS[feature]
        assert label != feature, f"label for {feature} is the raw column name"
        assert " " in label, f"label for {feature} is not plain language: {label!r}"


def test_example_values_follow_field_order():
    values = ui.example_values("clear_approve")
    assert isinstance(values, list)
    assert len(values) == 18
    for i, feature in enumerate(ui.FIELD_ORDER):
        assert values[i] == EXAMPLE_APPLICANTS["clear_approve"][feature]
    with pytest.raises(KeyError):
        ui.example_values("no_such_example")


def test_predict_end_to_end_offline():
    """The submit path: decline AND approve, fully offline (DEMO-02)."""
    # Decline path
    verdict_md, png_path, reasons_md, notice_md = ui.predict(
        *ui.example_values("clear_decline")
    )
    assert "DECLINE" in verdict_md
    assert ("%" in verdict_md) or ("P(bad)" in verdict_md)
    assert "Placeholder" in verdict_md  # D-03 honesty label rides the verdict
    assert isinstance(png_path, str)
    assert png_path.endswith(".png")
    assert os.path.exists(png_path)
    assert "Adverse Action Notice (Preview)" in notice_md
    # At least one plain-language reason code from the scored top_reasons
    # must surface in the reasons panel.
    result = inference.score(EXAMPLE_APPLICANTS["clear_decline"])
    assert result["top_reasons"], "clear_decline should have adverse drivers"
    assert any(r["reason_code"] in reasons_md for r in result["top_reasons"])

    # Approve path
    verdict_md, png_path, reasons_md, notice_md = ui.predict(
        *ui.example_values("clear_approve")
    )
    assert "APPROVE" in verdict_md
    assert "No adverse action" in notice_md


def test_dropdown_choices_from_fitted_encoder():
    choices = ui.dropdown_choices()
    assert set(choices.keys()) == set(config.CATEGORICAL_FEATURES)
    for feature, values in choices.items():
        assert values, f"no choices for {feature}"
        assert all(isinstance(v, str) for v in values)
    assert "36 months" in choices["term"]
    # Every categorical value the one-click examples use must be selectable.
    for name, payload in EXAMPLE_APPLICANTS.items():
        for feature in config.CATEGORICAL_FEATURES:
            assert payload[feature] in choices[feature], (
                f"{name}.{feature}={payload[feature]!r} not in dropdown choices"
            )


def test_model_banner_states_provenance():
    banner = ui.model_banner()
    assert isinstance(banner, str)
    assert "Placeholder" in banner  # committed placeholder is what's loaded
    assert "model" in banner.lower()
