"""Regression tests for the three one-click example applicants (D-05, DEMO-04).

Pinned to the COMMITTED placeholder artifact via the SAME
inference.score_with_bundle choke-point the Gradio app uses — the exact
live-demo path. Proves the shipped examples provably produce approve /
decline / borderline outcomes with non-knife-edge margins, so the demo
never flips as "today" advances.
"""

import pytest

from src import config
from src.serving.examples import EXAMPLE_APPLICANTS, EXAMPLE_LABELS
from src.serving.inference import score_with_bundle
from src.training.artifact import load_artifact

MARGIN = 0.02  # decisions must clear the threshold by at least this much


@pytest.fixture(scope="module")
def bundle():
    """The committed placeholder — the SHIPPED demo model."""
    return load_artifact(config.PLACEHOLDER_ARTIFACT_PATH)


@pytest.fixture(scope="module")
def results(bundle):
    return {
        name: score_with_bundle(payload, bundle)
        for name, payload in EXAMPLE_APPLICANTS.items()
    }


def test_shape():
    assert set(EXAMPLE_APPLICANTS.keys()) == {
        "clear_approve",
        "clear_decline",
        "borderline",
    }
    assert set(EXAMPLE_LABELS.keys()) == set(EXAMPLE_APPLICANTS.keys())
    for name, payload in EXAMPLE_APPLICANTS.items():
        missing = [f for f in config.FEATURE_ALLOWLIST if f not in payload]
        assert not missing, f"{name} missing features: {missing}"


def test_outcomes(results):
    """The D-05 guarantee: one-click examples produce their advertised verdicts."""
    assert results["clear_approve"]["decision"] == "approve"
    assert results["clear_decline"]["decision"] == "decline"


def test_borderline_between_and_closest_to_threshold(results):
    approve = results["clear_approve"]["score"]
    decline = results["clear_decline"]["score"]
    border = results["borderline"]["score"]
    threshold = results["borderline"]["threshold"]
    assert approve < border < decline
    assert abs(border - threshold) < abs(approve - threshold)
    assert abs(border - threshold) < abs(decline - threshold)


def test_margins_are_clear(results):
    """Not knife-edge: the demo must not flip when 'today' advances."""
    threshold = results["clear_approve"]["threshold"]
    assert results["clear_approve"]["score"] <= threshold - MARGIN
    assert results["clear_decline"]["score"] >= threshold + MARGIN
