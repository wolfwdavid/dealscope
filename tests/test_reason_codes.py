"""Tests for the ECOA-style reason-code dictionary (EXPL-03, D-02, D-04).

Pure data tests — no fixture or model needed. Enforces:
- complete FEATURE_ALLOWLIST coverage (no driver ever surfaces without a
  friendly, compliant label; no stray extra keys),
- non-causal language (D-04: the wording describes what the model weighted,
  never real-world causation),
- specific canonical wordings, and
- fail-loud lookup on unknown features (never silently invent a reason).
"""

import pytest

from src import config
from src.explainability.reason_codes import REASON_CODES, reason_for


def test_reason_codes_cover_exactly_the_feature_allowlist():
    """Every one of the 18 allowlist features has a reason, no extras (D-02)."""
    assert set(REASON_CODES.keys()) == set(config.FEATURE_ALLOWLIST)


def test_reason_codes_are_nonempty_and_non_causal():
    """D-04 non-causal language guard: no causal claims in any reason string."""
    forbidden = ("caused", "causes", "will default", "because")
    for feature, reason in REASON_CODES.items():
        assert isinstance(reason, str) and reason.strip(), (
            f"Reason for '{feature}' must be a non-empty string"
        )
        lowered = reason.lower()
        for word in forbidden:
            assert word not in lowered, (
                f"Reason for '{feature}' contains causal language '{word}': {reason!r}"
            )


def test_reason_for_canonical_wordings():
    assert reason_for("dti") == "Debt-to-income ratio too high"
    assert reason_for("fico_range_low") == "Credit score too low"
    assert reason_for("fico_range_high") == "Credit score too low"
    assert reason_for("fico_range_low") == reason_for("fico_range_high")


def test_reason_for_unknown_feature_raises_keyerror_naming_the_feature():
    """Fail loud — never silently invent a reason for an uncovered feature."""
    with pytest.raises(KeyError, match="not_a_feature"):
        reason_for("not_a_feature")
