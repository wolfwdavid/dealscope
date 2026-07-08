"""Behavioral tests for `src.training.threshold.expected_loss_threshold` (D-01/D-02 / MODL-04).

Uses a small deterministic synthetic scenario (no model needed) to prove
the expected-loss-minimizing threshold contract: it returns a threshold in
(0, 1), echoes back the (possibly defaulted) cost assumptions for artifact
metadata storage, and responds in the correct direction to the LGD/margin
cost ratio.
"""

import numpy as np

from src import config
from src.training.threshold import expected_loss_threshold

Y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
P = np.array([0.05, 0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9])


def test_default_assumptions_surfaced_for_metadata():
    res = expected_loss_threshold(Y, P)
    assert 0 < res["threshold"] < 1
    assert res["lgd"] == config.DEFAULT_LGD
    assert res["margin"] == config.DEFAULT_MARGIN


def test_custom_assumptions_echoed_back():
    res = expected_loss_threshold(Y, P, lgd=0.9, margin=0.05)
    assert res["lgd"] == 0.9
    assert res["margin"] == 0.05


def test_cost_ratio_direction():
    # Higher LGD/margin ratio -> lower (stricter) approve threshold.
    t_strict = expected_loss_threshold(Y, P, lgd=0.95, margin=0.02)["threshold"]
    t_lax = expected_loss_threshold(Y, P, lgd=0.05, margin=0.95)["threshold"]
    assert t_strict <= t_lax


def test_expected_cost_is_nonnegative_and_matches_curve_min():
    res = expected_loss_threshold(Y, P)
    assert res["expected_cost_per_loan"] >= 0
    assert res["expected_cost_per_loan"] == min(res["cost_curve"])
