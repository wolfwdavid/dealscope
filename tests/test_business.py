"""Behavioral tests for `src.evaluation.business` (EVAL-03, D-06).

Reuses the same threshold.py cost-model convention: APPROVE if p_bad <=
threshold; approving a bad loan costs lgd, declining a good loan costs
margin. Small deterministic arrays prove the contract without a real model.
"""

import numpy as np

from src import config
from src.evaluation.business import expected_loss_reduction, scenario_table

# A discriminating scenario: goods cluster at low p_bad, bads at high p_bad.
Y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
P = np.array([0.05, 0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.9])


def test_scenario_table_shape_and_monotonic_approval_rate():
    rows = scenario_table(Y, P, [0.1, 0.5, 0.9])
    assert len(rows) == 3
    for row in rows:
        assert set(row.keys()) == {"threshold", "approval_rate", "approved_bad_rate", "expected_loss"}
    approval_rates = [r["approval_rate"] for r in rows]
    assert approval_rates == sorted(approval_rates)  # non-decreasing as threshold rises


def test_scenario_table_no_approvals_yields_zero_bad_rate_no_crash():
    rows = scenario_table(Y, P, [0.0])  # threshold 0.0 -> nobody approved (p<=0.0 never true here)
    row = rows[0]
    assert row["approval_rate"] == 0.0
    assert row["approved_bad_rate"] == 0.0


def test_scenario_table_default_lgd_margin_used():
    rows = scenario_table(Y, P, [0.5])
    row = rows[0]
    # approve if p<=0.5 -> approves the 4 goods only -> approved_bad=0, declined_good=0
    assert row["approved_bad_rate"] == 0.0
    assert row["expected_loss"] == 0.0


def test_expected_loss_reduction_discriminating_model():
    res = expected_loss_reduction(Y, P, threshold=0.5)
    assert res["approve_all_expected_loss"] >= res["model_expected_loss"]
    assert 0.0 <= res["expected_loss_reduction_pct"] <= 1.0
    # threshold 0.5 approves exactly the 4 goods -> zero approved-bad loss
    assert res["model_expected_loss"] == 0.0
    assert res["expected_loss_reduction_pct"] == 1.0


def test_expected_loss_reduction_echoes_defaults_and_principal():
    res = expected_loss_reduction(Y, P, threshold=0.5)
    assert res["lgd"] == config.DEFAULT_LGD
    assert res["margin"] == config.DEFAULT_MARGIN
    assert res["principal"] == 1.0
    assert res["chosen_threshold"] == 0.5


def test_expected_loss_reduction_custom_assumptions_echoed():
    res = expected_loss_reduction(Y, P, threshold=0.5, lgd=0.9, margin=0.05, principal=1000.0)
    assert res["lgd"] == 0.9
    assert res["margin"] == 0.05
    assert res["principal"] == 1000.0


def test_functions_run_on_synthetic_fixture_test_slice_without_error():
    from src.data.clean import clean
    from src.data.load import _normalize
    from src.features.select import select_features
    from src.training.run import build_full_artifact
    from src.training.split import time_aware_split
    from tests.fixtures.synthetic_lc import make_synthetic_lc

    tiny_search = {
        "max_depth": [2],
        "learning_rate": [0.3],
        "n_estimators": [20],
        "min_child_weight": [1],
        "subsample": [1.0],
        "colsample_bytree": [1.0],
    }

    clean_df = clean(_normalize(make_synthetic_lc()))
    pipeline, calibrator, meta = build_full_artifact(clean_df, search_space=tiny_search)

    test_df = time_aware_split(clean_df)["test"]
    X_test, _ = select_features(test_df)
    y_test = test_df["bad"].to_numpy()
    p_test = calibrator.predict_proba(X_test)[:, 1]

    rows = scenario_table(y_test, p_test, [0.1, 0.5, 0.9])
    assert len(rows) == 3

    headline = expected_loss_reduction(y_test, p_test, threshold=meta["threshold"])
    assert headline["approve_all_expected_loss"] >= 0.0
