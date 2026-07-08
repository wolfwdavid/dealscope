"""Invariant tests for src/config.py — the leakage/proxy allowlist manifest.

These tests are the automated enforcement of DATA-04: they must fail loudly
if a disallowed (LC-decision, post-origination-leakage, or redlining-proxy)
column ever sneaks into FEATURE_ALLOWLIST.
"""

import pytest

from src.config import (
    BAD_STATUSES,
    CATEGORICAL_FEATURES,
    DATE_FEATURES,
    DEFAULT_LGD,
    DEFAULT_MARGIN,
    EXCLUDED_LC_DECISION,
    EXCLUDED_LEAKAGE,
    FEATURE_ALLOWLIST,
    GOOD_STATUSES,
    MONOTONE_CONSTRAINTS,
    NUMERIC_FEATURES,
    PROXY_COLS,
    SPLIT_COL,
    SPLIT_FRACTIONS,
    TARGET_COL,
    XGB_SEARCH_SPACE,
)
from tests.fixtures.synthetic_lc import make_synthetic_lc


def test_allowlist_disjoint_from_lc_decision():
    assert set(FEATURE_ALLOWLIST).isdisjoint(set(EXCLUDED_LC_DECISION))


def test_allowlist_disjoint_from_leakage():
    assert set(FEATURE_ALLOWLIST).isdisjoint(set(EXCLUDED_LEAKAGE))


def test_allowlist_disjoint_from_proxy_cols():
    assert set(FEATURE_ALLOWLIST).isdisjoint(set(PROXY_COLS))


def test_allowlist_excludes_lc_own_decision_fields():
    assert "grade" not in FEATURE_ALLOWLIST
    assert "sub_grade" not in FEATURE_ALLOWLIST
    assert "int_rate" not in FEATURE_ALLOWLIST


def test_split_and_target_cols_not_in_allowlist():
    assert SPLIT_COL not in FEATURE_ALLOWLIST
    assert TARGET_COL not in FEATURE_ALLOWLIST


def test_allowlist_is_exactly_numeric_plus_categorical_plus_date():
    assert set(FEATURE_ALLOWLIST) == set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES) | set(
        DATE_FEATURES
    )
    assert len(FEATURE_ALLOWLIST) == 18


def test_split_fractions_sum_to_one():
    assert sum(SPLIT_FRACTIONS.values()) == pytest.approx(1.0)


def test_fixture_contains_every_config_referenced_column():
    """Guards fixture/config drift: every allowlist/proxy/LC-decision/leakage
    column referenced in src.config must exist as a column in the synthetic
    fixture, so downstream tests can rely on the fixture's schema matching
    the config it's meant to exercise."""
    df = make_synthetic_lc()
    referenced = (
        set(FEATURE_ALLOWLIST)
        | set(PROXY_COLS)
        | set(EXCLUDED_LC_DECISION)
        | set(EXCLUDED_LEAKAGE)
        | {SPLIT_COL, "loan_status"}
    )
    missing = referenced - set(df.columns)
    assert not missing, f"Fixture is missing config-referenced columns: {missing}"


def test_fixture_survivor_size_and_categorical_balance():
    """Survivor-size and categorical-balance contract (plan 01-01 Task 3).

    Guarded with importorskip since src.data.load/src.data.clean land in
    plan 01-02 — this activates automatically once that plan exists, keeping
    01-01 green standalone in the meantime.
    """
    load_mod = pytest.importorskip("src.data.load")
    clean_mod = pytest.importorskip("src.data.clean")

    normalized = load_mod._normalize(make_synthetic_lc())
    cleaned = clean_mod.clean(normalized)

    # Survivor-size contract: >=40 matured, labeled rows survive.
    assert len(cleaned) >= 40
    assert (cleaned[TARGET_COL] == 0).sum() >= 2
    assert (cleaned[TARGET_COL] == 1).sum() >= 2

    # Categorical-balance contract: every observed category of every
    # balanced categorical feature has >=2 rows of each outcome class.
    for col in ("term", "home_ownership", "verification_status", "purpose"):
        counts = cleaned.groupby([col, TARGET_COL]).size()
        for category in cleaned[col].unique():
            for cls in (0, 1):
                count = counts.get((category, cls), 0)
                assert count >= 2, (
                    f"{col}={category!r} has only {count} rows with "
                    f"{TARGET_COL}={cls} among survivors (need >=2)"
                )


def test_loan_status_values_present_in_fixture():
    df = make_synthetic_lc()
    statuses = set(df["loan_status"])
    assert GOOD_STATUSES <= statuses
    assert BAD_STATUSES <= statuses
    for drop_status in ("Current", "Issued", "In Grace Period", "Late (31-120 days)"):
        assert drop_status in statuses


def test_monotone_constraints_keys_are_numeric_features():
    """Every constrained feature must survive preprocessing under its own
    name, which requires it to be one of the raw NUMERIC_FEATURES (Phase 2
    plan 02-01: the preprocessor emits numeric names unprefixed)."""
    assert set(MONOTONE_CONSTRAINTS) <= set(NUMERIC_FEATURES)


def test_monotone_constraints_values_are_valid_directions():
    assert set(MONOTONE_CONSTRAINTS.values()) <= {-1, 1}


def test_cost_defaults_are_valid_fractions():
    assert isinstance(DEFAULT_LGD, float) and 0 < DEFAULT_LGD < 1
    assert isinstance(DEFAULT_MARGIN, float) and 0 < DEFAULT_MARGIN < 1


def test_xgb_search_space_params_are_nonempty_lists():
    for param, values in XGB_SEARCH_SPACE.items():
        assert isinstance(values, list) and len(values) > 0, (
            f"XGB_SEARCH_SPACE[{param!r}] must be a non-empty list"
        )
