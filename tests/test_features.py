"""Behavioral proof of `src.features.select.select_features` (DATA-04).

Verifies the allowlist is enforced by construction: the model frame is
exactly `config.FEATURE_ALLOWLIST` (order-stable), LC-decision/leakage
columns never reach it, proxy columns are carved into a separate frame,
and schema drift (a missing allowlist column) fails loudly.
"""

import pytest

from src import config
from src.data.clean import clean
from src.data.load import _normalize
from src.features.select import select_features
from tests.fixtures.synthetic_lc import make_synthetic_lc


@pytest.fixture
def clean_fixture():
    return clean(_normalize(make_synthetic_lc()))


def test_model_frame_is_exactly_allowlist_in_order(clean_fixture):
    X_model, _ = select_features(clean_fixture)
    assert list(X_model.columns) == list(config.FEATURE_ALLOWLIST)


def test_lc_decision_and_leakage_columns_absent(clean_fixture):
    X_model, _ = select_features(clean_fixture)
    for col in ("grade", "sub_grade", "int_rate", "total_pymnt", "recoveries"):
        assert col in clean_fixture.columns  # present in input
        assert col not in X_model.columns  # excluded from model frame


def test_proxy_columns_absent_from_model_frame(clean_fixture):
    X_model, _ = select_features(clean_fixture)
    for col in config.PROXY_COLS:
        assert col not in X_model.columns


def test_proxy_frame_contains_proxies_and_shares_index(clean_fixture):
    X_model, proxy_df = select_features(clean_fixture)
    present_proxies = [c for c in config.PROXY_COLS if c in clean_fixture.columns]
    assert present_proxies, "fixture must include at least one proxy column"
    assert set(proxy_df.columns) == set(present_proxies)
    assert any(c in proxy_df.columns for c in ("zip_code", "addr_state", "emp_title"))
    assert proxy_df.index.equals(X_model.index)


def test_missing_allowlist_column_raises(clean_fixture):
    dropped = clean_fixture.drop(columns=[config.FEATURE_ALLOWLIST[0]])
    with pytest.raises(ValueError):
        select_features(dropped)
