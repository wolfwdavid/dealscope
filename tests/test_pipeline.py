"""Behavioral proof of `src.features.pipeline.build_preprocessor` (MODL-01).

Verifies the single ColumnTransformer fits on the Phase 1 allowlist frame
and emits a NAMED, NaN-free pandas matrix in which the four monotone-
constrained base features (`config.MONOTONE_CONSTRAINTS` keys) and the
derived `credit_history_years` column survive under unprefixed names, and
that an unseen category at transform time never errors.
"""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data.clean import clean
from src.data.load import _normalize
from src.features.pipeline import build_preprocessor, transformed_feature_names
from src.features.select import select_features
from tests.fixtures.synthetic_lc import make_synthetic_lc


@pytest.fixture
def X_allowlist():
    clean_df = clean(_normalize(make_synthetic_lc()))
    X, _ = select_features(clean_df)
    return X


def test_transform_returns_dataframe_with_no_nans(X_allowlist):
    pre = build_preprocessor()
    transformed = pre.fit(X_allowlist).transform(X_allowlist)
    assert isinstance(transformed, pd.DataFrame)
    assert transformed.isna().sum().sum() == 0


def test_monotone_constrained_features_survive_unprefixed(X_allowlist):
    pre = build_preprocessor()
    transformed = pre.fit(X_allowlist).transform(X_allowlist)
    for name in config.MONOTONE_CONSTRAINTS:
        assert name in transformed.columns


def test_credit_history_years_present_and_finite(X_allowlist):
    pre = build_preprocessor()
    transformed = pre.fit(X_allowlist).transform(X_allowlist)
    assert "credit_history_years" in transformed.columns
    values = transformed["credit_history_years"]
    assert pd.api.types.is_numeric_dtype(values)
    assert np.isfinite(values).all()


def test_fit_on_train_transform_on_holdout_handles_unseen_categories(X_allowlist):
    train = X_allowlist.iloc[:30]
    holdout = X_allowlist.iloc[30:]
    pre = build_preprocessor()
    pre.fit(train)
    transformed = pre.transform(holdout)
    assert isinstance(transformed, pd.DataFrame)
    assert len(transformed) == len(holdout)
    assert transformed.isna().sum().sum() == 0


def test_transformed_feature_names_helper_matches_get_feature_names_out(X_allowlist):
    pre = build_preprocessor()
    pre.fit(X_allowlist)
    assert transformed_feature_names(pre) == list(pre.get_feature_names_out())
