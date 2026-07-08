"""Tests for src/data/clean.py — target definition (D-08/D-09) and the
matured/seasoned-cohort filter (D-07).

Input is always the synthetic fixture passed through the loader's
`_normalize` first, matching the real pipeline shape (issue_d datetime,
term stripped) that `clean()` expects.
"""

import pandas as pd

from src import config
from src.data.clean import build_target, clean, filter_matured_cohort
from src.data.load import _normalize
from tests.fixtures.synthetic_lc import make_synthetic_lc


def _normalized_fixture() -> pd.DataFrame:
    return _normalize(make_synthetic_lc())


def test_build_target_maps_bad_and_good_statuses():
    df = build_target(_normalized_fixture())

    bad_rows = df[df["loan_status"].isin(config.BAD_STATUSES)]
    good_rows = df[df["loan_status"] == "Fully Paid"]

    assert len(bad_rows) > 0
    assert len(good_rows) > 0
    assert (bad_rows[config.TARGET_COL] == 1).all()
    assert (good_rows[config.TARGET_COL] == 0).all()


def test_build_target_drops_all_drop_statuses():
    df = build_target(_normalized_fixture())

    for drop_status in config.DROP_STATUSES:
        assert drop_status not in set(df["loan_status"])
    assert "Current" not in set(df["loan_status"])


def test_filter_matured_cohort_excludes_unmatured_rows():
    df = filter_matured_cohort(build_target(_normalized_fixture()))

    snapshot = pd.Timestamp(config.DATA_SNAPSHOT)
    months = df["term"].map(config.TERM_MONTHS)
    maturity = (df["issue_d"].dt.to_period("M") + months.astype(int)).dt.to_timestamp()
    assert (maturity <= snapshot).all()

    # The known un-matured 60-month loan issued Mar-2015 must be absent.
    unmatured_mask = (df["issue_d"] == pd.Timestamp("2015-03-01")) & (
        df["term"] == "60 months"
    )
    assert not unmatured_mask.any()


def test_build_target_bad_column_has_no_nan_and_binary_values():
    df = build_target(_normalized_fixture())

    assert df[config.TARGET_COL].isna().sum() == 0
    assert set(df[config.TARGET_COL].unique()) <= {0, 1}


def test_clean_returns_nonempty_labeled_seasoned_frame():
    df = clean(_normalized_fixture())

    assert len(df) > 0
    assert config.TARGET_COL in df.columns
    assert pd.api.types.is_datetime64_any_dtype(df["issue_d"])
    assert set(df[config.TARGET_COL].unique()) <= {0, 1}

    # Exact fixture contract (see tests/fixtures/synthetic_lc.py docstring):
    # the 48-row core is, by construction, already matured and finally
    # labeled, so all 48 survive clean() untouched; the 20 DROP_STATUSES
    # rows and 3 un-matured rows are all excluded.
    assert len(df) == 48
