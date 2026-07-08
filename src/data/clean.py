"""Target definition and matured/seasoned-cohort filtering.

Implements DATA-02 (binary bad/good target, D-08/D-09) and DATA-03
(matured-only cohort, D-07). Both operate on a loader-normalized frame
(see `src.data.load._normalize`): `issue_d` already parsed to datetime64
and `term` already stripped of its raw whitespace quirk.
"""

import pandas as pd

from src import config


def build_target(df: pd.DataFrame) -> pd.DataFrame:
    """Construct the binary `bad` target and drop ambiguous statuses.

    Keeps only rows whose `loan_status` is in `BAD_STATUSES | GOOD_STATUSES`
    (D-08), which simultaneously drops every `DROP_STATUSES` row (D-09) as
    well as any unrecognized/NaN status. Adds `config.TARGET_COL` ("bad") as
    an int8 column: 1 for `BAD_STATUSES`, 0 for `GOOD_STATUSES`.
    """
    keep_statuses = config.BAD_STATUSES | config.GOOD_STATUSES
    df = df[df["loan_status"].isin(keep_statuses)].copy()
    df[config.TARGET_COL] = df["loan_status"].isin(config.BAD_STATUSES).astype("int8")
    return df


def filter_matured_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only loans whose full term has elapsed relative to `issue_d`
    (D-07 seasoned/matured cohort).

    Rows with an unrecognized `term` value (not in `config.TERM_MONTHS`)
    are dropped, since maturity cannot be computed for them.
    """
    df = df.copy()
    months = df["term"].map(config.TERM_MONTHS)
    df = df[months.notna()].copy()
    months = months.loc[df.index]

    # issue_d is always day=1 (parsed from LC's "%b-%Y" format), so adding
    # whole months via a Period offset is exact and, unlike DateOffset
    # applied row-by-row, fully vectorized.
    maturity = (df["issue_d"].dt.to_period("M") + months.astype(int)).dt.to_timestamp()
    snapshot = pd.Timestamp(config.DATA_SNAPSHOT)

    return df[maturity <= snapshot].copy()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Full label + cohort pipeline: `build_target` then `filter_matured_cohort`.

    Input `df` must already be loader-normalized (see
    `src.data.load._normalize`): `issue_d` parsed to datetime64, `term`
    stripped of whitespace.
    """
    return filter_matured_cohort(build_target(df))
