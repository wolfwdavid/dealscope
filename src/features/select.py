"""Allowlist-driven feature selection and proxy carve-out (DATA-04).

Implements D-04/D-05/D-06: `config.FEATURE_ALLOWLIST` is the sole,
authoritative source of truth for what reaches the model. Any column not
present in `FEATURE_ALLOWLIST` — including every `EXCLUDED_LC_DECISION`
column (grade/sub_grade/int_rate/funded_amnt_inv), every `EXCLUDED_LEAKAGE`
column (total_pymnt/recoveries/etc.), and every `PROXY_COLS` redlining-proxy
column (zip_code/addr_state/emp_title) — is structurally excluded from the
model input frame. This is enforced by construction (an explicit `.loc`
column allowlist), not by remembering to drop denylisted columns.

Redlining-adjacent proxy columns are never fed to the model here. They are
carved into a SEPARATE `proxy_df` return value, retained only for Phase 3's
output-side fairness analysis (D-06). Callers must never concatenate
`proxy_df` back into a model-input frame.
"""

import pandas as pd

from src import config


def select_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a cleaned frame into the model-input frame and the proxy frame.

    Parameters
    ----------
    df:
        A cleaned, labeled frame (see `src.data.clean.clean`) still carrying
        its raw feature/leakage/proxy columns.

    Returns
    -------
    (X_model, proxy_df):
        `X_model` contains exactly the columns in `config.FEATURE_ALLOWLIST`,
        in allowlist order — nothing more, nothing less. `proxy_df` contains
        the `config.PROXY_COLS` present in `df`, sharing `X_model`'s row
        index, kept separate for Phase 3 output-side fairness use only
        (never a model input).

    Raises
    ------
    ValueError:
        If any `config.FEATURE_ALLOWLIST` column is missing from `df`. This
        is intentional fail-loud behavior: a missing allowlist column means
        the upstream schema drifted and must be reviewed, not silently
        dropped (which would silently shrink the model's feature set).
    """
    missing = [c for c in config.FEATURE_ALLOWLIST if c not in df.columns]
    if missing:
        raise ValueError(f"Allowlisted columns missing from input frame: {missing}")

    X_model = df.loc[:, list(config.FEATURE_ALLOWLIST)].copy()

    proxy_present = [c for c in config.PROXY_COLS if c in df.columns]
    proxy_df = df.loc[:, proxy_present].copy()

    return X_model, proxy_df
