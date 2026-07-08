"""Strictly chronological time-aware train/calibration/validation/test split (DATA-06).

Implements D-06's split discipline: earliest vintages train the model,
most-recent vintages are the held-out test set, and NOTHING is randomly
shuffled. This avoids macro-era leakage across the train/test boundary
(a model must not "see the future" via a randomly-interleaved fold that
mixes 2018 and 2012 vintages into the same training set).

`config.SPLIT_COL` ("issue_d") is used ONLY to order the split. It is never
a model feature (it is absent from `config.FEATURE_ALLOWLIST`), so it
cannot leak into the model itself — it purely determines row ordering here.
"""

import pandas as pd

from src import config


def time_aware_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split `df` into four strictly chronological, non-overlapping slices.

    Sorts ascending by `config.SPLIT_COL` (stable mergesort, so issue_d ties
    keep their input order deterministically) and cuts by cumulative
    row-count fractions from `config.SPLIT_FRACTIONS`, applied in the fixed
    order train -> calibration -> validation -> test. This is purely
    position-based on the chronological ordering, so it is robust on a tiny
    fixture and on the full ~2.2M-row dataset alike.

    NEVER uses a random-shuffle splitter (e.g. scikit-learn's row-shuffling
    train/test helper) — the split is a pure, deterministic function of
    `issue_d` ordering.

    Parameters
    ----------
    df:
        A frame containing `config.SPLIT_COL` as a datetime64 column.

    Returns
    -------
    dict with keys "train", "calibration", "validation", "test", each a
    DataFrame slice. Concatenating all four (in order) recovers every input
    row exactly once.

    Raises
    ------
    ValueError:
        If `config.SPLIT_COL` is missing, is not datetime64, or the frame
        has fewer than 4 rows (too small to split into 4 non-empty
        chronological slices), or any computed slice would be empty.
    """
    if config.SPLIT_COL not in df.columns:
        raise ValueError(f"Split column '{config.SPLIT_COL}' missing from input frame")
    if not pd.api.types.is_datetime64_any_dtype(df[config.SPLIT_COL]):
        raise ValueError(
            f"Split column '{config.SPLIT_COL}' must be datetime64; "
            "normalize the frame (see src.data.load._normalize) before splitting"
        )

    n = len(df)
    if n < 4:
        raise ValueError(
            f"Frame has only {n} rows; too small to split into 4 chronological slices"
        )

    ordered = df.sort_values(config.SPLIT_COL, kind="mergesort").reset_index(drop=True)

    fractions = config.SPLIT_FRACTIONS
    c_train = round(fractions["train"] * n)
    c_cal = c_train + round(fractions["calibration"] * n)
    c_val = c_cal + round(fractions["validation"] * n)

    slices = {
        "train": ordered.iloc[:c_train],
        "calibration": ordered.iloc[c_train:c_cal],
        "validation": ordered.iloc[c_cal:c_val],
        "test": ordered.iloc[c_val:],
    }

    empty = [name for name, s in slices.items() if len(s) == 0]
    if empty:
        raise ValueError(
            f"Split slice(s) {empty} are empty for a {n}-row frame under "
            f"SPLIT_FRACTIONS={fractions!r}; frame is too small/imbalanced "
            "to produce 4 non-empty chronological slices"
        )

    return slices
