"""Tests for src/data/load.py — raw CSV loader with a file-missing guard.

Covers DATA-01: the loader must fail loudly and actionably when the
manually-placed Kaggle CSV is absent, and must normalize `issue_d` /
`term` on load so downstream modules (clean.py) can rely on their shape.
"""

import pandas as pd
import pytest

from src.data.load import _normalize, load_raw
from tests.fixtures.synthetic_lc import make_synthetic_lc


def test_load_raw_missing_file_raises_actionable_error():
    with pytest.raises(FileNotFoundError) as exc_info:
        load_raw("does/not/exist.csv")

    message = str(exc_info.value)
    assert "accepted_2007_to_2018Q4.csv" in message
    assert "data/raw" in message


def test_normalize_parses_issue_d_and_strips_term():
    df = _normalize(make_synthetic_lc())

    assert pd.api.types.is_datetime64_any_dtype(df["issue_d"])
    # Fixture deliberately has a leading-space term quirk (" 36 months").
    stripped_terms = set(df["term"].dropna().unique())
    assert all(not t.startswith(" ") and not t.endswith(" ") for t in stripped_terms)
    assert "36 months" in stripped_terms
    assert "60 months" in stripped_terms


def test_load_raw_round_trip_row_count(tmp_path):
    fixture = make_synthetic_lc()
    csv_path = tmp_path / "synthetic_lc.csv"
    fixture.to_csv(csv_path, index=False)

    loaded = load_raw(csv_path)

    # Loader drops rows where issue_d fails to parse or loan_status is null;
    # the synthetic fixture has neither, so the round-trip is row-preserving.
    assert len(loaded) == len(fixture)
