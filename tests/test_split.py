"""Behavioral proof of `src.training.split.time_aware_split` (DATA-06).

Verifies the split is strictly chronological (monotone, non-overlapping
boundaries), loses/duplicates no rows, respects `SPLIT_FRACTIONS` sizing,
and is a deterministic, non-random function of `issue_d` ordering.
"""

import pytest

from src import config
from src.data.clean import clean
from src.data.load import _normalize
from src.training.split import time_aware_split
from tests.fixtures.synthetic_lc import make_synthetic_lc

_SLICE_ORDER = ("train", "calibration", "validation", "test")


@pytest.fixture
def clean_fixture():
    df = clean(_normalize(make_synthetic_lc()))
    # Attach a unique row id so tests can verify exact row-recovery/no-dupes
    # independent of the internal index reset performed by the split.
    return df.assign(row_id=range(len(df)))


def test_chronological_boundaries_are_monotone_and_non_overlapping(clean_fixture):
    slices = time_aware_split(clean_fixture)
    maxes = {name: slices[name][config.SPLIT_COL].max() for name in _SLICE_ORDER}
    mins = {name: slices[name][config.SPLIT_COL].min() for name in _SLICE_ORDER}

    assert maxes["train"] <= mins["calibration"]
    assert maxes["calibration"] <= mins["validation"]
    assert maxes["validation"] <= mins["test"]


def test_concat_recovers_every_row_exactly_once(clean_fixture):
    slices = time_aware_split(clean_fixture)
    total_rows = sum(len(slices[name]) for name in _SLICE_ORDER)
    assert total_rows == len(clean_fixture)

    all_ids = []
    for name in _SLICE_ORDER:
        all_ids.extend(slices[name]["row_id"].tolist())
    assert sorted(all_ids) == sorted(clean_fixture["row_id"].tolist())
    assert len(set(all_ids)) == len(all_ids)  # no duplicates


def test_slice_sizes_follow_split_fractions(clean_fixture):
    slices = time_aware_split(clean_fixture)
    n = len(clean_fixture)
    sizes = {name: len(slices[name]) for name in _SLICE_ORDER}

    # train largest, test smallest
    assert sizes["train"] == max(sizes.values())
    assert sizes["test"] == min(sizes.values())

    for name in _SLICE_ORDER:
        expected = round(config.SPLIT_FRACTIONS[name] * n)
        assert abs(sizes[name] - expected) <= 1


def test_split_is_deterministic_and_not_random(clean_fixture):
    slices_a = time_aware_split(clean_fixture)
    slices_b = time_aware_split(clean_fixture)

    for name in _SLICE_ORDER:
        assert slices_a[name]["row_id"].tolist() == slices_b[name]["row_id"].tolist()


def test_too_small_frame_raises(clean_fixture):
    tiny = clean_fixture.iloc[:2]
    with pytest.raises(ValueError):
        time_aware_split(tiny)


def test_split_source_has_no_random_shuffle():
    import pathlib

    src = pathlib.Path("src/training/split.py").read_text()
    assert "train_test_split" not in src
    assert "shuffle=True" not in src
