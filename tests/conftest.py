"""Shared pytest fixtures for the Phase 1+ test suite."""

import pytest

from tests.fixtures.synthetic_lc import make_synthetic_lc


@pytest.fixture
def synthetic_lc():
    """A deterministic, LC-shaped raw DataFrame (see tests/fixtures/synthetic_lc.py)."""
    return make_synthetic_lc()


# `matured_labeled_lc` (a fixture yielding the post-clean() matured+labeled
# frame) will be added once src.data.clean lands in plan 01-02. Downstream
# Phase 1 tests can build it by wrapping `synthetic_lc` with `clean(_normalize(...))`.
