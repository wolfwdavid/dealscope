"""First-class, CI-breaking leakage guard (DATA-05).

This is Phase 1's highest-value regression test: it enforces the feature
allowlist (no LC-decision/post-origination-leakage/redlining-proxy column
may ever reach the model input frame) AND flags any single allowlisted
feature whose standalone predictive power vs. the target is suspiciously
high (`LEAKAGE_AUC_THRESHOLD`, config-driven, currently 0.75). Together
these two checks are what let DealScope honestly claim "we underwrite
independently, leakage-free" — this file must fail loudly (non-zero pytest
exit) if a future contributor reintroduces grade/int_rate/a payment field,
or if any feature separates the target suspiciously well.
"""

import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import config
from src.data.clean import clean
from src.data.load import _normalize
from src.features.select import select_features
from tests.fixtures.synthetic_lc import make_synthetic_lc


def _standalone_auc(y: pd.Series, x: pd.Series, is_categorical: bool, k: int = 10) -> float:
    """Standalone single-feature AUC of `x` vs. binary target `y`.

    `k` is a documented add-k Laplace smoothing constant (default k = 10,
    i.e. k=10) used for categorical target encoding.

    - Numeric: coerced to numeric, NaNs filled with the column median, then
      `roc_auc_score(y, xf)`.
    - Categorical: **smoothed (add-k) target encoding** — never a bare,
      unsmoothed per-category mean, since those saturate to 0/1 on small
      samples and produce false-positive AUC. Each category `c` is encoded
      as
      `(sum(y where x==c) + k*global_mean) / (count(x==c) + k)`, so
      small-sample category means shrink toward the global mean.

    Returns `max(auc, 1 - auc)` so the direction of the relationship is
    irrelevant — only the magnitude of separation matters for the guard.
    """
    if is_categorical:
        global_mean = y.mean()
        stats = y.groupby(x).agg(["sum", "count"])
        enc = (stats["sum"] + k * global_mean) / (stats["count"] + k)
        rate = x.map(enc).fillna(global_mean)
        auc = roc_auc_score(y, rate)
    else:
        xf = pd.to_numeric(x, errors="coerce")
        xf = xf.fillna(xf.median())
        auc = roc_auc_score(y, xf)

    return max(auc, 1.0 - auc)


@pytest.fixture
def clean_fixture():
    return clean(_normalize(make_synthetic_lc()))


def test_allowlist_enforcement_disjoint_from_excluded_and_proxy_columns(clean_fixture):
    """DATA-05 allowlist half: the model frame must never contain a
    disallowed column, no matter what the input frame carries."""
    X_model, _ = select_features(clean_fixture)

    assert set(X_model.columns).issubset(set(config.FEATURE_ALLOWLIST))
    disallowed = (
        set(config.EXCLUDED_LC_DECISION)
        | set(config.EXCLUDED_LEAKAGE)
        | set(config.PROXY_COLS)
    )
    assert set(X_model.columns).isdisjoint(disallowed)


def test_standalone_auc_guard_passes_on_legitimate_synthetic_features(clean_fixture):
    """DATA-05 standalone-AUC half: on the (deliberately non-leaky)
    synthetic fixture, every allowlisted feature's standalone AUC must stay
    at or below `config.LEAKAGE_AUC_THRESHOLD` — never a hardcoded, looser
    number."""
    X_model, _ = select_features(clean_fixture)
    y = clean_fixture[config.TARGET_COL]

    for col in config.NUMERIC_FEATURES:
        auc = _standalone_auc(y, X_model[col], is_categorical=False)
        assert auc <= config.LEAKAGE_AUC_THRESHOLD, (
            f"{col} standalone AUC {auc:.3f} exceeds LEAKAGE_AUC_THRESHOLD "
            f"({config.LEAKAGE_AUC_THRESHOLD}) on the synthetic fixture"
        )

    for col in config.CATEGORICAL_FEATURES:
        auc = _standalone_auc(y, X_model[col], is_categorical=True)
        assert auc <= config.LEAKAGE_AUC_THRESHOLD, (
            f"{col} standalone AUC {auc:.3f} exceeds LEAKAGE_AUC_THRESHOLD "
            f"({config.LEAKAGE_AUC_THRESHOLD}) on the synthetic fixture"
        )

    # DATE_FEATURES (earliest_cr_line) is a raw date string, not yet
    # converted to a credit-age-years numeric signal at this stage of the
    # pipeline — skipped here by design (Claude's discretion per plan).


def test_standalone_auc_guard_fires_on_injected_leakage(clean_fixture):
    """Positive control: proves the guard actually catches leakage rather
    than always passing. Inject `total_pymnt` (a real EXCLUDED_LEAKAGE
    column) built to near-perfectly separate the target directly into a
    copy of the model matrix, and assert the standalone-AUC check flags
    it (AUC > threshold)."""
    X_model, _ = select_features(clean_fixture)
    y = clean_fixture[config.TARGET_COL]

    X_bad = X_model.copy()
    # Perfectly separates the target by construction, plus tiny deterministic
    # noise so ties don't collapse the AUC computation.
    noise = pd.Series(range(len(y)), index=y.index) % 3
    X_bad["total_pymnt"] = y.astype(float) * 1000 + noise

    auc = _standalone_auc(y, X_bad["total_pymnt"], is_categorical=False)
    assert auc > config.LEAKAGE_AUC_THRESHOLD, (
        "positive control failed: injected total_pymnt leak was NOT flagged "
        f"(AUC {auc:.3f} <= threshold {config.LEAKAGE_AUC_THRESHOLD}) — the "
        "standalone-AUC guard is not firing on genuine leakage"
    )
    # And confirm it would never have been reachable via select_features in
    # the first place — total_pymnt is EXCLUDED_LEAKAGE, not allowlisted.
    assert "total_pymnt" not in config.FEATURE_ALLOWLIST
