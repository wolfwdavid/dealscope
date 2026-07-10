"""Serve-time application-date anchoring for credit_history_years (D-02, DEMO-05).

Training keeps the fixed `config.CREDIT_HISTORY_ASOF` snapshot anchor;
serving re-anchors the FITTED pipeline instance on the application date via
`set_serving_anchor` without retraining. Negative credit-history values
(earliest_cr_line postdating the anchor) can never reach the model: they
clamp to 0 and emit a UserWarning.
"""

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src import config
from src.data.clean import clean
from src.data.load import _normalize
from src.features.pipeline import _credit_age_years, build_preprocessor, set_serving_anchor
from src.features.select import select_features
from tests.fixtures.synthetic_lc import make_synthetic_lc


def _fixture_X():
    """Cleaned fixture allowlist frame (the model-input schema)."""
    X_model, _proxy = select_features(clean(_normalize(make_synthetic_lc())))
    return X_model


def test_training_default_anchor_unchanged():
    # No asof -> fixed CREDIT_HISTORY_ASOF anchor (2018-12-31).
    out = _credit_age_years(pd.DataFrame({"earliest_cr_line": ["Jun-2010"]}))
    assert abs(out["credit_history_years"].iloc[0] - 8.58) < 0.02


def test_explicit_asof_reanchors():
    out = _credit_age_years(
        pd.DataFrame({"earliest_cr_line": ["Jun-2010"]}), asof="2026-07-10"
    )
    assert abs(out["credit_history_years"].iloc[0] - 16.11) < 0.02


def test_negative_clamps_to_zero_with_userwarning():
    # earliest_cr_line postdates the anchor -> clamp to exactly 0.0 + warn.
    with pytest.warns(UserWarning, match="clamped"):
        out = _credit_age_years(
            pd.DataFrame({"earliest_cr_line": ["Jan-2030"]}), asof="2026-07-10"
        )
    assert out["credit_history_years"].iloc[0] == 0.0


def test_set_serving_anchor_mutates_fitted_instance():
    X = _fixture_X()
    p = Pipeline([("preprocessor", build_preprocessor())])
    p.fit(X)

    row = X.iloc[[0]]
    before = p.transform(row)["credit_history_years"].iloc[0]

    set_serving_anchor(p, "2026-07-10")
    after = p.transform(row)["credit_history_years"].iloc[0]

    expected_growth = (
        pd.Timestamp("2026-07-10") - pd.Timestamp(config.CREDIT_HISTORY_ASOF)
    ).days / 365.25  # ~7.53 years
    assert abs((after - before) - expected_growth) < 0.05


def test_training_path_untouched_mutation_is_instance_scoped():
    X = _fixture_X()
    row = X.iloc[[0]]

    fresh_a = Pipeline([("preprocessor", build_preprocessor())])
    fresh_a.fit(X)
    baseline = fresh_a.transform(row)["credit_history_years"].iloc[0]

    # Mutate a DIFFERENT fitted instance; the fresh one must be unaffected.
    mutated = Pipeline([("preprocessor", build_preprocessor())])
    mutated.fit(X)
    set_serving_anchor(mutated, "2026-07-10")

    again = fresh_a.transform(row)["credit_history_years"].iloc[0]
    assert again == baseline

    # And a brand-new fit after the mutation still anchors on the snapshot.
    fresh_b = Pipeline([("preprocessor", build_preprocessor())])
    fresh_b.fit(X)
    assert fresh_b.transform(row)["credit_history_years"].iloc[0] == pytest.approx(
        baseline
    )
