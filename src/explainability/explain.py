"""SHAP explanation engine on the RAW XGBoost booster (EXPL-01, D-03, D-04).

D-03: `shap.TreeExplainer` is built on the raw booster obtained via
`pipeline.named_steps["classifier"].get_booster()` and applied to the
PREPROCESSED feature matrix — NEVER on sklearn's calibration wrapper
(shap/shap#899: TreeExplainer cannot see through the calibration wrapper,
and the wrapper's sigmoid is not a tree). The calibrated
probability is what's shown to the user; the SHAP attribution explains the
underlying booster score that drove it.

D-04: SHAP values are mapped back to the ORIGINAL human-facing allowlist
feature names. One-hot categorical contributions are SUMMED into their
parent feature (Shapley values are additive, so the per-category
contributions of e.g. `purpose_*` columns aggregate exactly to a single
`purpose` contribution), and the derived `credit_history_years` column maps
back to `earliest_cr_line`. All downstream language must stay non-causal —
these values describe what the model weighted, never real-world causation.

Every function returns STRUCTURED data (DataFrames/dicts) — no printing, no
plotting. Phase 5's Gradio demo and the tests consume the same objects.
"""

import numpy as np
import pandas as pd
import shap

from src import config
from src.training.train import _XGB_FORBIDDEN_CHARS  # single source of truth for sanitize rule


def build_explainer(pipeline) -> shap.TreeExplainer:
    """Return a TreeExplainer on the pipeline's RAW booster (D-03).

    Uses `feature_perturbation="tree_path_dependent"` EXPLICITLY: no
    background/reference dataset is needed (the explainer reads cover
    statistics recorded in the trees), which keeps the artifact lightweight,
    and passing it explicitly pins the exact tree-path-dependent algorithm
    regardless of shap default/deprecation changes around the implicit
    no-background fallback.

    NEVER construct this from the calibrated wrapper — only from the fitted
    base pipeline's classifier step (shap/shap#899).
    """
    booster = pipeline.named_steps["classifier"].get_booster()
    return shap.TreeExplainer(booster, feature_perturbation="tree_path_dependent")


def preprocess_for_shap(pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Return `pipeline[:-1].transform(X)`: the NAMED, sanitized matrix the
    booster actually sees (preprocessor + sanitize steps, classifier
    excluded). SHAP values must be computed on THIS matrix so column order
    and names line up with the booster's feature names."""
    return pipeline[:-1].transform(X)


def feature_group_map(pipeline) -> dict[str, str]:
    """Map every transformed/sanitized column name -> its ORIGINAL allowlist
    feature (D-04).

    Construction (never parse names by splitting on "_" — category labels
    themselves contain underscores):
    - numeric features pass through under their original names,
    - the derived `credit_history_years` column maps to `earliest_cr_line`,
    - one-hot columns are reconstructed from the FITTED OneHotEncoder's
      `categories_` as `f"{feature}_{category}"` and then sanitized with the
      exact same `_XGB_FORBIDDEN_CHARS` substitution `src/training/train.py`
      applies (e.g. "emp_length_< 1 year" -> "emp_length__ 1 year"), so the
      map's keys match the booster's real column names by construction.
    """
    mapping: dict[str, str] = {f: f for f in config.NUMERIC_FEATURES}
    mapping["credit_history_years"] = "earliest_cr_line"

    ohe = pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
    for feat, cats in zip(config.CATEGORICAL_FEATURES, ohe.categories_):
        for cat in cats:
            mapping[_XGB_FORBIDDEN_CHARS.sub("_", f"{feat}_{cat}")] = feat
    return mapping


def aggregate_shap(
    shap_matrix: np.ndarray, columns: list[str], group_map: dict[str, str]
) -> pd.DataFrame:
    """Aggregate a (n_rows, n_transformed) SHAP matrix to (n_rows, 18) by
    summing each original feature's child columns (D-04).

    Shapley additivity makes the per-column sum the exact contribution of
    the parent feature. Column order follows `config.FEATURE_ALLOWLIST`;
    fails loud if any transformed column has no group mapping (drift guard).
    """
    missing = [c for c in columns if c not in group_map]
    if missing:
        raise ValueError(
            f"Transformed columns missing from feature group map: {missing} — "
            "feature_group_map() has drifted from the fitted preprocessor"
        )
    per_column = pd.DataFrame(np.asarray(shap_matrix), columns=list(columns))
    grouped = per_column.T.groupby([group_map[c] for c in columns]).sum().T
    return grouped.reindex(columns=list(config.FEATURE_ALLOWLIST), fill_value=0.0)


def global_importance(pipeline, X: pd.DataFrame) -> dict:
    """Global mean-|SHAP| importance per ORIGINAL feature over X (EXPL-01).

    Returns structured data only (no printing/plotting):
    ``{"importances": [{"feature", "mean_abs_shap"}, ...18, sorted desc],
    "n_rows": int, "base_value": float}``. `base_value` is the explainer's
    expected raw margin (log-odds space), normalized to a scalar across
    shap's scalar-vs-array return variants.
    """
    X_trans = preprocess_for_shap(pipeline, X)
    explainer = build_explainer(pipeline)
    sv = explainer.shap_values(X_trans)  # binary:logistic -> single (n, m) margin array
    base = float(np.ravel(explainer.expected_value)[0])
    agg = aggregate_shap(np.asarray(sv), list(X_trans.columns), feature_group_map(pipeline))
    return {
        "importances": [
            {"feature": f, "mean_abs_shap": float(v)}
            for f, v in agg.abs().mean(axis=0).sort_values(ascending=False).items()
        ],
        "n_rows": int(len(X_trans)),
        "base_value": base,
    }
