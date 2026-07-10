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
from src.explainability.reason_codes import reason_for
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


def explain_decision(
    applicant: pd.DataFrame, bundle: dict, top_n: int = 4, explainer=None
) -> dict:
    """Per-applicant score + decision + mapped SHAP drivers (EXPL-02).

    explainer: optional pre-built TreeExplainer (Phase 5 memoizes one at
    process start; per-request rebuilds are wasteful).

    FROZEN CONTRACT — Phase 5's Gradio demo consumes this dict verbatim; do
    not add, remove, or rename keys without updating that consumer:

    ``{
        "score": float,        # CALIBRATED P(bad) shown to the user (D-03)
        "threshold": float,    # approve/decline cutoff from artifact metadata
        "decision": str,       # "approve" iff score <= threshold else "decline"
        "base_value": float,   # explainer expected raw margin (log-odds)
        "drivers": [           # ALL 18 original features, sorted |shap| desc
            {"feature": str, "shap_value": float, "direction": str}, ...
        ],
        "top_reasons": [       # up to top_n ADVERSE drivers (D-01), possibly []
            {"feature": str, "reason_code": str, "shap_value": float,
             "direction": "increases_risk"}, ...
        ],
    }``

    Dual path (D-03): the score is `calibrator.predict_proba` — the
    calibrated probability the user sees — while the SHAP attribution is
    computed on the RAW booster that actually drove it (never the
    calibration wrapper; shap/shap#899).

    Direction semantics are NON-CAUSAL (D-04): "increases_risk" means the
    booster's margin toward P(bad) rose because of the association the model
    weighted for this feature's value — it is a statement about the model's
    score, never a real-world causal claim about default.

    top_reasons (D-01): drivers with POSITIVE aggregated SHAP push the
    margin toward higher P(bad), i.e. toward DECLINE — these are the
    "most-negative-for-the-applicant" contributions. They are sorted by
    shap_value descending, capped at `top_n` (default 4, the FCRA/ECOA
    adverse-action convention), and each carries its plain-language
    `reason_code` from `src.explainability.reason_codes`. Fewer than top_n
    adverse drivers yields fewer entries; zero yields []. Reasons are
    computed regardless of the decision — the adverse-action NOTICE layer
    (src/explainability/adverse_action.py) is what gates on decline.

    `applicant` must be a 1-row raw allowlist-schema DataFrame (the columns
    in `metadata["feature_list"]` / `select_features` output).

    Structured data only — no printing, no plotting.
    """
    if len(applicant) != 1:
        raise ValueError(
            f"explain_decision expects exactly 1 row, got {len(applicant)}"
        )
    pipeline, calibrator, metadata = (
        bundle["pipeline"],
        bundle["calibrator"],
        bundle["metadata"],
    )

    # Score: calibrated P(bad) — what the user sees (D-03).
    score = float(calibrator.predict_proba(applicant)[:, 1][0])

    # Decision: the exact src/training/threshold.py rule — never re-derived.
    threshold = float(metadata["threshold"])
    decision = "approve" if score <= threshold else "decline"

    # Attribution: raw booster SHAP on the preprocessed matrix (D-03),
    # aggregated back to the 18 original feature names (D-04).
    X_trans = preprocess_for_shap(pipeline, applicant)
    explainer = explainer if explainer is not None else build_explainer(pipeline)
    sv = np.asarray(explainer.shap_values(X_trans))
    base_value = float(np.ravel(explainer.expected_value)[0])
    agg = aggregate_shap(sv, list(X_trans.columns), feature_group_map(pipeline))
    row = agg.iloc[0]

    drivers = sorted(
        (
            {
                "feature": f,
                "shap_value": float(v),
                "direction": "increases_risk" if v > 0 else "decreases_risk",
            }
            for f, v in row.items()
        ),
        key=lambda d: abs(d["shap_value"]),
        reverse=True,
    )

    top_reasons = [
        {
            "feature": d["feature"],
            "reason_code": reason_for(d["feature"]),
            "shap_value": d["shap_value"],
            "direction": d["direction"],
        }
        for d in sorted(
            (d for d in drivers if d["shap_value"] > 0),
            key=lambda d: d["shap_value"],
            reverse=True,
        )[:top_n]
    ]

    return {
        "score": score,
        "threshold": threshold,
        "decision": decision,
        "base_value": base_value,
        "drivers": drivers,
        "top_reasons": top_reasons,
    }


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
