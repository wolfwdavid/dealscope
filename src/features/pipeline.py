"""Single ColumnTransformer preprocessor: the train/serve feature contract (MODL-01).

Implements the Phase 2 preprocessing half of the single-Pipeline train/serve
contract (see `.planning/research/ARCHITECTURE.md` Pattern 1): one
`ColumnTransformer`, fit only on the training slice, turns the Phase 1
allowlist frame (`src.features.select.select_features` output) into a
model-ready, NAMED numeric+one-hot matrix.

Two things this module guarantees, both load-bearing for downstream Phase 2
plans:
  - `earliest_cr_line` (a raw "%b-%Y" date string) becomes a numeric
    `credit_history_years` feature, computed relative to a FIXED anchor
    (`config.CREDIT_HISTORY_ASOF`) so the transform is stateless and
    identical at train and serve time.
  - Output column names are UNPREFIXED (`verbose_feature_names_out=False`),
    so the four monotone-constrained base features
    (`config.MONOTONE_CONSTRAINTS` keys: dti, fico_range_low,
    fico_range_high, delinq_2yrs) survive under their original names —
    letting `src/training/train.py` build an XGBoost `monotone_constraints`
    dict keyed by name regardless of the one-hot matrix's width.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src import config


def _credit_age_years(X: pd.DataFrame, asof=None) -> pd.DataFrame:
    """Convert a single-column `earliest_cr_line` "%b-%Y" string frame into
    years of credit history relative to an anchor date.

    TRAINING uses the fixed `config.CREDIT_HISTORY_ASOF` snapshot anchor
    (`asof=None`, the default — stateless and identical at train time).
    SERVING re-anchors on the APPLICATION DATE by passing `asof`, wired into
    the fitted FunctionTransformer via `set_serving_anchor` (D-02).

    Negative values (earliest_cr_line postdating the anchor) can never reach
    the model: they clamp to 0 with a UserWarning. NaT-parsed rows stay NaN
    for the downstream median imputer.
    """
    col = X.iloc[:, 0]
    parsed = pd.to_datetime(col, format="%b-%Y", errors="coerce")
    anchor = pd.Timestamp(asof) if asof is not None else pd.Timestamp(config.CREDIT_HISTORY_ASOF)
    years = (anchor - parsed).dt.days / 365.25
    if (years < 0).any():  # False for NaN, so NaT rows pass through untouched
        warnings.warn(
            f"{int((years < 0).sum())} earliest_cr_line value(s) postdate anchor "
            f"{anchor.date()}; credit_history_years clamped to 0",
            UserWarning,
            stacklevel=2,
        )
        years = years.clip(lower=0)
    return years.to_frame("credit_history_years")


def _to_object_dtype(X: pd.DataFrame) -> pd.DataFrame:
    """Cast a frame's columns to plain (numpy-backed) object dtype.

    `src.data.load._normalize` stores string columns as pandas nullable
    "string" dtype, whose missing-value sentinel is `pd.NA`. A bare
    `.astype(object)` keeps `pd.NA` sentinels in the resulting object
    array, and `SimpleImputer`'s NaN-detection (`X != X`) raises
    `TypeError: boolean value of NA is ambiguous` on `pd.NA`. Converting
    column-by-column via `to_numpy(..., na_value=np.nan)` swaps every
    `pd.NA` for a real float `np.nan`, which sklearn's imputer handles.
    """
    return pd.DataFrame(
        {col: X[col].to_numpy(dtype=object, na_value=np.nan) for col in X.columns},
        index=X.index,
    )


def _credit_age_feature_names_out(_transformer, _input_features):
    """Module-level `feature_names_out` callback for the age FunctionTransformer.

    Must be a NAMED module-level function (not a lambda): the fitted pipeline
    is joblib-pickled into the artifact bundle, and standard pickle cannot
    serialize a function-local lambda by reference.
    """
    return ["credit_history_years"]


def _credit_age_transformer() -> Pipeline:
    """FunctionTransformer (date string -> credit_history_years) + median
    imputer for any unparseable/missing `earliest_cr_line` value."""
    ft = FunctionTransformer(
        _credit_age_years,
        feature_names_out=_credit_age_feature_names_out,
    )
    return Pipeline([("age", ft), ("impute", SimpleImputer(strategy="median"))])


def build_preprocessor() -> ColumnTransformer:
    """Return an UNFITTED ColumnTransformer for the Phase 1 allowlist frame.

    - Numeric features (`config.NUMERIC_FEATURES`): median-imputed, passed
      through unprefixed under their original names.
    - `earliest_cr_line` (`config.DATE_FEATURES`): converted to
      `credit_history_years` via `_credit_age_transformer`.
    - Categorical features (`config.CATEGORICAL_FEATURES`): most-frequent
      imputed, one-hot encoded (`handle_unknown="ignore"` so an unseen
      category at transform time never errors).

    No `StandardScaler` is applied: XGBoost is scale-invariant, and leaving
    values unscaled keeps Phase 4 SHAP output in the original, readable
    feature units. `.set_output(transform="pandas")` +
    `verbose_feature_names_out=False` together guarantee `.transform()`
    returns a NAMED pandas DataFrame with unprefixed column names.
    """
    numeric = Pipeline([("impute", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        [
            ("cast", FunctionTransformer(_to_object_dtype, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric, list(config.NUMERIC_FEATURES)),
            ("age", _credit_age_transformer(), list(config.DATE_FEATURES)),
            ("cat", categorical, list(config.CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,  # keep numeric names unprefixed so monotone dict matches
    )
    pre.set_output(transform="pandas")
    return pre


def transformed_feature_names(fitted_pre: ColumnTransformer) -> list[str]:
    """Return the ordered output column names of a FITTED preprocessor.

    Thin helper over `get_feature_names_out()` so downstream modules (e.g.
    `src/training/train.py` building the XGBoost `monotone_constraints`
    dict) have one canonical place to fetch the transformed feature order.
    """
    return list(fitted_pre.get_feature_names_out())


def set_serving_anchor(fitted_pipeline, asof) -> None:
    """Re-anchor credit_history_years on the APPLICATION DATE for serving (D-02).

    Mutates the FITTED pipeline instance's age FunctionTransformer kw_args so
    every subsequent .transform()/.predict_proba() computes credit history
    relative to `asof` instead of the training-time CREDIT_HISTORY_ASOF
    snapshot. Instance-scoped: training code never calls this, so the
    train-time transform stays anchored on the fixed snapshot.
    `fitted_pipeline` is the full model Pipeline whose first step is named
    "preprocessor" (the artifact bundle's `pipeline`), or any Pipeline
    exposing that step name.
    """
    ft = (
        fitted_pipeline.named_steps["preprocessor"]
        .named_transformers_["age"]
        .named_steps["age"]
    )
    ft.kw_args = {"asof": pd.Timestamp(asof)}
