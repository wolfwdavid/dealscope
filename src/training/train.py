"""XGBoost probability-of-default training API (MODL-01/MODL-03).

Wraps `src.features.pipeline.build_preprocessor()` and an `XGBClassifier`
into a single `Pipeline`, the train/serve contract this project standardizes
on (see `.planning/research/ARCHITECTURE.md` Pattern 1). This module owns:

- `split_xy`: turns the Phase 1 time-aware slices into (X, y) pairs, where
  X is the allowlist-only frame (`src.features.select.select_features`).
- `compute_scale_pos_weight`: class-imbalance handling via XGBoost's native
  `scale_pos_weight` (D-05) — synthetic minority oversampling techniques are
  deliberately not used anywhere in this module, since generating synthetic
  applicants on mixed categorical/numeric credit features measurably
  distorts probability calibration (see `.planning/research/PITFALLS.md`
  Pitfall 1 / Technical Debt table).
- `build_estimator`: an UNFITTED `Pipeline(preprocessor, XGBClassifier)`
  with `monotone_constraints` applied by FEATURE NAME (D-03), keyed off
  `config.MONOTONE_CONSTRAINTS` so the constraint survives regardless of
  one-hot width (see `src/features/pipeline.py`'s unprefixed output names).
- `search_hyperparams` / `train_model`: a small, documented hyperparameter
  search that selects params by VALIDATION-slice AUC only (D-04) — the TEST
  slice is never read here; Phase 3 evaluation owns it exclusively.

The raw XGBoost booster stays addressable via
`pipeline.named_steps["classifier"].get_booster()` so Phase 4's SHAP
TreeExplainer can be built directly against it later (calibration in 02-03
must not break this).
"""

import itertools
import re

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from src import config
from src.features.pipeline import build_preprocessor
from src.features.select import select_features
from src.training.split import time_aware_split

# XGBoost's DMatrix feature-name validator rejects `[`, `]`, and `<` in
# column names. One-hot-encoded category labels can legitimately contain
# these (e.g. emp_length's "< 1 year" bucket), so every column name is
# sanitized right after the preprocessor. None of the monotone-constrained
# base features (config.MONOTONE_CONSTRAINTS keys) contain these characters,
# so the constraint dict below is unaffected by this rename.
_XGB_FORBIDDEN_CHARS = re.compile(r"[\[\]<]")


def _sanitize_feature_names(X):
    """Rename any DataFrame column containing `[`, `]`, or `<` so the
    resulting names are safe XGBoost feature names (bug fix; see module
    docstring above `_XGB_FORBIDDEN_CHARS`)."""
    renamed = {c: _XGB_FORBIDDEN_CHARS.sub("_", c) for c in X.columns}
    return X.rename(columns=renamed)


def _sanitized_feature_names_out(_transformer, input_features):
    """`feature_names_out` callable for the sanitize step: mirrors the same
    per-name substitution `_sanitize_feature_names` applies at transform
    time, so sklearn's output-name validation (`set_output(transform=...)`)
    matches the actual renamed columns."""
    return [_XGB_FORBIDDEN_CHARS.sub("_", str(f)) for f in input_features]


def split_xy(clean_df):
    """Turn a cleaned frame into per-slice (X, y) pairs.

    Runs `time_aware_split` (chronological train/calibration/validation/test)
    then, for each slice, carves the allowlist-only model frame via
    `select_features` and pulls `config.TARGET_COL` as an int array.

    Returns
    -------
    dict[str, tuple[pd.DataFrame, np.ndarray]]
        Keys "train", "calibration", "validation", "test".
    """
    slices = time_aware_split(clean_df)
    out = {}
    for name, s in slices.items():
        X, _proxy = select_features(s)
        y = s[config.TARGET_COL].to_numpy().astype(int)
        out[name] = (X, y)
    return out


def compute_scale_pos_weight(y):
    """Return (#negative / #positive) on `y` as a float (D-05).

    This is XGBoost's native class-imbalance mechanism (`scale_pos_weight`)
    — synthetic minority oversampling is deliberately not used anywhere in
    this module. Falls back to 1.0 if there are zero positives (degenerate
    single-class slice), avoiding a division by zero.
    """
    y = np.asarray(y)
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    return float(neg) / float(pos) if pos else 1.0


def build_estimator(params, scale_pos_weight):
    """Return an UNFITTED `Pipeline([preprocessor, classifier])`.

    `monotone_constraints` is a DICT keyed by the ORIGINAL feature name
    (`config.MONOTONE_CONSTRAINTS`) — features absent from the dict default
    to unconstrained (0). This is robust to one-hot width because
    `build_preprocessor()` emits the constrained numeric feature names
    unprefixed (D-03).
    """
    clf = XGBClassifier(
        **config.XGB_BASE_PARAMS,
        **params,
        scale_pos_weight=scale_pos_weight,
        monotone_constraints=dict(config.MONOTONE_CONSTRAINTS),
    )
    sanitize = FunctionTransformer(
        _sanitize_feature_names, feature_names_out=_sanitized_feature_names_out
    )
    return Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("sanitize", sanitize),
            ("classifier", clf),
        ]
    )


def _candidates(search_space):
    """Yield every hyperparameter dict in the Cartesian product of
    `search_space`'s value lists (a small, fully documented grid search)."""
    keys = list(search_space)
    for combo in itertools.product(*(search_space[k] for k in keys)):
        yield dict(zip(keys, combo))


def _safe_auc(y_true, p):
    """`roc_auc_score`, guarded against a single-class slice (undefined
    AUC on tiny fixtures) by returning NaN instead of raising."""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, p))


def search_hyperparams(slices_xy, search_space=None, scale_pos_weight=None):
    """Small, documented hyperparameter search selected on VALIDATION AUC.

    Fits one candidate pipeline per point in `search_space` (default
    `config.XGB_SEARCH_SPACE`) on the TRAIN slice, scores it on the
    VALIDATION slice, and returns the highest-AUC candidate (D-04). The
    TEST slice is never read here.

    A candidate with a NaN validation AUC (degenerate single-class slice)
    is never preferred over one with a real AUC score (NaN maps to -1.0
    internally so any real score wins), but can still "win" if every
    candidate is NaN.

    Returns
    -------
    (best_params, log_rows):
        `best_params` is the winning hyperparameter dict; `log_rows` is a
        list of `{"params": ..., "val_auc": ...}` dicts, one per candidate
        evaluated, in evaluation order — the documented search log (D-04).
    """
    search_space = search_space or config.XGB_SEARCH_SPACE
    X_tr, y_tr = slices_xy["train"]
    X_val, y_val = slices_xy["validation"]
    spw = scale_pos_weight if scale_pos_weight is not None else compute_scale_pos_weight(y_tr)

    log = []
    best = None
    for params in _candidates(search_space):
        est = build_estimator(params, spw)
        est.fit(X_tr, y_tr)
        p_val = est.predict_proba(X_val)[:, 1]
        auc = _safe_auc(y_val, p_val)
        log.append({"params": params, "val_auc": auc})
        score = auc if auc == auc else -1.0  # NaN != NaN -> -1.0 sentinel
        if best is None or score > best[0]:
            best = (score, params)
    return best[1], log


def train_model(clean_df, search_space=None, scale_pos_weight=None):
    """Train the full monotone-constrained, class-weighted PD pipeline.

    Splits `clean_df` chronologically (`split_xy`), computes
    `scale_pos_weight` from the TRAIN slice (unless overridden), runs
    `search_hyperparams` (selected on VALIDATION AUC only), refits the
    winning estimator on TRAIN, and reports the final VALIDATION AUC.

    The TEST slice is never touched by this function — it is returned
    (inside `slices_xy`) purely for callers/tests to score afterward;
    Phase 3 evaluation owns test-slice reporting.

    Returns
    -------
    dict with keys:
        "pipeline": the fitted `Pipeline`, trained on TRAIN only.
        "chosen_params": the winning hyperparameter dict.
        "scale_pos_weight": the float weight used to fit `pipeline`.
        "val_auc": final VALIDATION-slice AUC of the fitted pipeline.
        "search_log": the full search log (see `search_hyperparams`).
        "slices_xy": the `split_xy` output, for downstream calibration
            (02-03) and testing without re-splitting.
    """
    slices_xy = split_xy(clean_df)
    X_tr, y_tr = slices_xy["train"]
    spw = scale_pos_weight if scale_pos_weight is not None else compute_scale_pos_weight(y_tr)

    chosen, log = search_hyperparams(slices_xy, search_space=search_space, scale_pos_weight=spw)

    pipeline = build_estimator(chosen, spw)
    pipeline.fit(X_tr, y_tr)

    X_val, y_val = slices_xy["validation"]
    val_auc = _safe_auc(y_val, pipeline.predict_proba(X_val)[:, 1])

    return {
        "pipeline": pipeline,
        "chosen_params": chosen,
        "scale_pos_weight": spw,
        "val_auc": val_auc,
        "search_log": log,
        "slices_xy": slices_xy,
    }
