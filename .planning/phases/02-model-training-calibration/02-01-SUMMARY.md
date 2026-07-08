---
phase: 02-model-training-calibration
plan: 01
subsystem: ml-pipeline
tags: [xgboost, scikit-learn, column-transformer, feature-engineering, monotone-constraints]

# Dependency graph
requires:
  - phase: 01-data-foundation-leakage-safe-feature-engineering
    provides: FEATURE_ALLOWLIST, select_features(), clean(), _normalize(), synthetic fixture
provides:
  - Phase 2 modeling constants in src/config.py (MONOTONE_CONSTRAINTS, DEFAULT_LGD, DEFAULT_MARGIN, XGB_BASE_PARAMS, XGB_SEARCH_SPACE, CREDIT_HISTORY_ASOF, MODELS_DIR, ARTIFACT_PATH)
  - build_preprocessor() single ColumnTransformer with named pandas output
  - transformed_feature_names() helper for constraint-dict lookups
affects: [02-02-training, 02-03-calibration-threshold, 02-04-artifact]

# Tech tracking
tech-stack:
  added: [xgboost 3.2.0 (already installed, confirmed importable)]
  patterns:
    - "Single ColumnTransformer as the train/serve preprocessing contract (verbose_feature_names_out=False keeps monotone-constrained feature names unprefixed)"
    - "Stateless date-to-numeric feature derivation anchored to a fixed constant (CREDIT_HISTORY_ASOF) rather than 'today', so train/serve transforms are byte-identical"

key-files:
  created: [src/features/pipeline.py, tests/test_pipeline.py]
  modified: [src/config.py, tests/test_config.py]

key-decisions:
  - "Cast categorical columns from pandas nullable 'string' dtype to numpy object dtype (na_value=np.nan) before SimpleImputer, since sklearn's NaN-detection (X != X) raises TypeError on pd.NA sentinels"
  - "No StandardScaler in the preprocessor: XGBoost is scale-invariant and unscaled values keep Phase 4 SHAP output in original, interpretable units"
  - "credit_history_years computed relative to the fixed DATA_SNAPSHOT anchor (documented approximation), not 'today', for train/serve determinism"

patterns-established:
  - "Pattern: FunctionTransformer steps inside a Pipeline branch of a ColumnTransformer must declare feature_names_out explicitly (lambda or 'one-to-one') or get_feature_names_out() breaks on the whole ColumnTransformer"

requirements-completed: [MODL-01, MODL-03]

# Metrics
duration: 9min
completed: 2026-07-08
---

# Phase 2 Plan 01: Modeling Config + Named Preprocessor Summary

**Extended src/config.py with the Phase 2 monotone-constraint map, cost/threshold defaults, and XGBoost search grid; built a single named ColumnTransformer (build_preprocessor()) that turns the Phase 1 allowlist frame into a NaN-free, unprefixed numeric+one-hot matrix including a derived credit_history_years feature.**

## Performance

- **Duration:** 9 min
- **Started:** 2026-07-08T12:59:06-04:00 (prior plan commit baseline)
- **Completed:** 2026-07-08T13:07:40-04:00
- **Tasks:** 2
- **Files modified:** 4 (2 created, 2 modified)

## Accomplishments
- All Phase 2 modeling constants (MONOTONE_CONSTRAINTS, DEFAULT_LGD, DEFAULT_MARGIN, XGB_BASE_PARAMS, XGB_SEARCH_SPACE, CREDIT_HISTORY_ASOF, MODELS_DIR, ARTIFACT_PATH) are importable from src/config.py, with invariant tests proving constraint keys are valid NUMERIC_FEATURES and directions are in {-1, 1}
- build_preprocessor() produces a single, unfitted ColumnTransformer that, after fit/transform on the 48-row fixture, emits a NAMED pandas DataFrame with zero NaNs
- The four monotone-constrained base features (dti, fico_range_low, fico_range_high, delinq_2yrs) survive preprocessing verbatim (unprefixed), so a future XGBoost monotone_constraints dict can address them by name regardless of one-hot width
- earliest_cr_line (raw "%b-%Y" string) is converted to a numeric credit_history_years feature via a stateless transform anchored to CREDIT_HISTORY_ASOF
- Confirmed xgboost 3.2.0 already importable in the local Python 3.11 environment (no install needed)

## Task Commits

Each task was committed atomically:

1. **Task 1: Install xgboost and extend src/config.py with Phase 2 modeling constants** - `c996a27` (feat)
2. **Task 2: Build the ColumnTransformer preprocessor with named pandas output** - `ff03ede` (feat)

_No separate plan-metadata commit required by this workflow variant; this SUMMARY commit closes the plan._

## Files Created/Modified
- `src/config.py` - Appended MONOTONE_CONSTRAINTS, DEFAULT_LGD, DEFAULT_MARGIN, XGB_BASE_PARAMS, XGB_SEARCH_SPACE, CREDIT_HISTORY_ASOF, MODELS_DIR, ARTIFACT_PATH (Phase 1 constants untouched)
- `tests/test_config.py` - Added 4 invariant tests for the new constants (constraint keys subset of NUMERIC_FEATURES, constraint values in {-1,1}, cost defaults in (0,1), search-space params non-empty lists)
- `src/features/pipeline.py` - New module: `build_preprocessor()` (ColumnTransformer: numeric median-impute, credit-age derivation, categorical most-frequent-impute + one-hot, unprefixed pandas output) and `transformed_feature_names()` helper
- `tests/test_pipeline.py` - New behavioral test suite: no-NaN transform, monotone-constrained names present, credit_history_years present/finite, unseen-category holdout transform, feature-names helper parity

## Decisions Made
- Categorical columns are explicitly cast from pandas nullable `"string"` dtype to numpy object dtype (via `Series.to_numpy(dtype=object, na_value=np.nan)`) inside the categorical Pipeline branch before imputing — see Deviations below.
- No `StandardScaler` — XGBoost is scale-invariant and keeping raw units makes Phase 4 SHAP values directly interpretable in original feature units (dollars, years, percentages) rather than z-scores.
- `credit_history_years` is computed relative to the fixed `CREDIT_HISTORY_ASOF` (= `DATA_SNAPSHOT`, "2018-12-31") rather than "today," documented as an approximation so the transform is stateless and identical at train and serve time.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Fixed `TypeError: boolean value of NA is ambiguous` in categorical SimpleImputer**
- **Found during:** Task 2 (test_pipeline.py first run)
- **Issue:** `src.data.load._normalize` stores every object/string column as pandas nullable `"string"` dtype, whose missing-value sentinel is `pd.NA`. scikit-learn 1.5.2's `SimpleImputer` NaN-detection path (`X != X`) raises `TypeError: boolean value of NA is ambiguous` when it encounters `pd.NA` inside an object-dtype array (a plain `.astype(object)` cast is insufficient — it preserves the `pd.NA` sentinel rather than converting it to a float `NaN`).
- **Fix:** Added a `_to_object_dtype()` helper that converts each categorical column via `Series.to_numpy(dtype=object, na_value=np.nan)`, swapping every `pd.NA` for a real `float('nan')`, and inserted it as a `"cast"` step (with `feature_names_out="one-to-one"` so `ColumnTransformer.get_feature_names_out()` still resolves) at the head of the categorical Pipeline branch, before `SimpleImputer`.
- **Files modified:** src/features/pipeline.py
- **Verification:** `python -m pytest tests/test_pipeline.py -q` — all 5 tests pass (previously all 5 failed with the TypeError); full suite `python -m pytest -q` — 41/41 pass.
- **Committed in:** `ff03ede` (Task 2 commit)

---

**Total deviations:** 1 auto-fixed (1 bug fix)
**Impact on plan:** Necessary for correctness — without this fix, `build_preprocessor()` could not fit on the real (nullable-string-typed) categorical columns produced by Phase 1's loader, which would have blocked every downstream Phase 2 plan. No scope creep; fix is contained to the categorical branch of `build_preprocessor()`.

## Issues Encountered
None beyond the auto-fixed dtype issue documented above.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- `src.config` now carries every Phase 2 constant plan 02-02 (training) needs to build the XGBoost monotone-constraints dict, class-weighting, and search loop.
- `src.features.pipeline.build_preprocessor()` is the single preprocessing contract plan 02-02 wraps in a `Pipeline([("preprocessor", ...), ("classifier", XGBClassifier(...))])`.
- No blockers identified for plan 02-02.

---
*Phase: 02-model-training-calibration*
*Completed: 2026-07-08*

## Self-Check: PASSED

All created/modified files verified present on disk; both task commits (`c996a27`, `ff03ede`) verified present in git history.
