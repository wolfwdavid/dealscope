---
phase: 02-model-training-calibration
plan: 02
subsystem: ml-pipeline
tags: [xgboost, monotone-constraints, class-imbalance, hyperparameter-search, scikit-learn]

# Dependency graph
requires:
  - phase: 02-model-training-calibration
    plan: 01
    provides: MONOTONE_CONSTRAINTS, XGB_BASE_PARAMS, XGB_SEARCH_SPACE, build_preprocessor()
affects: [02-03-calibration-threshold, 02-04-artifact]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Pipeline(preprocessor, sanitize, classifier): a name-sanitizing FunctionTransformer sits between the ColumnTransformer and XGBClassifier so one-hot category labels containing XGBoost-forbidden characters ([, ], <) never reach the booster, while the monotone-constrained numeric feature names (none of which contain those characters) pass through unaffected"
    - "monotone_constraints as a DICT keyed by original feature name (not a positional tuple), so the constraint is robust to one-hot width drift"
    - "Hyperparameter search is a manual itertools.product grid loop scored on the VALIDATION slice only, logged as a list of {params, val_auc} rows returned to the caller (not GridSearchCV, to keep validation-only scoring explicit and auditable)"

key-files:
  created: [src/training/train.py, tests/test_train.py]
  modified: []

key-decisions:
  - "Added a 'sanitize' Pipeline step (FunctionTransformer) between the preprocessor and XGBClassifier to strip XGBoost-forbidden characters ([, ], <) from one-hot column names — discovered via the fixture's emp_length '< 1 year' category, which XGBoost's DMatrix feature-name validator rejects outright"
  - "search_hyperparams/train_model use a hand-rolled itertools.product grid loop (not sklearn's GridSearchCV) so validation-slice-only scoring is explicit in the code, not hidden inside a CV splitter"
  - "NaN validation AUC (single-class validation slice) is mapped to a -1.0 internal sentinel so any real AUC always outranks it, while still allowing the search to complete if every candidate is degenerate"

patterns-established:
  - "Pattern: any FunctionTransformer that renames pandas columns inside a Pipeline with set_output(transform='pandas') active must supply a matching feature_names_out callable (not the 'one-to-one' shorthand) or sklearn's output-name validation raises a mismatch ValueError at fit time"

requirements-completed: [MODL-01, MODL-03]

# Metrics
duration: 5min
completed: 2026-07-08
---

# Phase 2 Plan 02: XGBoost Training with Monotone Constraints Summary

**Built `src/training/train.py`: a single sklearn Pipeline (named preprocessor + name-sanitizer + XGBClassifier) trained on the Phase 1 train slice with `scale_pos_weight` class balancing and a `monotone_constraints` dict keyed by feature name, selected via a small documented grid search scored exclusively on the validation slice.**

## Performance

- **Duration:** ~5 min
- **Completed:** 2026-07-08T17:13:00Z
- **Tasks:** 2
- **Files modified:** 2 (both created)

## Accomplishments
- `split_xy()` turns the Phase 1 chronological slices into per-slice `(X_allowlist, y)` pairs via `select_features` + `config.TARGET_COL`
- `compute_scale_pos_weight()` implements D-05 class-imbalance handling (`#neg/#pos`) — no resampling/oversampling anywhere in the module (verified by negative grep in both the plan's acceptance criteria and the phase-level verification block)
- `build_estimator()` returns an unfitted `Pipeline(preprocessor, sanitize, classifier)` with `monotone_constraints=dict(config.MONOTONE_CONSTRAINTS)` keyed by the original (unprefixed) feature name — `dti`/`delinq_2yrs` constrained `+1`, `fico_range_low`/`fico_range_high` constrained `-1` (D-03)
- `search_hyperparams()` grid-searches `config.XGB_SEARCH_SPACE` (or a caller-supplied tiny space for tests), fitting each candidate on TRAIN and scoring only on VALIDATION, returning the winning params plus a full `{params, val_auc}` log (D-04) — the TEST slice is never read anywhere in this module
- `train_model()` orchestrates split → search → final fit → validation AUC report, returning the fitted pipeline, chosen params, `scale_pos_weight`, `val_auc`, `search_log`, and `slices_xy` (the last for calibration/testing without re-splitting)
- The raw XGBoost booster remains addressable via `pipeline.named_steps["classifier"].get_booster()`, proven both structurally (Test A) and via its own saved JSON config containing non-trivial monotone-constraint entries (Test B) — load-bearing for Phase 4 SHAP TreeExplainer
- Behavioral monotonicity proven on the fixture: sweeping `dti` and `delinq_2yrs` upward never decreases P(bad); sweeping `fico_range_low` upward never increases it (non-strict `np.diff` tolerance, since a flat response on a 20-tree tiny fixture does not violate a monotone constraint)
- Reproducibility proven: two independent `train_model` calls on identical inputs produce `np.array_equal` test-slice `predict_proba` output (fixed `RANDOM_SEED`, `n_jobs=1`, deterministic `hist` tree method)

## Task Commits

Each task was committed atomically:

1. **Task 1: Implement training API — split_xy, scale_pos_weight, monotone-constrained XGBClassifier, validation-slice search** - `c383b19` (feat)
2. **Task 2: Prove monotonicity (booster config + behavioral) and reproducibility on the fixture** - `15b0a17` (test)

## Files Created/Modified
- `src/training/train.py` - `split_xy`, `compute_scale_pos_weight`, `build_estimator`, `search_hyperparams`, `train_model`, plus the `_sanitize_feature_names`/`_sanitized_feature_names_out` bug-fix helpers
- `tests/test_train.py` - 5 behavioral tests (raw booster addressable, booster config records constraints, behavioral monotonicity sweeps, reproducibility, scale_pos_weight-matches-class-ratio)

## Decisions Made
- Inserted a `"sanitize"` Pipeline step between the preprocessor and the classifier rather than modifying `build_preprocessor()` (Phase 2 Plan 01's contract) — keeps the XGBoost-specific feature-name constraint local to the training module, since Phase 1's `OneHotEncoder` category labels are legitimately allowed to contain `<`/`[`/`]` for other consumers.
- Used a hand-rolled `itertools.product` grid loop for the hyperparameter search instead of `GridSearchCV`, so the "scored on validation only, never test" contract (D-04) is explicit in the code path rather than relying on a CV splitter's fold semantics, which would be easy to misconfigure into leaking test data.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Fixed XGBoost `ValueError: feature_names must be string, and may not contain [, ] or <`**
- **Found during:** Task 1, first manual acceptance-criteria run of `train_model`
- **Issue:** The fixture's `emp_length` category `"< 1 year"` one-hot-encodes to a column literally named `emp_length_< 1 year`. XGBoost's `DMatrix`/`QuantileDMatrix` feature-name validator raises a hard `ValueError` on any column name containing `[`, `]`, or `<`, so `est.fit(X_tr, y_tr)` failed inside `search_hyperparams` before any model could train.
- **Fix:** Added a `"sanitize"` step (`FunctionTransformer(_sanitize_feature_names, feature_names_out=_sanitized_feature_names_out)`) between `"preprocessor"` and `"classifier"` in `build_estimator()`'s Pipeline. It replaces `[`, `]`, `<` with `_` in every column name via regex. A first attempt using `feature_names_out="one-to-one"` failed sklearn's `set_output(transform="pandas")` output-name validation (renamed columns didn't match the claimed "identity" names), so a proper `feature_names_out` callable mirroring the same substitution was supplied instead. None of the four `config.MONOTONE_CONSTRAINTS` keys (`dti`, `fico_range_low`, `fico_range_high`, `delinq_2yrs`) contain these characters, so the constraint dict is unaffected by the rename.
- **Files modified:** src/training/train.py
- **Verification:** The plan's Task 1 acceptance-criteria one-liner (`train_model(...)` on the fixture, `predict_proba` in `[0,1]`) now exits 0; full `tests/test_train.py` (5 tests) and the full suite (46 tests) are green.
- **Committed in:** `c383b19` (Task 1 commit)

---

**Total deviations:** 1 auto-fixed (1 bug fix)
**Impact on plan:** Necessary for correctness — without this fix, `train_model`/`search_hyperparams` could not fit on any real-shaped Lending Club categorical data containing a `<`-bearing category label (e.g. `emp_length`'s `"< 1 year"` bucket is a genuine Lending Club value, not a fixture artifact), which would have blocked training entirely. No scope creep; the fix is contained to a single new Pipeline step inside `build_estimator()`.

## Issues Encountered
None beyond the auto-fixed feature-name issue documented above.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- `train_model()` returns `slices_xy["calibration"]` (unused by this plan) ready for plan 02-03's `CalibratedClassifierCV(cv="prefit")` fit.
- `pipeline.named_steps["classifier"].get_booster()` is proven addressable and carries verifiable monotone constraints — Phase 4 SHAP TreeExplainer can be built directly against it once 02-03 wraps (not replaces) this pipeline.
- The documented search log (`search_log`) and chosen params (`chosen_params`) are available in `train_model`'s return dict for 02-04's artifact metadata bundle.
- No blockers identified for plan 02-03.

---
*Phase: 02-model-training-calibration*
*Completed: 2026-07-08*

## Self-Check: PASSED

All created files verified present on disk; both task commits (`c383b19`, `15b0a17`) verified present in git history.
