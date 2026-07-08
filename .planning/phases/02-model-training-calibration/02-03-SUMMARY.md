---
phase: 02-model-training-calibration
plan: 03
subsystem: ml-pipeline
tags: [scikit-learn, calibration, cost-based-threshold, shap-compatibility, xgboost]

# Dependency graph
requires:
  - phase: 02-model-training-calibration
    plan: 02
    provides: train_model() fitted base pipeline + slices_xy (train/calibration/validation/test)
provides:
  - src/training/calibrate.py — calibrate(base_pipeline, X_calib, y_calib, method="sigmoid") -> CalibratedClassifierCV(cv="prefit"), SHAP-safe
  - src/training/threshold.py — expected_loss_threshold(y_true, p_bad, lgd, margin, grid) -> dict with threshold + cost assumptions
affects: [02-04-artifact, 04-explainability]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "CalibratedClassifierCV(base_pipeline, method='sigmoid', cv='prefit') wraps an already-fitted pipeline without refitting the booster, so base_pipeline.named_steps['classifier'].get_booster() stays addressable for Phase 4 shap.TreeExplainer (shap#899)"
    - "expected_loss_threshold() is a pure, data-agnostic function (no model dependency) that sweeps a threshold grid minimizing (approved_bad*lgd + declined_good*margin)/n, returning both the chosen threshold and the cost assumptions used, ready for artifact metadata storage"

key-files:
  created: [src/training/calibrate.py, tests/test_calibrate.py, src/training/threshold.py, tests/test_threshold.py]
  modified: []

key-decisions:
  - "calibrate() is a thin 2-line wrapper (CalibratedClassifierCV(...).fit(...)) rather than adding retry/fallback logic for degenerate slices, since the fixture's actual calibration slice (7 rows, 1 bad / 6 good) is not single-class in practice — the documented stratified-sampling fallback lives in the test file's calibration-set helper, not in production code, since production always calls this on the real Phase 1 calibration slice"
  - "Ties on the expected-loss cost curve resolve to the lowest (argmin-first) threshold, i.e. the stricter/more conservative cutoff for a lender, per the plan's documented tie-break rule"

patterns-established: []

requirements-completed: [MODL-02, MODL-04]

# Metrics
duration: 3min
completed: 2026-07-08
---

# Phase 2 Plan 03: Calibration & Cost-Based Threshold Summary

**Wrapped the fitted XGBoost pipeline in `CalibratedClassifierCV(cv="prefit")` fit on the Phase 1 calibration slice (raw booster still addressable for Phase 4 SHAP) and built a pure expected-dollar-loss threshold selector with tunable LGD/margin cost assumptions.**

## Performance

- **Duration:** ~3 min
- **Completed:** 2026-07-08T17:17:58-04:00
- **Tasks:** 2
- **Files modified:** 4 (all created)

## Accomplishments
- `calibrate(base_pipeline, X_calib, y_calib, method="sigmoid")` in `src/training/calibrate.py` wraps an ALREADY-FITTED pipeline with `CalibratedClassifierCV(..., cv="prefit")` fit on the calibration slice, with no resampling applied anywhere upstream or here (D-05 discipline preserved)
- Calibrated probabilities proven in `[0, 1]` and finite on held-out data; raw booster proven addressable post-calibration via `base_pipeline.named_steps["classifier"].get_booster()` (SHAP-safe, D-06); `cv="prefit"` proven structurally via `len(cal.calibrated_classifiers_) == 1` (a single canonical booster, not a k-fold ensemble)
- `expected_loss_threshold(y_true, p_bad, lgd=None, margin=None, grid=None)` in `src/training/threshold.py` sweeps a 99-point threshold grid minimizing `(approved_bad*lgd + declined_good*margin)/n`, returning `{"threshold", "lgd", "margin", "expected_cost_per_loan", "grid", "cost_curve"}` — defaults pulled from `config.DEFAULT_LGD`/`config.DEFAULT_MARGIN` (D-01/D-02) and always echoed back for artifact-metadata storage
- Cost-ratio direction proven on a deterministic 8-point synthetic scenario: a higher LGD/margin ratio (0.95/0.02) yields a threshold `<=` a lower-ratio scenario (0.05/0.95), matching the "stricter cutoff when default losses dominate" economic intuition
- Verified against the real fixture: the Phase 1 chronological calibration slice (7 rows: 1 bad / 6 good) is not single-class in practice, so `calibrate()` was also manually exercised end-to-end against it (not just the test's documented fallback path) with valid `[0,1]` output

## Task Commits

Each task was committed atomically:

1. **Task 1: Calibrate the fitted pipeline with CalibratedClassifierCV(cv="prefit") on the calibration slice** - `357b7d6` (feat)
2. **Task 2: Cost-based expected-loss threshold selection with tunable LGD/margin** - `f2f822e` (feat)

## Files Created/Modified
- `src/training/calibrate.py` - `calibrate()`: wraps a fitted pipeline in `CalibratedClassifierCV(cv="prefit")` on the calibration slice
- `tests/test_calibrate.py` - 3 tests: `[0,1]` probability contract, booster addressable post-calibration, single `calibrated_classifiers_` entry proving `cv="prefit"`; includes a documented stratified-sampling fallback helper for a hypothetically single-class calibration slice
- `src/training/threshold.py` - `expected_loss_threshold()`: pure expected-dollar-loss threshold grid search with tunable LGD/margin
- `tests/test_threshold.py` - 4 tests: default assumptions surfaced, custom assumptions echoed, cost-ratio direction, expected-cost non-negativity and cost-curve-min consistency

## Decisions Made
- Kept `calibrate()` as a minimal, literal wrapper matching the plan's exact specification (`CalibratedClassifierCV(base_pipeline, method=method, cv="prefit")`) rather than adding any single-class-slice guard in production code — the guard belongs in the test's calibration-set construction (documented fallback), since production training always calls this against the real Phase 1 calibration slice, which is empirically 2-class on this fixture and by construction non-degenerate on the full dataset.
- `expected_loss_threshold` ties resolve to the lowest threshold via plain `np.argmin` (the grid is ascending), which is the conservative/stricter choice for a lender — matches the plan's documented tie-break rule exactly, no deviation.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
None. The plan's documented "single-class calibration slice" fallback was implemented in the test file as specified, but was not exercised in practice since the fixture's actual calibration slice already contains both classes (1 bad / 6 good out of 7 rows) — confirmed by direct inspection before writing the test.

## User Setup Required
None - no external service configuration required.

## Next Phase Readiness
- `calibrate()` and `expected_loss_threshold()` are both ready for plan 02-04's artifact bundling: the calibrator wraps `train_model(...)["pipeline"]` cleanly, and `expected_loss_threshold`'s full return dict (threshold + lgd + margin + expected_cost_per_loan) is a drop-in for the artifact's metadata bundle (D-07's `{fitted pipeline, calibrator, metadata}` contract).
- `base_pipeline.named_steps["classifier"].get_booster()` remains addressable after calibration — proven directly, not just assumed — so Phase 4's `shap.TreeExplainer` can be built against the same object 02-04 will serialize.
- No blockers identified for plan 02-04.

---
*Phase: 02-model-training-calibration*
*Completed: 2026-07-08*

## Self-Check: PASSED

All created files verified present on disk; both task commits (`357b7d6`, `f2f822e`) verified present in git history.
