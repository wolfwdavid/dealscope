---
phase: 05-gradio-demo-huggingface-deployment
plan: 01
subsystem: serving
tags: [xgboost, sklearn, joblib, function-transformer, gitignore, provenance]

# Dependency graph
requires:
  - phase: 02-model-calibration-artifact
    provides: build_full_artifact orchestrator, build_metadata/save_artifact/load_artifact bundle contract, _credit_age_transformer preprocessor step
  - phase: 01-data-foundation-leakage-safe-feature-engineering
    provides: synthetic fixture (make_synthetic_lc), clean/_normalize, select_features allowlist frame
provides:
  - set_serving_anchor(fitted_pipeline, asof) — serve-time application-date re-anchoring of credit_history_years without retraining (D-02)
  - _credit_age_years(X, asof=None) — parameterized transform; negatives clamp to 0 with UserWarning; training default byte-identical
  - metadata["provenance"] self-labeling ("real-data (Lending Club CSV)" default vs "placeholder (synthetic fixture)") (D-03)
  - config.PLACEHOLDER_ARTIFACT_PATH + committed models/placeholder.joblib (~32 KB, fixture-trained, loads standalone)
  - python -m src.training.build_placeholder one-command builder reusing build_full_artifact
  - gitignore negation (models/* + !models/placeholder.joblib) keeping real retrains ignored
affects: [05-02 inference.score choke-point, 05-03 HF Space packaging, 06 repo polish/README]

# Tech tracking
tech-stack:
  added: []
  patterns: [instance-scoped kw_args mutation of a fitted FunctionTransformer for serve-time reparameterization, single training orchestrator for both real and placeholder artifacts]

key-files:
  created:
    - src/training/build_placeholder.py
    - models/placeholder.joblib
    - tests/test_serving_anchor.py
    - tests/test_placeholder_artifact.py
  modified:
    - src/features/pipeline.py
    - src/training/artifact.py
    - src/training/run.py
    - src/config.py
    - .gitignore

key-decisions:
  - "set_serving_anchor mutates the fitted instance's age FunctionTransformer kw_args — instance-scoped, so training code and other fitted pipelines are unaffected"
  - "Negative credit-history clamp lives inside _credit_age_years (False-for-NaN mask keeps NaT rows flowing to the median imputer unchanged)"
  - "gitignore uses models/* + !models/placeholder.joblib (directory-level models/ would make the negation dead)"
  - "feature_names_out lambda replaced with a module-level named function so the fitted pipeline pickles under plain python (latent bug fix)"

patterns-established:
  - "Serve-time reparameterization: mutate fitted FunctionTransformer.kw_args via named_steps['preprocessor'].named_transformers_['age'].named_steps['age'], never rebuild/refit"
  - "Provenance labeling: every artifact metadata dict self-identifies its training data source for honest UI labeling"

requirements-completed: [DEMO-05]

# Metrics
duration: 7min
completed: 2026-07-10
---

# Phase 5 Plan 01: Serving Foundation Summary

**Serve-time application-date anchoring via set_serving_anchor (clamp-to-0 + UserWarning), provenance-labeled artifact metadata, and a committed ~32 KB fixture-trained models/placeholder.joblib built by one command reusing build_full_artifact**

## Performance

- **Duration:** ~7 min
- **Started:** 2026-07-10T14:07:28Z
- **Completed:** 2026-07-10T14:14:47Z
- **Tasks:** 2 (both TDD)
- **Files modified:** 9

## Accomplishments

- D-02: `_credit_age_years` gained an `asof` parameter (default `None` keeps the fixed `CREDIT_HISTORY_ASOF` training snapshot, byte-identical behavior); `set_serving_anchor(fitted_pipeline, asof)` re-anchors a FITTED pipeline on the application date by mutating the age FunctionTransformer's `kw_args` — instance-scoped, no retraining, proven by tests that a mutated pipeline shifts credit history by ~7.53 years while fresh pipelines stay on the snapshot anchor.
- Negative credit-history values can never reach the model: they clamp to exactly 0.0 and emit a `UserWarning` matching "clamped"; NaT-parsed rows still flow to the median imputer untouched.
- D-03: `build_metadata`/`build_full_artifact` gained a `provenance` kwarg (default `"real-data (Lending Club CSV)"`); `python -m src.training.build_placeholder` trains a tiny bundle on the synthetic fixture through the SAME `build_full_artifact` orchestrator (no second training path) and writes the one committed model file `models/placeholder.joblib` (32,639 bytes), self-labeled `"placeholder (synthetic fixture)"`.
- `.gitignore` switched from `models/` to `models/*` + `!models/placeholder.joblib`: verified `git check-ignore` ignores `models/pipeline.joblib` (rc=0) but tracks the placeholder (rc=1). `python -m src.training.run` is documented in its docstring as THE retrain-and-swap command.

## Task Commits

Each task was committed atomically (TDD: test then feat):

1. **Task 1: Serve-time credit-history anchor (D-02)** — `690d928` (test, RED) + `2aa0b93` (feat, GREEN)
2. **Task 2: Provenance + placeholder artifact (D-03)** — `3224774` (test, RED) + `eb88f88` (fix, deviation) + `0783cbd` (feat, GREEN)

## Files Created/Modified

- `src/features/pipeline.py` — `asof`-parameterized `_credit_age_years` with clamp+warn, named `_credit_age_feature_names_out`, new `set_serving_anchor`
- `src/training/artifact.py` — `build_metadata(..., provenance=...)`, `"provenance"` key in metadata
- `src/training/run.py` — `build_full_artifact(..., provenance=...)` pass-through; `main()` docstring documents the retrain-and-swap command
- `src/training/build_placeholder.py` — one-command fixture-trained placeholder builder (`PLACEHOLDER_SEARCH_SPACE`, `PLACEHOLDER_PROVENANCE`, `build()`)
- `src/config.py` — `PLACEHOLDER_ARTIFACT_PATH`
- `.gitignore` — `models/*` + `!models/placeholder.joblib`
- `models/placeholder.joblib` — committed 32 KB placeholder bundle {pipeline, calibrator, metadata}
- `tests/test_serving_anchor.py` — 5 tests (default anchor, explicit asof, clamp+warn, instance mutation, instance-scoping)
- `tests/test_placeholder_artifact.py` — 4 tests (provenance kwarg/default, one-command build, shipped-artifact regression, gitignore contract)

## Decisions Made

- `set_serving_anchor` accesses the fitted transformer via `named_steps["preprocessor"].named_transformers_["age"].named_steps["age"]` exactly as planned; kw_args mutation confirmed to flow through `.transform()` on the fitted clone.
- Test 4/5 use `select_features(...)[0]` (the function returns an `(X_model, proxy_df)` tuple, not a dict — the plan's conditional note resolved in favor of tuple unpacking).

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Unpicklable `feature_names_out` lambda broke artifact serialization under plain python**
- **Found during:** Task 2 (first run of `python -m src.training.build_placeholder`)
- **Issue:** `_credit_age_transformer` passed a function-local lambda as `feature_names_out`; standard pickle cannot serialize local lambdas by reference, so `joblib.dump` raised `PicklingError` outside the pytest environment — meaning the documented retrain command `python -m src.training.run` would also have crashed at `save_artifact` (latent, never-exercised bug).
- **Fix:** Replaced the lambda with a module-level named function `_credit_age_feature_names_out` (identical behavior, pickles by reference).
- **Files modified:** src/features/pipeline.py
- **Verification:** `python -m src.training.build_placeholder` exits 0 and writes the artifact; full suite stays green (131 passed).
- **Committed in:** `eb88f88` (dedicated fix commit before the Task 2 feat commit)

---

**Total deviations:** 1 auto-fixed (1 bug)
**Impact on plan:** Fix was required to ship the committed artifact at all and repairs the real-data retrain path too. No scope creep.

## Issues Encountered

None beyond the deviation above.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- Plan 05-02's `inference.score()` can now: load `config.PLACEHOLDER_ARTIFACT_PATH` (falling back from `config.ARTIFACT_PATH`), read `metadata["provenance"]` for the honest UI label, and call `set_serving_anchor(bundle["pipeline"], application_date)` at process start.
- Full suite green: 131 tests (122 pre-existing + 9 new), zero regressions.

---
*Phase: 05-gradio-demo-huggingface-deployment*
*Completed: 2026-07-10*

## Self-Check: PASSED

All 4 created files exist on disk; all 5 task commits (690d928, 2aa0b93, 3224774, eb88f88, 0783cbd) present in git history; full suite 131 passed.
