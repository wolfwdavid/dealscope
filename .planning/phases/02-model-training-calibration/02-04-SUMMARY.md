---
phase: 02-model-training-calibration
plan: 04
subsystem: ml-pipeline
tags: [joblib, artifact-serialization, orchestration, xgboost, calibration]

# Dependency graph
requires:
  - phase: 02-model-training-calibration
    plan: 01
    provides: build_preprocessor(), Phase 2 modeling constants
  - phase: 02-model-training-calibration
    plan: 02
    provides: train_model() fitted base pipeline + slices_xy
  - phase: 02-model-training-calibration
    plan: 03
    provides: calibrate(), expected_loss_threshold()
provides:
  - src/training/artifact.py — build_metadata(), save_artifact(), load_artifact(): the ONE joblib bundle {pipeline, calibrator, metadata}
  - src/training/run.py — build_full_artifact(clean_df) end-to-end orchestrator + main()/__main__ real-data CLI
affects: [04-explainability, 05-serving-demo]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Single joblib.dump/load of a dict bundle {pipeline, calibrator, metadata} is the sole train->serve crossing point (D-07); load_artifact fails loud with KeyError on any malformed/partial bundle rather than letting it silently reach serving"
    - "build_full_artifact orchestrates train -> calibrate(calibration slice) -> threshold(validation slice) -> metadata without ever touching the test slice, verified both by a source-level string-absence assertion and by test-file convention"

key-files:
  created: [src/training/artifact.py, tests/test_artifact.py, src/training/run.py, tests/test_run.py]
  modified: [.gitignore]

key-decisions:
  - "models/ (artifact binary output directory) added to .gitignore — the serialized pipeline.joblib is a build output, never committed to the repo"
  - "main()/__main__ is the only code path in src/training/run.py that touches the real CSV (via src.data.load.load_raw); every other function in the module is fixture-testable with tmp_path, no real data dependency"
  - "No single-class-calibration-slice fallback added to build_full_artifact's production code (matches the 02-03 precedent): the fixture's real calibration slice already contains both classes, and production always calls this against the real Phase 1 calibration slice, which the 60% train fraction sample guarantees is 2-class on the full dataset"

patterns-established: []

requirements-completed: [MODL-05]

# Metrics
duration: 4min
completed: 2026-07-08
---

# Phase 2 Plan 04: Artifact Bundle + End-to-End Orchestrator Summary

**Built the single train->serve contract (D-07): `src/training/artifact.py` serializes/deserializes ONE joblib bundle `{pipeline, calibrator, metadata}` that round-trips calibrated predictions exactly, and `src/training/run.py::build_full_artifact()` wires train -> calibrate -> threshold -> metadata into one end-to-end call, fixture-tested without the real CSV.**

## Performance

- **Duration:** ~4 min
- **Completed:** 2026-07-08T17:23:03-04:00
- **Tasks:** 2
- **Files modified:** 5 (4 created, 1 modified)

## Accomplishments
- `build_metadata()` assembles the full D-07 metadata contract: threshold, cost assumptions (LGD + margin), chosen hyperparameters, `scale_pos_weight`, validation AUC, feature list (defaulting to `config.FEATURE_ALLOWLIST`), train vintages (`{"min", "max"}`), and the data snapshot date
- `save_artifact()`/`load_artifact()` serialize/deserialize the ONE `{"pipeline", "calibrator", "metadata"}` dict via `joblib.dump`/`joblib.load`; `load_artifact()` raises `KeyError` on any bundle missing a required key rather than letting a malformed artifact reach serving
- Round-trip identity proven with `np.array_equal`: a saved-then-reloaded calibrator produces byte-identical `predict_proba` output to the original in-memory calibrator on the same held-out data
- `build_full_artifact(clean_df)` chains `train_model` (train slice) -> `calibrate` (calibration slice) -> `expected_loss_threshold` (validation slice) -> `build_metadata`, returning `(pipeline, calibrator, metadata)`; confirmed by source-level grep that the module never references `"test"` — the test slice is exclusively Phase 3's to consume
- `main()`/`if __name__ == "__main__":` is the sole real-CSV code path (`load_raw` -> `clean` -> `build_full_artifact` -> `save_artifact`), manually verified to raise the expected `FileNotFoundError` with download instructions when `data/raw/accepted_2007_to_2018Q4.csv` is absent
- `models/` (the artifact binary output directory) added to `.gitignore` — `pipeline.joblib` is a generated build output, never committed

## Task Commits

Each task was committed atomically:

1. **Task 1: Artifact bundle — build_metadata, save_artifact, load_artifact with exact round-trip** - `df6265e` (feat)
2. **Task 2: End-to-end orchestrator build_full_artifact + CLI, integration-tested on the fixture** - `e63c41f` (feat)

## Files Created/Modified
- `src/training/artifact.py` - `build_metadata()`, `save_artifact()`, `load_artifact()` — the D-07 joblib bundle contract
- `tests/test_artifact.py` - 4 tests: exact round-trip identity (`np.array_equal`), required-keys contract, full metadata contract, `KeyError` on a malformed bundle
- `src/training/run.py` - `build_full_artifact()`, `_train_vintages()`, `main()`/`__main__` — the end-to-end orchestrator + real-data CLI entry point
- `tests/test_run.py` - 3 tests: end-to-end save/load/predict on the fixture, metadata defaults + vintage ordering, source-level assertion that the test slice is never referenced
- `.gitignore` - added `models/`

## Decisions Made
- `models/` is gitignored outright (not just the `.joblib` extension), matching the project's existing tiered `data/` gitignore convention — the entire directory is build output, nothing inside it is meant to be committed.
- Kept `main()` real-data path free of any test coverage requirement (`pragma: no cover` comments) since it depends on a multi-GB file that is deliberately never present in CI/dev environments; it was instead manually verified to fail loud with the expected `FileNotFoundError`.
- Did not add a single-class-calibration-slice production fallback inside `build_full_artifact` — consistent with the precedent set in plan 02-03's `calibrate()`, since the real Phase 1 calibration slice is guaranteed non-degenerate on the full dataset and the fixture's calibration slice already empirically contains both classes.

## Deviations from Plan

None - plan executed exactly as written.

## Issues Encountered
None.

## User Setup Required
None - no external service configuration required. (Running `python -m src.training.run` end-to-end on real data requires the user to manually place `accepted_2007_to_2018Q4.csv` in `data/raw/` per the existing `data/README.md` instructions — this is pre-existing Phase 1 setup, not new to this plan.)

## Next Phase Readiness
- `src.training.artifact.load_artifact()` is the single, stable entry point Phase 4 (SHAP explainability) and Phase 5 (serving/demo) will both import to load `models/pipeline.joblib` — the bundle's three keys (`pipeline`, `calibrator`, `metadata`) are now the fixed contract those phases depend on.
- `bundle["pipeline"].named_steps["classifier"].get_booster()` remains addressable straight out of a reloaded artifact (proven transitively: `save_artifact`/`load_artifact` never touch or re-fit the pipeline object), so Phase 4's `shap.TreeExplainer` can be built directly against a loaded bundle with no extra plumbing.
- `bundle["metadata"]["threshold"]` and `bundle["metadata"]["feature_list"]` give Phase 5's serving layer everything needed to build a single-row inference input and an approve/decline decision without re-deriving anything from training code.
- No blockers identified for Phase 3 (evaluation/fairness) or Phase 4 (explainability).

---
*Phase: 02-model-training-calibration*
*Completed: 2026-07-08*

## Self-Check: PASSED

All created/modified files verified present on disk; both task commits (`df6265e`, `e63c41f`) verified present in git history.
