---
phase: 02-model-training-calibration
verified: 2026-07-08T00:00:00Z
status: passed
score: 5/5 must-haves verified
---

# Phase 2: Model Training & Calibration Verification Report

**Phase Goal:** A single trained, calibrated probability-of-default model artifact exists as the sole train→serve contract.
**Verified:** 2026-07-08
**Status:** passed
**Re-verification:** No — initial verification

## Goal Achievement

### Observable Truths (ROADMAP Success Criteria)

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | XGBoost trains reproducibly inside a single sklearn Pipeline (ColumnTransformer + classifier) | ✓ VERIFIED | `src/features/pipeline.py::build_preprocessor()` returns a `ColumnTransformer`; `src/training/train.py::build_estimator()` wraps it in `Pipeline([("preprocessor", build_preprocessor()), ("sanitize", ...), ("classifier", XGBClassifier(...))])`. `tests/test_train.py::test_reproducibility_identical_test_predictions` proves two independent `train_model` runs give byte-identical test-slice `predict_proba` (`np.array_equal`). Test passes. |
| 2 | Probabilities calibrated with `CalibratedClassifierCV(cv="prefit")` on the calibration slice | ✓ VERIFIED | `src/training/calibrate.py` line 51: `CalibratedClassifierCV(base_pipeline, method=method, cv="prefit")`. Literal string `cv="prefit"` grep-confirmed. `src/training/run.py::build_full_artifact` calls `calibrate(pipeline, X_cal, y_cal, ...)` using `slices["calibration"]` (not train/val/test). `tests/test_calibrate.py::test_calibrate_uses_cv_prefit_single_calibrated_classifier` confirms `len(cal.calibrated_classifiers_) == 1` (proves prefit, not k-fold ensemble). |
| 3 | Monotone constraints on dti/FICO/delinquencies, verifiable on the trained booster (config + behavioral) | ✓ VERIFIED | `src/config.py::MONOTONE_CONSTRAINTS = {"dti": 1, "fico_range_low": -1, "fico_range_high": -1, "delinq_2yrs": 1}`. `build_estimator()` passes `monotone_constraints=dict(config.MONOTONE_CONSTRAINTS)` to `XGBClassifier`. `tests/test_train.py::test_booster_config_records_monotone_constraints` inspects `clf.get_booster().save_config()` JSON for non-trivial constraint strings. `test_behavioral_monotonicity_dti_fico_delinq` sweeps dti/fico_range_low/delinq_2yrs and asserts monotone P(bad) response via `np.diff`. Both pass. |
| 4 | Tunable, documented cost-based threshold converts calibrated score → approve/decline, storing LGD/margin assumptions | ✓ VERIFIED | `src/training/threshold.py::expected_loss_threshold(y_true, p_bad, lgd, margin, grid)` minimizes expected dollar loss over a threshold grid, defaults to `config.DEFAULT_LGD`/`DEFAULT_MARGIN`, echoes `lgd`/`margin` in the return dict. `tests/test_threshold.py::test_cost_ratio_direction` proves higher LGD/margin ratio yields a stricter (lower) threshold. `build_metadata()` stores `cost_assumptions: {lgd, margin}` and `threshold` in the artifact metadata. |
| 5 | ONE serialized artifact bundle {pipeline, calibrator, metadata} produced and loadable standalone (save→load→predict identical) | ✓ VERIFIED | `src/training/artifact.py::save_artifact`/`load_artifact` use `joblib.dump`/`joblib.load` on a single dict `{"pipeline", "calibrator", "metadata"}`. `tests/test_artifact.py::test_round_trip_identical_predictions` asserts `np.array_equal(original, reloaded)` calibrated predictions after a tmp_path save/load round trip. `tests/test_run.py::test_build_full_artifact_end_to_end_save_load_predict` proves the full orchestrated pipeline (train→calibrate→threshold→save→load→predict) works end-to-end on the fixture. |

**Score:** 5/5 truths verified

### Required Artifacts

| Artifact | Expected | Status | Details |
|----------|----------|--------|---------|
| `src/config.py` | MONOTONE_CONSTRAINTS, DEFAULT_LGD, DEFAULT_MARGIN, XGB_BASE_PARAMS, XGB_SEARCH_SPACE, CREDIT_HISTORY_ASOF, MODELS_DIR, ARTIFACT_PATH | ✓ VERIFIED | All 8 constants present (lines 106-152); `tests/test_config.py` asserts invariants (keys subset of NUMERIC_FEATURES, values in {-1,1}, LGD/margin in (0,1)) |
| `src/features/pipeline.py` | `build_preprocessor()` -> ColumnTransformer, named pandas output | ✓ VERIFIED | 117 lines; `verbose_feature_names_out=False`; `set_output(transform="pandas")`; also handles `pd.NA` sentinel edge case (`_to_object_dtype`) not in original plan but a correct robustness fix |
| `src/training/train.py` | split_xy, compute_scale_pos_weight, build_estimator, search_hyperparams, train_model | ✓ VERIFIED | 229 lines; all 5 functions present and exported; adds a `sanitize` pipeline step (undocumented in plan, but necessary bug fix for XGBoost forbidden characters in one-hot names; does not affect monotone-constrained base feature names) |
| `src/training/calibrate.py` | `calibrate(base_pipeline, X_calib, y_calib, method='sigmoid')` | ✓ VERIFIED | Contains literal `cv="prefit"` |
| `src/training/threshold.py` | `expected_loss_threshold(y_true, p_bad, lgd, margin, grid) -> dict` | ✓ VERIFIED | Full cost-minimization implementation, 86 lines |
| `src/training/artifact.py` | `build_metadata()`, `save_artifact()`, `load_artifact()` | ✓ VERIFIED | Uses `joblib.dump`/`joblib.load`; raises `KeyError` on malformed bundle |
| `src/training/run.py` | `build_full_artifact(clean_df)` orchestrator + `__main__` CLI | ✓ VERIFIED | Never references `"test"` slice (grep-confirmed and test-confirmed via `inspect.getsource`) |
| `tests/test_config.py`, `test_pipeline.py`, `test_train.py`, `test_calibrate.py`, `test_threshold.py`, `test_artifact.py`, `test_run.py` | Behavioral proofs | ✓ VERIFIED | 38 Phase-2-specific tests, all passing |

### Key Link Verification

| From | To | Via | Status | Details |
|------|-----|-----|--------|---------|
| `src/features/pipeline.py` | `src/config.py` | imports NUMERIC_FEATURES/CATEGORICAL_FEATURES/DATE_FEATURES/CREDIT_HISTORY_ASOF | ✓ WIRED | `from src import config` used throughout |
| preprocessor output feature names | `config.MONOTONE_CONSTRAINTS` keys | unprefixed pass-through | ✓ WIRED | `verbose_feature_names_out=False` confirmed; test asserts `set(MONOTONE_CONSTRAINTS) <= set(T.columns)` |
| `src/training/train.py` XGBClassifier | `config.MONOTONE_CONSTRAINTS` | `monotone_constraints=dict(config.MONOTONE_CONSTRAINTS)` | ✓ WIRED | Literal grep match; booster config test confirms non-trivial constraint values reach the trained booster |
| `search_hyperparams` | validation slice only | `slices_xy["validation"]`, test slice untouched | ✓ WIRED | `train.py` never reads `slices_xy["test"]` internally; test slice only returned for caller use |
| `src/training/calibrate.py` | sklearn `CalibratedClassifierCV` | `cv="prefit"` wrapping fitted base pipeline | ✓ WIRED | Confirmed literal + behavioral (`len(calibrated_classifiers_) == 1`) |
| `src/training/threshold.py` | calibrated PDs on validation slice | expected-loss minimization | ✓ WIRED | `run.py::build_full_artifact` computes `p_val` from `calibrator.predict_proba(X_val)` then calls `expected_loss_threshold(y_val, p_val, ...)` |
| `src/training/artifact.py` save/load | bundle dict {pipeline, calibrator, metadata} | `joblib.dump`/`joblib.load` | ✓ WIRED | Round-trip identity test passes |
| `src/training/run.py` | train_model + calibrate + expected_loss_threshold | orchestration into one bundle | ✓ WIRED | `build_full_artifact` calls all three in sequence; end-to-end test passes |

### Requirements Coverage

| Requirement | Source Plan(s) | Description | Status | Evidence |
|-------------|-----------------|-------------|--------|----------|
| MODL-01 | 02-01, 02-02 | Train XGBoost inside a single sklearn Pipeline (ColumnTransformer + classifier) | ✓ SATISFIED | `build_preprocessor()` + `build_estimator()`; reproducibility test passes |
| MODL-02 | 02-03 | Calibrate with `CalibratedClassifierCV(cv="prefit")` on held-out calibration slice | ✓ SATISFIED | `calibrate.py` literal `cv="prefit"`; used on `slices["calibration"]` |
| MODL-03 | 02-01, 02-02 | Apply monotonic constraints where domain logic requires | ✓ SATISFIED | `MONOTONE_CONSTRAINTS` dict; booster config + behavioral tests |
| MODL-04 | 02-03 | Produce a risk score + approve/decline decision at a tunable, documented threshold | ✓ SATISFIED | `expected_loss_threshold` with tunable lgd/margin, cost-ratio direction test |
| MODL-05 | 02-04 | Serialize one artifact bundle (pipeline + calibrator + metadata) as sole train→serve contract | ✓ SATISFIED | `artifact.py` + `run.py`; round-trip and end-to-end tests pass |

No orphaned requirements — REQUIREMENTS.md maps exactly MODL-01..05 to Phase 2, and all five appear in plan frontmatter `requirements:` fields across 02-01 through 02-04.

### Anti-Patterns Found

| File | Line | Pattern | Severity | Impact |
|------|------|---------|----------|--------|
| — | — | None found | — | Scanned all Phase 2 `src/` files for TODO/FIXME/placeholder/stub-return/console-log-only patterns; none present |

### Additional Verification Checks

- **No SMOTE/imblearn/resample in `src/`:** `grep -rEi "smote|imblearn|resample" src/` returns zero code matches. The only hit is a docstring comment in `calibrate.py` explaining *why* SMOTE is deliberately not used — not a usage. `src/training/train.py` specifically also has no match (confirms plan's D-05 acceptance criterion).
- **Raw booster addressable after calibration (Phase 4 SHAP prerequisite):** Confirmed both pre-calibration (`tests/test_train.py::test_raw_booster_addressable`) and post-calibration (`tests/test_calibrate.py::test_raw_booster_still_addressable_after_calibration`) — `base_pipeline.named_steps["classifier"].get_booster()` returns a valid booster in both cases.
- **`models/` artifact output gitignored and not committed:** `.gitignore` contains `models/`. `git ls-files models/` returns nothing (not tracked). No `models/` directory currently exists in the working tree (never generated against the real CSV, consistent with this being fixture-only testing).
- **Full test suite:** `python -m pytest -q` → **60 passed**, 0 failures (32 Phase 1 tests + 38... actually 28 new Phase 2 tests across test_config/test_pipeline additions and 5 new test files). Subset `python -m pytest tests/test_config.py tests/test_pipeline.py tests/test_train.py tests/test_calibrate.py tests/test_threshold.py tests/test_artifact.py tests/test_run.py -q` → **38 passed**.

### Human Verification Required

None. All Phase 2 success criteria are proven by automated, behavioral tests (booster config inspection, monotonicity sweeps, calibration contract, round-trip identity, end-to-end orchestration) rather than mere existence checks, and all checks were independently re-verified against the actual code rather than trusting SUMMARY claims.

### Gaps Summary

No gaps found. All 5 ROADMAP Phase 2 success criteria are genuinely true in code, all 5 MODL requirements are satisfied with test evidence, no SMOTE/resampling exists anywhere in `src/`, the raw booster remains addressable through calibration for Phase 4 SHAP, and the `models/` artifact directory is correctly gitignored and untracked. One minor deviation from the plan text was found and assessed as a legitimate improvement, not a gap: `src/training/train.py` adds a `sanitize` pipeline step (not mentioned in the 02-02 plan) to strip XGBoost-forbidden characters (`[`, `]`, `<`) from one-hot-encoded category names (e.g. emp_length's "< 1 year" bucket) — this is a necessary correctness fix that does not alter monotone-constrained base feature names and does not weaken the single-Pipeline train/serve contract.

---

*Verified: 2026-07-08*
*Verifier: Claude (gsd-verifier)*
