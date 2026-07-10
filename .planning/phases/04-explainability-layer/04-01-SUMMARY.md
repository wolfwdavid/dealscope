---
phase: 04-explainability-layer
plan: 01
subsystem: explainability
tags: [shap, treeexplainer, xgboost, ecoa, adverse-action, reason-codes]

# Dependency graph
requires:
  - phase: 02-model-training-calibration
    provides: fitted 3-step Pipeline (preprocessor + sanitize + XGBClassifier) with raw booster addressable via get_booster(); cv="prefit" calibration that never wraps the booster away
  - phase: 01-data-foundation-leakage-safe-feature-engineering
    provides: FEATURE_ALLOWLIST (18 features) in src/config.py; synthetic fixture for CSV-free testing
provides:
  - REASON_CODES dict mapping all 18 allowlist features to plain-language, non-causal ECOA-style adverse-action reasons + fail-loud reason_for() lookup
  - build_explainer() — shap.TreeExplainer on the RAW booster (get_booster(), tree_path_dependent, no background data)
  - preprocess_for_shap() — pipeline[:-1].transform(X), the named sanitized matrix the booster actually sees
  - feature_group_map() / aggregate_shap() — exact one-hot-child-to-parent-feature SHAP aggregation over the 18 originals
  - global_importance() — structured mean-|SHAP| summary {importances (sorted desc), n_rows, base_value}
affects: [04-02 per-decision explanations and adverse-action preview, 05-demo Gradio rendering]

# Tech tracking
tech-stack:
  added: [shap 0.51.0 (first production use; already installed)]
  patterns: [TreeExplainer-on-raw-booster (D-03, shap#899), one-hot SHAP aggregation to parent features via fitted encoder categories_ + shared _XGB_FORBIDDEN_CHARS sanitize rule (D-04), structured-data-only explanation returns]

key-files:
  created:
    - src/explainability/__init__.py
    - src/explainability/reason_codes.py
    - src/explainability/explain.py
    - tests/test_reason_codes.py
    - tests/test_explain.py
  modified: []

key-decisions:
  - "feature_perturbation='tree_path_dependent' passed explicitly to TreeExplainer: no background dataset to ship, and pins the exact algorithm against shap's deprecating implicit fallback"
  - "feature_group_map rebuilds one-hot column names from the FITTED encoder's categories_ plus the shared _XGB_FORBIDDEN_CHARS regex — never parses names by splitting on underscores (categories contain underscores)"
  - "aggregate_shap fails loud (ValueError) on any transformed column missing from the group map — drift guard between preprocessor and explainer"
  - "explain.py docstring references 'sklearn's calibration wrapper' rather than the class name so the D-03 source-inspection guard (no CalibratedClassifierCV string) holds structurally"

patterns-established:
  - "Reason wording single-source: REASON_CODES is the ONLY place adverse-action language lives; 04-02 and Phase 5 import it"
  - "Explanation functions return structured dicts/DataFrames only — no printing or plotting; Phase 5 renders"

requirements-completed: [EXPL-01, EXPL-03]

# Metrics
duration: 6min
completed: 2026-07-10
---

# Phase 4 Plan 01: Explanation Engine Core Summary

**SHAP TreeExplainer on the raw XGBoost booster (get_booster, tree_path_dependent) with exact one-hot-to-parent-feature aggregation, structured global mean-|SHAP| importance, and a complete 18-feature non-causal ECOA reason-code dictionary**

## Performance

- **Duration:** ~6 min
- **Started:** 2026-07-10T13:19:52Z
- **Completed:** 2026-07-10T13:26:00Z
- **Tasks:** 2 (both TDD)
- **Files modified:** 5 created

## Accomplishments

- REASON_CODES covers every FEATURE_ALLOWLIST entry (18/18, enforced by key-set-equality test) with FCRA/ECOA-flavored, non-causal wording; `reason_for()` raises a KeyError naming the feature on any miss (EXPL-03, D-02, D-04)
- `build_explainer()` constructs `shap.TreeExplainer` directly on `pipeline.named_steps["classifier"].get_booster()` — never the calibration wrapper — with `feature_perturbation="tree_path_dependent"` explicit (EXPL-01, D-03, shap#899)
- `feature_group_map()`/`aggregate_shap()` map every sanitized model column (numeric passthrough, `credit_history_years` → `earliest_cr_line`, sanitized one-hot children) back to exactly one of the 18 originals; additivity test proves aggregated SHAP + base value reconstructs the booster's raw margin to 1e-3 (D-04)
- `global_importance()` returns the structured `{importances, n_rows, base_value}` contract, sorted by mean |SHAP| descending; works on a single-row degenerate input
- Entire suite runs on the synthetic fixture — no real-CSV dependency; full suite 112 passed (103 pre-existing + 9 new, zero regressions)

## Task Commits

Each task was committed atomically (TDD: test → feat):

1. **Task 1: Reason-code dictionary** — `e99e879` (test RED), `1e15c76` (feat GREEN)
2. **Task 2: SHAP engine** — `bc7a866` (test RED), `537c1d0` (feat GREEN)

**Plan metadata:** see final docs commit

## Files Created/Modified

- `src/explainability/__init__.py` — package marker
- `src/explainability/reason_codes.py` — REASON_CODES (18 entries) + fail-loud `reason_for()`; single source of adverse-action wording
- `src/explainability/explain.py` — `build_explainer`, `preprocess_for_shap`, `feature_group_map`, `aggregate_shap`, `global_importance`
- `tests/test_reason_codes.py` — allowlist coverage, non-causal wording, canonical strings, KeyError guard (4 tests)
- `tests/test_explain.py` — group-map completeness, margin additivity, structured contract, D-03 source guard, single-row degenerate (5 tests)

## Decisions Made

- Passed `feature_perturbation="tree_path_dependent"` explicitly — lightweight (no background/reference dataset in the artifact) and pinned against shap default changes
- Group map built from the fitted OneHotEncoder's `categories_` plus the imported `_XGB_FORBIDDEN_CHARS` sanitize regex (single source of truth with `src/training/train.py`) — structurally cannot drift from the booster's real column names
- `aggregate_shap` raises `ValueError` listing any unmapped transformed columns (fail loud on preprocessor/explainer drift)

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Removed the literal wrapper class name from explain.py's docstring**
- **Found during:** Task 2 (SHAP engine GREEN phase)
- **Issue:** The module docstring cited the calibration wrapper by its sklearn class name, tripping the plan's own D-03 source-inspection guard (`inspect.getsource` must not contain that string)
- **Fix:** Reworded to "sklearn's calibration wrapper" — same meaning, guard now holds structurally
- **Files modified:** src/explainability/explain.py
- **Verification:** `test_explainer_built_on_raw_booster_never_calibrated_wrapper` passes; grep count is 0
- **Committed in:** `537c1d0` (part of Task 2 commit)

---

**Total deviations:** 1 auto-fixed (1 bug)
**Impact on plan:** Trivial wording fix required by the plan's own acceptance criteria. No scope creep.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- 04-02 (per-decision explanations + adverse-action preview) can now compose `build_explainer` + `aggregate_shap` + `reason_for` directly; return shapes are stable and documented
- Phase 5 Gradio demo consumes the same structured dicts (`global_importance` output) with no re-plumbing
- No blockers

---
*Phase: 04-explainability-layer*
*Completed: 2026-07-10*

## Self-Check: PASSED

All 5 created files exist on disk; all 4 task commits (e99e879, 1e15c76, bc7a866, 537c1d0) present in git log. Full suite: 112 passed.
