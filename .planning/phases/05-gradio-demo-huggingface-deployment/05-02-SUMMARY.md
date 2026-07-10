---
phase: 05-gradio-demo-huggingface-deployment
plan: 02
subsystem: serving
tags: [shap, matplotlib, agg, calibration, sigmoid, singleton, gradio-prep]

# Dependency graph
requires:
  - phase: 05-gradio-demo-huggingface-deployment
    provides: set_serving_anchor (D-02), provenance metadata, committed models/placeholder.joblib, PLACEHOLDER_ARTIFACT_PATH (05-01)
  - phase: 04-explainability-adverse-action
    provides: explain_decision frozen contract, build_explainer, adverse_action_notice/format_notice
  - phase: 02-model-calibration-artifact
    provides: load_artifact/save_artifact bundle contract, build_full_artifact orchestrator
provides:
  - inference.score(payload) — THE serving choke-point (D-04, DEMO-05); lazy singleton bundle + memoized TreeExplainer, artifact resolution order (pipeline.joblib preferred, placeholder fallback)
  - inference.score_with_bundle(payload, bundle, explainer=None, asof=None) — same path pinned to an explicit bundle (what tests use)
  - inference.model_label(metadata) — honest placeholder-vs-real-data provenance label (D-03)
  - waterfall.render_waterfall(explanation) -> PNG path on the Agg backend (D-01, DEMO-03)
  - examples.EXAMPLE_APPLICANTS + EXAMPLE_LABELS — approve/decline/borderline one-click payloads regression-pinned to the shipped placeholder (D-05, DEMO-04)
  - save_artifact ship-time guard rejecting inverted sigmoid calibration maps
  - build_full_artifact(calibration_slices=...) additive kwarg (train/calibration only)
affects: [05-03 Gradio app.py + HF packaging, 06 repo polish/README]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Lazy module-level singleton (_STATE + reset_state test hook) for one-time artifact+explainer load per process"
    - "Ship-time semantic validation at the single train->serve crossing point (save_artifact), never in in-memory test paths"
    - "Hand-rolled cumulative matplotlib waterfall from the frozen drivers contract — no shap JS, no display"

key-files:
  created:
    - src/serving/__init__.py
    - src/serving/inference.py
    - src/serving/waterfall.py
    - src/serving/examples.py
    - tests/test_inference.py
    - tests/test_waterfall.py
    - tests/test_examples.py
  modified:
    - src/explainability/explain.py
    - src/training/artifact.py
    - src/training/run.py
    - src/training/build_placeholder.py
    - models/placeholder.joblib
    - tests/test_run.py
    - tests/test_artifact.py
    - tests/test_placeholder_artifact.py

key-decisions:
  - "Inverted-calibration guard lives in save_artifact (the sole train->serve crossing point), not calibrate()/build_full_artifact — in-memory test bundles that never ship stay untouched"
  - "Placeholder calibrates on the train+calibration union (36 well-ranked rows) — documented placeholder-only trade-off; real retrain keeps the held-out calibration slice default"
  - "Borderline example fico tuned to 650 (score 0.682 vs threshold 0.71); all three outcomes verified stable through 2040 as the application-date anchor advances"

patterns-established:
  - "explainer kwarg injection: explain_decision(applicant, bundle, explainer=...) lets serving pass the process-level memoized TreeExplainer without touching the frozen return contract"

requirements-completed: [DEMO-03, DEMO-04, DEMO-05]

# Metrics
duration: 32min
completed: 2026-07-10
---

# Phase 5 Plan 02: Serving Choke-Point, Waterfall Renderer & Example Applicants Summary

**inference.score() single choke-point with one-time bundle+TreeExplainer load and per-call application-date anchoring, an Agg-backend SHAP waterfall PNG renderer, and three regression-pinned example applicants — plus a discovered-and-fixed inverted sigmoid calibration in the shipped placeholder, now rejected at ship time by save_artifact**

## Performance

- **Duration:** ~32 min
- **Started:** 2026-07-10T14:18:11Z
- **Completed:** 2026-07-10T14:50:00Z
- **Tasks:** 3 (all TDD)
- **Files modified:** 15

## Accomplishments

- D-04/DEMO-05: `src/serving/inference.py::score(payload)` is the ONE serving entry point. Lazy singleton loads the bundle and builds the SHAP TreeExplainer exactly once per process (proven by counting-wrapper tests); artifact resolution prefers `models/pipeline.joblib` (real retrain) and falls back to the committed placeholder. A source-guard test proves no preprocessing construct (`build_preprocessor`, `OneHotEncoder`, `SimpleImputer`, `ColumnTransformer`, direct `predict_proba(`) appears in the module — the payload becomes a 1-row raw allowlist frame and the artifact's own pipeline does everything.
- D-02: every call re-anchors credit history on the application date via `set_serving_anchor` (default: today). The identity guard `calibrator.calibrated_classifiers_[0].estimator is bundle["pipeline"]` pins that the prefit calibrator wraps the SAME pipeline object after the joblib round-trip, so re-anchoring provably reaches the CALIBRATED score the demo displays.
- Structured result: frozen `explain_decision` keys + `notice_markdown` + `model_provenance` + honest `model_label` ("Placeholder model — …" vs "Real-data model — …"). `explain_decision` gained an additive `explainer=None` kwarg (frozen return contract untouched; Phase 4 tests stay green).
- D-01/DEMO-03: `render_waterfall` draws a hand-rolled cumulative waterfall (top-10 drivers + collapsed "( n other features )" bar, baseline/final-margin reference lines, non-causal footnote) on the Agg backend pinned before pyplot import; PNG magic-byte verified, zero figure leak, degenerate all-zero input renders.
- D-05/DEMO-04: `EXAMPLE_APPLICANTS` produce approve (0.088), decline (0.907), borderline (0.682) against threshold 0.71 on the committed placeholder via the exact live-demo path, with non-knife-edge margins; verified stable for every application year through 2040.

## Task Commits

Each task was committed atomically (TDD: test then feat):

1. **Task 1: inference.score() choke-point** — `8888c07` (test, RED) + `0f52d4f` (feat, GREEN)
2. **Task 2: Agg waterfall PNG renderer** — `c65e80e` (test, RED) + `a913d28` (feat, GREEN)
3. **Task 3: Example applicants** — `830fec2` (test, RED) + `9c7d523` (fix, deviation) + `89b4b34` (feat, GREEN)

## Files Created/Modified

- `src/serving/inference.py` — score/score_with_bundle/get_state/reset_state/resolve_artifact_path/model_label
- `src/serving/waterfall.py` — render_waterfall on Agg
- `src/serving/examples.py` — EXAMPLE_APPLICANTS + EXAMPLE_LABELS
- `src/explainability/explain.py` — additive `explainer=None` kwarg on explain_decision
- `src/training/artifact.py` — `_assert_calibrator_not_inverted` ship-time guard in save_artifact
- `src/training/run.py` — `calibration_slices` kwarg (train/calibration only) on build_full_artifact
- `src/training/build_placeholder.py` — calibrates on train+calibration union (documented trade-off)
- `models/placeholder.joblib` — regenerated (32,639 bytes, sigmoid a_=−5.78, proper increasing map)
- `tests/test_inference.py` (11 tests), `tests/test_waterfall.py` (4), `tests/test_examples.py` (4)
- `tests/test_run.py` — +2 guard tests; plumbing tests use legal-to-save calibration config
- `tests/test_artifact.py` — bundle helper calibrates on train+cal union
- `tests/test_placeholder_artifact.py` — +1 shipped-artifact direction regression

## Decisions Made

- Guard placement: `save_artifact` is the documented "sole crossing point between the offline training world and the online serving world" — validating there protects both shipping commands (`python -m src.training.run`, `python -m src.training.build_placeholder`) with zero blast radius on the ~12 in-memory fixture bundles other tests build.
- Borderline tuning used only the plan's sanctioned levers (fico down) and stayed inside fixture-realistic ranges; time-stability was verified explicitly because the placeholder DOES split on credit_history_years (score steps 0.682→0.811 around 2030, still passing every assertion).

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Committed placeholder shipped an INVERTED sigmoid calibration map**
- **Found during:** Task 3 (example tuning loop — the plan's "guaranteed" monotone directions moved the calibrated score the WRONG way)
- **Issue:** The placeholder's Platt calibrator was fit on the fixture's ~7-row chronological calibration slice (6 bad / 1 good) where the raw booster score is anti-correlated with labels (corr −0.145). The fitted sigmoid slope came out positive (a_=+0.6976), i.e. a DECREASING probability map: raising fico from 620→760 RAISED the displayed calibrated P(bad) from 0.762→0.827 while the raw booster correctly fell 0.66→0.10. This silently reversed the model's ranking, the monotone constraints, and every SHAP direction — making D-05's realistic examples impossible and the demo's explainability story self-contradictory.
- **Fix:** `build_full_artifact` gained an additive `calibration_slices` kwarg (default `("calibration",)`, unchanged for the real retrain; names restricted to train/calibration so validation stays reserved for threshold selection). `build_placeholder` passes `("train", "calibration")` (36 well-ranked rows → a_=−5.78, proper). Placeholder regenerated via the documented 05-01 command.
- **Files modified:** src/training/run.py, src/training/build_placeholder.py, models/placeholder.joblib, tests/test_run.py, tests/test_artifact.py, tests/test_placeholder_artifact.py
- **Verification:** shipped-artifact regression test asserts calibrated P(bad) strictly falls as fico rises; example outcomes now match monotone intuition; full suite green.
- **Commit:** `9c7d523`

**2. [Rule 2 - Missing critical validation] No guard against shipping a semantically corrupt calibrator**
- **Found during:** Task 3 (same investigation)
- **Issue:** Nothing prevented an inverted calibration map from being serialized into an artifact and served — the exact defect above had shipped in 05-01 unnoticed (all structural tests passed against it).
- **Fix:** `save_artifact` now calls `_assert_calibrator_not_inverted`: any sigmoid calibrator with fitted slope a_ >= 0 raises ValueError at the train→serve crossing point. Isotonic calibrators (increasing by construction) pass through. Regression test proves the exact original defect (TINY model + default calibration slice) is refused at save time.
- **Files modified:** src/training/artifact.py, tests/test_run.py
- **Commit:** `9c7d523`

---

**Total deviations:** 2 auto-fixed (1 bug, 1 missing critical validation)
**Impact on plan:** Required for Task 3's D-05 guarantee to be achievable at all with realistic values; also repairs the real-data retrain path's failure mode (a bad calibration slice now fails loud instead of shipping garbage). Two pre-existing test helpers were switched to legal-to-save calibration configs; no contract weakened, no scope creep beyond the fix.

## Issues Encountered

None beyond the deviations above.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- 05-03's `app.py` needs only: `from src.serving.inference import score`, `from src.serving.waterfall import render_waterfall`, `from src.serving.examples import EXAMPLE_APPLICANTS, EXAMPLE_LABELS` — the entire data layer is built and test-guaranteed.
- Full suite green: 153 tests (131 pre-existing + 19 new + 3 added regression tests, minus 0 removed), zero regressions.

---
*Phase: 05-gradio-demo-huggingface-deployment*
*Completed: 2026-07-10*

## Self-Check: PASSED

All 8 created/regenerated files exist on disk; all 7 task commits (8888c07, 0f52d4f, c65e80e, a913d28, 830fec2, 9c7d523, 89b4b34) present in git history; full suite 153 passed.
