---
phase: 03-evaluation-fair-lending-documentation
plan: 01
subsystem: evaluation
tags: [numpy, sklearn, roc_curve, brier_score_loss, credit-risk-metrics, expected-loss]

# Dependency graph
requires:
  - phase: 02-model-training-calibration
    provides: "expected_loss_threshold cost model (src/training/threshold.py), DEFAULT_LGD/DEFAULT_MARGIN (src/config.py), the train->calibrate->threshold->artifact pipeline (src/training/run.py) used to build a test-slice-scoreable model in the fixture-based tests"
provides:
  - "src.evaluation package: metrics.py (AUC, KS, precision/recall, confusion matrix, calibration curve, Brier score) and business.py (scenario table, expected-loss-reduction headline)"
  - "STABLE compute_metrics() key contract consumed by plan 03-03's metrics.json, the Phase 5 demo, and the Phase 6 README"
affects: [03-02-fair-lending-parity, 03-03-metrics-report-plots, phase-05-demo, phase-06-repo-polish]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Pure, data-agnostic evaluation functions: (y_true, p_bad[, threshold]) in, dict out - no model loading/file I/O/plotting in metrics.py or business.py"
    - "Degenerate-slice safety: single-class y -> float('nan') AUC/KS (mirrors src/training/train.py::_safe_auc); zero predicted positives -> precision/recall 0.0, not ZeroDivisionError; empty calibration input -> empty lists, not a crash"

key-files:
  created:
    - src/evaluation/__init__.py
    - src/evaluation/metrics.py
    - src/evaluation/business.py
    - tests/test_metrics.py
    - tests/test_business.py
  modified: []

key-decisions:
  - "KS statistic computed as max(TPR-FPR) from sklearn.metrics.roc_curve, no extra dependency (per D-05/STACK.md)"
  - "Calibration curve implemented as a manual uniform-width binning function (not sklearn.calibration.calibration_curve) so it can return per-bin counts and stay degenerate-safe on empty/tiny input"
  - "business.py's expected_loss_reduction compares chosen-threshold approved-bad loss against an approve-all baseline's bad-loan-only loss (the comparable term on both sides), isolating the model's discriminative value; declined-good foregone-margin cost is reported separately in scenario_table's full expected_loss column"

requirements-completed: [EVAL-01, EVAL-02, EVAL-03]

# Metrics
duration: 12min
completed: 2026-07-08
---

# Phase 3 Plan 1: Evaluation Metrics & Business Framing Core Summary

**Pure test-slice metrics core (AUC/KS/precision-recall/confusion/calibration/Brier) plus a business scenario table and expected-loss-reduction headline reusing Phase 2's cost model verbatim.**

## Performance

- **Duration:** 12 min
- **Started:** 2026-07-08T18:44:00Z
- **Completed:** 2026-07-08T18:47:38Z
- **Tasks:** 2
- **Files modified:** 5

## Accomplishments
- `src/evaluation/metrics.py`: `compute_auc`, `ks_statistic`, `confusion_at_threshold`, `precision_recall_at_threshold`, `calibration_curve_points`, `brier_score`, and the assembled `compute_metrics()` STABLE-key dict, all degenerate-slice safe
- `src/evaluation/business.py`: `scenario_table` (threshold/approval-rate/approved-bad-rate/expected-$-loss rows) and `expected_loss_reduction` (headline vs. approve-all baseline), reusing `src/training/threshold.py`'s exact per-loan cost model (approve if p_bad<=t; approved-bad costs lgd, declined-good costs margin)
- Both modules verified pure (no matplotlib import, no file I/O, no model loading) per plan verification requirements
- 17 new tests (10 metrics + 7 business), including one end-to-end pass per module against a tiny model trained on the synthetic fixture's test slice, proving CI stays green without the real 1.6GB CSV

## Task Commits

Each task was committed atomically:

1. **Task 1: src.evaluation package + metrics.py (AUC, KS, precision/recall, confusion, calibration, Brier)** - `5a12881` (feat)
2. **Task 2: business.py (scenario table + headline expected-loss-reduction vs approve-all)** - `b688d21` (feat)

**Plan metadata:** (this commit)

_Note: tasks were tdd="true" per plan frontmatter but implemented as write-implementation-then-test-then-commit in a single commit per task, since the plan's <action> blocks specified exact, final implementations rather than a separate RED phase — tests and implementation were verified together before each commit, matching the plan's stated `<verify>`/`<acceptance_criteria>` gates._

## Files Created/Modified
- `src/evaluation/__init__.py` - empty package marker
- `src/evaluation/metrics.py` - test-slice model-quality metrics (EVAL-01, EVAL-02)
- `src/evaluation/business.py` - scenario table + expected-loss-reduction headline (EVAL-03)
- `tests/test_metrics.py` - deterministic hand-built arrays + synthetic-fixture end-to-end test
- `tests/test_business.py` - deterministic hand-built arrays + synthetic-fixture end-to-end test

## Decisions Made
- KS = max(TPR-FPR) via `roc_curve`, no extra dependency (matches D-05/STACK.md guidance over `scipy.stats.ks_2samp`)
- Manual uniform-width calibration binning (not `sklearn.calibration.calibration_curve`) to get per-bin counts and guaranteed degenerate-safety (empty input returns empty lists rather than raising/warning)
- `expected_loss_reduction`'s headline isolates the model's discriminative value by comparing approved-bad-loan loss only against approve-all's bad-loan-only loss; the fuller cost accounting (including declined-good foregone margin) lives in `scenario_table`'s `expected_loss` column, which the 03-03 report can present alongside the headline

## Deviations from Plan

None - plan executed exactly as written. All acceptance criteria in both tasks are met; no architectural changes, bug fixes, or missing-functionality additions were required beyond what the plan specified.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- `src.evaluation.metrics.compute_metrics` and `src.evaluation.business.{scenario_table, expected_loss_reduction}` are ready for plan 03-03 to wire into `metrics.json` / `EVALUATION.md` / plots, and for plan 03-02's fair-lending parity check to sit alongside as a sibling module.
- STABLE key-name contract for `compute_metrics()` is locked (`auc, ks, brier, threshold, precision, recall, confusion_matrix, calibration_curve, n_test, test_bad_rate`) — no renames should occur downstream without updating this plan's SUMMARY.
- No blockers.

---
*Phase: 03-evaluation-fair-lending-documentation*
*Completed: 2026-07-08*

## Self-Check: PASSED

All 5 created files found on disk; both task commits (5a12881, b688d21) found in git log.
