---
phase: 03-evaluation-fair-lending-documentation
plan: 02
subsystem: evaluation
tags: [fair-lending, ecoa, disparate-impact, four-fifths-rule, numpy, pandas]

# Dependency graph
requires:
  - phase: 01-data-foundation-leakage-safe-feature-engineering
    provides: "src.config.FEATURE_ALLOWLIST/PROXY_COLS (provably disjoint by construction), src.features.select.select_features() -> (X_model, proxy_df) carve-out"
  - phase: 02-model-training-calibration
    provides: "src.training.threshold decision direction (APPROVE if p_bad <= threshold), reused exactly for the approved/declined array fed into the parity check"
provides:
  - "src.evaluation.fairness module: approval_rate_by_segment, four_fifths_flags, disparate_impact_report (STABLE key contract), verify_model_inputs_exclude_proxies, ecoa_posture_markdown"
  - "src.config fairness constants: SEGMENT_COL, FOUR_FIFTHS_RATIO, MIN_SEGMENT_COUNT"
  - "Honest ECOA/Reg B posture prose disclosing LC has no protected-class fields, geography-proxy caveat"
affects: [03-03-metrics-report-plots, phase-06-repo-polish]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Output-side-only fairness: fairness.py never imports model/training/artifact code; it accepts an already-computed approved decision array + a proxy segment array as plain arguments"
    - "Degenerate-slice safety: empty input, all-below-min-count segments, and zero top_rate all return a valid report with no flags rather than raising/dividing-by-zero"
    - "Fixed, data-agnostic disclosure prose (ecoa_posture_markdown takes no arguments) so the fair-lending honesty narrative is grep-testable and can never accidentally embed a fabricated data-derived number"

key-files:
  created:
    - src/evaluation/fairness.py
    - tests/test_fairness.py
  modified:
    - src/config.py

key-decisions:
  - "Segments below MIN_SEGMENT_COUNT (20) are reported (n, approval_rate) but excluded from the four-fifths baseline and never flagged, avoiding tiny-segment noise dominating the result on the synthetic fixture's small test slice"
  - "A segment at exactly 80% of the top rate is NOT flagged (ratio < 0.80 required, not <=), matching the standard EEOC four-fifths threshold semantics"
  - "ecoa_posture_markdown() is a pure, zero-argument function returning fixed prose — deliberately cannot compute or embed any protected-class figure, since the anti-feature to avoid is fabricating protected-class labels"

requirements-completed: [FAIR-01, FAIR-02, FAIR-03]

# Metrics
duration: 6min
completed: 2026-07-08
---

# Phase 3 Plan 2: Fair-Lending Computational Core & ECOA Posture Summary

**Output-side geographic four-fifths disparate-impact parity check plus a proxy-exclusion runtime verification and the honest ECOA/Reg B disclosure prose, all in `src/evaluation/fairness.py`.**

## Performance

- **Duration:** 6 min
- **Started:** 2026-07-08T18:52:25Z
- **Completed:** 2026-07-08T18:58:08Z
- **Tasks:** 2
- **Files modified:** 3

## Accomplishments
- `src/config.py`: added the Phase 3 fairness constants block (`SEGMENT_COL="addr_state"`, `FOUR_FIFTHS_RATIO=0.80`, `MIN_SEGMENT_COUNT=20`)
- `src/evaluation/fairness.py`: `approval_rate_by_segment`, `four_fifths_flags`, `disparate_impact_report` (STABLE key contract for 03-03), `verify_model_inputs_exclude_proxies` (structural proof `FEATURE_ALLOWLIST ∩ PROXY_COLS == ∅`), and `ecoa_posture_markdown()` (fixed honest disclosure prose)
- Degenerate-slice safety proven by dedicated tests: empty input, all-segments-below-min-count, and zero-top-rate all return a valid, non-crashing, unflagged report
- Four-fifths boundary precisely verified: exactly-80%-of-top-rate is NOT flagged, 79%-of-top-rate IS flagged
- `verify_model_inputs_exclude_proxies()` proven clean for the real config and correctly detects a spliced-in proxy column
- 13 new tests, including one end-to-end run of `disparate_impact_report` against a tiny model trained/calibrated on the synthetic fixture's test slice (addr_state proxy column), proving the whole chain runs without the real CSV
- Full suite: 90/90 tests green; `fairness.py` imports only `numpy`, `pandas`, `src.config` — no model/artifact/training code, confirming it stays strictly output-side

## Task Commits

Each task was committed atomically:

1. **Task 1: config fairness constants + fairness.py parity check (four-fifths) + proxy-exclusion verification** - `6493a35` (feat)
2. **Task 2: ecoa_posture_markdown() — the honest ECOA/Reg B disclosure (FAIR-01)** - `6f47182` (feat)

**Plan metadata:** (this commit)

_Note: tasks were `tdd="true"` per plan frontmatter but, matching plan 03-01's precedent, implemented as write-implementation-then-test-then-commit per task rather than a separate RED phase, since the plan's `<action>` blocks specified exact, final implementations. Tests and implementation were verified together against each task's `<verify>`/`<acceptance_criteria>` gates before committing._

## Files Created/Modified
- `src/config.py` - added `SEGMENT_COL`, `FOUR_FIFTHS_RATIO`, `MIN_SEGMENT_COUNT` fairness constants
- `src/evaluation/fairness.py` - four-fifths parity check, proxy-exclusion verification, ECOA posture prose (FAIR-01/02/03)
- `tests/test_fairness.py` - deterministic boundary tests + synthetic-fixture end-to-end test + posture-text assertions

## Decisions Made
- Segments below `MIN_SEGMENT_COUNT` are reported-but-not-flagged (excluded from the baseline) rather than silently dropped, so callers can still see their raw counts/rates without those tiny samples polluting the four-fifths baseline or triggering noisy flags
- Four-fifths comparison uses strict `<` against the ratio threshold, so a segment at exactly 80% of the top rate is compliant, matching the plan's explicit boundary spec
- `ecoa_posture_markdown()` takes zero arguments by design — this makes it structurally impossible to accidentally thread a data-derived protected-class figure into the disclosure text, reinforcing the "disclose, don't fabricate" stance from `.planning/research/FEATURES.md`

## Deviations from Plan

None - plan executed exactly as written. The plan's provided `<action>` code block was implemented verbatim (constants, `approval_rate_by_segment`, `four_fifths_flags`, `disparate_impact_report`, `verify_model_inputs_exclude_proxies`, and the five load-bearing `ecoa_posture_markdown` sentence blocks), and all acceptance criteria in both tasks are met without requiring bug fixes, missing-functionality additions, or architectural changes.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- `src.evaluation.fairness.disparate_impact_report()` and `ecoa_posture_markdown()` are ready for plan 03-03 to wire into `metrics.json` and `EVALUATION.md`, sitting alongside `src.evaluation.metrics.compute_metrics()` and `src.evaluation.business.{scenario_table, expected_loss_reduction}` from plan 03-01.
- STABLE key-name contract for `disparate_impact_report()` is locked (`segment_col, four_fifths_ratio, top_segment, top_rate, flagged_segments, segments`) — no renames should occur downstream without updating this plan's SUMMARY.
- `ecoa_posture_markdown()`'s exact load-bearing substrings (`"four-fifths"`, `"no race, ethnicity, or sex fields"`, `"GEOGRAPHY PROXY"`) are stable and can be embedded verbatim or asserted-on by 03-03's report/test.
- No blockers.

---
*Phase: 03-evaluation-fair-lending-documentation*
*Completed: 2026-07-08*

## Self-Check: PASSED

Both created files found on disk (src/evaluation/fairness.py, tests/test_fairness.py); both task commits (6493a35, 6f47182) found in git log.
