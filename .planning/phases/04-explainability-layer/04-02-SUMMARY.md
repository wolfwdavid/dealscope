---
phase: 04-explainability-layer
plan: 02
subsystem: explainability
tags: [shap, adverse-action, ecoa, fcra, reason-codes, per-decision-explanation]

# Dependency graph
requires:
  - phase: 04-explainability-layer
    plan: 01
    provides: build_explainer/preprocess_for_shap/feature_group_map/aggregate_shap engine (raw-booster SHAP, one-hot-to-parent aggregation) + REASON_CODES/reason_for dictionary
  - phase: 02-model-training-calibration
    provides: bundle contract {pipeline, calibrator, metadata} with metadata["threshold"]; approve iff p_bad <= threshold decision rule
provides:
  - explain_decision(applicant, bundle) — FROZEN per-decision contract {score, threshold, decision, base_value, drivers, top_reasons} (calibrated score + booster SHAP dual path)
  - adverse_action_notice(explanation) — decline-gated notice dict with up to 4 deduplicated plain-language principal reasons + non-causal DISCLOSURE
  - format_notice(notice) — markdown preview renderer ("Adverse Action Notice (Preview)" / "No adverse action" paths)
affects: [05-demo Gradio rendering (consumes explain_decision + format_notice verbatim)]

# Tech tracking
tech-stack:
  added: []
  patterns: [dual-path scoring (calibrated probability displayed, raw-booster SHAP attributed — D-03), reason-category dedup keeping highest-magnitude occurrence (fico low/high -> one slot), notice layer gates on decline while explanation layer always computes reasons]

key-files:
  created:
    - src/explainability/adverse_action.py
    - tests/test_adverse_action.py
  modified:
    - src/explainability/explain.py
    - tests/test_explain.py

key-decisions:
  - "top_reasons computed regardless of decision — the NOTICE layer (adverse_action.py) is the sole decline gate, so Phase 5 can show drivers for approved applicants too"
  - "adverse_action_notice selects from explanation['drivers'] (full 18-feature adverse pool), not top_reasons, because dedup can consume candidates before the 4-slot cap fills"
  - "Dedup keeps the FIRST (highest-magnitude) occurrence of a repeated reason category — fico_range_low/high collapse to one 'Credit score too low' slot"

patterns-established:
  - "explain_decision return dict is a documented FROZEN contract; Phase 5 must not see key changes without a coordinated update"
  - "Hand-built explanation dicts in tests/test_adverse_action.py pin the cross-module explain_decision -> adverse_action_notice shape"

requirements-completed: [EXPL-02, EXPL-04]

# Metrics
duration: 8min
completed: 2026-07-10
---

# Phase 4 Plan 02: Per-Decision Explanations & Adverse-Action Preview Summary

**explain_decision() delivers the frozen {score, threshold, decision, base_value, drivers, top_reasons} per-applicant contract (calibrated score, raw-booster SHAP, 18 mapped drivers, up-to-4 adverse reasons with ECOA reason codes), and adverse_action.py renders declined applicants an up-to-4 deduplicated plain-language principal-reasons notice preview with a non-causal disclosure**

## Performance

- **Duration:** ~8 min
- **Started:** 2026-07-10T13:27:41Z
- **Completed:** 2026-07-10T13:36:00Z
- **Tasks:** 2 (both TDD)
- **Files modified:** 2 created, 2 modified

## Accomplishments

- `explain_decision(applicant, bundle)` returns exactly {score, threshold, decision, base_value, drivers, top_reasons}: calibrated `predict_proba` score (D-03 dual path), the verbatim `score <= threshold` approve rule from `src/training/threshold.py`, all 18 original-feature drivers sorted by |SHAP| with non-causal direction labels, and up-to-4 positive-SHAP (toward-decline) top_reasons each carrying its `REASON_CODES` label (EXPL-02, D-01, D-04)
- Multi-row input fails loud (ValueError); forced-approve bundles still compute top_reasons — the notice layer, not the explanation layer, gates on decline
- `adverse_action_notice()` builds a decline-gated notice from the full 18-driver adverse pool with reason-category dedup (fico_range_low + fico_range_high collapse to one "Credit score too low" slot, keeping the higher magnitude), capped at 4 principal reasons (EXPL-04, D-01, D-02); approved applicants yield `eligible=False` with zero reasons
- `format_notice()` renders the markdown preview: "## Adverse Action Notice (Preview)" + numbered reasons + italicized non-causal DISCLOSURE for declines; a one-paragraph "**No adverse action**" line (score/threshold to 3 decimals) for approvals; the zero-adverse-drivers decline renders "No individual adverse factors exceeded the reporting threshold." without crashing
- Non-causal language enforced by test: disclosure contains "not causal"; neither module source nor rendered output contains "caused default"
- Entire suite fixture-only: full run 122 passed (112 pre-existing + 10 new, zero regressions), no real CSV needed

## Task Commits

Each task was committed atomically (TDD: test → feat):

1. **Task 1: explain_decision()** — `6f1e75d` (test RED), `3c1a35c` (feat GREEN)
2. **Task 2: Adverse-action-notice preview** — `e9b4f0e` (test RED), `d0dcd8a` (feat GREEN)

**Plan metadata:** see final docs commit

## Files Created/Modified

- `src/explainability/explain.py` — added `explain_decision()` composing the 04-01 engine (calibrated score, threshold decision, aggregated booster SHAP, reason-coded top_reasons); frozen contract documented in the docstring
- `src/explainability/adverse_action.py` — `DISCLOSURE`, `adverse_action_notice()`, `format_notice()`; translation layer from SHAP attribution to compliant plain-language reasons (CFPB Circular 2022-03 framing; demonstration preview, not a legal notice)
- `tests/test_explain.py` — 5 new tests: frozen return shape, calibrated-score source, 18-driver sort/direction, top-4 adverse selection with reason codes, multi-row guard + forced-approve path
- `tests/test_adverse_action.py` — 5 tests: declined-path ordering/reason validity, fico dedup keeping higher magnitude, approved ineligibility, zero-adverse-drivers rendering, non-causal disclosure everywhere

## Decisions Made

- top_reasons are computed for every decision (approve included) — the notice layer is the single decline gate, keeping the explanation contract uniform for Phase 5's UI
- `adverse_action_notice` draws from `drivers` rather than `top_reasons` so dedup has the full adverse pool before the 4-slot cap is applied
- Dedup keeps the first (highest-magnitude) occurrence of a repeated reason category

## Deviations from Plan

None - plan executed exactly as written.

## Known Stubs

None — all functions are fully wired from the trained artifact through to rendered output.

## Issues Encountered

None.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- Phase 5 (demo) can call `explain_decision` + `adverse_action_notice` + `format_notice` directly; both return shapes are frozen and pinned by hand-built-dict contract tests
- Phase 4 (explainability layer) is now complete: EXPL-01..04 all satisfied
- No blockers

---
*Phase: 04-explainability-layer*
*Completed: 2026-07-10*

## Self-Check: PASSED

All 5 claimed files exist on disk; all 4 task commits (6f1e75d, 3c1a35c, e9b4f0e, d0dcd8a) present in git log. Full suite: 122 passed.
