---
phase: 04-explainability-layer
verified: 2026-07-10T00:00:00Z
status: passed
score: 4/4 must-haves verified
---

# Phase 4: Explainability Layer Verification Report

**Phase Goal:** Every model decision exposes its drivers in plain, ECOA-aligned language.
**Verified:** 2026-07-10
**Status:** passed
**Re-verification:** No — initial verification

## Goal Achievement

### Observable Truths (ROADMAP Phase 4 Success Criteria)

| #   | Truth | Status | Evidence |
| --- | ----- | ------ | -------- |
| 1   | Global feature-importance summary via `shap.TreeExplainer` on the raw booster (never the calibrated wrapper) | ✓ VERIFIED | `src/explainability/explain.py:45-46` builds `shap.TreeExplainer(pipeline.named_steps["classifier"].get_booster(), feature_perturbation="tree_path_dependent")`; `global_importance()` (explain.py:210-231) returns structured mean-\|SHAP\| per original feature. Source guard test `test_explainer_built_on_raw_booster_never_calibrated_wrapper` (tests/test_explain.py:108-112) asserts `get_booster()` present and `CalibratedClassifierCV` absent from the module source — grep confirms zero occurrences of the wrapper in src/explainability/. |
| 2   | Any individual applicant's prediction has a per-decision SHAP explanation showing the top drivers | ✓ VERIFIED | `explain_decision()` (explain.py:102-207) returns the frozen `{score, threshold, decision, base_value, drivers, top_reasons}` contract: 18 drivers mapped to ORIGINAL feature names (one-hot aggregated to parent via `feature_group_map` + `aggregate_shap`, `credit_history_years` → `earliest_cr_line`), sorted by \|SHAP\| desc. Additivity test (test_explain.py:76-89) proves aggregated SHAP + base value reconstructs the deployed booster's raw margin (atol=1e-3). |
| 3   | Reason-code dictionary maps raw features to plain-language ECOA-style adverse-action categories | ✓ VERIFIED | `REASON_CODES` (reason_codes.py:32-54) covers all 18 features; keys manually cross-checked against `src/config.py` FEATURE_ALLOWLIST (12 numeric + 5 categorical + 1 date) — exact match. Coverage enforced by `test_reason_codes_cover_exactly_the_feature_allowlist` (set equality). `reason_for()` fails loud on unknown features. |
| 4   | A declined applicant produces an adverse-action-notice preview listing top reasons in plain language | ✓ VERIFIED | `adverse_action_notice()` (adverse_action.py:40-109) gates on decline, selects up to 4 (`max_reasons: int = 4`) adverse drivers sorted by SHAP desc, dedupes reason categories (fico_range_low/high → one "Credit score too low" slot), attaches non-causal DISCLOSURE. `format_notice()` renders the "## Adverse Action Notice (Preview)" markdown. Tests cover decline, approve (ineligible), dedup, and zero-adverse-drivers paths. |

**Score:** 4/4 truths verified

### Required Artifacts

| Artifact | Expected | Status | Details |
| -------- | -------- | ------ | ------- |
| `src/explainability/__init__.py` | package marker | ✓ VERIFIED | Exists (empty marker, matches src/evaluation pattern) |
| `src/explainability/reason_codes.py` | REASON_CODES (18 entries) + reason_for() | ✓ VERIFIED | 70 lines; 18 verbatim entries; fail-loud KeyError lookup; documented non-causal contract |
| `src/explainability/explain.py` | build_explainer, preprocess_for_shap, feature_group_map, aggregate_shap, global_importance, explain_decision (min 80 lines) | ✓ VERIFIED | 232 lines; all 6 functions present, substantive, documented; frozen Phase 5 contract in explain_decision docstring |
| `src/explainability/adverse_action.py` | adverse_action_notice + format_notice (min 50 lines) | ✓ VERIFIED | 143 lines; DISCLOSURE constant, dedup logic, markdown rendering |
| `tests/test_reason_codes.py` | coverage + non-causal wording tests | ✓ VERIFIED | 4 tests: allowlist set equality, forbidden causal words, canonical wordings, KeyError |
| `tests/test_explain.py` | group-map, additivity, global-importance, explain_decision tests | ✓ VERIFIED | 10 tests incl. additivity, D-03 source guard, single-row degenerate, frozen return shape, calibrated-score source, top-4 selection, multi-row guard |
| `tests/test_adverse_action.py` | decline/approve notice tests incl. dedup and up-to-4 cap | ✓ VERIFIED | 5 tests: ordered reasons, dedup keeps higher magnitude, ineligible approve, zero-adverse render, non-causal disclosure |

### Key Link Verification

| From | To | Via | Status | Details |
| ---- | --- | --- | ------ | ------- |
| explain.py | `pipeline.named_steps['classifier'].get_booster()` | shap.TreeExplainer construction (D-03) | ✓ WIRED | explain.py:45-46, explicit `feature_perturbation="tree_path_dependent"` |
| explain.py | preprocessor+sanitize sub-pipeline | `pipeline[:-1].transform` | ✓ WIRED | explain.py:54 |
| reason_codes.py | config.FEATURE_ALLOWLIST | coverage test set equality | ✓ WIRED | tests/test_reason_codes.py:20 |
| explain_decision | `calibrator.predict_proba` | calibrated score shown to user (D-03 dual path) | ✓ WIRED | explain.py:158; pinned by test_explain.py:154-162 |
| explain_decision | reason_codes.reason_for | top_reasons carry reason_code | ✓ WIRED | explain.py:189 |
| adverse_action.py | explain_decision output dict | notice built from `explanation["drivers"]` adverse subset | ✓ WIRED | adverse_action.py:79-83; cross-module contract pinned by hand-built dicts in tests |

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
| ----------- | ----------- | ----------- | ------ | -------- |
| EXPL-01 | 04-01 | Global feature-importance via SHAP TreeExplainer on the raw booster | ✓ SATISFIED | `global_importance()` + raw-booster explainer + source guard test |
| EXPL-02 | 04-02 | Per-decision SHAP explanation with top drivers for an individual applicant | ✓ SATISFIED | `explain_decision()` frozen structured contract, 18 mapped drivers |
| EXPL-03 | 04-01 | Reason-code dictionary → plain-language ECOA-style categories | ✓ SATISFIED | REASON_CODES 18/18 coverage, test-enforced |
| EXPL-04 | 04-02 | Adverse-action-notice preview for a declined applicant | ✓ SATISFIED | `adverse_action_notice()` + `format_notice()`, up-to-4 deduped reasons |

No orphaned requirements: REQUIREMENTS.md maps exactly EXPL-01..04 to Phase 4; all four are claimed by the two plans.

### Test Suite

`python -m pytest -q` → **122 passed** in 8.34s (full suite, synthetic fixture only, no real CSV required). Includes 19 new Phase 4 tests across test_reason_codes.py (4), test_explain.py (10), test_adverse_action.py (5).

### Anti-Patterns Found

None. Grep of src/explainability/ found no TODO/FIXME/placeholder/stub patterns, no empty returns, no causal language ("caused", "will default" absent — test-enforced). All functions return structured data (no prints/plots), suitable for Phase 5 consumption.

### Human Verification Required

None. All success criteria are programmatically verifiable and verified; the phase produces structured data and markdown strings (Phase 5 renders visuals).

### Gaps Summary

No gaps. Phase goal achieved: every model decision exposes its drivers via raw-booster SHAP, mapped to the 18 original applicant-facing features, translated to plain-language non-causal ECOA-style reason codes, with a declined applicant receiving an up-to-4-principal-reasons adverse-action-notice preview.

Note (informational, non-blocking): the ROADMAP.md progress table still shows Phase 4 as "0/TBD Not started" while the plan checkboxes are marked complete — bookkeeping drift only, not a code gap.

---

_Verified: 2026-07-10_
_Verifier: Claude (gsd-verifier)_
