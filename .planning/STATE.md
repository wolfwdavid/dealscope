---
gsd_state_version: 1.0
milestone: v1.0
milestone_name: milestone
status: unknown
stopped_at: Completed 06-02-PLAN.md
last_updated: "2026-07-11T03:01:04.126Z"
progress:
  total_phases: 6
  completed_phases: 6
  total_plans: 17
  completed_plans: 17
---

# Project State

## Project Reference

See: .planning/PROJECT.md (updated 2026-07-08)

**Core value:** An underwriter (or interviewer) can enter a deal's parameters and instantly see a defensible, explainable approve/decline decision with the top reasons — proving the model reduces default risk *and* survives a fair-lending audit.
**Current focus:** Phase 06 — repo-polish-tests-ci-documentation

## Current Position

Phase: 06 (repo-polish-tests-ci-documentation) — EXECUTING
Plan: 2 of 2 (06-01 complete; 06-02 next)

## Performance Metrics

**Velocity:**

- Total plans completed: 0
- Average duration: - min
- Total execution time: 0 hours

**By Phase:**

| Phase | Plans | Total | Avg/Plan |
|-------|-------|-------|----------|
| - | - | - | - |

**Recent Trend:**

- Last 5 plans: -
- Trend: -

*Updated after each plan completion*
| Phase 01 P01 | 35min | 3 tasks | 14 files |
| Phase 01 P02 | 12min | 2 tasks | 4 files |
| Phase 01 P03 | 10min | 3 tasks | 6 files |
| Phase 02 P01 | 9 | 2 tasks | 4 files |
| Phase 02 P02 | 5 | 2 tasks | 2 files |
| Phase 02 P03 | 3 | 2 tasks | 4 files |
| Phase 02 P04 | 4 | 2 tasks | 5 files |
| Phase 03 P01 | 12 | 2 tasks | 5 files |
| Phase 03 P02 | 6 | 2 tasks | 3 files |
| Phase 03 P03 | 38 | 2 tasks | 5 files |
| Phase 04 P01 | 6 | 2 tasks | 5 files |
| Phase 04 P02 | 8 | 2 tasks | 4 files |
| Phase 05 P01 | 7 | 2 tasks | 9 files |
| Phase 05 P02 | 32min | 3 tasks | 15 files |
| Phase 05 P03 | 6min | 3 tasks | 7 files |
| Phase 06 P01 | 6min | 3 tasks | 4 files |
| Phase 06 P02 | 5min | 3 tasks | 6 files |

## Accumulated Context

### Decisions

Decisions are logged in PROJECT.md Key Decisions table.
Recent decisions affecting current work:

- [Roadmapping]: 6-phase structure follows research SUMMARY.md's dependency chain (data → model → eval/fair → explainability → demo → repo polish); each category (DATA/MODL/EVAL+FAIR/EXPL/DEMO/REPO) maps to exactly one phase
- [Roadmapping]: FAIR-01..03 grouped into Phase 3 (Evaluation) rather than split, since disparate-impact measurement is an evaluation/documentation activity distinct from the proxy-exclusion decision already enforced by Phase 1's allowlist
- [Phase 01]: src/config.py encodes D-04..D-09 verbatim as importable allowlist/target constants; allowlist provably disjoint from LC-decision, leakage, and proxy columns
- [Phase 01]: Raw synthetic fixture omits a pre-baked 'bad' column (derived later by clean() in 01-02), matching real raw LC CSV shape
- [Phase 01]: Fixture includes the full EXCLUDED_LEAKAGE column list (16 cols) rather than a partial subset for an exhaustive drift-guard test
- [Phase 01]: src/data/load.py drops rows with unparseable issue_d or null loan_status at load time; no feature-value imputation happens until Phase 2 preprocessing
- [Phase 01]: matured-cohort maturity computed via vectorized Period arithmetic (issue_d.dt.to_period + months) rather than row-wise DateOffset, avoiding a pandas PerformanceWarning
- [Phase 01]: select_features() enforces FEATURE_ALLOWLIST by explicit .loc construction (structurally impossible for a disallowed column to reach X_model), carving PROXY_COLS into a separate never-modeled frame
- [Phase 01]: time_aware_split() produces 4 strictly chronological slices via stable sort + integer row-index cuts on SPLIT_FRACTIONS; never random shuffle
- [Phase 01]: Leakage test (DATA-05) uses add-k (k=10) smoothed target encoding for categorical standalone-AUC scoring; fixed two accidental fixture confounds (emp_length, delinq_2yrs) it surfaced rather than loosening LEAKAGE_AUC_THRESHOLD
- [Phase 02]: Cast categorical columns from pandas nullable string dtype to numpy object dtype (na_value=np.nan) before SimpleImputer to avoid pd.NA TypeError
- [Phase 02]: No StandardScaler in the preprocessor: XGBoost is scale-invariant and unscaled values keep SHAP interpretable in original units
- [Phase 02]: credit_history_years computed relative to fixed DATA_SNAPSHOT anchor for train/serve determinism
- [Phase 02]: Added a sanitize Pipeline step to strip XGBoost-forbidden characters ([, ], <) from one-hot column names, discovered via emp_length's '< 1 year' category
- [Phase 02]: Hyperparameter search uses a hand-rolled itertools.product grid loop scored on the validation slice only, not GridSearchCV
- [Phase 02]: monotone_constraints applied as a dict keyed by original feature name, robust to one-hot width
- [Phase 02]: calibrate() is a minimal literal CalibratedClassifierCV(cv=prefit) wrapper; single-class-slice fallback lives only in the test's calibration-set helper, not production code
- [Phase 02]: expected_loss_threshold ties resolve to the lowest (stricter) threshold via ascending-grid argmin
- [Phase 02]: models/ artifact output directory gitignored; pipeline.joblib is a build output, never committed
- [Phase 02]: build_full_artifact orchestrates train->calibrate->threshold->metadata without touching the test slice; no single-class-calibration fallback added to production code (matches 02-03 precedent)
- [Phase 03]: KS statistic computed as max(TPR-FPR) via sklearn.metrics.roc_curve, no extra dependency (D-05)
- [Phase 03]: Manual uniform-width calibration binning (not sklearn.calibration.calibration_curve) for per-bin counts and guaranteed degenerate-safety
- [Phase 03]: expected_loss_reduction headline isolates model discriminative value (approved-bad loss vs approve-all bad-loan-only loss); fuller cost accounting lives in scenario_table's expected_loss column
- [Phase 03]: Segments below MIN_SEGMENT_COUNT reported-but-not-flagged (excluded from four-fifths baseline) to avoid tiny-segment noise
- [Phase 03]: ecoa_posture_markdown() takes zero arguments by design, structurally preventing fabricated protected-class figures
- [Phase 03]: evaluate_on_test threads raw y_test/p_bad through a private _raw key so build_report can plot without re-scoring; write_metrics_json always strips it before dumping
- [Phase 03]: metrics.json NaN/inf sanitized to null via a recursive _sanitize() before json.dump, so single-class test-slice AUC/KS stay valid JSON
- [Phase 03]: reports/ (metrics.json, EVALUATION.md, figures/) gitignored as generated build output, mirroring the models/ precedent
- [Phase 04]: TreeExplainer built on the raw booster via get_booster() with explicit feature_perturbation=tree_path_dependent (no background data, pinned algorithm; shap#899)
- [Phase 04]: One-hot SHAP contributions aggregated to parent features via fitted encoder categories_ + shared _XGB_FORBIDDEN_CHARS sanitize regex, never by underscore-splitting; aggregate_shap fails loud on unmapped columns
- [Phase 04]: REASON_CODES is the single source of adverse-action wording (18/18 allowlist coverage, non-causal language, fail-loud lookup)
- [Phase 04]: explain_decision returns the frozen {score, threshold, decision, base_value, drivers, top_reasons} contract; top_reasons computed for every decision — the notice layer is the sole decline gate
- [Phase 04]: adverse_action_notice dedups repeated reason categories from the full drivers pool (fico low/high -> one 'Credit score too low' slot, highest magnitude kept) before the up-to-4 cap
- [Phase 05]: set_serving_anchor re-anchors the FITTED pipeline's age FunctionTransformer via kw_args mutation — instance-scoped serve-time application-date anchoring, training keeps the fixed snapshot (D-02)
- [Phase 05]: Committed models/placeholder.joblib via models/* + !models/placeholder.joblib gitignore negation; artifact metadata carries a provenance label (placeholder vs real-data) (D-03)
- [Phase 05]: Replaced feature_names_out lambda with module-level named function — fitted pipelines now joblib-pickle under plain python (latent bug in the retrain path)
- [Phase 05]: Inverted-calibration guard lives in save_artifact (the sole train->serve crossing point), not calibrate()/build_full_artifact — in-memory test bundles that never ship stay untouched
- [Phase 05]: Placeholder calibrates on the train+calibration union via build_full_artifact's new calibration_slices kwarg — fixture's ~7-row calibration slice fit an INVERTED sigmoid map (a_=+0.70); regenerated placeholder has a proper increasing map (a_=-5.78)
- [Phase 05]: explain_decision gained additive explainer=None kwarg so serving injects the process-level memoized TreeExplainer; frozen return contract untouched
- [Phase 05]: Borderline example fico tuned to 650 (score 0.682 vs threshold 0.71); all three example outcomes verified stable through 2040 as the application-date anchor advances
- [Phase 05]: app.py is import-safe thin wiring: all demo behavior lives in gradio-free src/serving/ui.py (unit-tested without a server); inputs list built from FIELD_ORDER so predict(*values) alignment fails loud at build time
- [Phase 05]: requirements.txt pins the 9 exact verified local Python 3.11 versions (gradio 6.9.0 etc.); README front matter is the HF Space config with a PHASE6-BODY marker reserving the append point for the full Phase 6 README
- [Phase 06]: README metrics table transcribed from freshly generated placeholder metrics.json; null AUC/KS rendered as N/A (degenerate fixture test slice) rather than fabricated
- [Phase 06]: pyproject reconciled to Python >=3.11 with floors from verified requirements.txt pins; pyarrow dropped, matplotlib added, gradio stays a requirements.txt serving concern
- [Phase 06]: Pre-existing ruff F401 in tests/test_fairness.py deferred to 06-02 (owns lint/CI) via deferred-items.md
- [Phase 06]: No CI badge in README until a real GitHub remote exists (guessed slug = fake badge); ci.yml documents the badge URL pattern for post-push
- [Phase 06]: Smoke-train validated locally via temp-path build() so the committed placeholder.joblib is never dirtied; CI runs the plain module command in a throwaway workspace
- [Phase 06]: Three internal-attribution comments in src/config.py and tests/test_leakage.py reworded at source during the D-06 honesty sweep

### Pending Todos

None yet.

### Blockers/Concerns

- [Phase 1]: Exact Lending Club CSV leakage-column list and `loan_status` category set must be verified against the actual downloaded dataset vintage before finalizing the allowlist (flagged MEDIUM confidence in research)
- [Phase 3]: Proxy-based disparate-impact caveat language (state/region as geography proxy) needs careful, precise framing during planning to avoid overclaiming as a real protected-class audit

## Session Continuity

Last session: 2026-07-11T03:01:04.119Z
Stopped at: Completed 06-02-PLAN.md
Resume file: None
