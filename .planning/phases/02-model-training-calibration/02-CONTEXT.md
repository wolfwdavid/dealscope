# Phase 2: Model Training & Calibration - Context

**Gathered:** 2026-07-08
**Status:** Ready for planning

<domain>
## Phase Boundary

Train a single, calibrated probability-of-default XGBoost model as the sole train→serve contract, on top of the Phase 1 leakage-safe dataset. This phase delivers: the sklearn Pipeline (ColumnTransformer + XGBClassifier), probability calibration, monotonic constraints, a tunable approve/decline threshold, and one serialized artifact bundle. Evaluation/metrics, fair-lending docs, SHAP explainability, the demo, and repo polish are later phases.

</domain>

<decisions>
## Implementation Decisions

### Approve/decline threshold (MODL-04)
- **D-01:** Set the decision threshold by **cost-based / expected-loss optimization** — choose the cutoff that minimizes expected dollar loss given a cost of a false approve (funding a defaulter → loss given default) vs. a false decline (foregone margin). Ties directly to CREDD's IRR/fund-performance framing.
- **D-02:** Threshold must remain **tunable and documented** — expose the cost assumptions (LGD, margin) as named parameters with sensible defaults so the cutoff can be recomputed; store the chosen threshold + its assumptions in the artifact metadata.

### Monotonic constraints (MODL-03)
- **D-03:** Apply monotone constraints only to **a few unambiguous-signal features**: higher DTI → higher risk, higher FICO/credit score → lower risk, more recent delinquencies → higher risk. Keep the rest unconstrained to preserve accuracy. Constraints must be verifiable on the trained booster.

### Hyperparameter tuning
- **D-04:** Run a **small, documented search** (compact grid or Optuna, few trials) over key XGBoost params (max_depth, learning_rate, n_estimators, min_child_weight, subsample/colsample) using the Phase 1 **validation** slice (never the test slice). Log the search space and the chosen params.

### Class imbalance
- **D-05:** Handle imbalance with **class weighting (`scale_pos_weight`) + decision-threshold tuning** — NO resampling/SMOTE. This protects probability calibration, which the "defensible, honest PD" core value depends on.

### Calibration & artifact (locked by research/roadmap)
- **D-06:** Calibrate with `CalibratedClassifierCV(cv="prefit")` fit on the held-out **calibration** slice from Phase 1; explain/serve semantics must keep the raw booster addressable for Phase 4 SHAP (never wrap the booster so TreeExplainer breaks).
- **D-07:** Serialize ONE artifact bundle = `{fitted pipeline, calibrator, metadata (threshold + cost assumptions + chosen params + feature list + train vintages)}`, loadable standalone for serving. Use joblib for the sklearn objects; keep the XGBoost booster reload-safe.

### Claude's Discretion
- Exact cost defaults (LGD %, per-loan margin) used to seed the expected-loss threshold — pick reasonable, documented values.
- Search library choice (sklearn GridSearchCV vs. Optuna) and exact trial budget.
- Preprocessing details inside the ColumnTransformer (numeric imputation strategy, categorical encoding) — must be fit only on the train slice.
- Random seed handling for reproducibility.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

No external ADRs/specs — research artifacts + Phase 1 code are the canonical set:

### Model architecture & calibration
- `.planning/research/ARCHITECTURE.md` — single-Pipeline train/serve contract, `CalibratedClassifierCV(cv="prefit")` pattern, SHAP-safe calibration (booster stays addressable), artifact bundling
- `.planning/research/STACK.md` — XGBoost 3.3 (`monotone_constraints`, native save), scikit-learn 1.9 calibration/metrics, joblib vs. booster.save_model guidance
- `.planning/research/PITFALLS.md` — SMOTE-distorts-calibration warning, calibration/TreeExplainer incompatibility (shap #899)

### Phase 1 foundation (inputs this phase consumes)
- `src/config.py` — FEATURE_ALLOWLIST, categorical/numeric feature lists, split fractions, threshold/cost constant slots
- `src/data/clean.py`, `src/features/select.py`, `src/training/split.py` — the pipeline producing train/calibration/validation/test slices
- `.planning/phases/01-data-foundation-leakage-safe-feature-engineering/01-*-SUMMARY.md` — exact APIs available

### Requirements
- `.planning/REQUIREMENTS.md` — MODL-01 … MODL-05

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `src/config.py` (Phase 1): source of truth for feature lists and split fractions; extend it with the monotone-constraint map, cost/threshold defaults, and tuning search space rather than hardcoding elsewhere.
- `src/training/split.py::time_aware_split()`: produces train/calibration/validation/test — Phase 2 consumes calibration for `cv="prefit"` and validation for tuning.
- `tests/fixtures/synthetic_lc.py`: the synthetic fixture — Phase 2 training must be unit-testable against it (tiny model trains fast) so CI stays green without the real CSV.

### Established Patterns
- Allowlist-driven, fit-only-on-train discipline (Phase 1). Preprocessing lives inside the Pipeline so train/serve can't drift.
- Tests assert behavior against the synthetic fixture; keep that pattern (train a tiny model in tests).

### Integration Points
- Phase 2's serialized artifact (`models/pipeline.joblib` or similar) is the sole input to Phase 4 (explainability) and Phase 5 (serving/demo). Metadata contract set here is consumed there.

</code_context>

<specifics>
## Specific Ideas

- The expected-loss threshold is the interview showpiece for this phase — it connects the ML directly to fund economics (Padova's world). Make the cost assumptions explicit and defensible.
- Keep calibration honest: the model should say "15% PD" and be right ~15% of the time. Don't sacrifice calibration for a prettier AUC.

</specifics>

<deferred>
## Deferred Ideas

- WOE/optbinning logistic-regression scorecard baseline (V2-01) — nice comparison, still v2.
- Thorough Optuna study — chose a small documented search instead to avoid over-engineering a portfolio project.

</deferred>

---

*Phase: 02-model-training-calibration*
*Context gathered: 2026-07-08*
