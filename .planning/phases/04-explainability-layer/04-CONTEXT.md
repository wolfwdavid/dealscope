# Phase 4: Explainability Layer - Context

**Gathered:** 2026-07-09
**Status:** Ready for planning

<domain>
## Phase Boundary

Turn the Phase 2 trained booster into plain-language, per-decision explanations. Delivers: SHAP `TreeExplainer` on the RAW booster (never the calibrated wrapper), a global feature-importance summary, per-decision SHAP explanations, a feature→ECOA reason-code dictionary, and an adverse-action-notice preview for declined applicants. The Gradio UI wiring is Phase 5; this phase provides the explanation ENGINE (functions returning structured data) that the demo consumes.

</domain>

<decisions>
## Implementation Decisions

### Adverse-action notice (EXPL-04)
- **D-01:** List **up to 4 principal reasons** — the FCRA/ECOA convention for adverse-action notices. Select the top-N by most-negative SHAP contribution (features pushing toward decline). If fewer than 4 meaningful negative drivers, list only those.

### Reason-code dictionary (EXPL-03)
- **D-02:** Map **every model feature** (all ~18 allowlist features) to a plain-language ECOA-style reason category (e.g., `dti` → "Debt-to-income ratio too high", `fico_range_low` → "Credit score too low", `delinq_2yrs` → "Recent delinquencies on file"). Complete coverage so no driver ever surfaces without a friendly, compliant label. Dictionary lives in a documented, importable structure (extend `src/config.py` or a dedicated module).

### SHAP mechanics (locked by research)
- **D-03:** Use `shap.TreeExplainer` on the **raw XGBoost booster** obtained via `get_booster()` (or the fitted `XGBClassifier` inside the pipeline), applied to the PREPROCESSED feature matrix — NEVER on the `CalibratedClassifierCV` wrapper (shap #899). The calibrated probability is what's shown to the user; the SHAP attribution explains the underlying booster score.
- **D-04:** Explanations map SHAP values back to the ORIGINAL human-facing feature names (reverse the ColumnTransformer/one-hot naming) so reason codes are legible. Language must be non-causal ("associated with higher risk", not "caused default").

### Claude's Discretion
- Exact per-feature reason-code wording (keep it plain, ECOA-flavored, non-causal).
- How one-hot categorical contributions are aggregated back to the parent feature for reason mapping.
- Global-importance representation (mean |SHAP| per feature) and its serialized form.
- Background/reference dataset handling for TreeExplainer (TreeExplainer needs none for exact path — keep it lightweight).

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### SHAP method & pitfalls
- `.planning/research/ARCHITECTURE.md` — TreeExplainer-on-raw-booster pattern, calibration/SHAP incompatibility resolution (shap #899)
- `.planning/research/PITFALLS.md` — SHAP misuse (non-causal language, correlated-feature attribution instability, raw-SHAP≠adverse-action-reason → needs the reason-code mapping layer)
- `.planning/research/FEATURES.md` — ECOA/CFPB reason-code posture; adverse-action-notice expectations; explain the ACTUAL deployed model, not a surrogate

### Model + preprocessing inputs
- `src/training/train.py`, `src/training/calibrate.py` — how to reach the raw booster (`get_booster()`) after calibration
- `src/features/pipeline.py` — `build_preprocessor()` + `transformed_feature_names()` (needed to map SHAP columns back to human names)
- `src/training/artifact.py`, `src/training/run.py` — load the trained artifact to explain
- `src/config.py` — FEATURE_ALLOWLIST, NUMERIC/CATEGORICAL feature lists

### Requirements
- `.planning/REQUIREMENTS.md` — EXPL-01…04

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `src/training/artifact.py::load_artifact()` — get the trained pipeline + calibrator to explain.
- `src/features/pipeline.py::transformed_feature_names()` — the key to mapping SHAP columns back to original feature names.
- `tests/fixtures/synthetic_lc.py` — explain a tiny model on the fixture so CI stays green without the real CSV.
- shap 0.51.0 installed.

### Established Patterns
- Fit-only-on-train, single-artifact contract. Explanation functions must load/accept the artifact and return STRUCTURED data (dicts/dataclasses), not print — so Phase 5's Gradio app and tests both consume the same functions.
- Everything unit-testable on the fixture; handle tiny/degenerate inputs gracefully.

### Integration Points
- Phase 5 (demo) calls these explanation functions to render the SHAP visual + top reasons. Keep the return shapes stable and documented (e.g., `explain_decision(applicant) -> {score, decision, top_reasons:[{feature, reason_code, shap_value, direction}], ...}`).

</code_context>

<specifics>
## Specific Ideas

- The adverse-action preview is a standout interview artifact — it shows you understand that a declined applicant is legally owed specific reasons, and that those reasons must come from the model that actually decided (not a simpler surrogate). CFPB Circular 2022-03 backs this.
- Keep SHAP language non-causal and map cleanly to the reason-code dictionary — raw SHAP output is NOT a compliant reason on its own.

</specifics>

<deferred>
## Deferred Ideas

- Counterfactual "what-would-change-the-decision" slider — strong showpiece but tracked as v2 (V2-06); not this phase.
- Interactive SHAP force/waterfall rendering — that's Phase 5 (demo UI); Phase 4 provides the data behind it.

</deferred>

---

*Phase: 04-explainability-layer*
*Context gathered: 2026-07-09*
