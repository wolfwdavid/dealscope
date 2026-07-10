# Phase 5: Gradio Demo & HuggingFace Deployment - Context

**Gathered:** 2026-07-10
**Status:** Ready for planning

<domain>
## Phase Boundary

Wrap the trained artifact + Phase 4 explanation engine in a live, interactive Gradio demo, built locally and ready to push to HuggingFace Spaces. Delivers: the applicant-input form with plain-language labels, live score + approve/decline verdict, per-decision SHAP visual + top plain-language reasons, three pre-loaded example applicants, the single serving choke-point (`inference.score()`), and complete HF Space config (README YAML, split runtime/dev requirements). The actual push to HF is the USER's action (their credentials). Repo polish/CI is Phase 6.

</domain>

<decisions>
## Implementation Decisions

### SHAP visual (DEMO-03)
- **D-01:** Render the per-decision explanation as a **matplotlib waterfall PNG** (Agg backend) — robust, renders identically everywhere including HF Spaces. No interactive JS force plots.

### Serving-time credit-history anchor
- **D-02:** At SERVE time, compute credit-history length relative to the **application date ("today")**, matching real underwriting. TRAINING keeps the fixed `CREDIT_HISTORY_ASOF` snapshot anchor (consistent with the data's vintage). Implement as a serving-side transform parameter — never allow negative credit-history values (clamp at 0 with a validation warning).

### Demo model artifact
- **D-03:** Ship a **fixture-trained placeholder artifact** so the demo runs immediately; provide ONE documented command (e.g. `python -m src.training.run`) that retrains on the real Kaggle CSV and swaps the artifact in place. The demo UI clearly labels which model is loaded (placeholder vs real-data) by reading the artifact metadata.

### Serving contract (locked by roadmap/research)
- **D-04:** ONE serving choke-point: `src/serving/inference.py::score(payload)` — loads the artifact once at process start, runs the SAME pipeline (no reimplemented preprocessing), returns structured results consumed by BOTH the Gradio app and the test suite (DEMO-05).
- **D-05:** Three pre-loaded example applicants — clear approve, clear decline, borderline — loadable with one click (DEMO-04). Derive them from fixture-realistic values.
- **D-06:** HF Space config complete and push-ready: README.md YAML front matter pinning `sdk: gradio`, `sdk_version`, `python_version`; `app.py` at repo root; split `requirements.txt` (serving-only: gradio, xgboost, scikit-learn, shap, matplotlib, pandas, joblib) vs `requirements-dev.txt` (adds pytest, ruff, etc.). No raw data or large files shipped (DEMO-06).

### Claude's Discretion
- Gradio Blocks layout/styling details, field ordering, plain-language label wording.
- Exact example-applicant values (must produce the intended approve/decline/borderline outcomes with the placeholder model).
- How the model-provenance label is worded in the UI.
- Version pins in requirements.txt compatible with the local env (xgboost 3.2.0 / shap 0.51.0 / sklearn 1.5.2) while staying HF-deployable.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

### Serving & deployment mechanics
- `.planning/research/ARCHITECTURE.md` — serving choke-point pattern, train/serve skew prevention, HF Space packaging (lean requirements, no raw data)
- `.planning/research/PITFALLS.md` — HF free-tier limits (2 vCPU/16GB, non-persistent disk), preprocessing-mismatch trap, slow-SHAP-at-inference trap
- `.planning/research/STACK.md` — Gradio SDK pinning, HF Space YAML config

### APIs this phase consumes
- `src/training/artifact.py::load_artifact()` — the artifact bundle {pipeline, calibrator, metadata}
- `src/explainability/` (Phase 4 output) — explain_decision / reason codes / adverse-action preview (read the Phase 4 SUMMARYs for exact signatures)
- `src/features/pipeline.py` — the credit-history transform to parameterize for serve-time anchoring (D-02)
- `src/config.py` — thresholds, feature lists, paths

### Requirements
- `.planning/REQUIREMENTS.md` — DEMO-01…06

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- Phase 4 explanation engine returns structured data designed for this UI — consume it directly, do not re-derive SHAP in app.py.
- `src/training/run.py::build_full_artifact()` — the retrain-and-swap command for D-03.
- `tests/fixtures/synthetic_lc.py` — source for the placeholder model training and example applicants.

### Established Patterns
- Single-artifact train→serve contract; fit-only-on-train; everything unit-testable on the fixture; degenerate-input safe.
- Generated binaries (models/, reports/) gitignored — the PLACEHOLDER artifact for the demo is the exception: it must ship with the Space; decide its location/size handling explicitly (small fixture-trained model is tiny, committable).

### Integration Points
- `app.py` at repo root (HF requirement) calling only `src/serving/inference.py`. Tests call the same inference module (DEMO-05). Phase 6 README consumes the HF config + metrics.json.

</code_context>

<specifics>
## Specific Ideas

- The demo is the single most important interview artifact: an interviewer clicks example applicants and sees score + verdict + waterfall + plain-language reasons in seconds. De-risk the live demo path above all else.
- The model-provenance label (placeholder vs real-data) is an honesty feature — consistent with the project's whole posture.

</specifics>

<deferred>
## Deferred Ideas

- Counterfactual what-if slider — v2 (V2-06).
- Batch CSV portfolio scoring UI — v2 (V2-03).
- Actual push to HuggingFace — user action with their credentials (out of scope for the assistant).

</deferred>

---

*Phase: 05-gradio-demo-huggingface-deployment*
*Context gathered: 2026-07-10*
