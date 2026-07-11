# Roadmap: DealScope — Explainable Credit Underwriting Engine

## Overview

DealScope goes from raw Lending Club data to a live, explainable credit decision engine in six phases. The journey follows a strict dependency chain: first lock down a leakage-free, time-aware dataset and feature allowlist (Phase 1), then train and calibrate a single-artifact XGBoost pipeline on top of it (Phase 2), then measure model quality and document fair-lending posture (Phase 3), then turn the trained booster into human-readable, ECOA-aligned explanations (Phase 4), then wrap the artifact and explanations in a live Gradio demo ready for HuggingFace (Phase 5), and finally consolidate everything into a polished, tested, CI-backed, reproducible GitHub repo (Phase 6). Each phase produces a verifiable output the next phase depends on — nothing downstream can be honestly built before the data and feature decisions in Phase 1.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [ ] **Phase 1: Data Foundation & Leakage-Safe Feature Engineering** - Build a clean, leakage-free, time-aware dataset and documented feature allowlist
- [ ] **Phase 2: Model Training & Calibration** - Train and calibrate a single-artifact XGBoost PD pipeline
- [ ] **Phase 3: Evaluation & Fair-Lending Documentation** - Measure model quality and document ECOA/fair-lending posture
- [ ] **Phase 4: Explainability Layer** - Turn the trained booster into plain-language, per-decision reason codes
- [ ] **Phase 5: Gradio Demo & HuggingFace Deployment** - Ship a live, interactive explainable-decision demo
- [ ] **Phase 6: Repo Polish, Tests, CI & Documentation** - Consolidate into a clean, tested, reproducible, documented repo

## Phase Details

### Phase 1: Data Foundation & Leakage-Safe Feature Engineering
**Goal**: A clean, leakage-free, time-aware dataset and feature set exists that every downstream phase can trust.
**Depends on**: Nothing (first phase)
**Requirements**: DATA-01, DATA-02, DATA-03, DATA-04, DATA-05, DATA-06
**Success Criteria** (what must be TRUE):
  1. The raw Lending Club CSV loads from a local file and is never tracked by git
  2. The `bad` target is derived as `Charged Off | Default`, excludes right-censored statuses (Current, Issued, In Grace Period), and is restricted to a seasoned loan cohort
  3. The feature set is built from a documented allowlist file containing only application-time-only fields (no post-origination or LC-decision fields like grade/int_rate/payment history)
  4. An automated leakage test fails the build if a disallowed feature is present or any single feature shows a suspiciously high standalone AUC
  5. Train/calibration/validation/test slices are produced by a time-aware split on `issue_d`, never a random shuffle
**Plans**: 3 plans

Plans:
- [x] 01-01-PLAN.md — Repo scaffolding, config allowlist manifest & synthetic LC fixture (DATA-04)
- [x] 01-02-PLAN.md — Raw loader with file-missing guard, target definition & matured-cohort filter (DATA-01/02/03)
- [x] 01-03-PLAN.md — Allowlist feature selection, time-aware issue_d split & leakage test (DATA-04/05/06)

### Phase 2: Model Training & Calibration
**Goal**: A single trained, calibrated probability-of-default model artifact exists as the sole train→serve contract.
**Depends on**: Phase 1
**Requirements**: MODL-01, MODL-02, MODL-03, MODL-04, MODL-05
**Success Criteria** (what must be TRUE):
  1. An XGBoost classifier trains reproducibly inside a single scikit-learn Pipeline (ColumnTransformer + classifier) on the Phase 1 dataset
  2. Predicted probabilities are calibrated with `CalibratedClassifierCV(cv="prefit")` on the held-out calibration slice
  3. Monotonic constraints are applied where domain logic requires (e.g., higher DTI never lowers risk) and are verifiable on the trained model
  4. A tunable, documented threshold converts the calibrated risk score into an approve/decline decision
  5. One serialized artifact bundle (`pipeline + calibrator + metadata`) is produced and loadable standalone for serving
**Plans**: 4 plans

Plans:
- [x] 02-01-PLAN.md — Config modeling constants + ColumnTransformer preprocessor (numeric impute, credit-age, one-hot; named output) (MODL-01/03)
- [x] 02-02-PLAN.md — XGBoost training: monotone constraints + scale_pos_weight + validation-slice hyperparameter search (MODL-01/03)
- [x] 02-03-PLAN.md — CalibratedClassifierCV(cv="prefit") calibration + cost-based expected-loss threshold (MODL-02/04)
- [x] 02-04-PLAN.md — Single {pipeline, calibrator, metadata} artifact bundle + end-to-end orchestrator (MODL-05)

### Phase 3: Evaluation & Fair-Lending Documentation
**Goal**: Model quality and fair-lending posture are measured, documented, and machine-readable.
**Depends on**: Phase 2
**Requirements**: EVAL-01, EVAL-02, EVAL-03, EVAL-04, FAIR-01, FAIR-02, FAIR-03
**Success Criteria** (what must be TRUE):
  1. A machine-readable `metrics.json` contains AUC, KS statistic, precision/recall at the chosen threshold, confusion matrix, calibration curve, and Brier score
  2. Results are framed in business terms — expected loss / cost of false approve vs. false decline
  3. A documented ECOA/Reg B posture explicitly discloses that the Lending Club dataset has no protected-class fields
  4. A proxy/segment (state/region) approval-rate parity check is published, clearly caveated as illustrative — not a true protected-class audit
  5. Redlining-adjacent fields (zip, state, employer title) are verified absent from model inputs; fairness measurement is output-side only, never a model input
**Plans**: 3 plans

Plans:
- [x] 03-01-PLAN.md — Evaluation metric core (AUC/KS/precision-recall/confusion/calibration/Brier) + business expected-loss framing (EVAL-01/02/03)
- [x] 03-02-PLAN.md — Fair-lending core: geographic four-fifths approval-rate parity + proxy-exclusion verification + ECOA/Reg B posture disclosure (FAIR-01/02/03)
- [x] 03-03-PLAN.md — Reporting orchestrator: metrics.json + EVALUATION.md + calibration/confusion/ROC-KS plots on the test slice (EVAL-04)

### Phase 4: Explainability Layer
**Goal**: Every model decision exposes its drivers in plain, ECOA-aligned language.
**Depends on**: Phase 2
**Requirements**: EXPL-01, EXPL-02, EXPL-03, EXPL-04
**Success Criteria** (what must be TRUE):
  1. A global feature-importance summary is generated via `shap.TreeExplainer` on the raw booster (never the calibrated wrapper)
  2. Any individual applicant's prediction has a per-decision SHAP explanation showing the top drivers
  3. A reason-code dictionary maps raw features to plain-language ECOA-style adverse-action categories
  4. A declined applicant produces an adverse-action-notice preview listing the top reasons in that plain language
**Plans**: 2 plans

Plans:
- [x] 04-01-PLAN.md — Reason-code dictionary (all 18 features) + SHAP TreeExplainer engine on the raw booster with one-hot-to-parent aggregation and global importance (EXPL-01/03)
- [x] 04-02-PLAN.md — Per-decision explain_decision() contract + adverse-action-notice preview with up-to-4 deduped plain-language reasons (EXPL-02/04)

### Phase 5: Gradio Demo & HuggingFace Deployment
**Goal**: A live, interactive demo lets anyone enter deal parameters and see an explainable, defensible decision, built locally and ready to push to HuggingFace.
**Depends on**: Phase 2, Phase 4
**Requirements**: DEMO-01, DEMO-02, DEMO-03, DEMO-04, DEMO-05, DEMO-06
**Success Criteria** (what must be TRUE):
  1. A Gradio app presents an applicant-input form using plain-language field labels
  2. Submitting the form returns a live risk score and approve/decline verdict
  3. The result view includes a per-decision SHAP visual (waterfall/force) plus plain-language top reasons
  4. Three pre-loaded example applicants (clear approve, clear decline, borderline) load with one click to de-risk the live demo
  5. The app and the test suite call one shared serving function (`inference.score()`) with no reimplemented preprocessing, and the HF Space config (README YAML pinning python_version/sdk_version, split runtime vs. dev requirements) is complete and ready to push
**Plans**: 3 plans

Plans:
- [x] 05-01-PLAN.md — Serve-time credit-history anchor, provenance metadata & committed placeholder artifact (DEMO-05)
- [x] 05-02-PLAN.md — inference.score() serving choke-point, SHAP waterfall PNG renderer & three verified example applicants (DEMO-03/04/05)
- [x] 05-03-PLAN.md — Gradio Blocks app with plain-language form + HF Space config with split requirements (DEMO-01/02/06)

### Phase 6: Repo Polish, Tests, CI & Documentation
**Goal**: The repository reads as professionally engineered, reproducible, and honest about its scope and limits.
**Depends on**: Phases 1-5
**Requirements**: REPO-01, REPO-02, REPO-03, REPO-04, REPO-05, REPO-06
**Success Criteria** (what must be TRUE):
  1. The repo follows a clean structure: `src/` organized by pipeline stage, `notebooks/` exploratory only, tiered gitignored `data/`
  2. The README documents a metrics table, architecture summary, data provenance, and reproduction steps
  3. `MODEL_CARD.md` documents intended use, limitations, and honest AUC/fair-lending caveats
  4. A pytest suite (leakage test, pipeline round-trip, serving regression, SHAP sanity bounds) exists and passes
  5. GitHub Actions CI runs lint + tests + a smoke training run on push, and a LICENSE plus explicit "demonstration only, not a production lending system" disclaimer are present
**Plans**: 2 plans

Plans:
- [ ] 06-01-PLAN.md — README body + metrics table, MODEL_CARD.md, MIT LICENSE, Python 3.11 pin reconciliation (REPO-02/03/06)
- [ ] 06-02-PLAN.md — REPO-04 test-type mapping + tests/README.md, GitHub Actions CI (lint/tests/smoke-train), final repo-structure & honesty audit (REPO-01/04/05)

## Progress

**Execution Order:**
Phases execute in numeric order: 1 → 2 → 3 → 4 → 5 → 6

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Data Foundation & Leakage-Safe Feature Engineering | 0/3 | Not started | - |
| 2. Model Training & Calibration | 0/4 | Not started | - |
| 3. Evaluation & Fair-Lending Documentation | 0/TBD | Not started | - |
| 4. Explainability Layer | 0/TBD | Not started | - |
| 5. Gradio Demo & HuggingFace Deployment | 0/TBD | Not started | - |
| 6. Repo Polish, Tests, CI & Documentation | 0/TBD | Not started | - |
