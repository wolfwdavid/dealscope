# Requirements: DealScope — Explainable Credit Underwriting Engine

**Defined:** 2026-07-08
**Core Value:** An underwriter/interviewer can enter a deal's parameters and instantly see a defensible, explainable approve/decline decision with the top reasons — proving the model reduces default risk *and* survives a fair-lending audit.

## v1 Requirements

Requirements for initial release (34 total). Each maps to roadmap phases.

### Data & Features

- [x] **DATA-01**: Load the Lending Club public dataset from a local raw file (never committed to git)
- [x] **DATA-02**: Define the default target as `bad = Charged Off | Default`, excluding right-censored statuses (Current, Issued, In Grace Period)
- [x] **DATA-03**: Restrict to a seasoned loan cohort so outcomes are actually resolved (avoid survivorship bias)
- [x] **DATA-04**: Build features from a documented **allowlist** of application-time-only fields (no post-origination or LC-decision fields like grade/int_rate/payment history)
- [x] **DATA-05**: Automated leakage test enforces the allowlist and flags any single feature with suspiciously high standalone AUC
- [x] **DATA-06**: Time-aware split by `issue_d` into train / calibration / validation / test slices (no random shuffle)

### Modeling

- [x] **MODL-01**: Train an XGBoost probability-of-default model inside a single scikit-learn Pipeline (ColumnTransformer + classifier)
- [x] **MODL-02**: Calibrate probabilities with `CalibratedClassifierCV(cv="prefit")` on a held-out calibration slice
- [x] **MODL-03**: Apply monotonic constraints where domain logic requires (e.g., higher DTI never lowers risk)
- [x] **MODL-04**: Produce a risk score + approve/decline decision at a tunable, documented threshold
- [x] **MODL-05**: Serialize one artifact bundle (`pipeline + calibrator + metadata`) as the sole train→serve contract

### Evaluation

- [x] **EVAL-01**: Report AUC, KS statistic, precision/recall at the chosen threshold, and a confusion matrix
- [x] **EVAL-02**: Report probability calibration (calibration curve + Brier score)
- [x] **EVAL-03**: Frame results in business terms (expected loss / cost of false approve vs. false decline)
- [x] **EVAL-04**: Write all metrics to a machine-readable `metrics.json` consumed by the README and demo

### Fair Lending

- [x] **FAIR-01**: Document ECOA / Reg B posture and explicitly disclose that Lending Club data has no protected-class fields
- [x] **FAIR-02**: Run a proxy/segment (state/region) approval-rate parity check, clearly caveated as illustrative — not a true protected-class audit
- [x] **FAIR-03**: Exclude redlining-adjacent proxies (zip, state, employer title) from model inputs; fairness analysis is output-side only

### Explainability

- [x] **EXPL-01**: Global feature-importance summary via SHAP TreeExplainer on the raw booster
- [x] **EXPL-02**: Per-decision SHAP explanation showing the top drivers for an individual applicant
- [x] **EXPL-03**: Reason-code dictionary mapping features → ECOA-style adverse-action categories in plain language
- [x] **EXPL-04**: Generate an adverse-action-notice preview (top reasons) for a declined applicant

### Demo (HuggingFace Gradio)

- [x] **DEMO-01**: Gradio app with an applicant-input form using plain-language labels
- [x] **DEMO-02**: Live output: risk score + approve/decline verdict on submit
- [x] **DEMO-03**: Per-decision SHAP visual (waterfall/force) plus plain-language top reasons in the UI
- [x] **DEMO-04**: Pre-loaded example applicants (clear approve, clear decline, borderline) to de-risk the live demo
- [x] **DEMO-05**: Single serving choke-point (`inference.score()`) shared by the app and tests — no reimplemented preprocessing
- [x] **DEMO-06**: HF Space config (README YAML pinning python_version/sdk_version; split runtime vs. dev requirements) — built locally, ready to push

### Repository & Rigor

- [x] **REPO-01**: Clean, reproducible repo structure (src/ by pipeline stage, notebooks/ exploratory only, tiered gitignored data/)
- [x] **REPO-02**: README with metrics table, architecture summary, data provenance, and reproduction steps
- [x] **REPO-03**: MODEL_CARD.md documenting intended use, limitations, and the honest AUC/fair-lending caveats
- [x] **REPO-04**: pytest suite (leakage test, pipeline round-trip, serving regression, SHAP sanity bounds)
- [x] **REPO-05**: GitHub Actions CI (lint + tests + smoke training run)
- [x] **REPO-06**: LICENSE + explicit "demonstration only, not a production lending system" disclaimer

## v2 Requirements

Deferred to future release. Tracked but not in current roadmap.

### Advanced Modeling & Ops

- **V2-01**: WOE/optbinning logistic-regression scorecard baseline alongside XGBoost
- **V2-02**: Full Fairlearn bias-mitigation pipeline (blocked — LC data lacks protected-class labels)
- **V2-03**: Batch CSV portfolio-scoring UI
- **V2-04**: PSI / drift-monitoring dashboard
- **V2-05**: Docker containerization
- **V2-06**: Counterfactual "what-would-change-the-decision" interactive slider (strong showpiece; deferred to keep v1 focused)

## Out of Scope

Explicitly excluded. Documented to prevent scope creep.

| Feature | Reason |
|---------|--------|
| Using race/sex or fabricated protected-class labels as model inputs | Illegal/dishonest; LC data lacks these — disclose, don't fabricate |
| Grade / sub_grade / int_rate / payment-history features | Leak the target (LC's own decision + post-origination) — destroys credibility |
| Random train/test split | Leaks macro/policy-era signal; time-aware split is mandatory |
| Claiming production/regulatory readiness | This is a portfolio demonstration; overclaiming reads as naive to a risk-literate founder |
| Assistant pushing to GitHub/HuggingFace | User retains credentials and does the final push |
| Deep-learning / LLM underwriting model | Tabular data favors GBMs; DL sacrifices explainability, the core value |

## Traceability

Which phases cover which requirements. Populated during roadmap creation.

| Requirement | Phase | Status |
|-------------|-------|--------|
| DATA-01 | Phase 1 | Complete |
| DATA-02 | Phase 1 | Complete |
| DATA-03 | Phase 1 | Complete |
| DATA-04 | Phase 1 | Complete |
| DATA-05 | Phase 1 | Complete |
| DATA-06 | Phase 1 | Complete |
| MODL-01 | Phase 2 | Complete |
| MODL-02 | Phase 2 | Complete |
| MODL-03 | Phase 2 | Complete |
| MODL-04 | Phase 2 | Complete |
| MODL-05 | Phase 2 | Complete |
| EVAL-01 | Phase 3 | Complete |
| EVAL-02 | Phase 3 | Complete |
| EVAL-03 | Phase 3 | Complete |
| EVAL-04 | Phase 3 | Complete |
| FAIR-01 | Phase 3 | Complete |
| FAIR-02 | Phase 3 | Complete |
| FAIR-03 | Phase 3 | Complete |
| EXPL-01 | Phase 4 | Complete |
| EXPL-02 | Phase 4 | Complete |
| EXPL-03 | Phase 4 | Complete |
| EXPL-04 | Phase 4 | Complete |
| DEMO-01 | Phase 5 | Complete |
| DEMO-02 | Phase 5 | Complete |
| DEMO-03 | Phase 5 | Complete |
| DEMO-04 | Phase 5 | Complete |
| DEMO-05 | Phase 5 | Complete |
| DEMO-06 | Phase 5 | Complete |
| REPO-01 | Phase 6 | Complete |
| REPO-02 | Phase 6 | Complete |
| REPO-03 | Phase 6 | Complete |
| REPO-04 | Phase 6 | Complete |
| REPO-05 | Phase 6 | Complete |
| REPO-06 | Phase 6 | Complete |

**Coverage:**
- v1 requirements: 34 total (corrected from initial count of 33 — verified by direct enumeration of all requirement IDs)
- Mapped to phases: 34/34
- Unmapped: 0

---
*Requirements defined: 2026-07-08*
*Last updated: 2026-07-08 after roadmap creation (6 phases, full coverage)*
