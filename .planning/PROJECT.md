# DealScope — Explainable Credit Underwriting Engine

## What This Is

DealScope is an explainable credit-underwriting ("deal optimization") engine that ingests a loan/deal application and returns a **risk score**, an **approve/decline decision**, and a **human-readable explanation of the drivers** behind that decision. It is a portfolio/interview project built to demonstrate deep understanding of private-credit underwriting for a conversation with CREDDnet (a private-credit / lending fintech). It ships as an open-source GitHub repo plus a live HuggingFace Gradio demo.

## Core Value

An underwriter (or interviewer) can enter a deal's parameters and instantly see a defensible, **explainable** approve/decline decision with the top reasons — proving the model reduces default risk *and* survives a fair-lending audit. If everything else fails, the explainability + fair-lending story must land.

## Requirements

### Validated

- ✓ Leakage-free, time-aware Lending Club data foundation + documented feature allowlist — Phase 1 (DATA-01…06; 32 tests green, CI-breaking leakage guard, grade/int_rate excluded, chronological split)
- ✓ Single trained, calibrated XGBoost PD model artifact (the train→serve contract) — Phase 2 (MODL-01…05; 60 tests green, cv="prefit" calibration, monotone constraints on DTI/FICO/delinquencies, cost-based expected-loss threshold, one joblib bundle)
- ✓ Evaluation metrics + honest fair-lending documentation — Phase 3 (EVAL-01…04, FAIR-01…03; 103 tests green, metrics.json + EVALUATION.md + plots, expected-loss business framing, four-fifths geographic parity check, ECOA posture disclosing no protected-class fields)
- ✓ Plain-language explainability engine — Phase 4 (EXPL-01…04; 122 tests green, TreeExplainer on raw booster only, 18-feature ECOA reason-code dictionary with coverage test, explain_decision structured contract, FCRA up-to-4-reason adverse-action preview)
- ✓ Live Gradio demo + push-ready HF Space config — Phase 5 (DEMO-01…06; 162 tests green, 18-field plain-language form, SHAP waterfall PNG, three verified example applicants, single inference.score() choke-point, committed 32KB placeholder artifact with retrain-swap command, README YAML + split requirements)
- ✓ Professional, honest, push-ready repository — Phase 6 (REPO-01…06; MIT license, honest placeholder-provenance README + MODEL_CARD, tests/README type mapping, GitHub Actions CI (ruff + 162 tests + smoke-train), zero AI references on publishable surfaces, pyproject aligned to py3.11)

**v1 COMPLETE — all 34 requirements shipped and verified (2026-07-10).**

### Active

- [ ] Train a probability-of-default model on the Lending Club public dataset (XGBoost/scikit-learn)
- [ ] Produce a risk score + approve/decline decision at a tunable threshold
- [ ] Generate per-decision SHAP explanations ("top drivers") in plain language
- [ ] Report model quality: AUC, KS statistic, precision/recall, calibration
- [ ] Document fair-lending / ECOA posture: adverse-action reason codes, disparate-impact awareness
- [ ] Clean, reproducible GitHub repo: training code, tests, README with metrics table
- [ ] Live HuggingFace Gradio Space: user enters deal params → sees score + explanation
- [ ] Everything built locally and ready-to-push (user pushes to their own accounts)

### Out of Scope

- Real production lending decisions — this is a demonstration/portfolio project, not a deployed underwriting system
- CREDD's proprietary data or branding as the project name — domain-accurate but neutrally named to avoid impersonation
- Live push to GitHub/HuggingFace by the assistant — user retains control of credentials and does the final push
- Deep-learning / LLM underwriting models — gradient-boosted trees chosen for speed, tabular fit, and native explainability

## Context

- **Purpose:** Interview differentiation for CREDDnet. Founder Michael Padova (ex-Wall Street; risk mitigation, cash-flow analysis, credit/debt management; Series 7/63/62) values *truth, fairness, and empowering underserved small-business borrowers*. The project deliberately mirrors that: reduce defaults **and** keep decisions fair/explainable.
- **CREDD products the project echoes:** AI-driven underwriting (core of the platform), risk scoring tied to fund performance (iCred Capital, 20–24% IRR target), and a fair/transparent stance toward borrowers.
- **Dataset:** Lending Club consumer-loan data — rich features, clear default labels, closest public analog to deal flow, ideal for SHAP demos.
- **Two-surface deliverable:** GitHub proves engineering maturity (tests, CI-ready, docs, reproducibility); HuggingFace proves ability to ship live models/demos, not just code.

## Constraints

- **Tech stack**: Python + XGBoost/scikit-learn + SHAP + Gradio — chosen for speed, tabular performance, and native explainability (a black box is useless to an underwriter)
- **Explainability**: Every decision must expose its drivers (SHAP) — non-negotiable, it is the core value
- **Regulatory awareness**: Must address ECOA / adverse-action and fair-lending concerns explicitly in docs
- **Deployment**: Assistant builds locally; user holds credentials and performs the final `git push` / HF upload
- **Timeline**: Optimized for interview readiness — a working, clickable, defensible artifact over exhaustive scope

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Lending Club dataset | Rich features, clear default labels, best SHAP demo, closest analog to CREDD deal flow | — Pending |
| Full-stack v1 (model + repo + Gradio demo) | The complete standout package; a clickable demo beats a README | — Pending |
| Build local, user pushes | User keeps control of GitHub/HF credentials | — Pending |
| Domain-accurate but neutral name ("DealScope") | Shows insight without impersonating CREDD | — Pending |
| XGBoost + SHAP over deep learning | Tabular fit, speed, native explainability for fair-lending story | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd:transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd:complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-07-10 after Phase 6 — v1 milestone complete*
