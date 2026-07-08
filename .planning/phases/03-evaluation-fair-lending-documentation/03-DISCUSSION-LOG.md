# Phase 3: Evaluation & Fair-Lending Documentation - Discussion Log

> **Audit trail only.** Decisions captured in CONTEXT.md.

**Date:** 2026-07-08
**Phase:** 3-evaluation-fair-lending-documentation
**Areas discussed:** Fairness analysis approach, Metrics output form, Business framing

---

## Fairness / disparate-impact approach (FAIR-02)
- Geographic segment parity + four-fifths rule ✓ (selected)
- BISG-style proxy
- Approval-rate parity only, no rule

**Choice:** Geographic segment approval-rate parity with the four-fifths (80%) rule, caveated as a geography proxy, not a protected-class audit. LC data has no race/sex fields — disclose openly.

## Metrics output form (EVAL-01..04)
- metrics.json + human report + plots ✓ (selected)
- metrics.json + human report
- metrics.json only

**Choice:** metrics.json + EVALUATION.md + saved plots (calibration curve, confusion matrix, ROC/KS).

## Business / expected-loss framing (EVAL-03)
- Scenario table + one headline number ✓ (selected)
- Single expected-loss figure
- Full profit-curve analysis

**Choice:** Scenario table (threshold/approval-rate/bad-rate/expected-loss rows) + headline "expected loss reduced vs. approve-all".

## Deferred Ideas
- Score-vs-LC-grade benchmark → optional if it fits, else later
- Full profit-curve analysis → not chosen
- BISG race proxying → deliberately not chosen (overclaim risk)
