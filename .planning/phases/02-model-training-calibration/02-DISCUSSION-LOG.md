# Phase 2: Model Training & Calibration - Discussion Log

> **Audit trail only.** Decisions are captured in CONTEXT.md.

**Date:** 2026-07-08
**Phase:** 2-model-training-calibration
**Areas discussed:** Threshold policy, Monotonic constraints, Hyperparameter tuning, Class imbalance

---

## Threshold policy (MODL-04)
- Cost-based / expected-loss optimal ✓ (selected)
- Target approval rate
- Fixed PD threshold

**Choice:** Cost-based / expected-loss optimal. Ties to CREDD IRR/fund framing.

## Monotonic constraints (MODL-03)
- Constrain a few clear-signal features ✓ (selected)
- Constrain all reasonable features
- Minimal — just demonstrate one

**Choice:** Constrain DTI↑→risk↑, FICO↑→risk↓, delinquencies↑→risk↑; rest unconstrained.

## Hyperparameter tuning
- Small, documented search ✓ (selected)
- Sensible fixed defaults
- Thorough Optuna study

**Choice:** Small documented search on validation slice.

## Class imbalance
- Class weighting + threshold tuning ✓ (selected)
- No weighting, threshold only
- SMOTE resampling

**Choice:** scale_pos_weight + threshold tuning, no resampling (protects calibration).

## Deferred Ideas
- WOE/optbinning scorecard baseline → v2 (V2-01)
- Thorough Optuna study → avoided (over-engineering)
