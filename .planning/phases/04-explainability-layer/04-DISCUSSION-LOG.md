# Phase 4: Explainability Layer - Discussion Log

> **Audit trail only.** Decisions captured in CONTEXT.md.

**Date:** 2026-07-09
**Phase:** 4-explainability-layer
**Areas discussed:** Adverse-action reason count, Reason-code dictionary coverage

---

## Adverse-action notice reason count (EXPL-04)
- Up to 4 (FCRA convention) ✓ (selected)
- Top 3
- All contributing reasons

**Choice:** Up to 4 principal reasons, selected by most-negative SHAP contribution.

## Reason-code dictionary coverage (EXPL-03)
- Every model feature mapped ✓ (selected)
- Only the common drivers

**Choice:** Map all ~18 allowlist features to plain-language ECOA-style reason categories.

## Deferred Ideas
- Counterfactual what-if slider → v2 (V2-06)
- Interactive SHAP force/waterfall rendering → Phase 5 (demo UI)
