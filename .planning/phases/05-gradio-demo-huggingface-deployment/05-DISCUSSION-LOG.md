# Phase 5: Gradio Demo & HuggingFace Deployment - Discussion Log

> **Audit trail only.** Decisions captured in CONTEXT.md.

**Date:** 2026-07-10
**Phase:** 5-gradio-demo-huggingface-deployment
**Areas discussed:** SHAP visual form, Serving-time credit-history anchor, Demo model artifact

---

## SHAP visual (DEMO-03)
- Waterfall PNG ✓ (selected)
- Interactive HTML force plot

**Choice:** Matplotlib waterfall PNG (Agg) — robust in HF Spaces.

## Serving-time credit-history anchor
- Anchor on application date ✓ (selected)
- Keep frozen snapshot + clamp

**Choice:** Serve-time credit history computed relative to application date; training keeps the snapshot anchor; clamp negatives to 0 with warning.

## Demo model artifact
- Placeholder now, easy swap ✓ (selected)
- Wait for real data

**Choice:** Fixture-trained placeholder ships with the demo; one documented command retrains on the real CSV and swaps; UI labels model provenance.

## Deferred Ideas
- Counterfactual slider → v2 (V2-06)
- Batch scoring UI → v2 (V2-03)
- HF push → user action (credentials)
