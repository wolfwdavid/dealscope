---
title: DealScope
sdk: gradio
sdk_version: 6.9.0
python_version: "3.11"
app_file: app.py
pinned: false
---

# DealScope — Explainable Credit Underwriting Demo

Enter a loan application and get a calibrated probability of default, an
approve/decline verdict at a documented cost-based threshold, a per-decision
SHAP waterfall, and plain-language ECOA-style reasons for the decision.

**Model provenance:** ships with a tiny placeholder model trained on a
synthetic fixture so the demo runs immediately. To serve the real-data
model: place the Lending Club CSV at `data/raw/accepted_2007_to_2018Q4.csv`
and run `python -m src.training.run` — the app automatically prefers
`models/pipeline.joblib` when present. The UI banner always states which
model is loaded.

Run locally: `pip install -r requirements.txt` then `python app.py`.
Dev/test: `pip install -r requirements-dev.txt` then `python -m pytest`.

*Demonstration only — not a production lending system.*

<!-- PHASE6-BODY: Phase 6 appends the full project README (metrics table, architecture, provenance, reproduction) BELOW this marker. The YAML front matter above is the HF Space config — never edit or move it. -->
