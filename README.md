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

## What Is DealScope?

DealScope is an explainable credit-underwriting engine. It ingests a loan
application's parameters and returns a calibrated probability of default,
an approve/decline decision at a documented cost-based threshold, and
plain-language, ECOA-style reasons for that decision — including an
adverse-action-notice preview for declines. It is a portfolio
demonstration of leakage-safe credit modeling, calibration, explainability,
and fair-lending awareness — **not a production lending system**.

## Results

> **Provenance — read this first.** The table below was computed by the real
> evaluation pipeline, but from the committed **placeholder model** trained on
> a tiny synthetic fixture (so the demo and CI run without the 1.6 GB
> dataset). These numbers demonstrate the reporting machinery, not real
> credit-risk performance. After retraining on the actual Lending Club CSV
> (see Reproduction below), regenerate this table with
> `python -m src.evaluation.report`. A leakage-free PD model on this data
> realistically lands around **AUC ~ 0.68-0.75** — if you see much higher,
> audit for leakage before believing it.

| Metric | Value (placeholder model, synthetic fixture) |
|---|---|
| AUC | N/A (degenerate fixture test slice) |
| KS statistic | N/A (degenerate fixture test slice) |
| Brier score | 0.160 |
| Decision threshold (cost-based) | 0.71 |
| Precision at threshold | 1.000 |
| Recall at threshold | 0.400 |
| Confusion matrix (TN/FP/FN/TP) | 0 / 0 / 3 / 2 |
| Expected-loss reduction vs approve-all | 40.0% |

## Architecture

Application row -> allowlist feature selection -> sklearn Pipeline
(impute + credit-age + one-hot -> monotonically-constrained XGBoost) ->
prefit-calibrated probability -> cost-based threshold -> decision ->
TreeExplainer reason codes -> adverse-action preview.

Key design decisions:
- **Leakage-safe allowlist** (`docs/FEATURE_MANIFEST.md`): only
  application-time fields; LC-decision fields (grade, int_rate), post-origination
  fields (payment history), and redlining-adjacent proxies (zip, state,
  employer title) are structurally excluded, with a CI-breaking leakage test.
- **Time-aware split** on `issue_d` (train/calibration/validation/test) —
  never a random shuffle, so headline metrics are out-of-time honest.
- **Calibration**: `CalibratedClassifierCV(cv="prefit")` on a held-out slice;
  an inverted calibration map is rejected at artifact-save time.
- **Monotone constraints**: e.g. higher DTI can never lower risk.
- **One artifact**: `{pipeline, calibrator, metadata}` in a single joblib
  bundle is the sole train->serve contract.
- **One serving choke-point**: the app and the tests both call
  `src.serving.inference.score()` — no reimplemented preprocessing.
- **Explainability on the decision model**: SHAP TreeExplainer runs on the
  raw booster (never a surrogate), aggregated to parent features, mapped to
  ECOA-style reason codes.

Repository layout:

```
src/
  config.py        # allowlist, split fractions, thresholds — single source of truth
  data/            # raw CSV loader, target definition, matured-cohort filter
  features/        # allowlist selection + proxy carve-out
  training/        # preprocessor, XGBoost training, calibration, artifact, orchestrator
  evaluation/      # metrics, business framing, fairness, report writer
  explainability/  # TreeExplainer engine, reason codes, adverse-action notice
  serving/         # inference.score(), waterfall renderer, examples, gradio-free UI layer
app.py             # thin Gradio Blocks wiring (HF Space entry point)
tests/             # 162+ tests, fixture-only (no dataset needed); README.md maps the named test types
docs/              # FEATURE_MANIFEST.md — the leakage-safe allowlist rationale
models/            # gitignored build output; placeholder.joblib is the one committed model
data/, reports/    # gitignored (raw data is never committed; reports are regenerable)
.github/workflows/ # CI: ruff lint + full test suite + placeholder smoke-train
LICENSE            # MIT
MODEL_CARD.md      # intended use, fair-lending posture, limitations
```

All logic lives in tested `src/` modules — there are no exploratory notebooks;
the synthetic fixture plus the test suite is the exploration record.

## Data Provenance

- **Source:** Lending Club accepted-loans data, `accepted_2007_to_2018Q4.csv`,
  from the Kaggle "Lending Club" dataset (public). Download it manually and
  place it at `data/raw/accepted_2007_to_2018Q4.csv` — `data/raw/` is
  gitignored and the file is never committed.
- **Target:** `bad = Charged Off | Default`. Right-censored statuses
  (Current, Issued, In Grace Period) are excluded, and the cohort is
  restricted to loans old enough for outcomes to have resolved.
- **Known limitation:** the dataset contains **no protected-class fields**
  (race, sex, age). The fair-lending analysis is therefore an output-side,
  geography-proxy illustration — see `MODEL_CARD.md`.

## Reproduction

1. **Environment** (Python 3.11):
   `pip install -r requirements-dev.txt`
2. **Run the test suite** (fixture-only, no dataset needed):
   `python -m pytest`
3. **Run the demo immediately** (uses the committed placeholder model):
   `python app.py`
4. **Optional — retrain on real data:** place the Kaggle CSV at
   `data/raw/accepted_2007_to_2018Q4.csv`, then:
   `python -m src.training.run` (writes `models/pipeline.joblib`; the app
   automatically prefers it over the placeholder) and
   `python -m src.evaluation.report` (regenerates `reports/metrics.json`,
   `reports/EVALUATION.md`, and the figures — then update the Results table
   above with the real numbers).

## Testing

`python -m pytest` runs the full fixture-only suite (162+ tests).
See `tests/README.md` for the map of named test types (leakage, pipeline
round-trip, serving regression, SHAP sanity bounds) to concrete tests.

## Fair Lending & Model Card

See `MODEL_CARD.md` for intended use, the ECOA/Reg B posture, the
four-fifths geographic parity method and its proxy caveat, the
explainability method, and limitations. The generated
`reports/EVALUATION.md` carries the full disclosure text.

## License & Disclaimer

MIT — see `LICENSE`.

**Demonstration only — not a production lending system.** This project is a
portfolio artifact. It must not be used to make, support, or justify real
credit decisions.
