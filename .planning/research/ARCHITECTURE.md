# Architecture Research

**Domain:** Explainable tabular ML (credit-risk PD model) — training pipeline + GitHub repo + HuggingFace Gradio inference demo
**Researched:** 2026-07-08
**Confidence:** HIGH (repo layout, sklearn/XGBoost pipeline patterns, HF Space deployment mechanics, Lending Club leakage fields — all corroborated by multiple independent sources); MEDIUM (exact SHAP+calibration interaction — verified against a known SHAP GitHub issue but implementation details are project-specific)

## Standard Architecture

### System Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                         OFFLINE / TRAINING (repo)                     │
├──────────────────────────────────────────────────────────────────────┤
│  ┌───────────┐  ┌────────────┐  ┌───────────────┐  ┌──────────────┐  │
│  │  data/    │  │ src/data   │  │ src/features   │  │ src/training │  │
│  │  raw CSV  │→ │ loading +  │→ │ ColumnTransf.  │→ │ XGBoost fit  │  │
│  │  (LC)     │  │ leakage    │  │ (impute/scale/ │  │ + calibration│  │
│  │           │  │ removal    │  │ encode)        │  │ + time split │  │
│  └───────────┘  └────────────┘  └───────────────┘  └──────┬───────┘  │
│                                                             │          │
│                        ┌────────────────────────────────────┘         │
│                        ▼                                              │
│  ┌───────────────┐  ┌─────────────────┐  ┌──────────────────────┐    │
│  │ src/evaluation│  │ src/explainability│ │ models/ (artifact)   │    │
│  │ AUC/KS/precis.│  │ SHAP global +     │→│ pipeline.joblib      │    │
│  │ calibration   │  │ local (waterfall) │ │ metadata.json        │    │
│  └───────────────┘  └───────────────────┘  └──────────┬───────────┘   │
└─────────────────────────────────────────────────────────┼─────────────┘
                                                            │  (single artifact,
                                                            │   committed to repo)
┌───────────────────────────────────────────────────────────┼─────────┐
│                    ONLINE / SERVING (HF Space)              ▼        │
├───────────────────────────────────────────────────────────────────┤
│  ┌────────────┐   ┌──────────────────┐   ┌───────────────────┐    │
│  │  app.py     │→  │ src/serving      │→  │ Gradio Blocks UI   │    │
│  │  (entry)    │   │ load artifact,   │   │ score + reason     │    │
│  │             │   │ pipeline.predict │   │ codes + SHAP plot  │    │
│  └────────────┘   └──────────────────┘   └───────────────────┘    │
└───────────────────────────────────────────────────────────────────┘
```

The critical structural feature: there is exactly **one crossing point** between the offline and online worlds — the serialized artifact in `models/`. Nothing about preprocessing logic is reimplemented on the serving side; `app.py` only *loads and calls* what training produced.

### Component Responsibilities

| Component | Responsibility | Typical Implementation |
|-----------|----------------|------------------------|
| `src/data` | Load raw CSV, enforce dtypes, drop structurally-leaky columns, produce a clean intermediate dataframe | pandas, a documented leakage-column denylist, schema validation (pandera or manual assertions) |
| `src/features` | Define the feature contract: which raw columns become which model inputs, and how (impute, scale, encode) | `sklearn.compose.ColumnTransformer` + `Pipeline`, fit only on train fold |
| `src/training` | Time-aware split, fit XGBoost inside the pipeline, fit calibration on a held-out calibration slice | `xgboost.XGBClassifier` (sklearn API), `sklearn.model_selection` with a manual time-based splitter (not `train_test_split`'s random shuffle) |
| `src/evaluation` | Compute AUC, KS statistic, precision/recall at threshold, calibration curve/Brier score; write metrics to a report file the README table pulls from | scikit-learn metrics, custom KS function, reliability diagrams |
| `src/explainability` | Compute global SHAP importances (for docs/model card) and per-instance SHAP values (for the demo); render plain-language "top driver" strings | `shap.TreeExplainer` on the raw booster (see Anti-Pattern: Calibration Breaks TreeExplainer below) |
| `models/` (artifact store) | Hold the single serialized inference bundle: fitted pipeline + calibrator + metadata (feature list, threshold, training date, metric snapshot) | `joblib.dump()` of one bundled object (or two: pipeline + calibrator wrapper) |
| `src/serving` | Load the artifact once at process start; expose a single `score(payload) -> dict` function shared by the app and by tests | plain Python module imported by `app.py`, no Flask/FastAPI needed — Gradio is the server |
| `app.py` | Gradio Blocks UI: input form → calls `src/serving.score()` → renders score, decision, reason codes, SHAP plot | `gradio.Blocks`/`gradio.Interface`, thin — no business logic here |
| `notebooks/` | EDA, one-off leakage audits, exploratory SHAP checks — never imported by `src/` | Jupyter, numbered per cookiecutter-data-science convention |
| `tests/` | Pin the leakage denylist, verify pipeline reproducibility (same input → same output), verify serving matches training-time evaluation | pytest |

## Recommended Project Structure

```
dealscope/
├── data/
│   ├── raw/                    # immutable original Lending Club CSV(s) — .gitignore'd, not committed
│   ├── interim/                # cleaned/leakage-stripped intermediate parquet — .gitignore'd
│   └── processed/               # small artifacts safe to commit (e.g. a sampled reference set for SHAP background, feature manifest)
├── notebooks/
│   ├── 01-eda.ipynb              # exploratory data analysis, class balance, missingness
│   ├── 02-leakage-audit.ipynb    # documents every excluded column and why
│   └── 03-shap-exploration.ipynb # scratch space for explainability before it's promoted to src/
├── src/
│   ├── __init__.py
│   ├── config.py                 # paths, random seed, threshold, column denylist as a single source of truth
│   ├── data/
│   │   ├── load.py               # read raw CSV, dtype coercion
│   │   └── clean.py               # apply leakage denylist, target construction (loan_status -> binary default)
│   ├── features/
│   │   └── pipeline.py            # build_preprocessor() -> ColumnTransformer, feature manifest
│   ├── training/
│   │   ├── split.py               # time-aware split by issue_d (vintage-based, not random)
│   │   └── train.py                # fits Pipeline(preprocessor, XGBClassifier), fits calibrator, saves artifact
│   ├── evaluation/
│   │   └── metrics.py             # AUC, KS, precision/recall @ threshold, calibration curve, writes metrics.json
│   ├── explainability/
│   │   └── shap_utils.py           # TreeExplainer wrapper, global importance, per-instance waterfall + plain-language reason codes
│   └── serving/
│       └── inference.py            # load_artifact(), score(payload) — imported by both app.py and tests
├── models/
│   ├── pipeline.joblib             # the one deployable artifact (preprocessor + booster + calibrator + metadata)
│   └── metadata.json               # feature list, threshold, metric snapshot, training data date range
├── tests/
│   ├── test_leakage.py             # asserts denylist columns never reach the feature pipeline
│   ├── test_pipeline.py            # fit/transform roundtrip, no NaNs leak through
│   ├── test_serving.py             # score() on a fixed sample matches expected output (regression test)
│   └── test_explainability.py      # SHAP values sum to (logit - expected_value), sanity bounds
├── app.py                          # Gradio entry point — HF Space looks for this file at repo root
├── requirements.txt                 # serving-only deps (gradio, xgboost, scikit-learn, shap, pandas, joblib) — what HF Space installs
├── requirements-dev.txt             # training/dev extras (jupyter, matplotlib, pandera, pytest) — NOT installed by the Space
├── README.md                        # metrics table, architecture summary, how to run
├── MODEL_CARD.md                    # intended use, training data, limitations, fair-lending posture, adverse-action reason codes
└── .gitignore                        # data/raw, data/interim, .ipynb_checkpoints, __pycache__
```

### Structure Rationale

- **`data/` is tiered (raw/interim/processed) and mostly gitignored:** the raw Lending Club CSV is large (hundreds of MB to low GB across years) and must never be committed to either the GitHub repo or, especially, the HuggingFace Space — it would bloat clone size and is irrelevant to serving. Only `processed/` (small, e.g. a few KB reference sample for SHAP background or dropdown defaults) is safe to commit.
- **`src/` is organized by pipeline stage, not by data type**, mirroring the actual data flow (data → features → training → evaluation → explainability → serving). This makes the build order self-evident from the folder tree and lets each stage be tested in isolation.
- **`src/serving/inference.py` is the single choke point** both `app.py` and `tests/test_serving.py` import. This is the mechanism that structurally prevents train/serve skew — there is no second implementation of preprocessing logic anywhere in the serving path.
- **`models/` holds exactly one deployable artifact** (plus its metadata sidecar), not a zoo of experiment checkpoints. Experiment tracking (if any) stays local/notebook-side; only the final chosen artifact is versioned in the repo.
- **Two requirements files** separate the heavy training/dev toolchain from the lean serving footprint, so the HF Space only installs what `app.py` actually needs (see "Packaging for a Lightweight HF Space" below).
- **`notebooks/` is exploratory only** — nothing in `src/` imports from `notebooks/`. Once logic is validated in a notebook it gets promoted into a `src/` module. This is the standard cookiecutter-data-science convention and keeps the "real" pipeline code testable and reviewable ([Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/), [GitHub: drivendataorg/cookiecutter-data-science](https://github.com/drivendataorg/cookiecutter-data-science)).

## Architectural Patterns

### Pattern 1: Single sklearn Pipeline as the Train/Serve Contract

**What:** Wrap the `ColumnTransformer` (imputation, scaling, one-hot/ordinal encoding) and the `XGBClassifier` together in one `sklearn.pipeline.Pipeline`. Fit it once on raw-ish training rows; the same `.predict_proba()` call handles preprocessing and inference identically in training, evaluation, and serving.

**When to use:** Always, for this project. It is the standard mechanism for guaranteeing that whatever transformation logic ran at train time is exactly what runs at inference time — the single most common source of production ML bugs is preprocessing drift between training scripts and serving code.

**Trade-offs:** Slightly harder to introspect intermediate transformed features for debugging (mitigated by calling `pipeline.named_steps['preprocessor'].transform(X)` directly when needed). Also complicates SHAP (see Anti-Pattern below) and complicates calibration wrapping — both addressed by extracting the fitted booster for explainability rather than SHAP-explaining the whole pipeline object.

**Example:**
```python
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, NUMERIC_COLS),
    ("cat", categorical_pipeline, CATEGORICAL_COLS),
])

model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(**xgb_params)),
])

model_pipeline.fit(X_train, y_train)   # single fit call, no separate transform step to forget
joblib.dump(model_pipeline, "models/pipeline.joblib")
```

### Pattern 2: Time-Aware (Vintage) Split, Not Random Shuffle

**What:** Split train/validation/test by loan `issue_d` (origination date) instead of a random `train_test_split`. Train on earlier vintages, validate/test on later ones — mirroring how the model would actually be used (predict on future applicants using a model trained on past outcomes).

**When to use:** Always for credit risk / any temporally-generated tabular dataset. A random split leaks macro-economic and underwriting-policy-era information across the train/test boundary (e.g., 2015 and 2016 loans of the same borrower profile behave differently because underwriting standards and the economy shifted) and produces an optimistic, non-representative performance estimate. This is confirmed as standard PD-modeling practice: "loans funded on earlier dates are used to predict the outcome of loans funded on later dates," and "an out-of-time train-test split is considered the best approach for PD... modeling" ([Lending-Club-Credit-Scoring, allmeidaapedro](https://github.com/allmeidaapedro/Lending-Club-Credit-Scoring)).

**Trade-offs:** Out-of-time performance will typically look worse than an in-sample random split — this is expected and is the honest number to report. `issue_d` itself should be used only to *construct the split*, then dropped as a model input feature (it's not something a real applicant "has" at scoring time, and using it directly as a raw feature risks the model learning macro-era artifacts rather than generalizable risk signal).

**Example:**
```python
df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
cutoff_train = "2016-06-01"
cutoff_val   = "2017-06-01"

train = df[df.issue_d < cutoff_train]
val   = df[(df.issue_d >= cutoff_train) & (df.issue_d < cutoff_val)]
test  = df[df.issue_d >= cutoff_val]
# issue_d is dropped from X before fitting — used only for the split boundary
```

### Pattern 3: Calibrate Without Breaking SHAP TreeExplainer

**What:** XGBoost's raw output is a reasonably good ranking score but not always a well-calibrated probability. The standard fix is `sklearn.calibration.CalibratedClassifierCV`. However, `shap.TreeExplainer` **does not support** `CalibratedClassifierCV`-wrapped models directly — it raises "Model type not yet supported by TreeExplainer" ([shap/shap#899](https://github.com/slundberg/shap/issues/899)). Since this project's core value is per-decision SHAP explanations, the architecture must keep the raw fitted booster addressable for explainability while still serving calibrated probabilities for the score.

**When to use:** Any time calibration and tree-based SHAP explainability are both required from the same model (true for this project — calibration is an active requirement, SHAP is the core value).

**Trade-offs / recommended resolution:** Fit `CalibratedClassifierCV(estimator=fitted_pipeline, cv="prefit", method="isotonic"|"sigmoid")` on a held-out calibration slice (not the training or test set). This keeps one single fitted booster (`fitted_pipeline.named_steps["classifier"]`) reachable and unambiguous — `cv="prefit"` produces one calibrator wrapping one base estimator, unlike `cv=k` which internally cross-validates and produces an ensemble of k calibrated classifiers with no single canonical booster. At serving/explainability time: call the **calibrator** for the score shown to the user, and call `shap.TreeExplainer` on the **underlying booster** (with the already-transformed features from `preprocessor.transform(X)`) for the explanation. Both paths read from the same one artifact bundle, just different sub-objects inside it.

**Example:**
```python
from sklearn.calibration import CalibratedClassifierCV

base_pipeline.fit(X_train, y_train)                       # fit preprocessor + booster
calibrator = CalibratedClassifierCV(base_pipeline, cv="prefit", method="isotonic")
calibrator.fit(X_calib, y_calib)                            # separate held-out calibration slice

# Serving: probability of default
proba = calibrator.predict_proba(X_new)[:, 1]

# Explainability: SHAP on the raw booster, on preprocessed features
booster = base_pipeline.named_steps["classifier"]
explainer = shap.TreeExplainer(booster)
shap_values = explainer(base_pipeline.named_steps["preprocessor"].transform(X_new))
```
Persist `base_pipeline` (for SHAP) and `calibrator` (for scoring) together in the single `models/pipeline.joblib` bundle (e.g., as a dict `{"pipeline": base_pipeline, "calibrator": calibrator, "metadata": {...}}`), so `src/serving/inference.py` loads one file and has both.

## Data Flow

### Training-Time Flow

```
raw Lending Club CSV(s) (data/raw/)
    ↓  src/data/load.py — dtype coercion, concatenate vintages
raw dataframe
    ↓  src/data/clean.py — apply leakage denylist, derive binary target from loan_status
cleaned dataframe (application-time columns + issue_d + target)
    ↓  src/training/split.py — time-aware split on issue_d
train / calibration / validation / test slices  (issue_d dropped as a feature after split)
    ↓  src/features/pipeline.py — ColumnTransformer fit on TRAIN ONLY
    ↓  src/training/train.py — XGBClassifier fit inside Pipeline, early stopping on validation
fitted pipeline (preprocessor + booster)
    ↓  CalibratedClassifierCV(cv="prefit") fit on calibration slice
calibrated pipeline
    ↓  src/evaluation/metrics.py — AUC, KS, precision/recall@threshold, calibration curve on TEST (held out, never touched until here)
    ↓  src/explainability/shap_utils.py — TreeExplainer on booster + transformed features, global importance + reason-code templates
metrics.json + shap summary artifacts
    ↓  joblib.dump({"pipeline":..., "calibrator":..., "explainer_background":..., "metadata":...})
models/pipeline.joblib  (the one artifact that crosses into serving)
```

### Serving-Time Flow (HF Space)

```
user fills Gradio form (loan amount, term, income, DTI, credit history fields, etc.)
    ↓  app.py collects inputs into a single-row dataframe matching the training feature manifest
    ↓  src/serving/inference.py: load_artifact() (once, at process start, not per-request)
    ↓  calibrator.predict_proba(row) → probability of default
    ↓  threshold from metadata.json → approve/decline decision
    ↓  TreeExplainer(booster) on preprocessor.transform(row) → per-instance SHAP values
    ↓  shap_utils.top_reasons(shap_values, n=3) → plain-language reason codes
    ↓  Gradio renders: score, decision, top-3 driver text, SHAP waterfall/bar plot
```

### Key Data Flows

1. **Fit-only-on-train boundary:** the `ColumnTransformer` (imputer medians/modes, encoder categories) is fit exclusively on the training slice and only ever `.transform()`-called on validation/calibration/test/serving data. This is enforced structurally by only ever calling `.fit()` once, inside `src/training/train.py`, and never again downstream.
2. **One artifact, one load:** `models/pipeline.joblib` is the sole channel of information from the offline world into the online world. `app.py` never re-derives feature engineering logic, thresholds, or column order independently — everything needed to serve a request (feature manifest, preprocessing, model, calibrator, decision threshold, SHAP background) is inside that one file plus its `metadata.json` sidecar.
3. **Leakage denylist as a config constant, not tribal knowledge:** `src/config.py` holds an explicit, commented list of excluded raw columns (see Pitfalls below). `tests/test_leakage.py` asserts none of them ever reach `ColumnTransformer`, so a future contributor adding a "helpful" feature can't silently reintroduce leakage.

## Packaging for a Lightweight HF Space

- **Ship the artifact, not the dataset.** `models/pipeline.joblib` for a ColumnTransformer + single XGBoost booster + isotonic/sigmoid calibrator on Lending Club's ~30-60 application-time features is typically low single-digit MB — small enough to commit directly to the HF Space git repo without Git LFS. Never commit `data/raw/` (hundreds of MB–GB) to the Space; the Space only needs the trained artifact and, optionally, a small `data/processed/sample.csv` (a few KB) for populating UI defaults/dropdowns.
- **Split requirements files.** The HF Space installs whatever `requirements.txt` lists at the repo root — keep that file minimal and serving-only: `gradio`, `xgboost`, `scikit-learn`, `shap`, `pandas`, `joblib`, and a plotting lib only if SHAP plots are rendered as images (`matplotlib`) rather than returned as raw values. Training-only dependencies (`jupyter`, `pandera`, `pytest`, notebook extras) belong in `requirements-dev.txt`, which the Space never installs, keeping the build fast and the container small ([HF Spaces Gradio SDK docs](https://huggingface.co/docs/hub/en/spaces-sdks-gradio)).
- **Load the artifact once at import time**, not inside the Gradio callback — `src/serving/inference.py` should load `models/pipeline.joblib` at module load, so repeated requests reuse the in-memory model rather than re-deserializing per click.
- **Keep the SHAP background/reference set small and bundled.** `TreeExplainer` on XGBoost computes exact SHAP values from the tree structure itself and does not require a large background dataset the way `KernelExplainer` does — this keeps the artifact lightweight and avoids needing to ship a background sample of real applicant rows (a privacy plus, since Lending Club data being reused for a "reference" set is otherwise a mild footgun to avoid over-committing).
- **`app.py` at repo root is a hard HF Space requirement** for the Gradio SDK — the Space's build process specifically looks for that filename to launch the app ([HF Spaces Gradio SDK docs](https://huggingface.co/docs/hub/en/spaces-sdks-gradio)).

## Scaling Considerations

This is a portfolio/demo project on free-tier HF CPU infrastructure, not a production scaling problem — but noting where effort should (and shouldn't) go:

| Scale | Architecture Adjustments |
|-------|--------------------------|
| Demo / single-user clicking (actual scope) | Single process, artifact loaded once, synchronous scoring — current architecture is already correct. No queueing, no batching needed. |
| Bursty interview-day traffic (dozens of concurrent visitors) | HF free CPU Spaces handle light concurrent Gradio traffic fine for a sub-second XGBoost inference; no changes needed. If cold-start latency matters, keep the artifact small (see packaging above) so Space restarts are fast. |
| Hypothetical production volume (out of scope per PROJECT.md) | Would require: a real API layer decoupled from the UI, a feature store to guarantee train/serve consistency at scale, model monitoring for drift/vintage decay, and champion/challenger retraining cadence — none of this belongs in this project's scope, but is worth one sentence in the README/model card as "productionization would require X" to show awareness. |

### Scaling Priorities

Not applicable at this project's scope — the relevant "first bottleneck" is Space cold-start time and artifact size, both already addressed by the lightweight-packaging pattern above, not request throughput.

## Anti-Patterns

### Anti-Pattern 1: Reimplementing Preprocessing in `app.py`

**What people do:** Write feature engineering logic once in a training notebook/script, then hand-copy or rewrite similar-but-not-identical logic inside the Gradio app to turn form inputs into model-ready features.
**Why it's wrong:** Any divergence (a different median used for imputation, a missed one-hot category, different rounding) silently changes predictions in serving vs. what was evaluated in training — the classic train/serve skew bug, and it's invisible until scores look "off" with no error thrown.
**Do this instead:** `app.py` only builds a raw single-row dataframe matching the training-time raw schema, then calls the one shared `src/serving/inference.py::score()` function that wraps the persisted `Pipeline`/`ColumnTransformer`. All transformation logic lives in exactly one place.

### Anti-Pattern 2: Dropping Leakage Columns "By Eye" Without a Documented Denylist

**What people do:** Manually `df.drop(columns=[...])` a handful of obviously-bad columns (e.g., `total_pymnt`) inline in a notebook cell, with no test or config enforcing it, and no record of *why* each column was excluded.
**Why it's wrong:** Lending Club's raw export contains many columns that are technically present "at origination time" in the CSV but are actually populated or updated post-origination (see Phase-Specific Warnings below) — it's easy to miss one, and a silently-included leaky column can produce a model with implausibly high AUC that would never work on real applicants (a major credibility risk for an interview artifact whose whole point is rigor).
**Do this instead:** Maintain the excluded-column list as an explicit, commented constant in `src/config.py` (grouped by *why* excluded: post-origination performance fields, LC-assigned risk fields, PII/identifier fields), and enforce it with `tests/test_leakage.py` so any future feature addition that touches a denylisted column fails CI/tests immediately.

### Anti-Pattern 3: SHAP-Explaining the Calibrated Wrapper Directly

**What people do:** Call `shap.TreeExplainer(calibrated_pipeline)` where `calibrated_pipeline` is a `CalibratedClassifierCV`-wrapped estimator, expecting it to "just work" since it worked on the raw XGBoost model.
**Why it's wrong:** `TreeExplainer` does not support `CalibratedClassifierCV` and raises an explicit "model type not supported" error ([shap/shap#899](https://github.com/slundberg/shap/issues/899)); falling back to `KernelExplainer` to route around this is dramatically slower (model-agnostic, sampling-based) and is unnecessary complexity for a tree model.
**Do this instead:** Explain the raw fitted booster (pre-calibration) on preprocessed features, as shown in Pattern 3 above; use the calibrator only for the probability shown to the user, and the booster (accessed as `base_pipeline.named_steps["classifier"]`, kept addressable via `cv="prefit"`) for SHAP.

## Integration Points

### External Services

| Service | Integration Pattern | Notes |
|---------|---------------------|-------|
| Lending Club dataset (Kaggle mirror or LC archive) | One-time download into `data/raw/`, never committed | Large (multi-GB across all vintages); document the exact source/version in README for reproducibility since Lending Club's original public download portal is no longer actively serving new data |
| HuggingFace Spaces | Push repo (or a Space-specific subset) containing `app.py`, `requirements.txt`, `models/pipeline.joblib`, `src/` | User performs the actual `git push`/`huggingface-cli upload` per PROJECT.md constraints; local build must be validated to run standalone (`python app.py`) before handoff |
| GitHub | Standard repo push, README + model card as the primary "read this first" surface | CI (if added) should run `tests/` including the leakage-denylist test on every push, since that's the single highest-value regression guard for this project |

### Internal Boundaries

| Boundary | Communication | Notes |
|----------|---------------|-------|
| `src/data` ↔ `src/features` | in-memory pandas DataFrame, contract = the post-cleaning column schema | `src/features` must never see denylisted raw columns — enforced by `src/data/clean.py` dropping them before handoff |
| `src/training` ↔ `models/` (artifact) | `joblib.dump`/`joblib.load` of a single dict bundle | This is the only serialization boundary in the whole system; keep the bundle's internal keys (`pipeline`, `calibrator`, `metadata`) stable since `src/serving` and `src/explainability` both depend on that exact shape |
| `models/` (artifact) ↔ `app.py` / `src/serving` | file read at process start via `joblib.load` | One-directional, read-only from the Space's perspective — the Space never writes back to `models/` |
| `src/serving` ↔ `src/explainability` | both operate on the same loaded artifact dict, called sequentially per request | Kept as two modules (not merged) so scoring latency isn't coupled to explanation latency if the demo later wants to show score first and stream the explanation |

## Sources

- [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/) — HIGH confidence, canonical reference for ML repo layout (data/raw|interim|processed, src by pipeline stage, notebooks numbered/exploratory-only)
- [drivendataorg/cookiecutter-data-science (GitHub)](https://github.com/drivendataorg/cookiecutter-data-science) — HIGH confidence, structure details (config.py, dataset.py, features.py, modeling/train.py+predict.py)
- [HuggingFace Spaces — Gradio SDK docs](https://huggingface.co/docs/hub/en/spaces-sdks-gradio) — HIGH confidence, official docs: `app.py` at repo root required, `requirements.txt` installed automatically by the Space build
- [shap/shap Issue #899 — CalibratedClassifierCV support](https://github.com/slundberg/shap/issues/899) — HIGH confidence, official project issue tracker confirming TreeExplainer does not support CalibratedClassifierCV-wrapped models
- [allmeidaapedro/Lending-Club-Credit-Scoring (GitHub)](https://github.com/allmeidaapedro/Lending-Club-Credit-Scoring) — MEDIUM confidence, community project but methodology (out-of-time split, PD/EAD/LGD framing, excluding funded-amount/total-payments as leakage) matches standard credit-risk-modeling practice
- [tysonpond/lending-club-risk (GitHub)](https://github.com/tysonpond/lending-club-risk) — MEDIUM confidence, corroborates issue_d-based vintage split and leakage-column exclusions
- [elsalmi/LendingClub Data-Cleaning notes (GitHub)](https://github.com/elsalmi/LendingClub/blob/master/Data-Cleaning.md) — MEDIUM confidence, corroborates specific leaky column list (grade, int_rate, total_pymnt, recoveries, last_pymnt fields, out_prncp)
- scikit-learn official docs: [ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html), [Pipelines and composite estimators](https://scikit-learn.org/stable/modules/compose.html) — HIGH confidence, official API reference for the train/serve-boundary pattern

---
*Architecture research for: explainable credit-risk ML project (Lending Club PD model, GitHub + HuggingFace Gradio demo)*
*Researched: 2026-07-08*
