<!-- GSD:project-start source:PROJECT.md -->
## Project

**DealScope — Explainable Credit Underwriting Engine**

DealScope is an explainable credit-underwriting ("deal optimization") engine that ingests a loan/deal application and returns a **risk score**, an **approve/decline decision**, and a **human-readable explanation of the drivers** behind that decision. It is a portfolio/interview project built to demonstrate deep understanding of private-credit underwriting for a conversation with CREDDnet (a private-credit / lending fintech). It ships as an open-source GitHub repo plus a live HuggingFace Gradio demo.

**Core Value:** An underwriter (or interviewer) can enter a deal's parameters and instantly see a defensible, **explainable** approve/decline decision with the top reasons — proving the model reduces default risk *and* survives a fair-lending audit. If everything else fails, the explainability + fair-lending story must land.

### Constraints

- **Tech stack**: Python + XGBoost/scikit-learn + SHAP + Gradio — chosen for speed, tabular performance, and native explainability (a black box is useless to an underwriter)
- **Explainability**: Every decision must expose its drivers (SHAP) — non-negotiable, it is the core value
- **Regulatory awareness**: Must address ECOA / adverse-action and fair-lending concerns explicitly in docs
- **Deployment**: Assistant builds locally; user holds credentials and performs the final `git push` / HF upload
- **Timeline**: Optimized for interview readiness — a working, clickable, defensible artifact over exhaustive scope
<!-- GSD:project-end -->

<!-- GSD:stack-start source:research/STACK.md -->
## Technology Stack

## Recommended Stack
### Core Technologies
| Technology | Version | Purpose | Why Recommended |
|------------|---------|---------|-----------------|
| Python | 3.12.x | Runtime | XGBoost 3.3.0, SHAP 0.52.0, and NumPy 2.5.1 all now **require Python >=3.12** (verified via PyPI metadata, July 2026). 3.12 is the common floor that also satisfies pandas 3.x (>=3.11), scikit-learn 1.9 (>=3.11), Gradio 6.x (>=3.10), and pytest 9.x (>=3.10). Pin the whole project to 3.12 to avoid resolver conflicts. |
| pandas | 3.0.3 | Tabular data loading, cleaning, feature engineering | Ecosystem glue — scikit-learn, XGBoost's sklearn API, and SHAP all take pandas DataFrames natively. pandas 3.0 (Jan 2026) made Copy-on-Write the only mode and ships a PyArrow-backed `str` dtype by default when PyArrow is installed — faster string handling for Lending Club's many text/categorical columns (`emp_title`, `purpose`, `desc`, etc.). Install `pyarrow` alongside it. |
| XGBoost | 3.3.0 | Gradient-boosted trees for the PD model | Industry-standard for credit PD modeling. Chosen over LightGBM and deep learning for three concrete reasons: (1) **native `monotone_constraints`** — you can force `higher utilization → higher risk`, `higher income → lower risk`, which is a direct, defensible answer to a fair-lending/model-risk reviewer asking "could this model penalize someone for having more income?"; (2) exact, fast **TreeSHAP** integration is first-class and battle-tested; (3) broadest production/ecosystem support (ONNX, PMML exporters, `save_model`/`load_model` stability contract). Also matches the stack already decided in PROJECT.md. |
| scikit-learn | 1.9.0 | Preprocessing, pipelines, calibration, metrics, baseline model | The evaluation and calibration backbone: `CalibratedClassifierCV`, `roc_auc_score`, `average_precision_score`, `brier_score_loss`, `Pipeline`/`ColumnTransformer` for reproducible preprocessing. Also use `LogisticRegression` as an interpretable baseline scorecard model to benchmark XGBoost against (standard credit-industry practice — a GBM must beat a WOE/logistic scorecard to justify its added complexity). |
| SHAP | 0.52.0 | Per-decision and global explainability | `TreeExplainer` gives *exact* Shapley values for tree ensembles in near-linear time (not the slow model-agnostic Kernel SHAP path), which is what makes "explain every decision live in a Gradio demo" computationally realistic. This is the de facto explainability library for gradient-boosted credit models in both industry and academic fair-lending literature (FinRegLab 2023 white paper on consumer-lending explainability uses SHAP as the reference method). Note: 0.52.0 now requires Python >=3.12, reinforcing the Python pin above. |
| Gradio | 6.20.0 | Live web demo UI | Purpose-built for "enter inputs → see model output" ML demos and is the default SDK on Hugging Face Spaces (pre-installed, version pinned via `sdk_version` in the Space's README YAML front matter). Lets you render the SHAP waterfall/force plot for a single application alongside the approve/decline decision with a handful of `gr.Number`/`gr.Dropdown` inputs and a `gr.Plot` output — no separate frontend needed. |
### Supporting Libraries
| Library | Version | Purpose | When to Use |
|---------|---------|---------|-------------|
| joblib | 1.5.3 | Serialize the preprocessing pipeline + calibration wrapper | Use for the `ColumnTransformer`/`CalibratedClassifierCV` objects (pure sklearn objects). **Do not** use it (or raw `pickle`) to persist the XGBoost model itself — see "What NOT to Use." |
| optbinning | 0.21.0 | Monotonic WOE binning for the interpretable baseline scorecard | Only needed if you build the classic logistic-regression + Weight-of-Evidence scorecard baseline (recommended — see Core Technologies). `BinningProcess` + `Scorecard` give you monotonic bins and IV (information value) per feature, which doubles as a second, regulator-familiar explainability artifact independent of SHAP. |
| scipy | (ships with sklearn/numpy stack; latest 1.16.x) | KS statistic computation | The Kolmogorov-Smirnov statistic (`KS = max(TPR - FPR)`) is a standard credit-scoring discrimination metric that has **no built-in sklearn function**. Compute it directly from `sklearn.metrics.roc_curve`'s `tpr`/`fpr` arrays (`(tpr - fpr).max()`) — no extra dependency needed. `scipy.stats.ks_2samp` is a fine alternative if you prefer testing the two raw score distributions (goods vs. bads) directly. |
| imbalanced-learn | 0.14.2 | Optional resampling utilities | Only if class-weighting + threshold tuning (the recommended default — see below) proves insufficient. If used, prefer `SMOTETomek`/`SMOTEENN` (hybrid clean-up) over raw `SMOTE`, since raw SMOTE on mixed numeric/categorical Lending Club features can generate unrealistic synthetic applicants and will distort calibration. |
| fairlearn | latest (0.12.x) | Optional disparate-impact / group-fairness metrics for the fair-lending write-up | Use `MetricFrame` to compute selection-rate and false-negative-rate gaps across a proxy-protected-class split (Lending Club has no protected-class labels, so this is illustrative/documentation-only, not a deployed fairness constraint — do not use group-conditional thresholds in the actual model, which is itself an ECOA problem). |
| skops | latest (0.14.x) | Safer alternative to raw pickle for any sklearn-object artifacts shipped to the public HF Space | `skops.io` avoids `pickle`'s arbitrary-code-execution risk when loading model files — relevant because the HF Space will load a model artifact at every cold start and the repo is public. Optional but recommended over bare `joblib.load`/`pickle.load` for anything downloaded/loaded at runtime. |
| pytest-cov | latest (7.x) | Coverage reporting alongside pytest | Wire into CI badge for the README ("tested, not just built") — cheap credibility signal for the GitHub side of the deliverable. |
### Development Tools
| Tool | Purpose | Notes |
|------|---------|-------|
| uv | Environment + dependency management, lockfile | Astral's Rust-based resolver/installer is the 2026 default for new Python projects — 10-100x faster than pip, and `uv.lock` pins the full transitive dependency graph cross-platform for real reproducibility (vs. `pip freeze`, which only captures what happened to be installed on one machine/platform). Use `uv init`, `uv add <pkg>`, `uv sync`. |
| pytest | 9.1.1 | Test runner | Test the preprocessing pipeline (schema/nulls/leakage guards), the monotonic-constraint contract (score must not decrease when a "good" feature improves — a great regression test), and the SHAP explanation plumbing (top-k reason codes returned, sum of SHAP values + base value ≈ model output). |
| ruff | 0.15.20 | Lint + format (replaces flake8/isort/black) | Single fast tool, zero-config-friendly; matches "clean, reproducible repo" requirement in PROJECT.md with minimal setup overhead. |
| GitHub Actions | CI | Run `ruff check`, `pytest`, and a smoke-test training run (small sample) on push | Needed to make the "CI-ready" claim in PROJECT.md true rather than aspirational. |
## Installation
# Project init (uv)
# Optional / recommended extras
# Dev dependencies
# Export a plain requirements.txt for the HuggingFace Space
# (HF Spaces' build step consumes requirements.txt, not uv.lock)
## Alternatives Considered
| Recommended | Alternative | When to Use Alternative |
|-------------|-------------|--------------------------|
| XGBoost 3.3.0 | LightGBM 4.6.0 | If the training set balloons to the full multi-million-row Lending Club history (2007–2018 accepted+rejected, ~1.8M+ rows) and iteration speed on CPU becomes a bottleneck — LightGBM's leaf-wise histogram growth is materially faster at that scale. For a stratified sample or the "accepted loans" subset used for a portfolio demo, XGBoost's speed is not a constraint and its monotonic-constraint/SHAP ergonomics win. |
| XGBoost 3.3.0 | scikit-learn `HistGradientBoostingClassifier` | If you want to minimize dependencies (it ships inside scikit-learn 1.9 and now also supports `monotonic_cst` and native missing-value handling). Worth using as a zero-extra-dependency **baseline** to sanity-check XGBoost isn't wildly outperforming a "free" model, but its SHAP support and ecosystem tooling are thinner than XGBoost's, so it's not the shipped model. |
| pandas 3.0.3 | Polars 1.42.1 | If raw CSV ingestion of the full un-sampled Lending Club dump (multi-GB) is slow in pandas. Recommended pattern if needed: do ingestion/cleaning in Polars, `.to_pandas()` (zero-copy via Arrow) at the modeling boundary, since scikit-learn/XGBoost/SHAP all expect pandas/NumPy, not Polars, as first-class input. For this project's scope (a sampled/curated training set), plain pandas is simpler and sufficient. |
| CalibratedClassifierCV (sklearn) | Platt scaling / isotonic regression hand-rolled | Never — `CalibratedClassifierCV` already implements both `sigmoid` (Platt) and `isotonic` methods correctly with proper cross-validation to avoid overfitting the calibration curve; hand-rolling it just reintroduces bugs sklearn already solved. |
| Class weights + threshold tuning | SMOTE oversampling | If, after weighting + threshold tuning, minority-class (default) recall at the operating threshold is still unacceptably low. Even then, prefer `SMOTETomek`/`SMOTEENN` over raw SMOTE. |
| joblib for pipeline artifacts | `xgboost.Booster.save_model()` for the tree model | Always use `save_model()` (JSON/UBJ format) for the XGBoost model itself — joblib/pickle of the sklearn wrapper is explicitly called out by XGBoost's own docs as version-fragile across XGBoost releases. Use joblib only for the surrounding sklearn `Pipeline`/`CalibratedClassifierCV`. |
## What NOT to Use
| Avoid | Why | Use Instead |
|-------|-----|-------------|
| Deep learning (MLP/TabNet/transformers) for the PD model | Well-documented in both academic literature (Grinsztajn et al., "Why do tree-based models still outperform deep learning on tabular data?") and this project's own stated constraint: on medium-sized, heterogeneous tabular data (mixed numeric + high-cardinality categorical, missing values, non-smooth feature interactions), gradient-boosted trees consistently match or beat deep nets, train in minutes instead of hours/GPU-hours, and pair with *exact* fast TreeSHAP instead of slow/approximate DeepSHAP or KernelSHAP. There is no upside here for extra complexity. | XGBoost (primary), scikit-learn `HistGradientBoostingClassifier` (baseline) |
| Raw `pickle.dump()` / `joblib.dump()` of the XGBoost sklearn wrapper as the long-term model artifact | XGBoost's own docs state pickled models are "neither portable nor stable" across XGBoost or Python versions — a real risk here since the HF Space will rebuild its environment independently of your training environment over time. | `booster.save_model("model.ubj")` / `xgb.XGBClassifier().load_model(...)` |
| SMOTE as the default/only class-imbalance fix | Interpolates linearly in raw feature space; on mixed categorical/continuous credit features this can fabricate unrealistic synthetic applicants and measurably distorts probability calibration — a direct problem for a project whose core value is a *true, defensible* probability of default, not just a good AUC. | `scale_pos_weight` (XGBoost) or `class_weight="balanced"` + threshold tuning on the PR curve; hybrid SMOTE variants only as a documented fallback |
| Accuracy as a headline metric | Lending Club default rates run roughly 15-20%, so a model that predicts "never default" scores ~80%+ accuracy while being useless. Accuracy is not a credit-industry metric and undermines the "we understand underwriting" narrative this project is making. | AUC-ROC, KS statistic, PR-AUC/average precision, Brier score (calibration) — all reported together |
| `pip freeze > requirements.txt` as your source of truth for reproducibility | Captures only what happens to be installed on one machine, no cross-platform resolution, easily drifts from what `pip install -r requirements.txt` actually resolves to later. | `uv.lock` as source of truth; export a plain `requirements.txt` from it only for HF Spaces' build step |
| Deploying without pinning `python_version`/`sdk_version` in the HF Space README | HF Spaces defaults to Python 3.10, which is *below* the `>=3.12` floor required by XGBoost 3.3.0, SHAP 0.52.0, and NumPy 2.5.1 — the Space build will fail or silently resolve to older, untested dependency versions. | Explicit `python_version: "3.12"` and `sdk_version: 6.20.0` in the Space's YAML front matter |
## Stack Patterns by Variant
- Use plain pandas + XGBoost `hist` tree method on CPU.
- Because there's no dataset-size pressure that justifies Polars or LightGBM's extra speed, and keeping the dependency surface small matters more for a "clean, reproducible" portfolio repo.
- Add `optbinning` for monotonic WOE binning + `LogisticRegression` as a classic FICO-style scorecard.
- Because "here's a fully linear, coefficient-inspectable model, and here's a more powerful GBM with the same monotonic guarantees plus SHAP" is a stronger interview story than SHAP alone — it shows you know the regulatory-conservative baseline the industry actually still uses in production in many shops.
- Precompute/cache the `TreeExplainer` background dataset once at Space startup (module-level, not per-request) and keep it small (≤200 rows) via `shap.sample`/`shap.kmeans`.
- Because TreeExplainer's per-call cost scales with both the background sample size and tree count; a small fixed background set keeps single-prediction explanation latency well under a second even on shared CPU.
## Version Compatibility
| Package A | Compatible With | Notes |
|-----------|------------------|-------|
| xgboost==3.3.0 | python>=3.12, numpy>=2.x | Verified via PyPI `requires_python` metadata (2026-07-08). |
| shap==0.52.0 | python>=3.12 | From v0.50.0 onward SHAP dropped Python <3.11 support entirely; 0.52.0 has since moved the floor to 3.12 — confirm against your exact pinned SHAP version before locking. |
| pandas==3.0.3 | python>=3.11; pyarrow strongly recommended (not hard-required) | Copy-on-Write is the *only* mode in pandas 3.x — code written against pandas 2.x chained-assignment patterns will need review. |
| scikit-learn==1.9.0 | python 3.11–3.14 | Newly depends on `narwhals` for dataframe interoperability; shouldn't affect this project directly. |
| gradio==6.20.0 (HF Space) | python>=3.10, but pin python_version="3.12" for consistency with the rest of the stack | HF Spaces installs whatever `sdk_version`/`python_version` you declare in the README YAML — mismatches vs. your local `uv.lock` resolution are the most common "works locally, breaks on Spaces" failure mode. |
| optbinning==0.21.0 | python>=3.7 | No conflict with the 3.12 floor; listed low `requires_python` just means it hasn't tightened its floor, not that it's stale — last-checked release metadata only, verify CHANGELOG for 2026 activity before relying on it long-term. |
## Sources
- https://pypi.org/project/xgboost/ — version 3.3.0, released 2026-06-17, `Requires: Python >=3.12` (HIGH confidence, verified via PyPI JSON metadata)
- https://pypi.org/project/scikit-learn/ — version 1.9.0, released 2026-06-02, `Requires: Python >=3.11` (HIGH confidence)
- https://pypi.org/pypi/shap/json — version 0.52.0, `requires_python >=3.12` (HIGH confidence)
- https://pypi.org/project/gradio/ — version 6.20.0, released 2026-07-07, `Requires: Python >=3.10` (HIGH confidence)
- https://pypi.org/pypi/pandas/json — version 3.0.3, `requires_python >=3.11` (HIGH confidence)
- https://pypi.org/pypi/numpy/json — version 2.5.1, `requires_python >=3.12` (HIGH confidence)
- https://pypi.org/pypi/pytest/json — version 9.1.1, `requires_python >=3.10` (HIGH confidence)
- https://pypi.org/pypi/joblib/json — version 1.5.3 (HIGH confidence)
- https://pypi.org/pypi/ruff/json — version 0.15.20 (HIGH confidence)
- https://pypi.org/pypi/optbinning/json — version 0.21.0, `requires_python >=3.7` (MEDIUM confidence — low floor suggests infrequent metadata updates, cross-check CHANGELOG before pinning)
- https://pypi.org/pypi/imbalanced-learn/json — version 0.14.2, `requires_python >=3.10` (HIGH confidence)
- https://pypi.org/pypi/polars/json — version 1.42.1, `requires_python >=3.10` (HIGH confidence)
- https://pandas.pydata.org/docs/whatsnew/v3.0.0.html — pandas 3.0 Copy-on-Write default, PyArrow-backed strings (HIGH confidence, official docs)
- https://xgboost.readthedocs.io/en/latest/tutorials/saving_model.html — official guidance against pickle for long-term model storage (HIGH confidence, official docs)
- https://skops.readthedocs.io/en/latest/persistence.html and https://huggingface.co/blog/skops — skops as a pickle-avoidance serialization option for HF Hub-hosted sklearn artifacts (MEDIUM-HIGH confidence, official HF/skops sources)
- https://huggingface.co/docs/hub/en/spaces-sdks-gradio and community forum threads on `python_version` — HF Spaces defaults to Python 3.10, `python_version`/`sdk_version` configurable via README YAML front matter (MEDIUM confidence — official doc confirms mechanism; exact default and edge-case behavior corroborated via forum discussion, not a single authoritative page)
- WebSearch synthesis on SMOTE-for-credit-imbalance best practice (2026 sources) — recommendation to prefer class-weighting/threshold-tuning over raw SMOTE, hybrid SMOTE-Tomek/ENN if resampling is needed (MEDIUM confidence — consistent across multiple 2026 sources, no single canonical authority on this specific judgment call)
- arXiv 2210.02516, "Equalizing Credit Opportunity in Algorithms: Aligning Algorithmic Fairness Research with U.S. Fair Lending Regulation" — basis for the ECOA warning against group-conditional thresholds (MEDIUM confidence, academic source, not law itself — final fair-lending framing should still be treated as illustrative for a portfolio project, not compliance advice)
- Grinsztajn et al., "Why do tree-based models still outperform deep learning on tabular data?" — cited from training-data knowledge, not re-verified this session; widely corroborated in current (2026) WebSearch results on GBM-vs-DL-for-tabular consensus (MEDIUM confidence)
<!-- GSD:stack-end -->

<!-- GSD:conventions-start source:CONVENTIONS.md -->
## Conventions

Conventions not yet established. Will populate as patterns emerge during development.
<!-- GSD:conventions-end -->

<!-- GSD:architecture-start source:ARCHITECTURE.md -->
## Architecture

Architecture not yet mapped. Follow existing patterns found in the codebase.
<!-- GSD:architecture-end -->

<!-- GSD:workflow-start source:GSD defaults -->
## GSD Workflow Enforcement

Before using Edit, Write, or other file-changing tools, start work through a GSD command so planning artifacts and execution context stay in sync.

Use these entry points:
- `/gsd:quick` for small fixes, doc updates, and ad-hoc tasks
- `/gsd:debug` for investigation and bug fixing
- `/gsd:execute-phase` for planned phase work

Do not make direct repo edits outside a GSD workflow unless the user explicitly asks to bypass it.
<!-- GSD:workflow-end -->



<!-- GSD:profile-start -->
## Developer Profile

> Profile not yet configured. Run `/gsd:profile-user` to generate your developer profile.
> This section is managed by `generate-claude-profile` -- do not edit manually.
<!-- GSD:profile-end -->
