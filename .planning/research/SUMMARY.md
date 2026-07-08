# Project Research Summary

**Project:** DealScope — Explainable Credit Underwriting Engine
**Domain:** Explainable tabular credit-risk (probability-of-default) modeling — GitHub repo + HuggingFace Gradio demo
**Researched:** 2026-07-08
**Confidence:** HIGH

## Executive Summary

DealScope is a portfolio-grade PD (probability-of-default) scoring system built on the Lending Club public dataset, and the expert-standard way to build it is well-established: a gradient-boosted tree model (XGBoost) wrapped in a single sklearn `Pipeline`, trained on a **temporal (vintage-based) split** with a rigorously **leakage-free, allowlisted feature set**, calibrated with `CalibratedClassifierCV(cv="prefit")`, and explained per-decision with `shap.TreeExplainer` on the raw booster. This pattern is corroborated across comparable public repos (CreditLens, shashi-hue/loan-default-risk-system), official scikit-learn/XGBoost/SHAP documentation, and CFPB adverse-action guidance. The architecture has exactly one crossing point between offline training and online serving — a single serialized artifact (`models/pipeline.joblib`) — which structurally prevents train/serve skew and is the single most important architectural discipline for this project.

The recommended approach is: Python 3.12 + XGBoost 3.3.0 + scikit-learn 1.9 + SHAP 0.52.0 + Gradio 6.20.0, all version-compatible on a common floor. The core value proposition — a defensible, explainable approve/decline decision — depends on getting three things right simultaneously: (1) a feature set that is honestly application-time-only (no `grade`/`sub_grade`/`int_rate`/payment-history fields), (2) calibrated probabilities alongside raw SHAP explanations of the *actual* deployed booster (not a surrogate), and (3) an explicit reason-code translation layer that turns SHAP values into ECOA/Reg-B-style adverse-action language.

The dominant risk is **target/feature leakage** — Lending Club's CSV is a loan-servicing table, not an application table, and naive modeling on the full column set produces a fraudulently high AUC (0.90–0.99+) that any risk-literate reviewer will immediately distrust. A close second risk is **fair-lending credibility**: including `zip_code`/`addr_state`/`emp_title` as raw features risks reconstructing a race/geography proxy, which is the single most reputationally damaging mistake available given the audience (a founder who explicitly values fairness/transparency). Both risks are mitigated the same way — front-load a documented, tested feature allowlist before any modeling begins, and treat "realistic AUC ≈ 0.68–0.75" as a sanity ceiling rather than a target to beat.

## Key Findings

### Recommended Stack

The stack is settled with HIGH confidence: Python 3.12 (the common version floor forced by XGBoost 3.3.0, SHAP 0.52.0, and NumPy 2.5.1), pandas 3.0.3 for data handling, XGBoost 3.3.0 for the model (native `monotone_constraints` + fast exact TreeSHAP), scikit-learn 1.9 for pipelines/calibration/metrics, SHAP 0.52.0 for explainability, and Gradio 6.20.0 for the HF Space demo (pre-installed on HF, pinned via `sdk_version`). `uv` is recommended for dependency/lockfile management, with a plain `requirements.txt` exported specifically for HF Spaces' build step (which does not consume `uv.lock`).

**Core technologies:**
- XGBoost 3.3.0: gradient-boosted trees for the PD model — native monotonic constraints + exact TreeSHAP, industry standard for credit PD
- scikit-learn 1.9.0: preprocessing pipelines, `CalibratedClassifierCV`, metrics, interpretable logistic-regression baseline
- SHAP 0.52.0: per-decision and global explainability via `TreeExplainer` — exact, fast, the reference explainability method in fair-lending literature
- Gradio 6.20.0: live demo UI, default SDK on HF Spaces, no separate frontend needed
- pandas 3.0.3 + pyarrow: tabular data loading/cleaning, fast string handling for Lending Club's categorical/text columns

**Critical stack rule:** never `pickle`/`joblib` the XGBoost model itself (version-fragile per XGBoost's own docs) — use `booster.save_model()`. Never use `TreeExplainer` directly on a `CalibratedClassifierCV`-wrapped model — it is unsupported and raises an explicit error; explain the raw booster instead.

### Expected Features

Comparable public repos (CreditLens, shashi-hue/loan-default-risk-system, JensBender/loan-default-prediction) converge on a clear table-stakes bar, and DealScope's explicit PROJECT.md requirements (SHAP explanations, ECOA posture, calibration, metrics reporting) already match or exceed it.

**Must have (table stakes):**
- Calibrated PD score + single global approve/decline threshold
- Global + per-decision SHAP explanation (TreeExplainer on the actual deployed model)
- AUC, KS statistic, precision/recall, calibration curve, confusion matrix — reported together, never accuracy alone
- ECOA/Reg B posture doc + explicit disclosure that Lending Club data has no protected-class fields
- Gradio demo: applicant form, live score + verdict, SHAP visual, plain-language top-3 reasons
- README with metrics table, model card, data provenance, reproducible training script, tests, LICENSE

**Should have (competitive differentiators):**
- Reason-code dictionary mapping features → ECOA-style regulatory categories, feeding an adverse-action-notice preview
- Monotonic constraints on the GBM (defensible, near-free with XGBoost)
- Business-cost/expected-loss ($) framing and profit-optimized threshold — echoes CREDD's IRR/fund-performance framing
- Temporal (vintage-based) train/test split, documented as a deliberate honesty tradeoff vs. random split
- Proxy-based approval-rate parity check (state/region), explicitly caveated as illustrative, not a true protected-class audit
- Counterfactual "what would change the decision" — strong interview showpiece
- Pre-loaded example applicants (clear-approve, clear-decline, borderline) to de-risk live demo

**Defer (v2+):**
- Full Fairlearn bias-mitigation pipeline on real protected-class data (Lending Club doesn't have it — fabricating labels is explicitly an anti-feature)
- Batch CSV portfolio-scoring UI, PSI drift-monitoring dashboard, Docker containerization
- Model/segment comparison toggle inside the live demo (dilutes the one clean interview narrative)

### Architecture Approach

The system has two clearly separated worlds — offline training (repo) and online serving (HF Space) — joined by exactly one artifact: `models/pipeline.joblib` (a bundle of the fitted preprocessing+booster pipeline, the `cv="prefit"` calibrator, and metadata). Repo structure follows the cookiecutter-data-science convention: `src/` organized by pipeline stage (data → features → training → evaluation → explainability → serving), `notebooks/` strictly exploratory (nothing in `src/` imports from it), and a tiered `data/` directory that is mostly gitignored (raw Lending Club CSV never committed to either GitHub or the HF Space).

**Major components:**
1. `src/data` + `src/features` — load raw CSV, apply a documented leakage/proxy allowlist, build a `ColumnTransformer` fit only on the training slice
2. `src/training` — time-aware (vintage/`issue_d`-based) split, fit `Pipeline(preprocessor, XGBClassifier)`, fit `CalibratedClassifierCV(cv="prefit")` on a held-out calibration slice
3. `src/evaluation` + `src/explainability` — full metrics suite (AUC/KS/PR/calibration) and `TreeExplainer` on the raw booster (never the calibrated wrapper) for both global importance and per-instance reason codes
4. `src/serving` + `app.py` — single `score(payload)` function loaded once at process start, shared by the Gradio app and by tests, structurally preventing train/serve skew

### Critical Pitfalls

1. **Target leakage via post-origination fields** — Lending Club's CSV is a servicing table, not an application table. Fields like `total_pymnt`, `recoveries`, `last_pymnt_d`, and even LC's own `grade`/`sub_grade`/`int_rate` (another underwriter's decision output) will inflate AUC to 0.90–0.99+ if included. Avoid with a documented feature **allowlist** (not denylist) restricted to what's known at decision time, enforced by an automated test, and treat AUC > 0.85–0.90 as a red flag requiring re-audit (realistic range: ~0.68–0.75).
2. **Target definition errors** — naively mapping `loan_status` without excluding right-censored `Current`/`Issued`/`In Grace Period` loans, and skipping a seasoning/cohort filter, corrupts the label. Define `bad = Charged Off | Default`, exclude unresolved statuses, and restrict to a seasoned cohort (loans old enough to have reached maturity).
3. **Fair-lending proxy variables** — `zip_code`/`addr_state`/`emp_title` are redlining-adjacent proxies; using them as raw model inputs risks reconstructing a race/geography proxy even with no protected-class field present. Exclude them from the model, and build any disparate-impact analysis as a strictly post-hoc, output-side artifact — never feed proxy data into the model.
4. **Evaluation traps** — random (row-wise) train/test split on time-series-like loan data leaks macro/policy-era information across the boundary and inflates AUC; AUC-only reporting hides miscalibration and imbalance-blindness. Use a time-aware (`issue_d`) split and report AUC + KS + PR-AUC + a calibration curve/Brier score together.
5. **SHAP misuse** — presenting SHAP values as causal ("this feature causes default"), letting `TreeExplainer`'s correlated-feature attribution instability go undocumented, or shipping raw SHAP output as if it were a compliant adverse-action reason. Use non-causal language everywhere, and build an explicit reason-code translation table before the demo ships.

## Implications for Roadmap

Based on combined research, suggested phase structure:

### Phase 1: Data Foundation & Leakage-Safe Feature Engineering
**Rationale:** Every downstream phase (training, evaluation, SHAP, demo) inherits the feature-set and target-definition decisions made here — Pitfalls research is explicit that this cannot be fixed cheaply later and must be phase 1.
**Delivers:** Documented feature allowlist (`src/config.py` / `FEATURE_MANIFEST.md`), clean target definition (`bad = Charged Off | Default`, seasoned cohort, excluded in-progress loans), time-aware (`issue_d`-based) train/calibration/validation/test split, automated leakage test (single-feature AUC check, allowlist enforcement test).
**Addresses:** Table-stakes "reproducible training pipeline" and data provenance requirements from FEATURES.md.
**Avoids:** Pitfall 1 (target leakage), Pitfall 2 (target definition/cohort seasoning), and the split-strategy half of Pitfall 4 (random split leakage).

### Phase 2: Model Training & Calibration
**Rationale:** Requires the clean feature set and split from Phase 1; architecture research shows calibration and the single-artifact bundle must be designed together (the `cv="prefit"` pattern) before explainability work begins.
**Delivers:** Fitted `sklearn.Pipeline(ColumnTransformer, XGBClassifier)`, `CalibratedClassifierCV(cv="prefit")` fit on a held-out calibration slice, optional monotonic constraints, single `models/pipeline.joblib` artifact bundle (`{pipeline, calibrator, metadata}`) saved via `booster.save_model()` semantics.
**Uses:** XGBoost 3.3.0, scikit-learn 1.9 `CalibratedClassifierCV`, joblib for the sklearn-object wrapper.
**Implements:** Architecture Pattern 1 (single pipeline as train/serve contract) and Pattern 3 (calibrate without breaking TreeExplainer).

### Phase 3: Evaluation & Fair-Lending Documentation
**Rationale:** Depends on a trained, calibrated model; produces the metrics and disclosures that the README/model card and demo "About" panel both need, and must be resolved before the demo can honestly claim any quality bar.
**Delivers:** Full metrics suite (AUC, KS, PR-AUC, precision/recall, calibration curve/Brier score, confusion matrix) written to `metrics.json`; ECOA/Reg B posture doc; explicit protected-class data-limitation disclosure; proxy-based (state/region) approval-rate parity check with an explicit "illustrative, not a true audit" caveat.
**Addresses:** Table-stakes evaluation features and the fair-lending differentiators from FEATURES.md.
**Avoids:** Pitfall 3 (fair-lending proxy traps — output-side only, disclosure precedes the parity table) and Pitfall 4 (AUC-only/uncalibrated reporting).

### Phase 4: Explainability Layer
**Rationale:** Requires the final trained booster and finalized feature list; the reason-code dictionary is a documentation/data-structure task that should be designed alongside Phase 1's feature list but is only exercised here once real SHAP values exist.
**Delivers:** `shap.TreeExplainer` on the raw booster (not the calibrated wrapper), global importance summary, per-instance SHAP with plain-language top-3/top-4 reason codes, feature→ECOA-category reason-code dictionary, adverse-action notice preview format.
**Uses:** SHAP 0.52.0 `TreeExplainer`.
**Implements:** Architecture Pattern 3's explainability half; avoids Pitfall 5 (SHAP causal misreading, unmapped raw SHAP output).

### Phase 5: Gradio Demo & HuggingFace Deployment
**Rationale:** Depends on the finished artifact (Phase 2) and explanation pipeline (Phase 4); this is the second "surface" of the two-surface deliverable and has its own well-documented deployment mechanics distinct from the modeling work.
**Delivers:** `app.py` Gradio Blocks UI (applicant form with plain-language labels, score + verdict, SHAP waterfall, top-3 reasons, 3 pre-loaded example applicants), `src/serving/inference.py` single choke-point scoring function, split `requirements.txt`/`requirements-dev.txt`, HF Space README YAML front matter pinning `python_version`/`sdk_version`.
**Avoids:** Anti-Pattern 1 (reimplementing preprocessing in `app.py`), HF free-tier resource-limit pitfalls (non-persistent disk, no raw CSV shipped, small artifact size).

### Phase 6: Repo Polish, Tests, CI & Documentation
**Rationale:** Comes last because it consolidates and packages outputs from every prior phase (metrics, model card content, fair-lending docs) rather than producing new modeling logic; PROJECT.md explicitly requires this to be "clean, reproducible."
**Delivers:** README with metrics table + architecture summary, MODEL_CARD.md (HF front matter), LICENSE + demonstration-only disclaimer, pytest suite (leakage denylist/allowlist test, pipeline roundtrip, serving regression test, SHAP sanity bounds), GitHub Actions CI (lint + tests + smoke training run).
**Addresses:** Repo-credibility table stakes from FEATURES.md in full.

### Phase Ordering Rationale

- Strict dependency chain from ARCHITECTURE.md's data flow (data → features → training → evaluation → explainability → serving) drives phases 1–5 directly; nothing downstream can be correctly built before the feature/target decisions in Phase 1.
- Fair-lending work is split deliberately: proxy-variable *exclusion* happens in Phase 1 (a feature-engineering decision), while the *disparate-impact measurement artifact* happens in Phase 3 (an evaluation/documentation decision) — PITFALLS.md is explicit these are different operations that must not be conflated or reordered.
- The reason-code dictionary is designed early (conceptually, alongside Phase 1's feature list) but only executed in Phase 4 once real SHAP values exist — kept as a Phase 4 deliverable to avoid a phase with no verifiable output.
- Demo/deployment is deliberately last among build phases (Phase 5) because it consumes the finished artifact rather than producing modeling logic; polish/CI (Phase 6) is last of all because it consolidates everything already produced.

### Research Flags

Phases likely needing deeper research during planning:
- **Phase 1 (Data Foundation):** the exact leakage-column list and `loan_status` category set vary slightly by Lending Club CSV export vintage (PITFALLS.md flags this MEDIUM confidence) — verify column names/values against the actual downloaded dataset before finalizing the allowlist.
- **Phase 3 (Fair-Lending Documentation):** proxy-based disparate-impact methodology (BISG-style geography proxying, four-fifths rule) needs careful, precise framing to avoid overclaiming — worth a focused research pass on how to phrase the caveat defensibly.

Phases with standard patterns (skip research-phase):
- **Phase 2 (Model Training & Calibration):** the `Pipeline` + `CalibratedClassifierCV(cv="prefit")` + `TreeExplainer`-on-raw-booster pattern is fully specified in ARCHITECTURE.md with working code examples and an official-source-confirmed gotcha (SHAP issue #899).
- **Phase 4 (Explainability):** `TreeExplainer` usage and the reason-code dictionary pattern are well-documented; no further research needed beyond what's already in FEATURES.md/ARCHITECTURE.md.
- **Phase 5 (Gradio/HF Deployment):** HF Spaces mechanics (`app.py` at root, `requirements.txt` build step, YAML front matter for `python_version`/`sdk_version`, free-tier resource limits) are confirmed via official HF docs.
- **Phase 6 (Repo Polish/CI):** standard GitHub Actions + pytest + ruff patterns, no domain-specific research needed.

## Confidence Assessment

| Area | Confidence | Notes |
|------|------------|-------|
| Stack | HIGH | All core versions verified directly against PyPI JSON metadata (2026-07-08); compatibility floor (Python 3.12) cross-checked across all 5 core packages |
| Features | MEDIUM-HIGH | Verified against 3+ comparable public repos and official CFPB guidance; fair-lending feature specifics carry an inherent data-availability caveat (Lending Club lacks protected-class fields) that all sources agree must be disclosed, not worked around |
| Architecture | HIGH | Repo layout corroborated by canonical cookiecutter-data-science reference + official sklearn/HF docs; the SHAP+calibration interaction gotcha is confirmed via the actual SHAP GitHub issue tracker, not inference |
| Pitfalls | HIGH (general patterns) / MEDIUM (exact column lists) | Leakage pattern, ECOA requirements, and SHAP limitations are cross-verified across multiple independent sources; exact Lending Club leaky-column list and the "realistic AUC 0.68–0.75" heuristic vary by CSV vintage/study and should be treated as sanity checks, not hard specs |

**Overall confidence:** HIGH

### Gaps to Address

- **Exact Lending Club CSV schema:** the leakage-column list and `loan_status` category set must be verified against whichever specific dataset export/vintage is actually downloaded — treat PITFALLS.md's column list as a starting allowlist-exclusion draft, not a final spec, and re-verify during Phase 1.
- **Realistic AUC ceiling:** the ~0.68–0.75 "sanity check" range is a heuristic synthesized across multiple published studies, not a hard benchmark — use it as a leakage smell-test threshold, not a target to hit or a pass/fail bar.
- **Proxy-fairness methodology precision:** the proxy-based disparate-impact check (state/region as a geography proxy) needs careful caveat language to avoid being misread as a real protected-class audit — flagged for a possible focused research pass during Phase 3 planning.
- **optbinning library freshness:** PyPI metadata shows a low `requires_python` floor (MEDIUM confidence per STACK.md) suggesting infrequent updates — verify current CHANGELOG activity if the WOE-scorecard baseline (optional differentiator) is pursued.

## Sources

### Primary (HIGH confidence)
- https://pypi.org/project/xgboost/, /scikit-learn/, /shap/, /gradio/, /pandas/, /numpy/ — version and `requires_python` metadata, verified 2026-07-08
- https://xgboost.readthedocs.io/en/latest/tutorials/saving_model.html — official guidance against pickling XGBoost models
- https://github.com/slundberg/shap/issues/899 — official confirmation TreeExplainer does not support `CalibratedClassifierCV`
- https://huggingface.co/docs/hub/en/spaces-sdks-gradio, https://huggingface.co/docs/hub/storage-limits — HF Spaces deployment mechanics and free-tier resource limits
- https://cookiecutter-data-science.drivendata.org/ — canonical ML repo layout reference
- https://www.consumerfinance.gov/compliance/circulars/circular-2022-03-... — CFPB adverse-action requirements for complex-algorithm credit decisions
- scikit-learn official docs: ColumnTransformer, Pipelines and composite estimators

### Secondary (MEDIUM confidence)
- GitHub repos MohamedGamal04/CreditLens, shashi-hue/loan-default-risk-system, JensBender/loan-default-prediction, allmeidaapedro/Lending-Club-Credit-Scoring, tysonpond/lending-club-risk, elsalmi/LendingClub — comparable-project feature/architecture/leakage-column patterns
- Multiple independent Lending Club leakage-pattern write-ups (scholarworks.calstate.edu, nycdatascience.com, rstudio-pubs) — general leakage pattern cross-verified, exact column list vintage-dependent
- Law-firm/compliance secondary sources on CFPB Circular 2023-03 and ECOA/Reg B specificity requirements

### Tertiary (LOW confidence)
- Cross-referenced published Lending Club PD study AUC/Gini ranges (~0.68–0.75) — heuristic sanity check, not a verified single-source benchmark

---
*Research completed: 2026-07-08*
*Ready for roadmap: yes*
