# Feature Research

**Domain:** Explainable credit-underwriting / PD-scoring portfolio project (fintech interview artifact)
**Researched:** 2026-07-08
**Confidence:** MEDIUM-HIGH (modeling/eval/repo norms verified against comparable public repos + official CFPB guidance; fair-lending specifics carry an important data-availability caveat noted below)

## Feature Landscape

Features are grouped by the six domains requested, then rolled up into the standard Table Stakes / Differentiators / Anti-Features tables (with a `Category` column) so the structure matches downstream requirements format.

### Domain summary

1. **Modeling** — PD score, threshold, calibration, segment cutoffs
2. **Explainability** — global/local SHAP, adverse-action reason codes, plain language
3. **Evaluation** — AUC, KS, precision/recall, calibration, confusion matrix, cost/expected-loss framing
4. **Fair-lending** — disparate-impact awareness, approval-rate parity, ECOA/Reg B posture
5. **Demo/UX** — Gradio inputs, score gauge, SHAP visuals, example applicants
6. **Repo-credibility** — README metrics, tests, reproducibility, model card, data provenance

---

### Table Stakes (Users Expect These)

Missing these = the project reads as a toy notebook, not a credible underwriting artifact. All comparable public repos found (CreditLens, shashi-hue/loan-default-risk-system, JensBender/loan-default-prediction) include these.

| Feature | Category | Why Expected | Complexity | Notes |
|---------|----------|--------------|------------|-------|
| PD score output (0–1 probability) | Modeling | Core output of any credit model; everything else hangs off it | LOW | XGBoost/LightGBM `predict_proba` |
| Single global approve/decline threshold | Modeling | Underwriters think in cutoffs, not raw probabilities | LOW | Depends on PD score |
| Probability calibration (isotonic or Platt) | Modeling | Raw GBM probabilities are notoriously mis-calibrated; needed for any "expected loss" or "bad rate" claim to be honest | MEDIUM | Every comparable repo found does this (CreditLens: ECE 0.331→0.002 post-calibration) |
| Global SHAP importance (bar/beeswarm) | Explainability | Baseline "what drives the model" story every reviewer expects | LOW | `shap.TreeExplainer` on GBM is fast, exact |
| Per-decision (local) SHAP explanation | Explainability | This IS the project's core value per PROJECT.md — a score with no per-applicant "why" is not defensible to an underwriter | LOW-MEDIUM | TreeExplainer supports both global and local for free |
| Adverse-action-style reason codes (top-N negative SHAP → borrower-readable reason) | Explainability | Explicit PROJECT.md requirement; without it, "fair-lending story" has no artifact — rare in generic portfolio repos but table stakes *for this project's positioning* | MEDIUM | Requires a feature→reason-code dictionary (see Differentiators) |
| Plain-language explanation sentences | Explainability | Interviewer (non-technical or time-constrained) needs the "why" in one sentence, not a SHAP array | LOW-MEDIUM | Template strings keyed to feature + direction |
| AUC-ROC | Evaluation | Universal discrimination metric; its absence reads as amateur | LOW | sklearn one-liner |
| KS statistic | Evaluation | Industry-standard for credit scoring specifically (not common ML metric) — its presence signals domain fluency to a lending audience | LOW-MEDIUM | Max separation of good/bad score CDFs; 0.3–0.7 typical acceptable range, <0.2 weak, >0.8 suspect overfit |
| Precision/recall/F1 at chosen threshold | Evaluation | Standard classifier reporting | LOW | |
| Calibration curve (reliability diagram) | Evaluation | Proves the probability calibration claim visually | LOW-MEDIUM | Depends on Modeling calibration feature |
| Confusion matrix at threshold | Evaluation | Ties threshold choice to concrete approve/decline counts | LOW | |
| ECOA / Reg B explainer in docs (up to 4 principal reasons, adverse-action notice content requirements) | Fair-lending | Explicit PROJECT.md requirement; CFPB Circular 2022-03 states "too complex to explain" is not a valid excuse — documenting this posture is what proves regulatory literacy | LOW | Pure documentation, no code — cheap, high credibility |
| Explicit disclosure of protected-class data limitation | Fair-lending | Lending Club's public dataset has **no** race/ethnicity/sex/age fields — the honest, credible move is to state this plainly rather than silently omit or (worse) fabricate proxies | LOW | See Anti-Features — do not invent protected-class labels |
| Gradio form with deal/applicant parameter inputs | Demo/UX | An interviewer must be able to type in a scenario and get a score — this is the whole point of the HF Space | LOW-MEDIUM | Income, DTI, loan amount/term, purpose, grade, employment length, home ownership, etc. |
| Live score + approve/decline verdict | Demo/UX | Immediate, visible payoff for any input | LOW | |
| Top-3 plain-language reasons in the demo | Demo/UX | Mirrors the adverse-action reason-code feature; without it the demo is "just a number" | LOW | Depends on Explainability reason-code work |
| README with metrics table | Repo-credibility | First thing a technical reviewer checks; absence signals unfinished work | LOW | AUC, KS, precision/recall, calibration all in one table |
| Reproducible training script/pipeline | Repo-credibility | "Trust me, it works" is not credible without a runnable path | LOW-MEDIUM | Single `python train.py` or numbered notebooks that produce the shipped model |
| Data provenance section (source, license, date pulled, known biases) | Repo-credibility | Basic scientific hygiene; also the natural place to disclose the protected-class-field gap | LOW | |
| Unit tests (schema validation, threshold logic, reason-code mapping) | Repo-credibility | PROJECT.md explicitly calls for tests; distinguishes an engineering deliverable from a notebook dump | LOW-MEDIUM | Doesn't need to be exhaustive — a handful of meaningful tests beats 100% coverage theater |
| Model card (intended use, training data, metrics, limitations, ethical considerations) | Repo-credibility | HF Spaces natively render `README.md` front matter as a model card — near-zero marginal cost given metrics/data-provenance content already exists; increasingly expected for any regulated-domain ML repo | LOW-MEDIUM | Google/HF Model Card schema is well-established; mostly assembly of content already produced elsewhere |
| LICENSE + "not for production use / demonstration only" disclaimer | Repo-credibility | Protects against the project being mistaken for real underwriting advice; also a maturity/liability-awareness signal | LOW | |

---

### Differentiators (Competitive Advantage)

These are where DealScope can look meaningfully better than the typical "Lending Club + XGBoost + SHAP" portfolio repo, and where it should specifically echo CREDDnet's stated values (fairness, transparency, default reduction, risk-mitigation background).

| Feature | Category | Value Proposition | Complexity | Notes |
|---------|----------|-------------------|------------|-------|
| Reason-code dictionary mapping features → ECOA-style regulatory categories (e.g., "high DTI" → "Excessive obligations in relation to income") | Explainability | Most portfolio repos stop at "SHAP shows feature X mattered." A structured, regulator-shaped mapping is what a real adverse-action notice needs — very few public repos do this | MEDIUM | Feeds both the reason-code table-stakes feature and the demo's adverse-action preview |
| Adverse-action notice preview (formatted like a real denial letter, with the top-4 reasons) | Demo/UX | Turns an abstract "explainability" claim into a tangible compliance artifact an underwriter/interviewer instantly recognizes | LOW-MEDIUM | Depends on reason-code dictionary |
| Monotonic constraints on the GBM (e.g., risk must not decrease as DTI increases) | Modeling | Directly addresses the CFPB/industry concern that black-box GBMs can learn nonsensical, indefensible directional relationships; a defensible modeling choice per current fair-lending guidance (monotonic GBM or constrained GAM are called out as the credible middle ground between logistic regression and unconstrained deep models) | MEDIUM | XGBoost supports `monotone_constraints` natively — near-free once feature relationships are documented |
| Business-cost / expected-loss ($ framing) — e.g. "at this threshold, expected portfolio loss = $X per 1,000 loans" | Evaluation | Speaks directly to founder's risk-mitigation/cash-flow background and CREDD's IRR-target framing; most portfolio repos stop at bad-rate %, not $ | MEDIUM | Depends on calibrated probabilities + a loss-given-default assumption |
| Profit/cost-optimized threshold (vs. default 0.5 or arbitrary bad-rate target) | Evaluation | Shows the threshold was chosen for a business reason, not a metric-maximizing reflex — matches comparable repos (shashi-hue targets 10% bad rate / 49% approval) but framed as $ tradeoff | MEDIUM-HIGH | Depends on business-cost framing |
| Gains/lift chart with decile analysis | Evaluation | Concrete, visual "riskiest 10% of applicants capture Nx the base default rate" story — used in CreditLens (3.3x) as a headline stat | LOW-MEDIUM | |
| Temporal (vintage-based) train/test split instead of random split | Evaluation | Lending Club spans 2007–2018; a random split leaks future information and is a known rookie mistake — a walk-forward split signals real underwriting/vintage-risk awareness | MEDIUM | Slightly reduces measured AUC vs. random split — document why that's more honest |
| Segment-specific cutoffs (e.g., threshold varies by loan grade or purpose) | Modeling | Mirrors real risk-based pricing/tiering (echoes CREDD's deal-tiering model) rather than one-size-fits-all cutoff | MEDIUM | Needs the global threshold established first |
| Proxy-based approval-rate parity check across non-protected but geography/segment proxies (state, zip3-derived region), with explicit "illustrative methodology, not a true protected-class audit" caveat | Fair-lending | Demonstrates knowledge of the 80%/four-fifths adverse-impact-ratio methodology and geographic-proxy redlining risk without fabricating data that doesn't exist — this is the single feature most aligned with the founder's stated fairness values | MEDIUM-HIGH | Must be paired with the data-limitation disclosure (table stakes) to avoid overclaiming |
| Feature-selection audit disclosing exclusion/justification of redlining-risk proxies (e.g., zip code, address state) | Fair-lending | Shows deliberate fair-lending-aware feature engineering, not just after-the-fact testing | LOW-MEDIUM | Documentation-heavy, low code cost |
| Counterfactual "what would change the decision" (e.g., "if DTI were 28% instead of 35%, this applicant would be approved") | Explainability + Demo/UX | Very strong interview showpiece — turns explainability from descriptive to actionable/recourse-oriented, which is where regulatory thinking (and CREDD's "empowering borrowers" framing) is heading | MEDIUM-HIGH | Depends on SHAP explainer + fast inference (cheap with XGBoost); simplest version = grid-search one feature at a time |
| Pre-loaded example applicants (clear-approve, clear-decline, borderline) | Demo/UX | Removes live-demo risk (interviewer doesn't have to invent plausible inputs) and lets you narrate three distinct SHAP stories | LOW | High ROI for interview reliability |
| Baseline model comparison (logistic regression vs. XGBoost) documented in README/notebook | Modeling | Shows rigor — GBM chosen because it outperforms/complements the interpretable baseline, not by default | LOW | Keep out of the live demo UI (see Anti-Features) |
| PSI (population stability index) drift-monitoring notebook/section | Evaluation | Signals "I understand models decay in production," a level above typical static portfolio repos | MEDIUM | Best framed as a "productionization roadmap" artifact rather than live-monitored infra |
| GitHub Actions CI (lint + tests on push) | Repo-credibility | Small effort, clear "this isn't just a notebook" signal | LOW-MEDIUM | Depends on tests existing |
| Architecture/pipeline diagram in README | Repo-credibility | Fast visual credibility, low cost | LOW | |

---

### Anti-Features (Commonly Requested, Often Problematic)

| Feature | Category | Why Requested | Why Problematic | Alternative |
|---------|----------|----------------|------------------|-------------|
| Fabricated/synthesized protected-class labels (race, sex) layered onto Lending Club data to run a "real" disparate-impact test | Fair-lending | Tempting because a numeric adverse-impact-ratio table looks rigorous and is a common tutorial pattern | Lending Club's public dataset does not include these fields; inventing them and presenting resulting numbers as fairness evidence is scientifically dishonest and legally risky messaging — the opposite of the "truth and fairness" value this project is trying to demonstrate | Proxy-based methodology demo (state/region) with an explicit, prominent caveat that it is illustrative only, plus a written explanation of what a true audit would require with real protected-class data |
| Full Fairlearn bias-mitigation pipeline (reweighing, equalized-odds post-processing) on top of proxy labels | Fair-lending | Looks impressively "complete" and mirrors some public repos (e.g. CreditLens) | Mitigating bias against labels that aren't real protected classes produces a number that means nothing and can't be defended if questioned in an interview | Document the *methodology* and cite the library; defer actual mitigation to "future work with real protected-class data" in the README |
| Explaining a surrogate/interpretable stand-in model while the production decision comes from the black-box GBM | Explainability | Common shortcut when SHAP-on-GBM feels slow or complex | Explicitly flagged by CFPB guidance discussion as a pitfall: the model that decides must be the model that explains, or the reasons given are not the real reasons | Use `TreeExplainer` directly on the deployed XGBoost model — it's fast and exact, no surrogate needed |
| Model/segment comparison toggle inside the live Gradio demo | Demo/UX | Feels like it showcases more rigor ("look, I built 3 models") | Clutters the interview-critical UI, increases surface area for live-demo bugs, and dilutes the one clean story (score → reasons → decision) the demo should tell | Keep baseline-vs-XGBoost comparison in the README/notebooks; demo ships one production model |
| User accounts, auth, persistence/database backend for the demo | Demo/UX | "Feels more like a real product" | Zero interview value, meaningful infra/security surface for a project explicitly scoped as a demonstration (PROJECT.md: not a deployed system) | Stateless Gradio Space; each session is independent |
| Real-time monitoring/alerting/logging infrastructure wired into the live HF Space | Repo-credibility | Signals "production-grade" | Over-engineering for a portfolio artifact; HF free-tier Spaces aren't the right place for this anyway | Describe a monitoring/drift-detection plan (PSI, retraining cadence) in the README as a "path to production" section instead of building it |
| Deep-learning / LLM-based underwriting model | Modeling | Trendy, could seem more "cutting edge" | Already excluded in PROJECT.md — kills native tree-based SHAP explainability (the core value prop), slower, worse fit for tabular Lending Club data, harder to defend to a fair-lending-literate founder | Gradient-boosted trees (XGBoost/LightGBM) with monotonic constraints |
| SHAP interaction values / full dependence-plot gallery for every feature pair | Explainability | Looks thorough, SHAP library makes it easy to generate | High compute/complexity for marginal storytelling value in an interview context; risk of drowning the core "top-3 reasons" narrative in exhaustive plots | Ship 1–2 illustrative dependence plots for the most interesting nonlinear relationship (e.g., DTI) in a notebook, not the main demo |
| Chasing 100% test coverage / elaborate commit-history theater | Repo-credibility | "More tests/commits = more credible" | Diminishing returns; time better spent on the explainability/fair-lending differentiators that actually match the interview's purpose | A focused set of meaningful tests (data schema, threshold logic, reason-code mapping) is sufficient |

---

## Feature Dependencies

```
[Trained PD model (XGBoost, calibrated)]
    └──requires──> [Lending Club data pipeline + train/test split (temporal)]

[Global approve/decline threshold]
    └──requires──> [PD score output]

[Calibration curve]
    └──requires──> [Probability calibration]
                       └──requires──> [PD score output]

[Per-decision SHAP explanation]
    └──requires──> [Trained PD model (tree-based, for TreeExplainer)]

[Adverse-action reason codes]
    └──requires──> [Per-decision SHAP explanation]
    └──requires──> [Reason-code dictionary (feature → Reg B category)]

[Plain-language explanation sentences]
    └──requires──> [Reason-code dictionary]

[Adverse-action notice preview (demo)]
    └──requires──> [Adverse-action reason codes]

[Counterfactual "what changes the decision"]
    └──requires──> [Per-decision SHAP explanation]
    └──requires──> [Fast model inference (XGBoost — already satisfied)]

[Business-cost / expected-loss framing]
    └──requires──> [Probability calibration]
    └──requires──> [Confusion matrix at threshold]

[Profit-optimized threshold]
    └──requires──> [Business-cost / expected-loss framing]

[Segment-specific cutoffs]
    └──requires──> [Global approve/decline threshold]

[Proxy-based approval-rate parity check]
    └──requires──> [Explicit protected-class data-limitation disclosure]  (must precede, not follow)

[Gradio demo: score gauge + verdict + SHAP waterfall + reasons]
    └──requires──> [Trained PD model]
    └──requires──> [Per-decision SHAP explanation]
    └──requires──> [Reason-code dictionary / plain-language sentences]

[CI (GitHub Actions)]
    └──requires──> [Unit tests]

[Model card]
    └──requires──> [Evaluation metrics finalized]
    └──requires──> [Data provenance section]
    └──requires──> [Fair-lending disclosure section]

[Monotonic constraints] ──enhances──> [Fair-lending defensibility of Modeling]
[Temporal train/test split] ──enhances──> [Evaluation credibility, avoids leakage]
[Fabricated protected-class labels] ──conflicts──> [Project's core "truth and fairness" value] — do not build
```

### Dependency Notes

- **Adverse-action reason codes require the reason-code dictionary before they require SHAP polish:** build the feature→Reg-B-category mapping early since it also feeds plain-language explanations and the demo's adverse-action preview. It's a documentation/data-structure task, not a modeling task — cheap to front-load.
- **Business-cost framing requires calibration first:** an expected-loss dollar figure computed from mis-calibrated probabilities is misleading and would undercut the project's credibility if an interviewer checks the math.
- **Proxy-based fairness check must be preceded by the data-limitation disclosure, not follow it:** presenting a parity table before explaining "Lending Club has no protected-class fields, this uses geographic proxies as an illustration of methodology" risks the number being read (or misquoted) as a real fairness audit.
- **Temporal split conflicts with maximizing headline AUC:** a random split will likely produce a higher, less honest AUC than a vintage-based split. Choose the temporal split anyway and explain the tradeoff in the README — it's a credibility differentiator, not a metrics-maximization choice.
- **Counterfactual explanations and the "what-if" demo slider share the same dependency chain** (SHAP explainer + fast inference) — worth building as one unit once the core per-decision SHAP path exists.

---

## MVP Definition

### Launch With (v1) — interview-ready

- [ ] Calibrated XGBoost PD model with a single global threshold, temporal train/test split — core deliverable
- [ ] Global + per-decision SHAP (TreeExplainer on the actual deployed model, not a surrogate)
- [ ] Reason-code dictionary + adverse-action-style top-3/top-4 plain-language reasons
- [ ] Core evaluation suite: AUC, KS, precision/recall, confusion matrix, calibration curve — all in a README metrics table
- [ ] ECOA/Reg B posture doc + explicit protected-class data-limitation disclosure — required for the fair-lending story to be honest
- [ ] Gradio demo: applicant input form, score + verdict, SHAP waterfall visual, plain-language reasons, 3 pre-loaded example applicants
- [ ] README with metrics table, model card (HF front matter), data provenance, reproducible `train.py`, tests, LICENSE

### Add After Validation (v1.x) — if v1 lands well and time remains

- [ ] Business-cost / expected-loss $ framing + profit-optimized threshold — trigger: v1 core metrics are solid and there's time to build the narrative CREDD will care about most
- [ ] Gains/lift decile chart — trigger: want an extra visual for README "Key Results"
- [ ] Monotonic constraints on the GBM — trigger: want the strongest possible fair-lending modeling defense
- [ ] Adverse-action notice formatted preview in the demo — trigger: want an extra tangible compliance artifact
- [ ] Counterfactual "what-if" slider in the demo — trigger: want the strongest interview showpiece
- [ ] Proxy-based approval-rate parity check (with caveats) — trigger: fair-lending story needs a second concrete artifact beyond the docs
- [ ] Segment-specific cutoffs — trigger: want to echo CREDD's deal-tiering model explicitly
- [ ] GitHub Actions CI — trigger: repo polish pass before sharing the link

### Future Consideration (v2+) — defer

- [ ] Batch CSV portfolio-level scoring UI — defer: not needed for a single-applicant interview narrative
- [ ] PSI drift-monitoring dashboard — defer: describe as roadmap item in README instead of building
- [ ] Full Fairlearn mitigation pipeline on real (not proxy) protected-class data — defer: requires data this project doesn't have
- [ ] Docker containerization — defer: HF Spaces builds directly from `requirements.txt`; only worth it if reproducibility questions come up
- [ ] SHAP interaction/dependence plot gallery — defer: one illustrative plot in a notebook is enough

---

## Feature Prioritization Matrix

| Feature | User Value | Implementation Cost | Priority |
|---------|------------|----------------------|----------|
| Calibrated PD model + threshold | HIGH | MEDIUM | P1 |
| Per-decision SHAP + reason codes | HIGH | MEDIUM | P1 |
| Core eval suite (AUC/KS/precision-recall/calibration/confusion matrix) | HIGH | LOW | P1 |
| ECOA/Reg B doc + data-limitation disclosure | HIGH | LOW | P1 |
| Gradio demo (form, gauge, verdict, SHAP waterfall, reasons, examples) | HIGH | MEDIUM | P1 |
| README + model card + data provenance + tests | HIGH | LOW-MEDIUM | P1 |
| Business-cost / expected-loss framing | HIGH | MEDIUM | P2 |
| Monotonic constraints | MEDIUM-HIGH | MEDIUM | P2 |
| Proxy-based approval-rate parity check (caveated) | HIGH | MEDIUM-HIGH | P2 |
| Counterfactual "what-if" | HIGH | MEDIUM-HIGH | P2 |
| Adverse-action notice preview | MEDIUM | LOW-MEDIUM | P2 |
| Segment-specific cutoffs | MEDIUM | MEDIUM | P3 |
| Gains/lift decile chart | MEDIUM | LOW-MEDIUM | P2 |
| GitHub Actions CI | LOW-MEDIUM | LOW-MEDIUM | P3 |
| PSI drift monitoring | LOW-MEDIUM | MEDIUM | P3 |
| Batch CSV scoring UI | LOW | MEDIUM | P3 |
| Docker containerization | LOW | MEDIUM | P3 |
| Full protected-class bias-mitigation pipeline | N/A — do not build | HIGH | Excluded |

**Priority key:**
- P1: Must have for the interview-ready v1
- P2: Should have, strongest ROI additions once P1 is solid
- P3: Nice to have, only if time remains

## Competitor / Comparable-Project Feature Analysis

| Feature | CreditLens (MohamedGamal04) | shashi-hue/loan-default-risk-system | DealScope Approach |
|---------|------------------------------|--------------------------------------|---------------------|
| Model(s) | 6 models incl. stacking ensemble | XGBoost + Optuna tuning | Single well-tuned XGBoost (LR baseline documented, not shipped in demo) — favors depth over breadth given interview time budget |
| Calibration | Isotonic, reports ECE before/after | Isotonic | Isotonic, reported in calibration curve |
| Explainability | Real SHAP per model type | Global + local SHAP | Global + local SHAP + reason-code dictionary + plain language (deeper than either comparable repo) |
| Fairness | Disparate-impact (80% rule) + equal opportunity across gender/age/region (their data supports these fields) | Not emphasized | Proxy-based (state/region) parity check with explicit caveat — LC data lacks true protected-class fields, unlike the dataset CreditLens uses |
| Business framing | Not emphasized | Bad-rate target (10%) / approval-rate tradeoff | Bad-rate/approval tradeoff **plus** $ expected-loss framing, aimed at CREDD's IRR/fund-performance framing |
| Demo | FastAPI + React | Streamlit dashboard | Gradio on Hugging Face Space (per PROJECT.md), with adverse-action notice preview and example applicants as differentiators neither comparable repo has |
| Monitoring | PSI drift detection | Not emphasized | Documented as roadmap item (v2+), not built for v1 |
| Regulatory docs | Not emphasized | "Ethical considerations" section | ECOA/Reg B explainer + adverse-action posture is the explicit centerpiece, matching CREDDnet's fairness/transparency positioning |

## Sources

- CFPB Circular 2022-03 — Adverse action notification requirements for credit decisions based on complex algorithms: https://www.consumerfinance.gov/compliance/circulars/circular-2022-03-adverse-action-notification-requirements-in-connection-with-credit-decisions-based-on-complex-algorithms/ (confirms: "too complex to explain" is not a valid excuse; up to 4 principal reasons required)
- CFPB Innovation Spotlight — Providing adverse action notices when using AI/ML models: https://www.consumerfinance.gov/about-us/blog/innovation-spotlight-providing-adverse-action-notices-when-using-ai-ml-models/
- Sei AI — Adverse Action Notices for AI Credit Decisions: An ECOA Reg B Playbook: https://www.seiright.com/blog/adverse-action-notices-ai-credit-decisions-ecoa-reg-b (reason-code dictionary pattern; "explain the deciding model, not a surrogate" pitfall)
- GitHub — MohamedGamal04/CreditLens: https://github.com/MohamedGamal04/CreditLens (comparable end-to-end fairness-audited credit risk repo)
- GitHub — shashi-hue/loan-default-risk-system: https://github.com/shashi-hue/loan-default-risk-system (comparable Lending Club + XGBoost + SHAP + business-threshold repo)
- GitHub — JensBender/loan-default-prediction: https://github.com/JensBender/loan-default-prediction (Gradio + Hugging Face Spaces deployment pattern)
- GitHub — Folarinosuolale/german-credit-risk: https://github.com/Folarinosuolale/german-credit-risk (Fairlearn disparate-impact pattern on a dataset that does have protected-class-adjacent fields)
- Towards Data Science — The Kolmogorov-Smirnov Statistic, Explained: Measuring Model Power in Credit Risk Modeling: https://towardsdatascience.com/kolmogorov-smirnov-statistic-explained-measuring-model-power-in-credit-risk-modeling/ (KS 0.3–0.7 typical acceptable range)
- SHAP official docs — waterfall plot: https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/waterfall.html
- Hugging Face Spaces — gradio/xgboost-income-prediction-with-explainability: https://huggingface.co/spaces/gradio/xgboost-income-prediction-with-explainability (reference pattern for XGBoost + explainability in a Gradio Space)

---
*Feature research for: explainable credit-underwriting PD-scoring portfolio project (DealScope)*
*Researched: 2026-07-08*
