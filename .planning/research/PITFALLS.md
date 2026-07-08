> **Note on template shape:** The requested question spans seven distinct pitfall categories (leakage, target definition, fair-lending, evaluation, SHAP misuse, demo/deploy, credibility). To keep this actionable for roadmap planning, "Critical Pitfalls" below covers the ones that can silently produce a *wrong or indefensible model* (leakage, target definition, fair lending, evaluation, SHAP misuse — these would embarrass the project in front of an underwriting team). Demo/deploy and credibility issues are folded into the supporting tables (Technical Debt, Performance Traps, "Looks Done But Isn't", Recovery Strategies) since they are more about shipping polish than model correctness.

# Pitfalls Research: Explainable Credit-Underwriting PD Model (Lending Club)

**Domain:** Credit risk modeling / probability-of-default scoring / regulated-domain ML explainability
**Researched:** 2026-07-08
**Confidence:** HIGH (leakage columns and general ECOA/SHAP findings are well-documented and cross-verified across multiple independent sources; some Lending-Club-specific column lists vary slightly by dataset vintage/export — flagged MEDIUM where applicable)

## Critical Pitfalls

### Pitfall 1: Target Leakage via Post-Origination / Post-Decision Fields

**What goes wrong:**
Lending Club's public CSV export is a *loan servicing* table, not an *application* table — it contains both what was known at underwriting time (application-time features) and everything that happened afterward (loan performance). If a model is trained on the full column set, it will trivially achieve AUC in the high 0.90s–0.99+ by learning "the loan already defaulted" from fields that are direct or near-direct restatements of the outcome. This produces a demo that looks impressive but is scientifically fraudulent — and any underwriter with real risk-modeling experience will spot it immediately (it's the single most common mistake in every public Lending Club Kaggle notebook).

Confirmed leakage fields (from Lending Club's data dictionary and repeated ML post-mortems):
- **Direct outcome restatements:** `recoveries`, `collection_recovery_fee`, `total_pymnt`, `total_pymnt_inv`, `total_rec_prncp`, `total_rec_int`, `total_rec_late_fee`, `last_pymnt_d`, `last_pymnt_amnt`, `next_pymnt_d`, `out_prncp`, `out_prncp_inv`, `debt_settlement_flag`, `debt_settlement_flag_date`, `settlement_status`, `settlement_date`, `settlement_amount`, `settlement_percentage`, `settlement_term`, `hardship_flag`, `hardship_*` fields, `pymnt_plan`.
- **Post-issuance derived/administrative fields:** `last_credit_pull_d`, `total_pymnt`-derived ratios, `collections_12_mths_ex_med` if computed post-issue (verify vintage), `policy_code` (near-constant, usually harmless but check).
- **Subtler leakage — Lending Club's own decision variables:** `grade`, `sub_grade`, `int_rate` are *not* raw applicant data — they are Lending Club's own risk model's output, assigned as part of the origination decision. Using them as a predictor of default means "predicting default using another underwriter's decision," not underwriting from scratch. This is a milder leakage than payment fields (it doesn't hit 0.99 AUC) but it is still a critical credibility problem for this project specifically: the entire pitch is "we can underwrite independently," and using LC's grade/rate as an input undermines that claim even if it's not classic leakage. `funded_amnt` vs `loan_amnt` is a smaller version of the same issue — `funded_amnt_inv` (investor-funded amount) is set after investors commit, i.e., after decisioning; `loan_amnt` (amount requested) is applicant-time and safe.
- **Time-inconsistent fields:** `issue_d` is fine as a vintage/cohort marker but must never be used as a numeric feature implying causality; `earliest_cr_line` is fine (pre-application).

**Why it happens:**
The dataset is genuinely a "loan performance" table released for investors, not an "application" table released for model builders — it was never designed for this task. Tutorials and Kaggle kernels routinely `df.drop(columns=['id'])` and dump everything else into XGBoost, then report AUC 0.97+ without questioning why a PD model is "too good." The failure is invisible unless you deliberately audit column-by-column against "would this be known at the moment the underwriter says yes/no?"

**How to avoid:**
- Build the feature set with a hard rule: **a feature is eligible only if it would exist in Lending Club's system at the moment of the credit decision** (loan application submitted, before funding/servicing begins). Concretely: keep applicant/loan-request attributes (`loan_amnt`, `term`, `purpose`, `emp_title`/`emp_length`, `home_ownership`, `annual_inc`, `verification_status`, `dti`, `delinq_2yrs`, `inq_last_6mths`, `open_acc`, `pub_rec`, `revol_bal`, `revol_util`, `total_acc`, `earliest_cr_line`, `fico_range_low/high` at origination, `addr_state`/`zip3` — with fair-lending caveats, see Pitfall 3) and credit-bureau-style attributes captured at application time.
- Explicitly exclude `grade`, `sub_grade`, `int_rate` from the primary "independent underwriting" model — or, if included at all, do so only in a clearly labeled *secondary/comparison* experiment ("how much of LC's own grade is explained by raw applicant data") never in the headline PD model. This is a stronger stance than most Kaggle notebooks take and is a differentiator worth stating explicitly in the README.
- Write a `FEATURE_MANIFEST.md` or code-level allowlist (not a denylist) — allowlisting is safer than denylisting because new/renamed columns in the CSV won't silently leak through.
- Sanity check: after building the clean feature set, if AUC is still above ~0.85–0.90, re-audit for leakage before trusting it. Realistic PD models on data of this richness typically land AUC ≈ 0.68–0.73, Gini ≈ 0.35–0.45 (multiple published Lending Club PD studies converge here) — MEDIUM confidence, published range varies 0.65–0.75 depending on feature engineering and default definition.
- Add an automated leakage test: assert that no feature has single-variable AUC > ~0.95 against the target (near-perfect single-feature separation is a leakage smell).

**Warning signs:**
- AUC > 0.90 on a first pass with minimal tuning.
- A single feature dominates SHAP summary plot with implausibly large magnitude (e.g., `total_pymnt`, `recoveries`, `last_pymnt_amnt` at the top).
- Feature importance list contains any field with "pymnt," "recover," "settlement," "hardship," "collection," or "last_" in the name.
- Model performs *worse* when restricted to origination-time-only features than the "kitchen sink" version — that gap itself is diagnostic of how much leakage was present.

**Phase to address:**
Data/feature engineering phase (before any modeling). This must be phase 1 or the first sub-step of the modeling phase — every downstream phase (training, evaluation, SHAP, demo) inherits this decision, so it cannot be fixed cheaply later. Include an explicit "leakage audit" checkpoint/test before advancing to model training.

---

### Pitfall 2: Target Definition — `loan_status` Mapping, In-Progress Loans, and Class Imbalance

**What goes wrong:**
Naively mapping `loan_status` to a binary target without care produces one of several failure modes: (a) including "Current" or "In Grace Period" loans as either class corrupts the label (their true outcome is unknown — this is a *right-censoring* problem, not a binary classification problem), (b) treating "Late (16-30 days)" / "Late (31-120 days)" ambiguously, (c) ignoring that "Fully Paid" early-terminated loans (e.g., paid off in 3 months on a 36-month term) are not equivalent to a loan that survived to full term, (d) not addressing that Lending Club's default rate is ~15-20% depending on vintage, creating class imbalance that inflates naive accuracy while accuracy-optimizing models degenerate to "always predict Fully Paid."

**Why it happens:**
`loan_status` has 7-9 category values across CSV vintages (`Fully Paid`, `Charged Off`, `Default`, `Current`, `In Grace Period`, `Late (16-30 days)`, `Late (31-120 days)`, `Issued`), and tutorials often do a lazy `.map({'Fully Paid': 0, 'Charged Off': 1})` and `.dropna()`, which silently drops "Current" loans — sounds fine, but if done carelessly it can also drop legitimately resolved loans with unexpected status strings, or keep ambiguous ones, without anyone checking the resulting class balance or cohort composition.

**How to avoid:**
- Define the target explicitly and document it: `bad = 1` for `Charged Off` and `Default`; `good = 0` for `Fully Paid`. This is the standard, defensible convention (aligns with how LC itself and most published studies define default).
- Exclude fully in-progress loans (`Current`, `Issued`, `In Grace Period`) from training/evaluation — their outcome is not yet resolved (right-censored), and including them as "good" biases the model toward under-predicting risk on loans that simply haven't had time to fail yet.
- Handle `Late (16-30 days)` / `Late (31-120 days)` as a judgment call — the defensible move is to exclude them too (ambiguous/unresolved) or treat severely late (31-120) as a leading indicator of default in a separate sensitivity analysis, but not silently fold them into either class.
- Restrict the training/eval population to a **seasoned cohort**: loans issued far enough in the past that they've had time to reach maturity (e.g., 36-month loans issued 3+ years before the data snapshot, 60-month loans issued 5+ years before). This avoids survivorship bias from recent vintages that haven't had time to default yet — a subtle version of Pitfall 2 that's easy to miss even after correctly filtering `loan_status`.
- For class imbalance (~15-20% bad rate is a moderate, not severe, imbalance — do not over-engineer): prefer class-weighting (`scale_pos_weight` in XGBoost) or threshold tuning over synthetic oversampling (SMOTE on tabular credit data with mixed categorical/numeric features is a known source of unrealistic synthetic borrowers — avoid it unless specifically justified). Report metrics that aren't fooled by imbalance: AUC, KS statistic, precision-recall AUC, and calibration — not raw accuracy.
- State the final target definition and cohort filter explicitly and prominently in the README/model card — an underwriter will ask "how did you define default?" in the first two minutes, and a crisp, correct answer is itself a credibility signal.

**Warning signs:**
- Training set includes `Current` loans labeled as non-default.
- Reported accuracy is high (~85%+) but AUC/recall on the minority class is mediocre — classic imbalance-masking.
- No mention anywhere of cohort/seasoning filter — reviewer can't tell if recent (unresolved) loans contaminated the label.
- Class balance isn't reported in the README at all.

**Phase to address:**
Data/target-definition phase, immediately after leakage audit and before train/test split design (Pitfall 4 depends on this). Should produce a short, explicit "Target Definition" section that is testable (a unit test asserting no `Current`/`Issued` rows remain in the modeling table).

---

### Pitfall 3: Fair-Lending / Prohibited-Basis and Proxy-Variable Traps

**What goes wrong:**
Two distinct failure modes get conflated in fair-lending work, and getting them backwards is a serious credibility risk in front of a regulated-lending audience:
1. **Using a prohibited-basis or proxy variable as a model *input*.** ECOA (Reg B) prohibits using race, color, religion, national origin, sex, marital status, or age (with narrow exceptions) as a factor in a credit decision. Lending Club's `zip_code`/`addr_state` are classic **redlining-adjacent proxies** — zip code correlates with race/ethnicity via historical residential segregation, and using it as a raw numeric/categorical feature risks the model reconstructing a race proxy even without ever seeing race directly. `emp_title` (free text) can leak inferred demographic signal too (occupation-based proxies). Including these carelessly, even "because they improved AUC," is the single most damaging mistake this project could make in front of a fair-lending-conscious fintech founder.
2. **Confusing "using race as an input" with "measuring disparate impact using race."** These are opposite operations: it is *illegal/inappropriate* to feed protected-class data into the model as a predictor, but it is *industry best practice and often necessary* to use protected-class data (or proxies, or a Bayesian surname/geography proxy like BISG) *after the fact*, held out of the model, purely to audit the model's outputs for disparate impact across groups. A project that does neither monitoring nor is honestly candid that it skipped monitoring reads as either legally naive or performative.

**Why it happens:**
Public datasets like Lending Club are attractive because they have rich geographic fields (`zip_code`, `addr_state`) that improve raw predictive power (regional macroeconomic conditions genuinely affect default rates) — so there's real modeling temptation to include them, and most public tutorials do include zip3/state with zero discussion of the fair-lending implications. Because Lending Club data has no race/ethnicity field, many builders assume "no protected data present = no fair-lending risk," which is exactly backward — the absence of the direct protected attribute is what makes proxy-variable risk *harder to see*, not absent.

**How to avoid:**
- Do not use `zip_code` (3-digit or 5-digit) as a raw categorical/target-encoded feature in the primary model. If geography is used at all, use it transparently and cautiously — e.g., a coarse, documented macroeconomic overlay (state-level unemployment rate at time of origination) rather than raw zip, and explicitly discuss in the model card why this is lower-risk than a raw zip dummy/frequency encoding (macro rate is an economic signal, not a population-composition proxy).
- Exclude `emp_title` (raw free text) from the model, or if used, restrict to a small, reviewed allowlist of normalized occupation categories with a documented rationale — free text is an easy accidental proxy channel (via NLP embeddings picking up demographic correlations).
- Be explicit in documentation about ECOA's enumerated prohibited bases (race, color, religion, national origin, sex, marital status, age, receipt of public assistance income, good-faith exercise of any right under the Consumer Credit Protection Act) and state plainly: **none of these are in the Lending Club dataset and none are used as inputs** — this sentence is nearly free to write and materially strengthens the fair-lending narrative.
- Add a **disparate-impact analysis as a distinct, separate artifact** from the model itself: construct a proxy for a protected class (e.g., a documented, clearly-labeled synthetic/proxy analysis using geography-based BISG-style proxying, or simply present this as "the kind of analysis a production deployment would require" if building a real proxy is out of scope) and show approval-rate / false-positive-rate parity across the proxy groups, computed *after* the model produces scores, never as a model input. Even a lightweight version (e.g., disparate impact ratio / adverse impact ratio, the "4/5ths rule" from EEOC guidance as commonly borrowed into fair-lending discussions) shown for one proxy dimension is far more credible than asserting fairness without evidence.
- Document the difference between **input fairness** (what predicts the score) and **output fairness** (whether the score's outcomes are equitable across groups) — conflating these in the README is the most common way even well-intentioned builders undermine their own fair-lending story.

**Warning signs:**
- `zip_code` or `addr_state` appears in the top-10 SHAP feature importance list without any accompanying discussion.
- The README claims "fair" or "unbiased" with no disparate-impact evidence attached — an assertion, not a demonstration.
- No mention anywhere of ECOA's actual prohibited-basis list, adverse action requirements (see Pitfall 5), or a monitoring plan — for this audience (an ex-Wall Street founder who explicitly cares about "truth and fairness"), a vague "we care about fairness" paragraph reads as less credible than a precise, technical, slightly critical one.

**Phase to address:**
Feature engineering phase (exclude proxy variables at the same time as the leakage audit in Pitfall 1 — both are "what goes into the model" decisions and should be resolved together) plus a dedicated fair-lending/bias-audit phase later (after model training, before/alongside the demo) that produces the disparate-impact analysis as its own deliverable.

---

### Pitfall 4: Evaluation Traps — Leaked-Feature AUC, Missing Calibration, Imbalance-Blind Metrics, Naive Random Split

**What goes wrong:**
Even with a clean feature set, evaluation methodology itself can silently reintroduce false confidence:
- **Random (row-wise) train/test split** on a time-series-like loan-performance dataset causes **temporal leakage**: loans from the same time period, same macro conditions, and sometimes the same borrower-adjacent cohort end up on both sides of the split, and the model implicitly "sees the future" (macro regime, underwriting-standard changes, Lending Club's own policy shifts over 2007-2018+) that a true production deployment would never have access to for genuinely new applicants. This inflates AUC relative to honest out-of-time performance.
- **AUC-only reporting.** AUC (discrimination) says nothing about whether predicted probabilities are trustworthy in absolute terms. A model can have excellent AUC and still be badly **miscalibrated** — e.g., predicting 40% PD when true default rate for that decile is 15%. For an underwriting audience, calibration is arguably more operationally relevant than AUC because thresholds/pricing depend on the actual probability being right, not just rank-ordering.
- **Ignoring class imbalance in metric choice** — accuracy, or even a bare confusion matrix at an arbitrary 0.5 threshold, is close to meaningless at a ~15-20% bad rate; threshold and metric choice must be deliberate (precision/recall at chosen operating points, KS statistic, PR-AUC alongside ROC-AUC).
- **No stability/discrimination-over-time check** — a model can look great in-sample and quietly degrade as macro conditions shift (e.g., trained pre-2015 data, tested post-2016 data with different rate environment) — not checking this makes the "underwriting readiness" claim weaker.

**Why it happens:**
`train_test_split(..., random_state=42)` is muscle memory for most practitioners and works fine for i.i.d. data, but loan performance data across a 10+ year window is not i.i.d. — it has strong cohort/vintage effects (interest rate regime, underwriting policy changes, 2008-2009 and 2020 macro shocks). Calibration is frequently skipped because tree ensembles (XGBoost) are known to produce reasonably well-ranked but not well-calibrated raw probabilities, and it's an extra step (Platt scaling / isotonic regression) that's easy to omit under time pressure.

**How to avoid:**
- Use a **time-aware (out-of-time) split**: train on loans issued in an earlier window (e.g., 2013-2016), validate/test on a strictly later window (e.g., 2017-2018), mirroring how the model would actually be used (predict on new applicants going forward). This is the single highest-credibility evaluation decision available and should be called out explicitly in the README ("we use an out-of-time split, not random split, because...").
- Report a full metrics suite, not just AUC: ROC-AUC, PR-AUC, KS statistic (standard in credit risk — max separation between cumulative good/bad distributions), and a **calibration plot / Brier score / reliability diagram** with predicted-vs-actual default rate by decile. Apply calibration (isotonic regression or Platt scaling on a held-out calibration set) if raw XGBoost probabilities are off, and show before/after.
- Choose and justify an operating threshold (or present a small set: e.g., "approve," "review," "decline" bands) rather than defaulting to 0.5 — 0.5 is almost never the right threshold on an imbalanced default-prediction problem, and picking it without justification signals inexperience to a risk-savvy reviewer.
- If feasible, show a simple **population stability / performance-over-vintage check** — even a single chart of AUC or bad-rate-by-decile computed separately per issue-year cohort demonstrates the kind of rigor that separates a portfolio project from a Kaggle notebook.

**Warning signs:**
- `train_test_split` with `shuffle=True` (default) on the full dataset with no `issue_d`-based ordering.
- Only one metric (AUC or accuracy) reported anywhere in the README/model card.
- No calibration plot, no mention of Platt/isotonic scaling, no Brier score.
- Threshold hardcoded at 0.5 with no discussion.

**Phase to address:**
Evaluation phase, directly after training — but the *split strategy* must be decided during data-preparation/feature-engineering (Pitfall 1-2 phase) since it determines how train/test tables are constructed, not bolted on afterward.

---

### Pitfall 5: SHAP Misuse — Causal Misreading, TreeExplainer Correlated-Feature Distortion, and Explanation-to-Adverse-Action Mismatch

**What goes wrong:**
Three related but distinct SHAP failure modes threaten the "explainability" core value of this project:
1. **Causal misinterpretation.** SHAP explains *how the trained model used a feature to arrive at a prediction* — it is not a causal-inference method and does not establish that changing the feature would change real-world default risk. Presenting a SHAP value as "this feature causes X% more default risk" (rather than "this feature drove the model's score by X") is a factual overstatement that a technically literate underwriting audience is likely to challenge directly.
2. **TreeExplainer + correlated features.** Lending Club's applicant/credit-bureau features are meaningfully correlated (e.g., `revol_util`, `revol_bal`, `total_acc`, `open_acc`, several `fico`-adjacent fields, `dti` vs `annual_inc`). With correlated inputs, SHAP credit can be split somewhat arbitrarily between correlated features (the *interventional* TreeExplainer default treats features as if independent when perturbing, which can produce misleading attributions when they're not); this affects the stability and face-validity of "top 3 reasons" if not managed, and can flip which of two correlated features shows up as the "driver" between similar applicants in a confusing way.
3. **SHAP-to-adverse-action mismatch.** ECOA/Reg B (and CFPB guidance, incl. Circular 2023-03) require that adverse-action reasons be **specific and individualized**, not vague buckets. Raw SHAP feature names/values ("revol_util SHAP = -0.42") don't map cleanly to a compliant reason statement — this requires a translation layer (feature → plain-language reason category, e.g., "high revolving credit utilization relative to limit") and a policy for selecting which top-N SHAP-ranked reasons become the stated adverse-action reasons. Skipping this translation and just dumping raw SHAP output as "the explanation" looks technically impressive but is not actually usable as a compliant adverse-action process — and for this audience (an underwriting team), showing awareness of that gap is more credible than pretending SHAP alone solves compliance.

**Why it happens:**
SHAP's marketing/tutorial ecosystem heavily emphasizes "explainability = trust" without equally emphasizing its limits; the causal-sounding language ("feature X pushed the prediction up") is baked into how SHAP plots are typically narrated, making the causal slip easy to make unintentionally. TreeExplainer's default behavior and its assumptions about feature independence are a genuinely subtle technical detail most practitioners never read past the first "SHAP explains any tree model" tagline.

**How to avoid:**
- In every explanation surface (README, demo UI, docs), use precise language: "the model weighted this factor as..." / "this was among the top factors driving the model's score" — never "this caused" or "this is why the applicant will default." A one-line disclaimer in the demo itself ("SHAP values reflect the trained model's reasoning, not a causal claim about real-world default risk") costs nothing and preempts the most obvious critique.
- Note the correlated-feature caveat explicitly for the most correlated cluster in this dataset (revolving-utilization/balance/account-count features), and consider either (a) grouping correlated features into a single "credit utilization" explanation bucket for the human-readable output, or (b) checking SHAP interaction values / feature clustering to confirm the top drivers are stable under reasonable perturbation. Don't need a full fix — awareness + a documented mitigation is sufficient for a portfolio project, but silence on this point is a gap a technical reviewer will probe.
- Build an explicit **reason-code mapping layer**: a small table mapping each candidate feature to a plain-language, ECOA-style adverse-action reason (e.g., `dti` → "debt-to-income ratio too high relative to approved applicants," `revol_util` → "revolving credit utilization is high," `inq_last_6mths` → "recent credit inquiries"), and generate the top-N (commonly 4, per common industry practice, though ECOA just requires "specific") reasons for declines by translating the top SHAP features through this table — this is the single feature that most directly proves the project understands *production* explainability requirements, not just "SHAP plot exists."
- Use TreeExplainer with awareness of its assumptions; if time allows, sanity-check headline SHAP conclusions against a simpler, inherently interpretable baseline (e.g., logistic regression coefficients or a shallow tree) to confirm directional agreement — discrepancies are worth a sentence of discussion, not silence.

**Warning signs:**
- README/demo text uses "causes," "leads to," or "because of" when describing SHAP-driven explanations.
- Top SHAP features for two very similar applicants disagree in a way that isn't explained (symptom of correlated-feature instability).
- No adverse-action reason-code mapping exists — the demo just shows a raw SHAP bar chart and calls it "explainable," without connecting to what a compliant declination notice would actually need to say.

**Phase to address:**
Explainability/SHAP-integration phase, after core model training — but the reason-code mapping table should be designed alongside feature engineering (Pitfall 1) since it depends on the final feature list.

---

## Technical Debt Patterns

| Shortcut | Immediate Benefit | Long-term Cost | When Acceptable |
|----------|--------------------|-----------------|------------------|
| Random train/test split instead of time-aware split | Faster to implement, higher headline AUC | Inflated, non-credible performance claims; an underwriter will ask about vintage effects | Never for the headline model — acceptable only as a quick internal sanity-check, clearly labeled as such |
| Including `grade`/`sub_grade`/`int_rate` "just to compare" | Easy AUC boost, interesting benchmark | Undermines the "independent underwriting" narrative if not clearly separated from the primary model | Acceptable only as an explicitly labeled secondary experiment, never the headline model |
| Skipping calibration | Saves an evaluation step | Predicted probabilities untrustworthy for pricing/thresholding — a red flag to a risk audience | Never for the final deliverable; acceptable to skip only in earliest prototyping |
| Using SMOTE/oversampling on mixed categorical-numeric tabular data | Simple imbalance "fix," bumps some metrics | Synthetic unrealistic borrower profiles, can distort calibration further | Rarely — prefer class weighting; only use SMOTE with explicit justification/ablation showing it helps |
| Precomputing SHAP for demo instead of live inference | Fast, reliable demo | Demo doesn't prove the system can explain arbitrary new inputs live | Acceptable for a small "example gallery" panel, but the main interactive form should compute SHAP live (with caching/speed mitigations) |
| Treating `zip_code`/`addr_state` as "just another feature" for a quick AUC win | Marginal accuracy gain | Fair-lending credibility damage, the single most reputationally risky shortcut in this project | Never |

## Integration Gotchas

| Integration | Common Mistake | Correct Approach |
|-------------|------------------|-------------------|
| Lending Club CSV ingestion | Loading the full ~150-column export and dropping columns ad hoc/inconsistently across notebook cells | Build one canonical, versioned feature-allowlist module used identically in training and serving |
| XGBoost + SHAP TreeExplainer | Using default `feature_perturbation='tree_path_dependent'` or default interventional background without understanding which was chosen, then not disclosing it | Explicitly choose and document the TreeExplainer mode; briefly justify given correlated features |
| Gradio input form → model preprocessing | Manually re-deriving preprocessing logic (encoding, scaling, missing-value handling) in the Gradio app separately from the training pipeline | Serialize and reuse the *exact* fitted preprocessing pipeline (e.g., `sklearn.Pipeline` + `joblib`/`pickle`, or ONNX) so train and serve share one code path |
| HuggingFace Spaces deployment | Assuming GPU/heavy compute available on free tier; assuming persistent storage for logs/artifacts | Free `cpu-basic` Spaces: 2 vCPU / 16GB RAM / 50GB *non-persistent* disk, and the Space sleeps after 48h inactivity on free tier — design the model/artifacts to fit comfortably (XGBoost model should be a few MB, not GB) and don't rely on writing state to disk between restarts |

## Performance Traps

| Trap | Symptoms | Prevention | When It Breaks |
|------|----------|------------|-----------------|
| Computing SHAP values on-the-fly per single prediction with a large/deep XGBoost ensemble | Demo feels laggy, multi-second delay after clicking "Score" | Use TreeExplainer (fast, exact for trees, not the slow KernelExplainer), keep model reasonably sized (moderate `n_estimators`/depth), consider caching explainer object across requests instead of re-instantiating per call | Noticeable above a few hundred trees / high depth, or if KernelExplainer/model-agnostic SHAP is mistakenly used instead of TreeExplainer |
| Loading full raw Lending Club CSV (millions of rows, ~150 cols) into the Space at runtime | Space fails to build or is slow to cold-start; exceeds free tier's non-persistent disk during build | Precompute the cleaned/trained artifact (model + preprocessing pipeline) offline; ship only the small serialized model + a tiny example dataset to the Space, not the raw multi-GB CSV | Immediately on free-tier Spaces with 50GB *non-persistent* disk if raw CSV + intermediate processing artifacts are bundled into the repo |

## Security Mistakes

| Mistake | Risk | Prevention |
|---------|------|------------|
| Embedding any API keys/tokens in the Gradio app code for convenience (e.g., a logging/analytics service) | Credential leak once repo is public on GitHub/HF | Use HF Spaces "Secrets" for any keys; never hardcode; scan repo before push |
| Committing the raw Lending Club dataset (or a large derived dataset) directly into the GitHub repo | Bloated repo, potential redistribution/licensing concerns depending on Lending Club's terms | Document the data source and a download/fetch script instead of committing raw data; if a small sample is needed for the demo/tests, keep it minimal and clearly synthetic/sampled |

## UX Pitfalls

| Pitfall | User Impact | Better Approach |
|---------|-------------|-------------------|
| Demo form exposes every raw column name (`dti`, `revol_util`, `fico_range_low`) with no explanation | Reviewer/underwriter has to guess what fields mean, feels like a raw data dump not a product | Use plain-language labels with short tooltips/help text per field, grouped logically (income/employment, credit history, requested loan terms) |
| Explanation panel shows a bare SHAP force plot/bar chart with numeric values only | Doesn't read as "adverse-action-ready" — underwriters want a decision narrative | Pair the SHAP chart with the plain-language reason-code translation (see Pitfall 5) as the primary text, with the chart as supporting visual |
| No visible model-quality/limitations statement in the demo itself | Reviewer assumes claims are stronger than they are, then feels misled on deeper inspection | Include a small, honest "About this model" panel in the demo: dataset, time period, known limitations, "not a production system" disclaimer |

## "Looks Done But Isn't" Checklist

- [ ] **Leakage-free feature set:** Often "looks" clean but still contains `grade`/`sub_grade`/`int_rate` or a stray post-origination column — verify with an explicit allowlist test, not just a denylist, and confirm AUC is in a realistic (~0.68-0.75) range rather than suspiciously high.
- [ ] **Target definition:** Often looks correct but silently retains `Current`/`Issued`/`In Grace Period` rows, or lacks a seasoning/cohort filter — verify class distribution and row counts before/after filtering are documented.
- [ ] **Fair-lending posture:** Often "mentioned" in a README paragraph but not backed by any actual disparate-impact computation — verify there's a concrete artifact (chart/table), not just prose.
- [ ] **Calibration:** Often looks complete because AUC/ROC curve is shown, but no calibration plot or Brier score exists — verify a reliability diagram is present.
- [ ] **Time-aware split:** Often looks fine because *a* train/test split exists, but verify it's ordered by `issue_d`, not randomly shuffled.
- [ ] **SHAP explanations map to adverse-action reasons:** Often looks complete because a SHAP plot renders in the demo, but verify there's a plain-language reason-code translation layer, not raw feature names.
- [ ] **Train/serve preprocessing parity:** Often looks fine in local testing but verify the exact fitted preprocessing pipeline (imputers, encoders, scalers) is serialized once and reused identically by the Gradio app — not reimplemented.
- [ ] **HF Space actually loads and infers within free-tier resource limits:** Often looks fine on a local machine with more RAM/CPU than the free Space provides — verify on the actual free `cpu-basic` tier (2 vCPU/16GB) before considering it done.
- [ ] **No overclaiming production-readiness:** Often looks like a strength ("production-ready system!") but reads as naive to a real underwriting team — verify README/demo explicitly frames this as a demonstration/portfolio artifact with a clear-eyed limitations section, which paradoxically increases credibility with a risk-experienced audience.

## Recovery Strategies

| Pitfall | Recovery Cost | Recovery Steps |
|---------|----------------|------------------|
| Leakage discovered after model is "done" (headline AUC was inflated) | MEDIUM | Rebuild the feature allowlist, retrain, re-run all downstream evaluation/SHAP/demo artifacts — costly but must be done before showing anyone; do not attempt to "patch" by removing just one column and re-reporting, audit the whole set |
| Random split used, discovered late | LOW-MEDIUM | Re-split by `issue_d`, retrain/retest — model code itself usually doesn't change, only the split logic and downstream metrics/plots |
| Fair-lending proxy (zip code) found embedded in a shipped model | MEDIUM | Remove the feature, retrain, and proactively note in the README/commit history that this was caught and corrected during development — turning a mistake into a demonstrated review process is itself a credibility asset for this audience |
| SHAP causal language found in demo copy after review | LOW | Text-only edit pass across README/demo strings; no retraining needed |
| HF Space exceeds free-tier resource limits at demo time | LOW-MEDIUM | Trim model size (fewer/shallower trees), precompute/cache SHAP explainer, remove unused large assets from the repo; as a fallback, offer a "compute explanation" button rather than instant-on-every-keystroke SHAP |

## Pitfall-to-Phase Mapping

| Pitfall | Prevention Phase | Verification |
|---------|--------------------|----------------|
| Target/leakage feature contamination | Data & feature engineering phase (first phase) | Automated test asserting only allowlisted columns reach the training matrix; single-feature AUC check flags any feature > ~0.95 |
| Target definition / `loan_status` mapping / cohort seasoning | Data & feature engineering phase | Test asserting no `Current`/`Issued`/`In Grace Period` rows in final table; documented class balance and cohort filter in README |
| Fair-lending proxy variables (zip, emp_title) | Data & feature engineering phase + dedicated fair-lending/bias-audit phase | Feature allowlist excludes proxies; separate disparate-impact artifact produced and reviewed |
| Random split / time leakage | Data & feature engineering phase (split logic) + Evaluation phase | Split is provably ordered by `issue_d`; out-of-time test set predates nothing in train set |
| AUC-only / no calibration / imbalance-blind metrics | Evaluation phase | Model card includes AUC, PR-AUC, KS, calibration plot/Brier score, and a justified operating threshold |
| SHAP causal misreading / correlated-feature instability / no adverse-action mapping | Explainability/SHAP integration phase | Demo and docs use non-causal language; reason-code mapping table exists and is exercised by the demo's decline path |
| Demo/deploy resource limits, train/serve preprocessing mismatch | Deployment/demo phase | Space runs and infers correctly on actual free `cpu-basic` tier; single shared preprocessing pipeline object used in both training script and Gradio app |
| Overclaiming production-readiness | Documentation/polish phase (final) | README explicitly scopes the project as a demonstration artifact with a stated limitations section |

## Sources

- Lending Club data-dictionary-derived leakage discussions and identified leak fields (`recoveries`, `collection_recovery_fee`, `total_pymnt`, `last_pymnt_d`, `last_pymnt_amnt`, `grade`, `int_rate`, `funded_amnt` vs `loan_amnt`): synthesized from multiple independent public analyses — [Predicting Loan Defaults using Machine Learning Techniques](https://scholarworks.calstate.edu/downloads/8k71nk666), [LendingClub Loan Default Predictions with Machine Learning (NYC Data Science)](https://nycdatascience.com/blog/student-works/lendingclub-loan-default-predictions-with-machine-learning/), [Lending Club Dataset Analysis](https://rstudio-pubs-static.s3.amazonaws.com/848359_58c1dcb7605e47be80db2fe057a63bb7.html) — MEDIUM confidence on exact column list per dataset vintage (verify against the specific CSV export used), HIGH confidence on the general leakage pattern (multiple independent sources agree).
- ECOA/Reg B adverse-action and AI/explainability requirements, CFPB Circular 2023-03 on specificity of reasons: [Using Explainable AI to Produce ECOA Adverse Action Reasons: What Are The Risks?](https://www.paceanalyticsllc.com/post/ecoa-adverse-actions-and-explainable-ai), [CFPB Applies Adverse Action Notification Requirement to Artificial Intelligence Models (Skadden)](https://www.skadden.com/insights/publications/2024/01/cfpb-applies-adverse-action-notification-requirement), [Adverse Action Notices for AI Credit Decisions: An ECOA Reg B Playbook](https://www.seiright.com/blog/adverse-action-notices-ai-credit-decisions-ecoa-reg-b) — MEDIUM-HIGH confidence, official regulatory guidance summarized by law-firm/compliance secondary sources; treat as directionally authoritative but verify specific citations against CFPB primary text if compliance precision is needed.
- SHAP causal-interpretation and TreeExplainer correlated-feature limitations: [SHAP TreeExplainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html), general SHAP methodology guides — HIGH confidence, matches well-established, widely corroborated SHAP literature.
- Hugging Face Spaces free-tier resource limits (2 vCPU / 16GB RAM / 50GB non-persistent disk, 48-hour sleep on `cpu-basic`): [Hugging Face Storage limits docs](https://huggingface.co/docs/hub/storage-limits), [Spaces Overview](https://huggingface.co/docs/hub/en/spaces-overview) — HIGH confidence, official documentation.
- General credit-risk PD modeling realistic AUC/Gini ranges (~0.68-0.75 AUC as a sanity ceiling for clean Lending Club feature sets): synthesized from cross-referenced published Lending Club PD studies — MEDIUM confidence (range varies by feature engineering and exact target definition; treat as a sanity-check heuristic, not a hard benchmark).

---
*Pitfalls research for: Explainable credit-underwriting PD model (Lending Club data), GitHub + HuggingFace Gradio deliverable*
*Researched: 2026-07-08*
