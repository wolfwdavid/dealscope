# Feature Manifest

This document is the human-readable companion to `src/config.py`, DealScope's single
source of truth for the leakage-safe, fair-lending-aware feature allowlist. Every
constant referenced below is defined in `src/config.py` and imported verbatim by
downstream Phase 1+ modules — this file exists so the *rationale* for each inclusion
and exclusion is auditable in one place, not tribal knowledge.

## Philosophy: Allowlist, not Denylist

The feature set is built as an explicit **allowlist** (`FEATURE_ALLOWLIST`) of
application-time-only fields — nothing known only after origination is eligible. A
denylist approach (drop the "obviously bad" columns, keep the rest) is fragile: new
or renamed columns in a future CSV export silently leak through. An allowlist fails
safe — an unrecognized column is excluded by default.

**Independent-underwriter stance (D-04):** Lending Club's own `grade`, `sub_grade`,
and `int_rate` are excluded entirely from model inputs, even though a case could be
made that they were "known" at some point in the origination flow. They are the
*output* of Lending Club's own risk/pricing model, not raw applicant data. Including
them would mean predicting default using another underwriter's decision rather than
underwriting independently from the application itself — undermining this project's
core "we underwrite independently" claim.

## Allowlisted Columns (`FEATURE_ALLOWLIST`, 18 total)

Every column below is known at the moment a Lending Club applicant submits a loan
request, before funding/servicing begins.

### Numeric features (`NUMERIC_FEATURES`)

| Column | Why application-time-safe |
|---|---|
| `loan_amnt` | Amount requested by the applicant — set at application, not `funded_amnt_inv` (investor-funded amount, set post-decision). |
| `annual_inc` | Self-reported/verified income at application. |
| `dti` | Debt-to-income ratio computed from application-time debt and income. |
| `delinq_2yrs` | Number of 30+ day delinquencies in the applicant's credit file, past 2 years — a bureau-pull snapshot at application. |
| `inq_last_6mths` | Credit inquiries in the last 6 months — bureau-pull snapshot at application. |
| `open_acc` | Number of open credit lines at application. |
| `pub_rec` | Number of derogatory public records at application. |
| `revol_bal` | Total revolving balance at application. |
| `revol_util` | Revolving line utilization rate at application. |
| `total_acc` | Total number of credit lines ever opened, at application. |
| `fico_range_low` | Lower bound of the applicant's FICO range at origination. |
| `fico_range_high` | Upper bound of the applicant's FICO range at origination. |

### Categorical features (`CATEGORICAL_FEATURES`)

| Column | Why application-time-safe |
|---|---|
| `term` | Loan term requested (36 or 60 months) — set at application. |
| `purpose` | Applicant-stated loan purpose. |
| `emp_length` | Applicant-stated employment length. |
| `home_ownership` | Applicant-stated home ownership status. |
| `verification_status` | Whether income was verified — a status set during underwriting, not post-origination performance. |

### Date features (`DATE_FEATURES`)

| Column | Why application-time-safe |
|---|---|
| `earliest_cr_line` | Date the applicant's earliest credit line was opened — a pre-application bureau fact, used to derive credit-history length. |

`issue_d` (`SPLIT_COL`) and `bad` (`TARGET_COL`) are deliberately **not** in the
allowlist: `issue_d` is used only to construct the chronological train/calibration/
validation/test split and is dropped before fitting; `bad` is the label itself.

## Excluded Columns, Grouped by Reason

### LC decision output (`EXCLUDED_LC_DECISION`)

These are Lending Club's own risk/pricing model output, assigned as part of the
origination decision — not raw applicant data. Using them would mean predicting
default using another underwriter's decision.

| Column | Reason |
|---|---|
| `grade` | LC's own risk grade — the model's own decision output. |
| `sub_grade` | LC's own risk sub-grade — finer-grained decision output. |
| `int_rate` | Priced directly from `grade`/`sub_grade` — decision output, not application input. |
| `funded_amnt_inv` | Investor-funded amount, set *after* investors commit to the loan — post-decision. |

### Post-origination leakage (`EXCLUDED_LEAKAGE`)

Direct or near-direct restatements of the loan's outcome, populated only after
origination during servicing. Including any of these produces a model that has
implicitly "seen" the answer.

| Column | Reason |
|---|---|
| `recoveries` | Post-charge-off recovery amount — only exists if the loan already defaulted. |
| `collection_recovery_fee` | Fee on recovered amounts — post-default. |
| `total_pymnt` | Cumulative payments received — a running restatement of loan performance. |
| `total_pymnt_inv` | Investor-share cumulative payments — same issue. |
| `total_rec_prncp` | Cumulative principal received — post-origination. |
| `total_rec_int` | Cumulative interest received — post-origination. |
| `total_rec_late_fee` | Cumulative late fees received — post-origination, correlates directly with delinquency/default. |
| `last_pymnt_d` | Date of last payment — post-origination servicing field. |
| `last_pymnt_amnt` | Amount of last payment — post-origination servicing field. |
| `next_pymnt_d` | Scheduled next payment date — implies the loan is still active/servicing. |
| `out_prncp` | Outstanding principal — a servicing balance, not an application fact. |
| `out_prncp_inv` | Investor-share outstanding principal — same issue. |
| `pymnt_plan` | Whether a workout payment plan is in place — only exists post-distress. |
| `last_credit_pull_d` | Date of LC's most recent credit pull — an ongoing servicing/monitoring event, not application-time. |
| `debt_settlement_flag` | Whether the loan entered debt settlement — post-default servicing status. |
| `hardship_flag` | Whether a hardship plan was granted — post-origination servicing status. |

### Redlining proxy — kept for Phase 3 output-side fairness only, never a model input (`PROXY_COLS`)

These columns are excluded from the model input set per D-06. They correlate with
protected-class membership (geography with historical residential segregation;
occupation-based text with demographic signal) even though Lending Club's dataset
has no direct protected-class field. They are retained in a **separate, non-model**
dataframe strictly for a later, output-side disparate-impact analysis (Phase 3) —
never fed to the model as a predictor. See `.planning/research/PITFALLS.md` §"Pitfall
3" for the full fair-lending rationale.

| Column | Reason |
|---|---|
| `zip_code` | Redlining-adjacent geography proxy — correlates with race/ethnicity via historical residential segregation. |
| `addr_state` | Coarser geography proxy, same concern as `zip_code`. |
| `emp_title` | Free-text occupation field — can leak inferred demographic signal (occupation-based proxies). |

## Realistic AUC Sanity Ceiling

Published Lending Club PD studies converge on a realistic clean-feature-set AUC of
roughly **0.68–0.75** (Gini ≈ 0.35–0.45). An AUC materially above this range —
particularly **above ~0.85** — on the allowlisted feature set is a **re-audit
trigger**: it indicates a leaked or decision-output column has likely slipped back
into the feature set, not a genuinely superior model. `LEAKAGE_AUC_THRESHOLD = 0.75`
in `src/config.py` also flags any *single* feature whose standalone AUC exceeds this
threshold, since near-perfect single-feature separation is itself a leakage smell.
