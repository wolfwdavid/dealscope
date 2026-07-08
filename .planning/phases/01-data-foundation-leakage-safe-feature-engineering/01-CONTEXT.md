# Phase 1: Data Foundation & Leakage-Safe Feature Engineering - Context

**Gathered:** 2026-07-08
**Status:** Ready for planning

<domain>
## Phase Boundary

Build a clean, leakage-free, time-aware Lending Club dataset and a documented feature allowlist that every downstream phase can trust. This phase delivers: raw-data loading, target definition, cohort filtering, the feature allowlist, the time-aware split, and an automated leakage test. Model training, evaluation, explainability, demo, and repo polish are later phases.

</domain>

<decisions>
## Implementation Decisions

### Dataset source & acquisition
- **D-01:** Use the standard Kaggle Lending Club **accepted loans** file `accepted_2007_to_2018Q4.csv` (~2.2M loans) — the richest, most credible public option.
- **D-02:** **Manual placement** model: the user downloads the file once and drops it in `data/raw/` (gitignored). A loader validates presence/schema and errors with a clear "download from Kaggle and place here" message if missing. No Kaggle-API credential dependency in the pipeline.
- **D-03:** Raw data is **never committed** to git (gitignore `data/raw/` and `data/` intermediates). Document exact filename + source URL in the README/data-provenance notes.

### Feature allowlist philosophy
- **D-04:** **Independent-underwriter stance** — exclude Lending Club's own `grade`, `sub_grade`, and `int_rate` entirely from model inputs. They are the OUTPUT of LC's own risk/pricing model; excluding them tells the strongest "we underwrite independently from raw applicant data" story.
- **D-05:** Feature set is an explicit **allowlist** (not a denylist) of application-time-only fields — nothing known only after origination. Allowlist lives in a documented config/manifest so it's auditable and testable.
- **D-06:** Redlining-adjacent proxies (`zip_code`, `addr_state`, `emp_title`) are excluded from model inputs here in Phase 1. (They may be retained in a separate, non-model dataframe purely for the Phase 3 output-side fairness analysis — never fed to the model.)

### Seasoned-cohort definition
- **D-07:** **Matured-only cohort** — keep only loans whose full term (36 or 60 months) has elapsed relative to `issue_d`, so the observed outcome (Fully Paid / Charged Off) is genuinely final. Accept the modest data reduction in exchange for label honesty.

### Target definition & edge cases
- **D-08:** Binary target: `bad = (loan_status in {Charged Off, Default})`, `good = (loan_status == Fully Paid)`.
- **D-09:** **Drop** rows with non-final / ambiguous statuses: `Current`, `Issued`, `In Grace Period`, `Late (16-30 days)`, `Late (31-120 days)`, and the legacy `Does not meet the credit policy...` variants. Clean binary label, no noisy in-progress rows.

### Claude's Discretion
- Exact time-split boundaries on `issue_d` for train / calibration / validation / test (proposed default: earliest vintages → train, then chronological calibration, validation, and a held-out most-recent test slice; finalize during planning). Split must be strictly chronological — never random.
- The specific standalone-AUC threshold used by the leakage test to flag a suspicious single feature (proposed: flag any single feature with standalone AUC ≳ 0.75, tunable).
- Concrete allowlist column set (draft from PITFALLS.md, then verify against the actual downloaded CSV header before finalizing).
- Handling of missing values / obviously malformed rows during load (documented, deterministic).

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

No external ADRs/specs — the research artifacts serve as the canonical reference set for this phase:

### Data leakage & target definition
- `.planning/research/PITFALLS.md` — LC leakage-column patterns, target-definition conventions, cohort seasoning, fair-lending proxy traps (the primary reference for this phase)
- `.planning/research/SUMMARY.md` §"Critical Pitfalls" and §"Phase 1" — synthesized allowlist rationale and the ~0.68–0.75 realistic-AUC leakage smell-test

### Architecture & build order
- `.planning/research/ARCHITECTURE.md` — repo layout (`src/data`, `src/features`), time-aware split by `issue_d`, fit-only-on-train discipline, tiered gitignored `data/`

### Stack
- `.planning/research/STACK.md` — pandas 3.0 / Python 3.12 handling, PyArrow-backed strings, `issue_d` parsing notes

### Requirements traceability
- `.planning/REQUIREMENTS.md` — DATA-01 … DATA-06 (this phase's acceptance criteria)

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- None — greenfield repo. Phase 1 establishes the foundational `src/data` and `src/features` modules and the `data/` directory convention that later phases build on.

### Established Patterns
- None yet. This phase sets the patterns: allowlist-driven feature selection, fit-only-on-train preprocessing discipline, chronological splitting.

### Integration Points
- Phase 1 outputs (clean split datasets + documented allowlist + leakage test) are the sole input contract to Phase 2 (model training).

</code_context>

<specifics>
## Specific Ideas

- The honesty framing is deliberate and matches the audience (ex-Wall Street, risk-literate founder who values "truth and fairness"): a realistic clean AUC (~0.68–0.75) with a defensible feature set beats a fake-high AUC from leaked features. Overclaiming reads as naive here.
- The leakage test is a first-class deliverable, not an afterthought — it should fail loudly (CI-breaking) if a disallowed feature sneaks into the model input set.

</specifics>

<deferred>
## Deferred Ideas

- Comparing DealScope's score against LC's own `grade` as a benchmark in evaluation — nice narrative, deferred to Phase 3 (Evaluation) rather than pulling grade into Phase 1.
- WOE/optbinning scorecard baseline — tracked as v2 (V2-01), not this phase.
- Using a Kaggle-API auto-download script — considered and deferred (D-02 chose manual placement to avoid a credential dependency).

</deferred>

---

*Phase: 01-data-foundation-leakage-safe-feature-engineering*
*Context gathered: 2026-07-08*
