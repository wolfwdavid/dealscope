# Phase 1: Data Foundation & Leakage-Safe Feature Engineering - Discussion Log

> **Audit trail only.** Do not use as input to planning, research, or execution agents.
> Decisions are captured in CONTEXT.md — this log preserves the alternatives considered.

**Date:** 2026-07-08
**Phase:** 1-data-foundation-leakage-safe-feature-engineering
**Areas discussed:** Dataset source & acquisition, Feature allowlist philosophy, Seasoned-cohort definition, Target edge cases

---

## Dataset source & acquisition

| Option | Description | Selected |
|--------|-------------|----------|
| Full accepted 2007-2018, manual placement | Kaggle accepted_2007_2018Q4.csv (~2.2M loans); user drops in data/raw/, loader validates | ✓ |
| Full set + Kaggle API script | Same file, auto-download via Kaggle API (needs kaggle.json) | |
| Work on a subsample first | Develop on a smaller subsample, run full set at end | |

**User's choice:** Full accepted 2007-2018, manual placement
**Notes:** Avoids a credential dependency; richest, most credible dataset.

---

## Feature allowlist philosophy

| Option | Description | Selected |
|--------|-------------|----------|
| Exclude entirely (independent underwriter) | Drop grade/sub_grade/int_rate; PD from raw applicant data only | ✓ |
| Exclude from model, show as benchmark | Keep out of model, compare score vs LC grade in evaluation | |
| Include int_rate as a feature | Let model use LC pricing signal; higher AUC, weaker narrative | |

**User's choice:** Exclude entirely (independent underwriter)
**Notes:** Strongest independent-underwriting story; benchmark-vs-grade idea deferred to Phase 3.

---

## Seasoned-cohort definition

| Option | Description | Selected |
|--------|-------------|----------|
| Matured only: issued ≤ term ago | Keep loans whose full 36/60-mo term elapsed; outcome truly final | ✓ |
| Terminal-status only | Any terminal status regardless of age; mild survivorship bias | |
| Both filters combined | Terminal status AND matured; most conservative | |

**User's choice:** Matured only: issued ≤ term ago
**Notes:** Trades some data volume for label honesty.

---

## Target edge cases

| Option | Description | Selected |
|--------|-------------|----------|
| Bad=ChargedOff+Default; drop Late/policy | bad = Charged Off\|Default; good = Fully Paid; drop in-progress + policy rows | ✓ |
| Also count Late (31-120d) as bad | Treat serious delinquency as bad; noisier label | |
| Keep 'does not meet credit policy' rows | Include legacy policy-rejected loans as a segment | |

**User's choice:** Bad=ChargedOff+Default; drop Late/policy
**Notes:** Clean binary label, no in-progress noise.

## Claude's Discretion

- Exact chronological split boundaries on issue_d (train/calibration/validation/test)
- Standalone-AUC leakage-flag threshold (~0.75, tunable)
- Final allowlist column set (verify against actual CSV header)
- Missing-value / malformed-row handling during load

## Deferred Ideas

- Score-vs-LC-grade benchmark → Phase 3
- WOE/optbinning scorecard baseline → v2 (V2-01)
- Kaggle-API auto-download script → deferred (chose manual placement)
