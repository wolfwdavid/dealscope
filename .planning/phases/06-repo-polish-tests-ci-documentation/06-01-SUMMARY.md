---
phase: 06-repo-polish-tests-ci-documentation
plan: 01
subsystem: docs
tags: [readme, model-card, mit-license, pyproject, huggingface, ecoa, shap]

# Dependency graph
requires:
  - phase: 05-serving-demo
    provides: committed placeholder.joblib artifact, HF-ready README front matter with PHASE6-BODY marker, verified requirements.txt pins (Python 3.11)
  - phase: 03-evaluation-fairness
    provides: build_report() / metrics.json contract used to source the README metrics table
provides:
  - MIT LICENSE (Copyright (c) 2026 David White Wolf)
  - Full README body below PHASE6-BODY marker (honest placeholder-provenance Results table, architecture, Kaggle data provenance, reproduction steps, demonstration-only disclaimer)
  - MODEL_CARD.md (intended use, training data, metrics, fair-lending posture, explainability method, limitations)
  - pyproject.toml aligned to Python >=3.11 with floors matching verified requirements.txt pins
affects: [06-02 (CI/lint plan), final push-ready repo]

# Tech tracking
tech-stack:
  added: []
  patterns: [honest placeholder-provenance metrics labeling, README metrics transcribed from generated reports/metrics.json (gitignored source of truth)]

key-files:
  created: [LICENSE, MODEL_CARD.md]
  modified: [pyproject.toml, README.md]

key-decisions:
  - "README metrics table transcribed from a freshly generated placeholder metrics.json (build_report on synthetic fixture); null AUC/KS rendered as N/A (degenerate fixture test slice) rather than fabricated"
  - "pyproject drops pyarrow (unused) and adds matplotlib (used by waterfall/plots); gradio stays out of [project] deps as a serving-app concern owned by requirements.txt"
  - "Pre-existing ruff F401 in tests/test_fairness.py logged to deferred-items.md for 06-02 (owns lint/CI), not fixed here"

patterns-established:
  - "Docs honesty framing: every shipped metric carries provenance (placeholder vs real-data) plus the realistic real-data AUC 0.68-0.75 leakage tripwire"

requirements-completed: [REPO-02, REPO-03, REPO-06]

# Metrics
duration: 6min
completed: 2026-07-10
---

# Phase 6 Plan 01: Credibility Documents Summary

**MIT LICENSE, full README body with an honestly placeholder-labeled metrics table sourced from build_report(), MODEL_CARD.md with ECOA/four-fifths fair-lending posture, and pyproject reconciled to the verified Python 3.11 environment**

## Performance

- **Duration:** ~6 min
- **Started:** 2026-07-11T02:47:49Z
- **Completed:** 2026-07-11T02:54:00Z
- **Tasks:** 3
- **Files modified:** 4

## Accomplishments

- LICENSE (MIT, "Copyright (c) 2026 David White Wolf") — REPO-06
- README body appended below the PHASE6-BODY marker: What Is DealScope, Results table (Brier 0.160, threshold 0.71, precision 1.000, recall 0.400, CM 0/0/3/2, 40.0% expected-loss reduction; AUC/KS honestly reported N/A for the degenerate fixture slice) with a provenance blockquote and the AUC ~0.68-0.75 leakage tripwire, Architecture, Data Provenance, Reproduction, Testing, Fair Lending pointer, License & Disclaimer — REPO-02. HF YAML front matter byte-identical (pure append verified via git diff)
- MODEL_CARD.md: model details, intended use (demonstration only), training data (allowlist, time-aware splits, placeholder provenance), same metrics table as README, ECOA/Reg B no-protected-class-fields disclosure with four-fifths geographic-proxy caveat, TreeExplainer-on-raw-booster explainability method, limitations — REPO-03
- pyproject.toml: requires-python >=3.11, dependency floors matching the 9 verified requirements.txt pins, pyarrow dropped / matplotlib added, ruff target py311 (D-05)
- Full suite green: 162 passed; D-06 grep (claude|chatgpt|gemini|anthropic|ai assistant) clean across README.md, MODEL_CARD.md, LICENSE, pyproject.toml

## Task Commits

Each task was committed atomically:

1. **Task 1: MIT LICENSE + Python-version/pin reconciliation** - `161b580` (chore)
2. **Task 2: Generate placeholder metrics.json and fill the README PHASE6-BODY** - `b73dc1f` (docs)
3. **Task 3: Write MODEL_CARD.md** - `345adee` (docs)

## Files Created/Modified

- `LICENSE` - MIT License, Copyright (c) 2026 David White Wolf
- `pyproject.toml` - requires-python >=3.11, floors aligned to requirements.txt, ruff py311
- `README.md` - full project body below PHASE6-BODY marker; front matter untouched
- `MODEL_CARD.md` - intended use, fair-lending posture, explainability method, limitations
- `.planning/phases/06-repo-polish-tests-ci-documentation/deferred-items.md` - out-of-scope lint finding for 06-02

## Decisions Made

- Rendered null AUC/KS as "N/A (degenerate fixture test slice)" per plan — the fixture's 5-row single-class test slice cannot produce a defined AUC, and stating that is the honesty play
- Kept gradio out of pyproject `[project]` dependencies (serving concern owned by requirements.txt; app.py is not part of the `src` package)

## Deviations from Plan

None - plan executed exactly as written. One line-wrap adjustment in MODEL_CARD.md (reflowed "no protected-class fields" onto one line so the D-04 acceptance phrase is contiguous) — cosmetic, same content.

**Out-of-scope discovery (not fixed, logged):** pre-existing ruff F401 (`tests/test_fairness.py:9` unused numpy import) makes `ruff check .` fail. Logged to `deferred-items.md`; 06-02 owns lint/CI and must fix it.

## Issues Encountered

None.

## Known Stubs

None — the "N/A (degenerate fixture test slice)" table entries are honest provenance labels for mathematically undefined metrics, documented in both README and MODEL_CARD, with the regeneration command (`python -m src.evaluation.report`) documented for the real-data path.

## User Setup Required

None - no external service configuration required. (Optional real-data retrain remains the user's documented action.)

## Next Phase Readiness

- Credibility docs complete; 06-02 (tests gap-fill + GitHub Actions CI) can proceed
- 06-02 MUST fix the deferred ruff F401 in tests/test_fairness.py or `ruff check .` will fail its CI job

---
*Phase: 06-repo-polish-tests-ci-documentation*
*Completed: 2026-07-10*

## Self-Check: PASSED

All created files exist (LICENSE, MODEL_CARD.md, README.md, pyproject.toml, 06-01-SUMMARY.md); all task commits verified (161b580, b73dc1f, 345adee); 162 tests passed; D-06 grep clean.
