---
phase: 06-repo-polish-tests-ci-documentation
plan: 02
subsystem: infra
tags: [ci, github-actions, ruff, pytest, repo-audit, test-map]

# Dependency graph
requires:
  - phase: 06-repo-polish-tests-ci-documentation
    plan: 01
    provides: README Testing section (extended here), pyproject >=3.11 alignment, LICENSE/MODEL_CARD honesty surfaces audited here
  - phase: 05-serving-demo
    provides: committed placeholder.joblib + build_placeholder rebuild path exercised by the CI smoke-train job
provides:
  - .github/workflows/ci.yml (lint-and-test + smoke-train jobs, ubuntu-latest / Python 3.11, push+PR, fixture-only)
  - tests/README.md mapping all four REPO-04 named test types to concrete passing tests
  - ruff-clean tree (last F401 removed from tests/test_fairness.py)
  - final repo-structure + zero-AI-reference honesty audit (REPO-01, D-06) — push-ready repo
affects: [user's GitHub/HF push (final milestone action)]

# Tech tracking
tech-stack:
  added: [GitHub Actions (actions/checkout@v4, actions/setup-python@v5 with pip cache)]
  patterns: [CI runs exactly the locally-verified commands (ruff check ., python -m pytest -q, python -m src.training.build_placeholder), fixture-only CI with no dataset download]

key-files:
  created: [.github/workflows/ci.yml, tests/README.md]
  modified: [tests/test_fairness.py, README.md, src/config.py, tests/test_leakage.py]

key-decisions:
  - "No CI badge added to README: repo has no GitHub remote yet, so any badge slug would be guessed/fake (user rule: no fake badges); ci.yml carries a top-of-file comment with the badge URL pattern for after the push"
  - "Smoke-train validated locally via a temp-path build() call so the committed placeholder.joblib is never dirtied; CI runs the plain module command in a throwaway workspace"
  - "Three internal-attribution comments found by the D-06 sweep in src/config.py and tests/test_leakage.py reworded at the source (content preserved, attribution removed)"

patterns-established:
  - "tests/README.md is the discoverable REPO-04 map: named test type -> concrete files -> what it proves, linked from the front-page Testing section"

requirements-completed: [REPO-01, REPO-04, REPO-05]

# Metrics
duration: 5min
completed: 2026-07-10
---

# Phase 6 Plan 02: Rigor & Audit Summary

**GitHub Actions CI (ruff lint + 162-test fixture-only pytest + placeholder smoke-train, every command pre-verified locally), a REPO-04 named-test-type map in tests/README.md, a ruff-clean tree, and a passed final repo-structure/zero-AI-reference audit**

## Performance

- **Duration:** ~5 min
- **Started:** 2026-07-11T02:54:55Z
- **Completed:** 2026-07-11T02:59:43Z
- **Tasks:** 3
- **Files modified:** 6

## Accomplishments

- REPO-04 mapping re-verified against the live suite (37 targeted tests green, anchor test names grep-confirmed) and published in `tests/README.md`: leakage (`test_leakage.py`), pipeline round-trip (`test_artifact.py` + `test_run.py`), serving regression (`test_inference.py` + `test_examples.py`), SHAP sanity bounds (`test_explain.py`); README Testing section links to it — no gap-fill was needed, all four types already had concrete tests
- Lint made fully clean: removed the sole `ruff check .` failure (F401 unused `import numpy as np`, tests/test_fairness.py:9, deferred from 06-01) — `ruff check .` exits 0
- `.github/workflows/ci.yml` (REPO-05, D-02): `lint-and-test` job (ruff + full pytest) and `smoke-train` job (rebuilds the placeholder artifact via `python -m src.training.build_placeholder`, then loads it and scores the `clear_decline` example through `score_with_bundle`) on ubuntu-latest / Python 3.11 with pip caching, push + pull_request triggers, concurrency cancellation; YAML parse-validated and every invoked command run green locally
- Final audit (REPO-01, D-06) passed: `data/raw/` and `reports/` gitignored (child-path checks, separate invocations), `git ls-files models/` returns exactly `models/placeholder.joblib`, no tracked file >5MB, HF YAML front matter byte-exact, "not a production lending system" present in both README (3x) and MODEL_CARD (1x), honesty grep clean across src/ tests/ app.py README.md MODEL_CARD.md LICENSE docs/ data/README.md .github/ pyproject.toml requirements*.txt
- README repository-layout tree updated to name `.github/workflows/`, `docs/`, `LICENSE`, `MODEL_CARD.md`, and the `tests/README.md` map
- Final gate on the finished tree: `ruff check .` exit 0, `python -m pytest -q` 162 passed

## Task Commits

Each task was committed atomically:

1. **Task 1: REPO-04 test-type mapping + tests/README.md + ruff clean** - `a46c7f1` (docs)
2. **Task 2: GitHub Actions CI (lint + tests + smoke-train)** - `4721a65` (chore)
3. **Task 3: Final repo-structure and honesty audit** - `e557427` (docs)

## Files Created/Modified

- `.github/workflows/ci.yml` - CI: lint-and-test + smoke-train jobs, ubuntu-latest / Python 3.11, fixture-only
- `tests/README.md` - REPO-04 named-test-type -> concrete test mapping table + suite overview
- `tests/test_fairness.py` - removed unused numpy import (last ruff F401)
- `README.md` - Testing section links tests/README.md; layout tree names .github/, docs/, LICENSE, MODEL_CARD.md
- `src/config.py` - two comment rewordings (attribution removed, content preserved)
- `tests/test_leakage.py` - one comment rewording (attribution removed)

## Decisions Made

- No CI badge in README until the user pushes to a real GitHub remote (a guessed slug is a fake badge); ci.yml documents the badge URL pattern in a top-of-file comment
- Local smoke-train validation used a temp-path `build()` call so the committed `models/placeholder.joblib` stayed byte-identical (`git status --porcelain` empty after validation)

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Reworded three AI-attribution comments surfaced by the D-06 honesty sweep**
- **Found during:** Task 3 (the sweep is the plan's own audit step; the plan instructs "remove/reword at the source")
- **Issue:** `grep -riE "claude|..."` hit two comments in `src/config.py` (lines 103, 144) and one in `tests/test_leakage.py` (line 100) — internal "Claude discretion" phrasing from earlier phases
- **Fix:** Reworded each comment to keep its technical content (threshold tunability, anchor rationale, skip-by-design note) without the attribution
- **Files modified:** src/config.py, tests/test_leakage.py
- **Commit:** e557427

Everything else executed exactly as written (all four REPO-04 types pre-existed; no gap-fill tests were needed).

## Issues Encountered

None.

## Known Stubs

None — this plan shipped only CI config and documentation; no data-flow stubs were introduced. The CI badge is intentionally absent (not a stub) until the user creates the GitHub remote.

## User Setup Required

**Before the public GitHub/HF push (user's action):**
- `CLAUDE.md` and `.planning/` are tracked internal-workflow files. Exclude them from the public push (e.g. `git rm --cached -r CLAUDE.md .planning/` + gitignore entries, or a filtered export/branch) — this exclusion is a push-time call, deliberately not made by this plan.
- After pushing, optionally add the CI status badge to README.md using the URL pattern documented at the top of `.github/workflows/ci.yml`.

## Next Phase Readiness

- This is the final plan of the final phase. The repo is push-ready: lint clean, 162 tests green, CI defined, docs honest, structure audited.
- Remaining actions are the user's: (optional) download the Kaggle CSV + retrain + refresh the README metrics table, exclude internal workflow files, push to GitHub, upload the HF Space.

---
*Phase: 06-repo-polish-tests-ci-documentation*
*Completed: 2026-07-10*

## Self-Check: PASSED

All created files exist (.github/workflows/ci.yml, tests/README.md, 06-02-SUMMARY.md); all task commits verified (a46c7f1, 4721a65, e557427); ruff clean; 162 tests passed; D-06 honesty grep clean; HF front matter intact.
