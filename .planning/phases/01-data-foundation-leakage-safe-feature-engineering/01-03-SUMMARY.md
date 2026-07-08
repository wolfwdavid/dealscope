---
phase: 01-data-foundation-leakage-safe-feature-engineering
plan: 03
subsystem: data
tags: [pandas, scikit-learn, pytest, feature-allowlist, leakage-test, time-split, fair-lending]

# Dependency graph
requires:
  - phase: 01-data-foundation-leakage-safe-feature-engineering (plan 01)
    provides: "src/config.py constants (FEATURE_ALLOWLIST, EXCLUDED_LC_DECISION, EXCLUDED_LEAKAGE, PROXY_COLS, SPLIT_COL, SPLIT_FRACTIONS, LEAKAGE_AUC_THRESHOLD, TARGET_COL) and tests/fixtures/synthetic_lc.py"
  - phase: 01-data-foundation-leakage-safe-feature-engineering (plan 02)
    provides: "src/data/clean.py::clean() (labeled, matured-cohort frame) and src/data/load.py::_normalize()"
provides:
  - "src/features/select.py: select_features(df) -> (X_model, proxy_df); enforces FEATURE_ALLOWLIST by construction, carves PROXY_COLS into a separate never-modeled frame"
  - "src/training/split.py: time_aware_split(df) -> dict[str, DataFrame]; strictly chronological train/calibration/validation/test slices by issue_d, zero random shuffle"
  - "tests/test_leakage.py: DATA-05's CI-breaking guard — allowlist-disjointness assertion + add-k(k=10)-smoothed standalone single-feature AUC check, with a proven-firing positive control"
  - "tests/test_features.py, tests/test_split.py: full behavioral proof of the selection/split contracts"
affects: [02-model-training]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Allowlist enforced by construction: select_features() builds X_model via an explicit .loc column list from FEATURE_ALLOWLIST, not by remembering to drop denylisted columns"
    - "Proxy carve-out: redlining-adjacent columns (zip_code/addr_state/emp_title) live in a structurally separate DataFrame sharing the model frame's index, never concatenated back in"
    - "Position-based chronological split: sort by issue_d (stable mergesort) then integer row-index cuts from SPLIT_FRACTIONS — deterministic, no train_test_split/shuffle anywhere"
    - "Smoothed (add-k, k=10) target encoding for the leakage test's categorical standalone-AUC check, replacing naive groupby-mean which saturates to 0/1 on small samples and produces false-positive leakage flags"

key-files:
  created:
    - src/features/select.py
    - src/training/split.py
    - tests/test_features.py
    - tests/test_split.py
    - tests/test_leakage.py
  modified:
    - tests/fixtures/synthetic_lc.py

key-decisions:
  - "select_features() fails loudly (ValueError) if any FEATURE_ALLOWLIST column is missing from the input frame, rather than silently shrinking the model's feature set on schema drift"
  - "time_aware_split() guards against too-small/degenerate input (n<4, or any resulting slice empty) with an explicit ValueError rather than silently returning empty splits"
  - "Fixed two accidental confounds in tests/fixtures/synthetic_lc.py surfaced by the leakage test's standalone-AUC guard: emp_length (n % 6) and delinq_2yrs (n % 4) shared a factor of 2 with the target's period-2 cycle, perfectly aliasing them with bad by fixture-construction accident rather than genuine signal. Fixed via the same (n // 2) % k coprime-hop technique the fixture already used for term/home/verif/purpose."
  - "Widened fico_range_low/high and dti jitter relative to their intentionally-realistic bad-correlated class-mean gap, dropping their standalone AUC from ~0.87-0.93 (too separable, would have failed the leakage guard on non-leaky data) to ~0.61-0.70 — comfortably under LEAKAGE_AUC_THRESHOLD (0.75) without loosening the threshold itself"
  - "DATE_FEATURES (earliest_cr_line) is skipped in the standalone-AUC loop by design — it is a raw date string at this pipeline stage, not yet a numeric credit-age-years feature, and converting it is out of this plan's scope"

patterns-established:
  - "select_features()/time_aware_split() are the sole entry points Phase 2 (model training) will call to get a model-ready, leakage-free, chronologically-split dataset — no other module re-derives allowlist or split logic"
  - "tests/test_leakage.py is the permanent CI-breaking regression guard: any future PR that adds a disallowed column to X_model or introduces an over-separable feature will fail this test"

requirements-completed: [DATA-04, DATA-05, DATA-06]

# Metrics
duration: 10min
completed: 2026-07-08
---

# Phase 1 Plan 3: Feature Selection, Chronological Split & Leakage Test Summary

**Allowlist-enforced `select_features()` with a separate proxy frame, a strictly chronological `time_aware_split()` on issue_d, and a CI-breaking leakage test using add-k(k=10)-smoothed standalone-AUC scoring — all 32 Phase 1 tests green, including a proven-firing positive control on injected `total_pymnt` leakage.**

## Performance

- **Duration:** ~10 min
- **Started:** 2026-07-08T13:50:02Z
- **Completed:** 2026-07-08T13:57:46Z
- **Tasks:** 3
- **Files modified:** 5 created, 1 modified

## Accomplishments
- `src/features/select.py::select_features()` returns `(X_model, proxy_df)`: the model frame is exactly `FEATURE_ALLOWLIST` in order (DATA-04), with LC-decision/leakage/proxy columns structurally unreachable; proxy columns are preserved separately for Phase 3 fairness use, never fed to the model
- `src/training/split.py::time_aware_split()` produces four chronological, non-overlapping, full-coverage slices by `issue_d` via stable sort + integer row-index cuts from `SPLIT_FRACTIONS` — provably deterministic and never randomly shuffled (DATA-06)
- `tests/test_leakage.py` — Phase 1's highest-value regression guard (DATA-05): asserts the model frame is disjoint from every disallowed column set, asserts every allowlisted feature's smoothed standalone AUC stays under `LEAKAGE_AUC_THRESHOLD` (0.75) on the legitimate synthetic fixture, and proves the guard actually fires by injecting a `total_pymnt` leak and confirming it's flagged
- Fixed two accidental fixture confounds (`emp_length`, `delinq_2yrs`) that the new leakage guard itself surfaced — they were perfectly aliased with the target by a fixture-construction accident, not by genuine signal
- Full suite: **32 passed, 0 skipped**

## Task Commits

Each task was committed atomically:

1. **Task 1: src/features/select.py — allowlist feature selection + proxy carve-out** - `e6cf137` (feat)
2. **Task 2: src/training/split.py — strictly chronological time-aware split** - `05656a3` (feat)
3. **Task 3: tests/test_leakage.py — allowlist enforcement + standalone-AUC guard (DATA-05)** - `92fafa4` (feat, includes fixture fix)

**Plan metadata:** (this commit)

## Files Created/Modified
- `src/features/select.py` - `select_features(df)` enforcing `FEATURE_ALLOWLIST` by construction; fail-loud on schema drift
- `src/training/split.py` - `time_aware_split(df)` producing 4 chronological slices via stable sort + fraction-based row cuts
- `tests/test_features.py` - 5 tests: exact allowlist columns/order, LC-decision/leakage absence, proxy absence from model frame, proxy frame presence/index-sharing, missing-column ValueError
- `tests/test_split.py` - 6 tests: monotone non-overlapping boundaries, full row recovery with no dupes, fraction-proportional sizing, determinism, too-small-frame guard, no-random-shuffle source check
- `tests/test_leakage.py` - 3 tests: allowlist-disjointness, smoothed standalone-AUC guard on legitimate features, positive-control guard-fires-on-injected-leakage
- `tests/fixtures/synthetic_lc.py` - Fixed `emp_length`/`delinq_2yrs` accidental target-aliasing; widened `fico_range_low/high`/`dti` jitter to reduce standalone AUC from leakage-guard-failing (~0.87-0.93) to safely-passing (~0.61-0.70)

## Decisions Made
- Enforced the allowlist by explicit `.loc` column construction rather than a "drop denylisted columns" approach — structurally impossible for a disallowed column to reach `X_model`, matching D-05's audit-friendly philosophy.
- `time_aware_split()` guards (missing/non-datetime split column, `n<4`, any empty resulting slice) all raise `ValueError` rather than degrading silently — consistent with the fail-loud pattern established in plans 01-01/01-02.
- Fixed the fixture's accidental `emp_length`/`delinq_2yrs` target confounds using the exact same coprime-hop technique (`(n // 2) % k`) plan 01-01 already used for `term`/`home_ownership`/`verification_status`/`purpose`, for consistency.
- Reduced `fico_range_low/high`/`dti`'s intentionally-realistic bad-correlation strength (wider jitter, smaller class-mean gap) rather than raising `LEAKAGE_AUC_THRESHOLD` — the threshold is a project-level constant from `src/config.py` and must stay authoritative; the fixture, not the test, was miscalibrated.

## Deviations from Plan

### Auto-fixed Issues

**1. [Rule 1 - Bug] Fixed accidental target-aliasing in `emp_length` and `delinq_2yrs` synthetic fixture columns**
- **Found during:** Task 3 (writing `tests/test_leakage.py`'s standalone-AUC guard)
- **Issue:** `emp_length` was assigned via `_EMP_LENGTHS[n % 6]` and `delinq_2yrs` via `n % 4`. Since both moduli (6, 4) share a factor of 2 with the target's `bad = n % 2` construction, every category's parity perfectly determined `bad` — an unintended fixture-construction artifact, not a genuine leakage-style signal. This produced standalone AUCs of 1.0 (`emp_length`) and 0.75 (`delinq_2yrs`), which the new leakage guard correctly flagged as suspicious.
- **Fix:** Switched both to `(n // 2) % k` — the same coprime-hop technique plan 01-01 already used to decorrelate `term`/`home_ownership`/`verification_status`/`purpose` from `bad`. Verified via direct simulation: both now score exactly 0.5 standalone AUC (fully decorrelated).
- **Files modified:** `tests/fixtures/synthetic_lc.py`
- **Verification:** `python -m pytest -q` — 32 passed, 0 skipped; manual AUC recomputation confirmed all `NUMERIC_FEATURES`/`CATEGORICAL_FEATURES` now sit between 0.50 and 0.70, safely under the 0.75 threshold.
- **Committed in:** `92fafa4` (Task 3 commit)

**2. [Rule 1 - Bug] Widened `fico_range_low/high` and `dti` jitter to reduce over-separability**
- **Found during:** Task 3 (same investigation as above)
- **Issue:** The fixture's intentional bad-vs-good class-mean gap for `fico_range_low`/`dti` (40-point FICO gap, 8-point DTI gap) was too large relative to its jitter range on only 48 rows, producing standalone AUCs of 0.927 (`fico_range_low`/`fico_range_high`) and 0.875 (`dti`) — both well above `LEAKAGE_AUC_THRESHOLD` (0.75) despite being a deliberately-realistic (not leaky) signal.
- **Fix:** Reduced the class-mean gap (40→20 for FICO, 8→2 for DTI) and widened the jitter range so within-class noise dominates over the between-class offset, per the plan's explicit "fix the fixture, not the threshold" guidance. Verified via direct simulation: `fico_range_low/high` now ~0.70, `dti` now ~0.61.
- **Files modified:** `tests/fixtures/synthetic_lc.py`
- **Verification:** `python -m pytest -q` — 32 passed, 0 skipped; `LEAKAGE_AUC_THRESHOLD` in `src/config.py` was NOT modified.
- **Committed in:** `92fafa4` (Task 3 commit)

---

**Total deviations:** 2 auto-fixed (both Rule 1 - bug fixes to test fixture infrastructure, surfaced by the very guard they were meant to validate)
**Impact on plan:** Both fixes were necessary for `tests/test_leakage.py`'s standalone-AUC guard to correctly discriminate "legitimate synthetic signal" from "leakage" — a flaky/over-separable fixture would have either forced a threshold change (explicitly disallowed) or left the leakage test permanently red. No scope creep: `src/features/select.py`, `src/training/split.py`, and the leakage-test logic itself are exactly as specified in the plan.

## Issues Encountered

The initial fixture (from plan 01-01) was well-designed for its own concerns (categorical balance, drop-status/cohort-filter exercising) but wasn't validated against a standalone-AUC leakage check, since that check didn't exist until this plan. Two of its raw numeric/categorical filler formulas happened to alias with the target's construction. Caught immediately by running the new leakage test's Test 2 before committing, confirmed via direct AUC computation, and fixed at the source (the fixture) rather than loosening the guard — exactly the "fix the encoding/fixture per the plan, not the threshold" directive for this execution.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- `src/features/select.py::select_features` and `src/training/split.py::time_aware_split` are ready for Phase 2 (model training) to import directly: call `select_features(clean(...))` to get `(X_model, proxy_df)`, then `time_aware_split(clean_df)` to get chronological train/calibration/validation/test slices before fitting.
- `tests/test_leakage.py` is now a permanent, CI-breaking regression guard — any future PR that adds a disallowed column to `X_model` or introduces an over-separable feature will fail this test immediately.
- Phase 1 is now complete: DATA-01 through DATA-06 all implemented and tested (18 config/fixture tests + 5 load/target tests + 5 feature-selection tests + 6 split tests + 3 leakage tests = 32 passing tests, 0 skipped).
- No blockers. Local environment remains Python 3.11.0 / pandas 2.3.3 / scikit-learn 1.5.2 / pytest 8.3.4 (slightly behind `pyproject.toml`'s pinned floors, as flagged in plans 01-01/01-02) — still no version-specific syntax required; worth reconciling before Phase 2 relies on pandas 3.0-only Copy-on-Write semantics or scikit-learn 1.9-only APIs.

---
*Phase: 01-data-foundation-leakage-safe-feature-engineering*
*Completed: 2026-07-08*

## Self-Check: PASSED

All 6 created/modified files verified present on disk; all 3 task commits (`e6cf137`, `05656a3`, `92fafa4`) verified present in git history.
