---
phase: 01-data-foundation-leakage-safe-feature-engineering
plan: 02
subsystem: data
tags: [pandas, pytest, target-definition, cohort-filtering, lending-club]

# Dependency graph
requires:
  - phase: 01-data-foundation-leakage-safe-feature-engineering (plan 01)
    provides: "src/config.py constants (BAD_STATUSES, GOOD_STATUSES, DROP_STATUSES, TERM_MONTHS, DATA_SNAPSHOT, TARGET_COL, RAW_CSV_PATH, RAW_CSV_NAME) and tests/fixtures/synthetic_lc.py"
provides:
  - "src/data/load.py: load_raw(path=None) with a file-missing guard raising an actionable FileNotFoundError; _normalize() parsing issue_d to datetime64 and stripping the term whitespace quirk"
  - "src/data/clean.py: build_target() (D-08/D-09 binary bad/good label, drops ambiguous statuses), filter_matured_cohort() (D-07 seasoned-cohort filter), clean() composition"
  - "tests/test_load.py, tests/test_target.py: full behavioral proof of the loader/target/cohort contracts on the synthetic fixture"
affects: [01-03-split-features-leakage-test]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "Pure _normalize()/build_target()/filter_matured_cohort() functions factored out from I/O (load_raw) so every behavior is unit-testable against the synthetic fixture without touching the real 1.6GB CSV"
    - "Vectorized month-based maturity arithmetic via Series.dt.to_period('M') + int-months instead of row-wise DateOffset application (avoids pandas' object-dtype PerformanceWarning)"

key-files:
  created:
    - src/data/load.py
    - src/data/clean.py
    - tests/test_load.py
    - tests/test_target.py
  modified: []

key-decisions:
  - "Malformed-row handling at load time (Claude's discretion per plan): drop rows where issue_d fails to parse (NaT) or loan_status is null, since neither can be chronologically split nor labeled; no feature-value imputation happens at this stage (deferred to Phase 2 preprocessing)"
  - "Maturity computed via Period arithmetic (issue_d.dt.to_period('M') + months) rather than row-wise DateOffset, since issue_d is always day=1 (parsed from LC's %b-%Y format) — exact and fully vectorized, avoiding a pandas PerformanceWarning"

patterns-established:
  - "Loader normalization (_normalize) is separate from disk I/O (load_raw), letting every downstream test exercise the exact same code path the real CSV load will use, against the synthetic fixture"
  - "clean() is a pure two-step composition (build_target -> filter_matured_cohort) documented to require loader-normalized input, keeping the target/cohort logic independently testable from the loader"

requirements-completed: [DATA-01, DATA-02, DATA-03]

# Metrics
duration: 12min
completed: 2026-07-08
---

# Phase 1 Plan 2: Raw-Data Loading & Target/Cohort Definition Summary

**Leakage-safe Lending Club ingestion layer: a fail-loud CSV loader plus a `bad = Charged Off | Default` target and matured-cohort filter, both proven against the synthetic fixture with zero row-count ambiguity.**

## Performance

- **Duration:** 12 min
- **Started:** 2026-07-08T13:44:30Z (approx.)
- **Completed:** 2026-07-08T13:46:56Z
- **Tasks:** 2
- **Files modified:** 4 created

## Accomplishments
- `src/data/load.py::load_raw()` raises a `FileNotFoundError` naming both `accepted_2007_to_2018Q4.csv` and `data/raw` when the manually-placed Kaggle file is absent (DATA-01) — never a silent failure
- `_normalize()` parses `issue_d` via LC's raw `%b-%Y` format to real datetime64 and strips the `" 36 months"` → `"36 months"` whitespace quirk so it matches `config.TERM_MONTHS` keys
- `src/data/clean.py::build_target()` implements the exact D-08/D-09 target: `bad=1` for Charged Off/Default, `bad=0` for Fully Paid, with every `DROP_STATUSES` row (Current/Issued/In Grace Period/Late variants/does-not-meet-policy) and any unrecognized status excluded — never silently coerced into a class
- `filter_matured_cohort()` implements D-07: keeps only loans whose full 36/60-month term has elapsed relative to `issue_d` against `DATA_SNAPSHOT` ("2018-12-31"), computed via vectorized Period arithmetic
- Activated the forward-guarded survivor-size/categorical-balance contract test in `tests/test_config.py` written in plan 01-01 — went from 9 passed/1 skipped to 18 passed/0 skipped with no code changes to that test file
- Full local test suite: **18 passed, 0 skipped**, no warnings

## Task Commits

Each task was committed atomically:

1. **Task 1: src/data/load.py — raw loader with file-missing guard** - `5f117e7` (feat)
2. **Task 2: src/data/clean.py — target definition + matured-cohort filter** - `6d7cf51` (feat)

**Plan metadata:** (this commit)

## Files Created/Modified
- `src/data/load.py` - `load_raw(path=None)` with `FileNotFoundError` guard; `_normalize()` parsing `issue_d`/stripping `term`
- `src/data/clean.py` - `build_target()`, `filter_matured_cohort()`, `clean()` implementing D-07/D-08/D-09
- `tests/test_load.py` - 3 tests: missing-file guard, normalization, CSV round-trip row count
- `tests/test_target.py` - 5 tests: label mapping, drop-status exclusion, seasoning filter, bad-column NaN/binary contract, exact 48-row `clean()` survivor count

## Decisions Made
- Dropped rows with unparseable `issue_d` (NaT) or null `loan_status` at load time — neither can be split chronologically nor labeled; explicitly did NOT impute any feature NaNs here (deferred to Phase 2 preprocessing per the plan's stated boundary).
- Computed cohort maturity via `Series.dt.to_period("M") + months` instead of applying `pd.DateOffset(months=...)` row-by-row — mathematically identical here (issue_d is always day=1) but fully vectorized, which also eliminated a pandas `PerformanceWarning` that the row-wise version raised during test runs.

## Deviations from Plan

None - plan executed exactly as written. The one implementation refinement (vectorizing the maturity-date computation with Period arithmetic instead of the plan's suggested row-wise `DateOffset.apply`) is explicitly invited by the plan's own text ("Use a vectorized equivalent if preferred") and produces byte-identical maturity dates — verified by all cohort tests passing, including the exact 48-row survivor-count assertion.

## Issues Encountered

The plan's suggested `df["issue_d"] + months.apply(lambda m: pd.DateOffset(months=int(m)))` pattern works but triggers a pandas `PerformanceWarning: Adding/subtracting object-dtype array to DatetimeArray not vectorized`. Resolved during Task 2 by switching to `(df["issue_d"].dt.to_period("M") + months.astype(int)).dt.to_timestamp()`, which the plan explicitly permitted as an alternative and is exact given `issue_d` is always day=1.

## User Setup Required

None - no external service configuration required. The real Kaggle CSV placement (manual, per D-02) remains documented in `data/README.md` from plan 01-01 and is exercised only via the `FileNotFoundError` guard test here, not required for the test suite to pass.

## Next Phase Readiness

- `src/data/load.py::load_raw`/`_normalize` and `src/data/clean.py::build_target`/`filter_matured_cohort`/`clean` are ready for plan 01-03 (chronological split, feature allowlist application, leakage test) to import directly.
- The forward-guarded survivor-size/categorical-balance test from plan 01-01 (`tests/test_config.py::test_fixture_survivor_size_and_categorical_balance`) is now active and green, empirically confirming >=40 matured/labeled survivors with >=2 rows per class per category — the exact substrate plan 01-03's split needs to guarantee non-degenerate class balance in every split fold.
- No blockers. Local environment remains Python 3.11.0 / pandas 2.3.3 / scikit-learn 1.5.2 / pytest 8.3.4 (slightly behind `pyproject.toml`'s pinned floors) — no version-specific syntax was needed in this plan either; still flagged for eventual reconciliation before relying on pandas 3.0-only behavior.

---
*Phase: 01-data-foundation-leakage-safe-feature-engineering*
*Completed: 2026-07-08*

## Self-Check: PASSED

All 4 created files verified present on disk; both task commits (`5f117e7`, `6d7cf51`) verified present in git history.
