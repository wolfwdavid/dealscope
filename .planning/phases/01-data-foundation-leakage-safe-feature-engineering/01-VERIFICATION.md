---
phase: 01-data-foundation-leakage-safe-feature-engineering
verified: 2026-07-08T14:02:19Z
status: passed
score: 5/5 must-haves verified
---

# Phase 1: Data Foundation & Leakage-Safe Feature Engineering Verification Report

**Phase Goal:** A clean, leakage-free, time-aware dataset and feature set exists that every downstream phase can trust.
**Verified:** 2026-07-08T14:02:19Z
**Status:** passed
**Re-verification:** No — initial verification

## Goal Achievement

### Observable Truths (ROADMAP.md Phase 1 Success Criteria)

| # | Truth | Status | Evidence |
|---|-------|--------|----------|
| 1 | The raw Lending Club CSV loads from a local file and is never tracked by git | ✓ VERIFIED | `src/data/load.py::load_raw()` reads `config.RAW_CSV_PATH` and raises `FileNotFoundError` with actionable instructions if absent (tested in `tests/test_load.py::test_load_raw_missing_file_raises_actionable_error`). `.gitignore` line 1 is `data/raw/`; `git check-ignore -v data/raw/accepted_2007_to_2018Q4.csv` confirms the pattern matches; `git ls-files | grep data/raw` returns nothing — never committed. |
| 2 | The `bad` target is `Charged Off \| Default`, excludes right-censored statuses, restricted to seasoned cohort | ✓ VERIFIED | `src/data/clean.py::build_target()` keeps only `BAD_STATUSES \| GOOD_STATUSES` rows (drops all `DROP_STATUSES` incl. Current/Issued/In Grace Period as a side effect of the allowlist-keep). `filter_matured_cohort()` computes `maturity = issue_d + term_months` and keeps only `maturity <= DATA_SNAPSHOT`. Proven by `tests/test_target.py` (5 tests, all pass): no-NaN binary target, zero DROP_STATUSES survivors, unmatured rows excluded. |
| 3 | Feature set built from documented allowlist file, application-time-only, no LC-decision/post-origination fields | ✓ VERIFIED | `src/config.py::FEATURE_ALLOWLIST` (18 cols) is a plain tuple of `NUMERIC_FEATURES + CATEGORICAL_FEATURES + DATE_FEATURES`; `docs/FEATURE_MANIFEST.md` documents every included column's application-time rationale and every excluded column's exclusion reason (LC decision, leakage, proxy) in tables. `src/features/select.py::select_features()` enforces the allowlist by construction (`.loc[:, list(FEATURE_ALLOWLIST)]`), fails loudly on schema drift. |
| 4 | Automated leakage test fails the build if a disallowed feature is present or standalone AUC too high | ✓ VERIFIED | `tests/test_leakage.py` — allowlist-disjointness test, standalone-AUC guard test using `config.LEAKAGE_AUC_THRESHOLD` (not hardcoded), and a positive control that injects a near-perfectly-separating `total_pymnt` column and asserts `_standalone_auc(...) > config.LEAKAGE_AUC_THRESHOLD` (confirmed by direct read: assertion present at line 119-123, references `config.LEAKAGE_AUC_THRESHOLD` not a magic number). Test file is collected and passes as part of the full suite. |
| 5 | Train/calibration/validation/test slices produced by time-aware split on `issue_d`, never random shuffle | ✓ VERIFIED | `src/training/split.py::time_aware_split()` sorts by `SPLIT_COL` with stable mergesort and cuts by cumulative `SPLIT_FRACTIONS` row counts — no `train_test_split`/`shuffle=True` anywhere in `src/` or `tests/` (`grep -rn "train_test_split\|shuffle=True" src/ tests/` returns zero matches in source; `tests/test_split.py::test_split_source_has_no_random_shuffle` explicitly greps the module source for these strings and asserts absence). |

**Score:** 5/5 truths verified

### Required Artifacts

| Artifact | Expected | Status | Details |
|----------|----------|--------|---------|
| `src/config.py` | Single source of truth: FEATURE_ALLOWLIST, EXCLUDED_*, PROXY_COLS, split fractions, threshold, seed, paths | ✓ VERIFIED | 104 lines. All constants present exactly as specified: `FEATURE_ALLOWLIST` (18 cols), `EXCLUDED_LC_DECISION`, `EXCLUDED_LEAKAGE`, `PROXY_COLS`, `SPLIT_FRACTIONS` (sums to 1.0), `LEAKAGE_AUC_THRESHOLD = 0.75`, `RANDOM_SEED = 42`. |
| `docs/FEATURE_MANIFEST.md` | Human-readable allowlist + exclusion rationale | ✓ VERIFIED | 132 lines. Contains full tables for allowlisted numeric/categorical/date columns, LC-decision exclusions, leakage exclusions, proxy exclusions, and the AUC sanity-ceiling discussion. Contains `grade`, `zip_code`, `int_rate` substrings. |
| `tests/fixtures/synthetic_lc.py` | `make_synthetic_lc()` LC-shaped synthetic frame | ✓ VERIFIED / WIRED | Imported and used by `tests/conftest.py`, `tests/test_config.py`, `tests/test_load.py`, `tests/test_target.py`, `tests/test_features.py`, `tests/test_split.py`, `tests/test_leakage.py` — the entire Phase 1 test suite runs on it, no real CSV required. |
| `.gitignore` | Ensures raw/interim data never committed | ✓ VERIFIED | Contains `data/raw/`, `data/interim/`, `data/processed/*.parquet`. `git check-ignore` confirms pattern match; `git ls-files` confirms zero tracked files under `data/raw`. |
| `tests/test_config.py` | Allowlist invariant tests | ✓ VERIFIED | 115 lines, 10 tests, all pass. Disjointness, exact-membership, split-fraction-sum, fixture-schema-drift, survivor-size/categorical-balance contracts all covered. |
| `src/data/load.py` | `load_raw()` with file-missing guard, issue_d/term normalization | ✓ VERIFIED / WIRED | Contains `FileNotFoundError` message with `data/raw` + `accepted_2007_to_2018Q4.csv`; contains `format="%b-%Y"`. Imported by `src/data/clean.py` tests (via `_normalize`), `tests/test_leakage.py`, `tests/test_config.py`. |
| `src/data/clean.py` | `build_target()`, `filter_matured_cohort()`, `clean()` | ✓ VERIFIED / WIRED | Contains `build_target`, `filter_matured_cohort`, `BAD_STATUSES`. Imported by `src/features/select.py` test chain and `tests/test_leakage.py`. |
| `src/features/select.py` | `select_features()` returning (X_model, proxy_frame) | ✓ VERIFIED / WIRED | Enforces allowlist via explicit `.loc` column selection; fail-loud `ValueError` on missing allowlist columns; proxy carve-out kept separate. Imported by `tests/test_leakage.py`. |
| `src/training/split.py` | `time_aware_split()` — chronological 4-way split | ✓ VERIFIED / WIRED | Contains `sort_values`, `SPLIT_FRACTIONS`; does NOT contain `train_test_split` or `shuffle=True`. Covered by 6 tests in `tests/test_split.py`. |
| `tests/test_leakage.py` | Allowlist-enforcement + standalone-AUC guard (CI-breaking) | ✓ VERIFIED | 126 lines, 3 tests, all pass. Uses `config.LEAKAGE_AUC_THRESHOLD` (not hardcoded), uses add-k=10 smoothed categorical encoding (not bare `groupby().transform("mean")`), positive control genuinely asserts failure on injected leakage. |

### Key Link Verification

| From | To | Via | Status | Details |
|------|-----|-----|--------|---------|
| `tests/test_config.py` | `src/config.py` | `from src.config import ...` | ✓ WIRED | Direct import of all named constants confirmed. |
| `tests/conftest.py` | `tests/fixtures/synthetic_lc.py` | `make_synthetic_lc()` fixture wrapper | ✓ WIRED | Confirmed present and used across all Phase 1 test files. |
| `src/data/clean.py` | `src/config.py` | `from src import config` | ✓ WIRED | Used for `BAD_STATUSES`, `GOOD_STATUSES`, `TERM_MONTHS`, `DATA_SNAPSHOT`, `TARGET_COL`. |
| `src/data/load.py` | `config.RAW_CSV_PATH` | default-path + existence guard | ✓ WIRED | `load_raw()` defaults to `config.RAW_CSV_PATH`, raises `FileNotFoundError` referencing `config.RAW_CSV_NAME`. |
| `tests/test_target.py` | `tests/fixtures/synthetic_lc.py` | `synthetic_lc` fixture | ✓ WIRED | Confirmed used via conftest fixture chain. |
| `src/features/select.py` | `src/config.py` | `FEATURE_ALLOWLIST` + `PROXY_COLS` import | ✓ WIRED | Confirmed by direct read of select.py; test suite exercises both halves. |
| `src/training/split.py` | `issue_d` ordering | `sort_values` + cumulative-fraction cuts | ✓ WIRED | Confirmed by direct read; `SPLIT_FRACTIONS` order (train, calibration, validation, test) matches fixed cut sequence. |
| `tests/test_leakage.py` | `src/features/select.py` + `src/config.py` | subset/disjoint + `roc_auc_score` | ✓ WIRED | Confirmed by direct read; both `select_features` and `config.LEAKAGE_AUC_THRESHOLD` are exercised. |

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
|-------------|-------------|--------------|--------|----------|
| DATA-01 | 01-02-PLAN.md | Load LC dataset from local raw file, never committed to git | ✓ SATISFIED | `src/data/load.py::load_raw()` + `.gitignore` `data/raw/` + `git ls-files` confirms zero tracked files. |
| DATA-02 | 01-02-PLAN.md | Define bad target as Charged Off\|Default, exclude right-censored statuses | ✓ SATISFIED | `src/data/clean.py::build_target()`, tested in `tests/test_target.py`. |
| DATA-03 | 01-02-PLAN.md | Restrict to seasoned loan cohort (avoid survivorship bias) | ✓ SATISFIED | `src/data/clean.py::filter_matured_cohort()`, tested in `tests/test_target.py::test_filter_matured_cohort_excludes_unmatured_rows`. |
| DATA-04 | 01-01-PLAN.md, 01-03-PLAN.md | Documented allowlist of application-time-only fields | ✓ SATISFIED | `src/config.py::FEATURE_ALLOWLIST`, `docs/FEATURE_MANIFEST.md`, `src/features/select.py::select_features()`. |
| DATA-05 | 01-03-PLAN.md | Automated leakage test enforces allowlist + flags high standalone AUC | ✓ SATISFIED | `tests/test_leakage.py` (3 tests, all pass, positive control confirmed genuinely firing). |
| DATA-06 | 01-03-PLAN.md | Time-aware split by issue_d, no random shuffle | ✓ SATISFIED | `src/training/split.py::time_aware_split()`, no `train_test_split`/`shuffle=True` anywhere in src/tests. |

No orphaned requirements — all 6 DATA-01..06 IDs from REQUIREMENTS.md are claimed by exactly one Phase 1 plan each, matching the ROADMAP.md `**Requirements**: DATA-01, DATA-02, DATA-03, DATA-04, DATA-05, DATA-06` line.

### Anti-Patterns Found

None. Scanned `src/config.py`, `src/data/load.py`, `src/data/clean.py`, `src/features/select.py`, `src/training/split.py`, `tests/test_leakage.py`, `tests/test_config.py` for TODO/FIXME/placeholder/stub markers, empty-return handlers, and hardcoded-empty-data patterns — none found. All functions have real logic and are covered by passing tests. No stub implementations detected.

### Test Suite Execution

```
python -m pytest -q
................................  [100%]
32 passed in 2.49s
```

Full suite (all Phase 1 test files) is green: `test_config.py` (10), `test_features.py` (5), `test_leakage.py` (3), `test_load.py` (3), `test_split.py` (6), `test_target.py` (5) = 32 tests, 0 failures, 0 skips (the `importorskip`-guarded survivor-size test in `test_config.py` activated normally since `src.data.load`/`src.data.clean` both exist).

### Human Verification Required

None. All Phase 1 deliverables are structural/logical (config constants, pure functions, pytest assertions) and fully verifiable by direct code inspection and automated test execution — no UI, real-time behavior, or external service integration in scope for this phase.

### Gaps Summary

No gaps. All 5 ROADMAP.md success criteria are demonstrably true in the code, all 6 DATA-01..06 requirements are satisfied with direct evidence, all must-have artifacts across the three plans exist, are substantive, and are wired together, the leakage test's positive control genuinely fires on injected leakage using the config-driven (non-hardcoded) threshold, the chronological split contains no random-shuffle code path, and `data/raw` is confirmed gitignored and never committed (the directory does not even exist on disk, and no such path has ever entered `git ls-files`).

---

_Verified: 2026-07-08T14:02:19Z_
_Verifier: Claude (gsd-verifier)_
