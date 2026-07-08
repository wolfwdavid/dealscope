---
phase: 01-data-foundation-leakage-safe-feature-engineering
plan: 01
subsystem: data
tags: [pandas, pytest, config, feature-allowlist, fair-lending, greenfield]

# Dependency graph
requires: []
provides:
  - "src/config.py: the single-source-of-truth constants (FEATURE_ALLOWLIST, EXCLUDED_LC_DECISION, EXCLUDED_LEAKAGE, PROXY_COLS, BAD/GOOD/DROP_STATUSES, TERM_MONTHS, DATA_SNAPSHOT, SPLIT_FRACTIONS, LEAKAGE_AUC_THRESHOLD, RAW_CSV_PATH)"
  - "docs/FEATURE_MANIFEST.md: human-readable rationale for every allowlisted/excluded column"
  - "tests/fixtures/synthetic_lc.py::make_synthetic_lc(): deterministic ~71-row LC-shaped fixture with a 48-row balanced/matured/labeled core"
  - "tests/conftest.py::synthetic_lc pytest fixture"
  - "pyproject.toml, tiered .gitignore, src/ + tests/ package skeleton"
affects: [01-02-data-loading-and-target, 01-03-split-features-leakage-test]

# Tech tracking
tech-stack:
  added: [pandas, pyarrow, numpy, scikit-learn, xgboost, shap, joblib, scipy, pytest, pytest-cov, ruff, hatchling]
  patterns:
    - "Allowlist (not denylist) feature selection: FEATURE_ALLOWLIST is the sole source of truth for what reaches the model"
    - "Deterministic, randomness-free synthetic fixture generation via index-based arithmetic (no random seed dependence, byte-identical across runs)"
    - "Guarded forward-reference tests via pytest.importorskip so a plan's tests stay green standalone before a later plan's modules exist"

key-files:
  created:
    - pyproject.toml
    - .gitignore
    - data/README.md
    - src/config.py
    - docs/FEATURE_MANIFEST.md
    - tests/fixtures/synthetic_lc.py
    - tests/conftest.py
    - tests/test_config.py
    - src/__init__.py
    - src/data/__init__.py
    - src/features/__init__.py
    - src/training/__init__.py
    - tests/__init__.py
    - tests/fixtures/__init__.py
  modified: []

key-decisions:
  - "Encoded D-04..D-09 verbatim as importable src/config.py constants per the plan's exact specification"
  - "Raw synthetic fixture rows do NOT include a pre-baked 'bad' column — bad is derived by clean() in plan 01-02, matching real raw LC CSV shape (no target column pre-exists in raw data)"
  - "Categorical balance for term/home_ownership/verification_status/purpose achieved via coprime-period index cycling (periods 2,3,5,7) fully decorrelated from the bad-label's period-2 alternation, verified empirically to give >=7 rows per class per category (well above the >=2 minimum)"
  - "Included the FULL EXCLUDED_LEAKAGE list (16 columns) in the fixture rather than a partial subset, making the fixture/config drift-guard test in test_config.py exhaustive rather than partial"
  - "Guarded the survivor-size/categorical-balance contract test with pytest.importorskip('src.data.load') and pytest.importorskip('src.data.clean') referencing the exact _normalize/clean interface defined in plan 01-02's frontmatter, so it activates automatically once 01-02 lands"

patterns-established:
  - "src/config.py as the single import surface for all leakage/proxy/target constants — no downstream module re-derives these"
  - "docs/FEATURE_MANIFEST.md as the audit trail: every column decision has a documented reason, grouped by exclusion category"
  - "tests/fixtures/synthetic_lc.py as the shared, deterministic substrate for every Phase 1 test — no test touches the real 1.6GB CSV"

requirements-completed: [DATA-04]

# Metrics
duration: 35min
completed: 2026-07-08
---

# Phase 1 Plan 1: Repo Scaffolding & Feature Allowlist Foundation Summary

**Documented, importable `src/config.py` feature allowlist (18 application-time-only columns) provably disjoint from LC-decision, post-origination-leakage, and redlining-proxy columns, backed by a deterministic 71-row synthetic Lending-Club fixture with a 48-row balanced/matured/labeled core.**

## Performance

- **Duration:** 35 min
- **Started:** 2026-07-08T13:07:00Z (approx.)
- **Completed:** 2026-07-08T13:42:16Z
- **Tasks:** 3
- **Files modified:** 14 created

## Accomplishments
- Greenfield `dealscope` package/test tree scaffolded (`pyproject.toml`, tiered `.gitignore`, `src/`+`tests/` skeleton) — `from src.config import ...` and `pytest` both resolve from repo root
- `src/config.py` encodes decisions D-04..D-09 as importable constants: `FEATURE_ALLOWLIST` (18 cols), `EXCLUDED_LC_DECISION`, `EXCLUDED_LEAKAGE` (16 cols), `PROXY_COLS`, target/status/cohort/split constants — verified programmatically disjoint from every exclusion set
- `docs/FEATURE_MANIFEST.md` documents the rationale for every included and excluded column, grouped by exclusion reason, plus the ~0.68–0.75 realistic-AUC sanity ceiling
- `tests/fixtures/synthetic_lc.py::make_synthetic_lc()` produces a deterministic 71-row frame (48-row balanced/matured/labeled core + 20 DROP_STATUSES rows + 3 un-matured rows) containing every column referenced anywhere in `src/config.py`, with injected NaNs and a leading-space `term` quirk exercised
- `tests/test_config.py` (9 passing, 1 forward-guarded skip) proves the allowlist invariants and a fixture/config drift guard

## Task Commits

Each task was committed atomically:

1. **Task 1: Repo scaffolding — pyproject, tiered gitignore, package + test tree** - `6b6915b` (chore)
2. **Task 2: src/config.py — the single source of truth (allowlist manifest)** - `d46f70f` (feat)
3. **Task 3: Synthetic LC fixture + conftest + config test** - `cf6a56e` (test)

**Plan metadata:** (this commit)

## Files Created/Modified
- `pyproject.toml` - PEP 621 project config, pinned dependencies, pytest/ruff config
- `.gitignore` - Tiered data policy: `data/raw/`, `data/interim/`, `data/processed/*.parquet` never tracked
- `data/README.md` - Manual Kaggle CSV placement instructions
- `src/config.py` - Single source of truth: FEATURE_ALLOWLIST, EXCLUDED_*, PROXY_COLS, statuses, split fractions, leakage threshold, paths
- `docs/FEATURE_MANIFEST.md` - Human-readable allowlist/exclusion rationale tables
- `tests/fixtures/synthetic_lc.py` - Deterministic LC-shaped synthetic fixture (`make_synthetic_lc()`)
- `tests/conftest.py` - `synthetic_lc` pytest fixture
- `tests/test_config.py` - Allowlist invariant tests + fixture/config drift guard + forward-guarded survivor/balance contract test
- `src/__init__.py`, `src/data/__init__.py`, `src/features/__init__.py`, `src/training/__init__.py`, `tests/__init__.py`, `tests/fixtures/__init__.py` - Empty package markers

## Decisions Made
- Raw fixture rows intentionally omit a `bad` column (unlike an early draft) since real raw Lending Club data has no such column — `bad` is derived downstream by `clean()` in plan 01-02. This keeps the fixture an honest stand-in for raw data.
- Included all 16 `EXCLUDED_LEAKAGE` columns (not just the 4 explicitly named in the plan's action text) in the fixture, since it costs little and makes the drift-guard test exhaustive rather than partial — strengthens the leakage-test substrate for plan 01-03.
- Used coprime-period index cycling (2, 3, 5, 7) to decorrelate `bad` from `term`/`home_ownership`/`verification_status`/`purpose` in the 48-row core, empirically verified to produce 7-12 rows per class per category (well above the ≥2 minimum) — see verification below.

## Deviations from Plan

None - plan executed exactly as written. The one implementation judgment call (omitting a raw `bad` column from the fixture, and including the full leakage list rather than a partial subset) falls within "Claude's discretion" already granted by the plan for fixture construction details and does not change any interface, file, or acceptance criterion specified in the plan.

## Issues Encountered

During fixture design, an initial vintage-cycling formula accidentally coupled the `term`-category period with the `issue_d` vintage-index period, causing only 4 of the intended 8 distinct core vintages to ever be selected. Caught during prototyping (before committing) by computing and inspecting the generated distinct-`issue_d` count; fixed by using independent running counters per term category. Verified post-fix: 8 distinct vintages in the core, 11 distinct `issue_d` values in the full fixture.

## User Setup Required

None - no external service configuration required.

## Next Phase Readiness

- `src/config.py` and `tests/fixtures/synthetic_lc.py` are ready for plan 01-02 (`src/data/load.py`, `src/data/clean.py`) to import directly per the interface contract already specified in 01-02's frontmatter (`_normalize`, `clean`, `build_target`, `filter_matured_cohort`).
- The guarded survivor-size/categorical-balance test in `tests/test_config.py` will activate automatically (no code change needed) once `src/data/load.py` and `src/data/clean.py` exist — already verified by manual simulation to produce 48 survivors with 7-12 rows per class per category, comfortably clearing the ≥40 / ≥2 thresholds.
- No blockers. Environment note: local dev environment runs Python 3.11.0 / pandas 2.3.3 / scikit-learn 1.5.2 / pytest 8.3.4, slightly older than the `pyproject.toml` pins (Python >=3.12, pandas>=3.0.3, scikit-learn>=1.9.0, pytest>=9.1.1) documented in `.planning/research/STACK.md`. This did not block any test in this plan (no version-specific syntax/features used) but should be reconciled (either upgrade the local environment or relax the pins) before relying on pandas 3.0 Copy-on-Write-specific behavior in later plans.

---
*Phase: 01-data-foundation-leakage-safe-feature-engineering*
*Completed: 2026-07-08*

## Self-Check: PASSED

All 14 created files verified present on disk; all 3 task commits (`6b6915b`, `d46f70f`, `cf6a56e`) verified present in git history.
