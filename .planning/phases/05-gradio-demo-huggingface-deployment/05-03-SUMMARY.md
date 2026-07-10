---
phase: 05-gradio-demo-huggingface-deployment
plan: 03
subsystem: serving
tags: [gradio, blocks, huggingface-spaces, yaml-front-matter, requirements-split, demo]

# Dependency graph
requires:
  - phase: 05-gradio-demo-huggingface-deployment
    provides: inference.score()/get_state()/model_label() choke-point, render_waterfall, EXAMPLE_APPLICANTS/EXAMPLE_LABELS (05-02); committed models/placeholder.joblib + provenance metadata (05-01)
  - phase: 04-explainability-adverse-action
    provides: DISCLOSURE text, notice_markdown/top_reasons contracts consumed via inference.score()
provides:
  - src/serving/ui.py — gradio-free callback layer (FIELD_ORDER, FIELD_LABELS, predict, example_values, dropdown_choices, model_banner), fully unit-tested without a server
  - app.py at repo root — thin gr.Blocks wiring (HF Space entry point), import-safe (launch only under __main__)
  - README.md — HF Space YAML front matter (sdk gradio 6.9.0 / python 3.11 / app_file app.py) + PHASE6-BODY append marker
  - requirements.txt (9 serving-only pins) / requirements-dev.txt (-r + pytest/pytest-cov/ruff) split
affects: [06 repo polish/README body append, user's HF push]

# Tech tracking
tech-stack:
  added: [gradio 6.9.0 (runtime pin; already installed locally)]
  patterns:
    - "Gradio-free callback layer: all demo behavior in plain functions (src/serving/ui.py); app.py is component wiring only, tested by import"
    - "Definition-time lambda binding ((lambda n: (lambda: ...))(name)) for per-button example loaders in a loop"
    - "README front matter is the HF Space config; PHASE6-BODY comment marker reserves the append point for the full project README"

key-files:
  created:
    - src/serving/ui.py
    - app.py
    - README.md
    - requirements.txt
    - requirements-dev.txt
    - tests/test_ui.py
    - tests/test_app_smoke.py
  modified: []

key-decisions:
  - "18 fields laid out in three always-open accordions (Loan request / Income & employment / Credit history) in rows of <=5; inputs list built from FIELD_ORDER so a group omission KeyErrors at build time"
  - "requirements.txt pins the 9 exact verified local versions (Python 3.11 env); STACK.md's 3.12-era versions superseded per plan, reconciled with pyproject.toml in Phase 6"
  - "model provenance label rides both the top banner AND the verdict panel (model_label inside verdict_md), so honesty survives screenshots of just the result"

patterns-established:
  - "UI text with compliance weight (DISCLOSURE, reason codes, notice) is always imported from its single source module, never re-typed in the UI layer"

requirements-completed: [DEMO-01, DEMO-02, DEMO-06]

# Metrics
duration: 6min
completed: 2026-07-10
---

# Phase 5 Plan 03: Demo Surface & HF Space Config Summary

**Gradio-free ui.py callback layer (verdict/waterfall/reasons/notice/banner/examples/dropdowns as plain unit-tested functions), a thin import-safe gr.Blocks app.py at repo root with the 18-field plain-language form and three one-click examples, and push-ready HF Space config: README YAML front matter pinning gradio 6.9.0 on Python 3.11 plus split serving/dev requirements**

## Performance

- **Duration:** ~6 min
- **Started:** 2026-07-10T14:41:44Z
- **Completed:** 2026-07-10T14:48:02Z
- **Tasks:** 3 (Task 1 TDD)
- **Files modified:** 7

## Accomplishments

- DEMO-01/02: `src/serving/ui.py` contains every demo behavior as plain functions with ZERO gradio imports. `predict(*values)` zips FIELD_ORDER into a payload, calls `inference.score()` (the ONLY scoring call in the UI layer, D-04), renders the waterfall PNG, and formats verdict/reasons/notice markdown — proven end-to-end offline for both the decline and approve example applicants by tests/test_ui.py (6 tests, no server, no browser).
- `dropdown_choices()` reads categorical options from the FITTED one-hot encoder, so the form adapts automatically when the real-data model is swapped in (D-03); `model_banner()` states loaded-model provenance, and the same honesty label also appears inside the verdict panel.
- DEMO-04 surface: `app.py` at repo root builds Blocks at import (no launch — guarded under `__main__`), with three example buttons whose loaders bind their example name at definition time; smoke tests verify Blocks construction on import, the launch guard, and the thin-wrapper rule (no `predict_proba`/`OneHotEncoder`/`explain_decision` anywhere in app.py source).
- DEMO-06: README.md opens with the exact HF front matter (`sdk: gradio`, `sdk_version: 6.9.0`, `python_version: "3.11"`, `app_file: app.py`, `pinned: false`) parsed and verified via yaml.safe_load; body documents the retrain-and-swap command and ends with the verbatim PHASE6-BODY marker. requirements.txt carries exactly the 9 verified serving pins (no pytest/ruff/pyarrow); requirements-dev.txt layers dev tools via `-r requirements.txt`. Verified: `git check-ignore data/raw` passes and no tracked file exceeds 5 MB.

## Task Commits

1. **Task 1: Gradio-free callback layer (TDD)** — `3ccc226` (test, RED) + `1cdbd4c` (feat, GREEN)
2. **Task 2: Thin gr.Blocks app.py + smoke tests** — `6c9a3f9` (feat)
3. **Task 3: HF Space config (README front matter + split requirements)** — `8d6c410` (chore)

## Files Created/Modified

- `src/serving/ui.py` — FIELD_ORDER/FIELD_LABELS, dropdown_choices, model_banner, example_values, predict
- `app.py` — build_demo() Blocks wiring; _FIELD_GROUPS accordion layout; About panel with DISCLOSURE + retrain command
- `README.md` — HF Space YAML front matter + minimal Space header + PHASE6-BODY marker
- `requirements.txt` — gradio/pandas/numpy/scikit-learn/xgboost/shap/matplotlib/joblib/scipy exact pins
- `requirements-dev.txt` — `-r requirements.txt` + pytest, pytest-cov, ruff
- `tests/test_ui.py` — 6 tests: field order, plain-language labels, example values, offline predict (decline+approve), fitted-encoder dropdowns, provenance banner
- `tests/test_app_smoke.py` — 3 tests: Blocks on import, launch-only-under-guard, thin-wrapper source guard

## Decisions Made

- Field layout discretion resolved as three always-open accordions in rows of up to 5 components; the `inputs` list is built by indexing the components dict with `ui.FIELD_ORDER`, so any grouping mistake fails loud at build time rather than misaligning `predict(*values)`.
- requirements.txt pins mirror the verified local Python 3.11 environment exactly (per plan: STACK.md's Python 3.12-era versions superseded; pyproject reconciliation deferred to Phase 6).

## Deviations from Plan

None - plan executed exactly as written.

## Known Stubs

None. The placeholder MODEL is an intentional, documented D-03 design feature (provenance-labeled in the UI and README, with the swap command `python -m src.training.run`), not a code stub — all UI panels render live data from the loaded artifact.

## Issues Encountered

None.

## User Setup Required

The actual push to HuggingFace Spaces remains the user's action (their credentials) — the repo is push-ready by design; no other setup needed.

## Next Phase Readiness

- Phase 6 appends the full project README below the PHASE6-BODY marker without touching the front matter, and reconciles pyproject.toml pins with requirements.txt.
- Full suite green: 162 tests (153 pre-existing + 9 new), zero regressions.

---
*Phase: 05-gradio-demo-huggingface-deployment*
*Completed: 2026-07-10*

## Self-Check: PASSED

All 7 created files + SUMMARY exist on disk; all 4 task commits (3ccc226, 1cdbd4c, 6c9a3f9, 8d6c410) present in git history; full suite 162 passed.
