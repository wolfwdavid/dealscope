---
phase: 03-evaluation-fair-lending-documentation
plan: 03
subsystem: evaluation
tags: [matplotlib, json, markdown-report, metrics-json, ecoa, credit-risk-reporting]

# Dependency graph
requires:
  - phase: 03-evaluation-fair-lending-documentation
    provides: "plan 03-01's src.evaluation.metrics.compute_metrics + src.evaluation.business.{scenario_table, expected_loss_reduction}; plan 03-02's src.evaluation.fairness.{disparate_impact_report, verify_model_inputs_exclude_proxies, ecoa_posture_markdown}"
  - phase: 02-model-training-calibration
    provides: "src.training.artifact.load_artifact bundle contract (calibrator, metadata.threshold, metadata.cost_assumptions); src.training.run.build_full_artifact (used to build a fixture artifact in tests)"
provides:
  - "src.evaluation.plots: plot_calibration_curve, plot_confusion_matrix, plot_roc_ks (headless matplotlib Agg, degenerate-safe)"
  - "src.evaluation.report: evaluate_on_test, write_metrics_json, write_evaluation_md, build_report, main() — the Phase 3 output orchestrator"
  - "config.REPORTS_DIR / FIGURES_DIR / METRICS_JSON_PATH / EVALUATION_MD_PATH constants"
  - "The STABLE metrics.json contract (quality metrics + business + fairness) consumed by Phase 5's demo About panel and Phase 6's README/MODEL_CARD"
affects: [phase-05-demo, phase-06-repo-polish]

# Tech tracking
tech-stack:
  added: []
  patterns:
    - "matplotlib.use('Agg') forced at import time, before pyplot import, so plotting works headlessly in CI with no display"
    - "Every plot function funnels through a shared _save(fig, out_path) helper that creates parent dirs, saves, and closes the figure — no figure leaks across calls"
    - "Degenerate-safe plotting: empty calibration input and single-class ROC/KS both render an explanatory placeholder figure instead of raising"
    - "evaluate_on_test performs its OWN time_aware_split + select_features (rather than accepting pre-split arrays) so it can retain the proxy_test carve-out for the fairness report alongside the model-input frame"
    - "Raw y_test/p_bad arrays are threaded through evaluate_on_test's return dict under a private '_raw' key (not part of the STABLE contract) so build_report can draw plots without re-scoring; write_metrics_json strips '_raw' before dumping"
    - "_sanitize() recursively replaces float NaN/inf with None before json.dump, since single-class test slices produce NaN auc/ks that json.dump cannot serialize as valid JSON"

key-files:
  created:
    - src/evaluation/plots.py
    - src/evaluation/report.py
    - tests/test_report.py
  modified:
    - src/config.py
    - .gitignore

key-decisions:
  - "build_report(out_dir=...) writes metrics.json/EVALUATION.md/figures/ directly under out_dir (or config.REPORTS_DIR/FIGURES_DIR by default) rather than nesting under a fixed report-name subfolder, keeping the tmp_path test layout identical to the real reports/ layout"
  - "build_report accepts a search_space parameter for interface symmetry with build_full_artifact but never uses it — build_report always evaluates an already-built bundle (passed in or loaded via load_artifact()), it never trains one; this keeps the plan's stated 'load_artifact() is the only bundle source' behavior explicit rather than silently building a stand-in model"
  - "Figure links in EVALUATION.md use paths relative to the report's own directory (e.g. 'figures/calibration_curve.png') so the generated reports/ tree is self-contained and portable"
  - "reports/ added to .gitignore alongside the existing models/ precedent (plan 02-04) — metrics.json/EVALUATION.md/figures/ are generated build artifacts; a curated committed copy is deferred to Phase 6's README work"

requirements-completed: [EVAL-04]

# Metrics
duration: 38min
completed: 2026-07-08
---

# Phase 3 Plan 3: Metrics Report Assembly, Plots & Human-Readable Evaluation Summary

**Orchestrator that scores the calibrated artifact on the TEST slice only and writes all three Phase 3 output forms — a stable-key `metrics.json`, an `EVALUATION.md` with the ECOA disclosure ordered before the geographic parity table, and three headless matplotlib plots.**

## Performance

- **Duration:** 38 min
- **Started:** 2026-07-08T19:00:25Z
- **Completed:** 2026-07-08T19:38:26Z
- **Tasks:** 2
- **Files modified:** 5

## Accomplishments

- `src/evaluation/plots.py`: `plot_calibration_curve`, `plot_confusion_matrix`, `plot_roc_ks` — headless (Agg backend), degenerate-safe (empty calibration bins, single-class ROC/KS render placeholder figures rather than raising), every function funnels through a shared `_save()` helper that always closes its figure
- `src/evaluation/report.py`: `evaluate_on_test` (own time-aware split + proxy carve-out, scores the calibrator on TEST only, assembles the STABLE metrics+business+fairness dict), `write_metrics_json` (NaN/inf-sanitized JSON), `write_evaluation_md` (disclosure-before-parity ordering per D-02), `build_report` (orchestrator wiring plots + both output files), `main()` (the sole real-CSV CLI entry point)
- `src/config.py`: added `REPORTS_DIR`, `FIGURES_DIR`, `METRICS_JSON_PATH`, `EVALUATION_MD_PATH`
- `.gitignore`: added `reports/` (generated build output, mirrors the `models/` precedent)
- 13 new tests: 5 plot tests (including empty-calibration and single-class-ROC degenerate paths) + 8 report tests (stable-key assembly, valid JSON with NaN sanitized to `null`, disclosure-before-parity index check, three figures written, `_sanitize` unit test, `_scenario_thresholds` unit test, and a source-inspection guard that `report.py` never indexes `["train"]`/`["calibration"]`/`["validation"]`)
- Full suite: 103/103 tests green; no test writes into the repo-tracked `reports/` dir (all report/plot tests use `tmp_path`)

## Task Commits

Each task was committed atomically:

1. **Task 1: plots.py — calibration curve, confusion matrix, ROC/KS figures (matplotlib Agg)** - `f7c527e` (feat)
2. **Task 2: report.py — evaluate test slice, write metrics.json + EVALUATION.md, CLI main()** - `3110c0a` (feat)

**Plan metadata:** (this commit)

_Note: `tests/test_report.py` was written as a single file covering both tasks' test surfaces (the plot tests and the report tests share fixtures/imports), then split across the two task commits by file — plots.py + the full test file landed in commit 1, and config.py/report.py/.gitignore landed in commit 2 alongside no further test changes. `python -m pytest tests/test_report.py -q -k plot` (Task 1's stated verify command) already passes against the state committed in `f7c527e`._

## Files Created/Modified

- `src/evaluation/plots.py` - headless matplotlib plot rendering (calibration curve, confusion matrix, ROC/KS), degenerate-safe
- `src/evaluation/report.py` - Phase 3 output orchestrator (metrics.json, EVALUATION.md, plots, CLI)
- `tests/test_report.py` - plot rendering tests + report assembly tests (stable keys, JSON validity, disclosure ordering, figure output)
- `src/config.py` - added `REPORTS_DIR`, `FIGURES_DIR`, `METRICS_JSON_PATH`, `EVALUATION_MD_PATH`
- `.gitignore` - added `reports/`

## Decisions Made

- `evaluate_on_test` returns raw `y_test`/`p_bad` under a private `"_raw"` key so `build_report` can draw the ROC/KS plot without re-scoring the calibrator; `write_metrics_json` always strips `"_raw"` before dumping so it never leaks into the stable contract
- `build_report`'s `search_space` parameter is accepted but unused (documented in its docstring) — the function always evaluates a pre-built bundle (passed in by the caller or loaded via `load_artifact()`), consistent with the plan's stated real-data path (`load_artifact() + clean(load_raw()) -> build_report()`)
- Figure markdown links in `EVALUATION.md` are relative to the report's own directory (`figures/<name>.png`), so the whole `reports/` tree (or a `tmp_path` test tree) is self-contained and portable without absolute-path leakage
- `reports/` gitignored alongside `models/`; a curated, committed evaluation summary is deferred to Phase 6's README/MODEL_CARD work, per the plan's Claude's-Discretion note

## Deviations from Plan

None — plan executed exactly as written. All acceptance criteria in both tasks are met; no bug fixes, missing-functionality additions, or architectural changes were required beyond what the plan specified. The `_scenario_thresholds` snippet was implemented exactly as corrected in the execution notes: `sorted(x for x in {round(v,2) for v in [0.05,0.10,0.20,t,0.50]} if 0 < x < 1)`.

## Issues Encountered

None. Both task verification commands (`pytest tests/test_report.py -q -k plot` and `pytest tests/test_report.py -q`) passed on the first implementation attempt; `ruff check` passed after removing one unused import in the test file.

## User Setup Required

None — no external service configuration required.

## Known Stubs

None. `build_report`'s real-data path (`clean_df=None` / `bundle=None` branches, and `main()`) is exercised only by source inspection and the plan's `# pragma: no cover` convention (mirrors `src/training/run.py`'s `main()`), not by a unit test against the real 1.6GB CSV — this is the plan's explicit, intended real-data-only entry point, not a stub.

## Next Phase Readiness

- Phase 3 (Evaluation & Fair-Lending Documentation) is now fully implemented: `src.evaluation.{metrics, business, fairness, plots, report}` together produce `reports/metrics.json`, `reports/EVALUATION.md`, and `reports/figures/*.png` on real data via `python -m src.evaluation.report`.
- `metrics.json`'s STABLE key contract (`auc, ks, brier, threshold, precision, recall, confusion_matrix, calibration_curve, business, fairness`) is locked for Phase 5 (demo "About" panel) and Phase 6 (README metrics table + MODEL_CARD) to consume verbatim — no renames should occur downstream without updating this plan's SUMMARY.
- `EVALUATION.md`'s ECOA/Reg B posture section (`ecoa_posture_markdown()`) and geographic parity table are ready to be embedded or excerpted into Phase 6's `MODEL_CARD.md`.
- No blockers.

---
*Phase: 03-evaluation-fair-lending-documentation*
*Completed: 2026-07-08*

## Self-Check: PASSED

All 3 created files found on disk (src/evaluation/plots.py, src/evaluation/report.py, tests/test_report.py); config.py contains METRICS_JSON_PATH; .gitignore contains reports/; both task commits (f7c527e, 3110c0a) found in git log.
