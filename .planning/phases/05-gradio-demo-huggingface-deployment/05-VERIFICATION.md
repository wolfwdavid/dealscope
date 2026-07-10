---
phase: 05-gradio-demo-huggingface-deployment
verified: 2026-07-10T15:15:00Z
status: passed
score: 16/16 must-haves verified
---

# Phase 5: Gradio Demo & HuggingFace Deployment — Verification Report

**Phase Goal:** A live, interactive demo lets anyone enter deal parameters and see an explainable, defensible decision, built locally and ready to push to HuggingFace.
**Verified:** 2026-07-10
**Status:** passed
**Re-verification:** No — initial verification

## Goal Achievement

### Observable Truths (ROADMAP Success Criteria)

| # | Truth | Status | Evidence |
| --- | --- | --- | --- |
| 1 | Gradio app presents an applicant-input form with plain-language field labels | ✓ VERIFIED | `app.py::_make_component` builds one component per allowlist feature using `ui.FIELD_LABELS` (18 plain-language labels, e.g. "Debt-to-income ratio (%)"); `tests/test_ui.py::test_field_labels_are_plain_language` pins that every label differs from the raw column name |
| 2 | Submitting returns a live risk score + approve/decline verdict | ✓ VERIFIED | Ran `ui.predict(*ui.example_values(...))` live for all three examples: verdict markdown renders `# APPROVE` / `# DECLINE` with `P(bad) = {score:.3f}` and threshold; wired to `submit.click(ui.predict, ...)` in app.py |
| 3 | Result view includes per-decision SHAP waterfall visual + plain-language top reasons | ✓ VERIFIED | `render_waterfall` produced valid existing .png files (Agg backend) for all three examples; reasons markdown lists numbered reason codes with SHAP values plus the non-causal footnote; adverse-action preview appears on decline |
| 4 | Three pre-loaded example applicants load with one click and produce intended outcomes | ✓ VERIFIED | Ran callbacks against the shipped placeholder: clear_approve score 0.0876 → approve; borderline 0.6820 → strictly between, closest to threshold 0.71; clear_decline 0.9065 → decline; margins ≥0.02 on both sides; three `btn.click` bindings populate the form via `ui.example_values` |
| 5 | One shared `inference.score()` choke-point + complete push-ready HF Space config | ✓ VERIFIED | `ui.predict` is the only scoring call in the UI layer; source-guard test asserts no `build_preprocessor`/`OneHotEncoder`/`ColumnTransformer` in inference.py (grep confirmed across inference/ui/app); README front matter pins `sdk: gradio`, `sdk_version: 6.9.0`, `python_version: "3.11"`, `app_file: app.py`; requirements.txt (9 serving pins, all matching installed versions exactly) split from requirements-dev.txt (`-r requirements.txt` + pytest/pytest-cov/ruff) |

**Score:** 16/16 plan must-have truths verified (4 from 05-01, 6 from 05-02, 6 from 05-03), all 5 ROADMAP success criteria TRUE.

### Required Artifacts

| Artifact | Expected | Status | Details |
| --- | --- | --- | --- |
| `src/features/pipeline.py` | asof-parameterized `_credit_age_years` + `set_serving_anchor` | ✓ VERIFIED | `asof=None` default keeps training anchor; `set_serving_anchor` mutates fitted FunctionTransformer `kw_args`; clamp `clip(lower=0)` + UserWarning "clamped" confirmed live |
| `src/training/build_placeholder.py` | One-command fixture-trained placeholder builder | ✓ VERIFIED | `PLACEHOLDER_SEARCH_SPACE` present; delegates to `build_full_artifact` (no second training path) |
| `models/placeholder.joblib` | Committed tiny placeholder bundle | ✓ VERIFIED | 32,639 bytes (<1 MB), git-tracked (`git ls-files models/` lists it), loads with provenance "placeholder (synthetic fixture)", threshold 0.71 |
| `.gitignore` | `models/*` + `!models/placeholder.joblib` exception | ✓ VERIFIED | `git check-ignore models/pipeline.joblib` rc=0 (ignored); `git check-ignore models/placeholder.joblib` rc=1 (tracked) |
| `src/serving/inference.py` | `score()` choke-point, lazy singleton bundle+explainer | ✓ VERIFIED | 107 lines; `_STATE` singleton; `build_explainer` called once in `get_state()`; memoization pinned by `test_one_time_load_and_memoized_explainer` |
| `src/serving/waterfall.py` | `render_waterfall` PNG on Agg | ✓ VERIFIED | `matplotlib.use("Agg")` before pyplot import; `plt.close(fig)` (no figure leak); temp-path default; degenerate input handled |
| `src/serving/examples.py` | `EXAMPLE_APPLICANTS` + `EXAMPLE_LABELS` | ✓ VERIFIED | Three 18-key payloads, fixture-valid categorical values; outcomes regression-pinned by tests/test_examples.py |
| `src/serving/ui.py` | Gradio-free callback layer | ✓ VERIFIED | 117 lines; no gradio import; FIELD_ORDER/FIELD_LABELS/predict/example_values/dropdown_choices/model_banner all present and tested |
| `app.py` | gr.Blocks at repo root, launch only under `__main__` | ✓ VERIFIED | `import app` succeeds in 5.2s without opening a port (7860 closed, `demo.is_running` False); `isinstance(app.demo, gr.Blocks)` True |
| `README.md` | HF Space YAML front matter + Phase 6 body marker | ✓ VERIFIED | `---` is line 1; sdk/sdk_version/python_version/app_file all pinned; `PHASE6-BODY` marker present; retrain command documented |
| `requirements.txt` / `requirements-dev.txt` | Serving-only pins / dev extras | ✓ VERIFIED | 9 pins exactly match `pip list` output; no pytest/ruff/pyarrow in runtime file; dev file chains `-r requirements.txt` |

### Key Link Verification

| From | To | Via | Status |
| --- | --- | --- | --- |
| build_placeholder.py | run.py::build_full_artifact | same orchestrator, no second training path | ✓ WIRED |
| artifact.py::build_metadata | metadata["provenance"] | provenance kwarg, default "real-data (Lending Club CSV)" | ✓ WIRED |
| pipeline.py::set_serving_anchor | fitted FunctionTransformer.kw_args | named_steps path — confirmed live: kw_args == {"asof": Timestamp} after every score() | ✓ WIRED |
| inference.py | explain.py::explain_decision | additive `explainer=` kwarg, frozen contract untouched | ✓ WIRED |
| inference.py | set_serving_anchor | applied every call; default anchor = today (confirmed live) | ✓ WIRED |
| inference.py | models/placeholder.joblib | resolve_artifact_path: ARTIFACT_PATH preferred, placeholder fallback | ✓ WIRED |
| tests/test_examples.py | inference.score_with_bundle | 3 uses, pinned to committed placeholder | ✓ WIRED |
| ui.py::predict | inference.score | the only scoring call in the UI layer | ✓ WIRED |
| app.py | src/serving/ui.py | thin wiring only; thin-wrapper guard test passes | ✓ WIRED |
| README.md | app.py | `app_file: app.py` in front matter | ✓ WIRED |
| calibrator | bundle["pipeline"] | shared object identity after joblib round-trip — confirmed live (`is` check True), so anchoring reaches the calibrated score | ✓ WIRED |

### Requirements Coverage

| Requirement | Source Plan | Description | Status | Evidence |
| --- | --- | --- | --- | --- |
| DEMO-01 | 05-03 | Applicant-input form with plain-language labels | ✓ SATISFIED | FIELD_LABELS + _make_component; test_field_labels_are_plain_language |
| DEMO-02 | 05-03 | Live risk score + approve/decline verdict on submit | ✓ SATISFIED | ui.predict run live on all three examples; submit.click wiring |
| DEMO-03 | 05-02 | Per-decision SHAP waterfall + plain-language top reasons | ✓ SATISFIED | render_waterfall PNGs verified on disk; reason codes in reasons_md |
| DEMO-04 | 05-02 | Pre-loaded approve/decline/borderline examples | ✓ SATISFIED | Outcomes confirmed by direct execution: 0.088 / 0.682 / 0.907 vs threshold 0.71 |
| DEMO-05 | 05-01, 05-02 | Single inference.score() choke-point, no reimplemented preprocessing | ✓ SATISFIED | Source-guard test + grep: zero preprocessing symbols in serving/UI layer |
| DEMO-06 | 05-03 | HF Space config: README YAML pins, split requirements, push-ready | ✓ SATISFIED | Front matter pins verified; pins match installed env; no tracked file >5 MB; data/raw gitignored |

No orphaned requirements: REQUIREMENTS.md maps exactly DEMO-01..06 to Phase 5, and all six are claimed across the three plans.

### Anti-Patterns Found

None. No TODO/FIXME/stub markers in app.py, src/serving/*, README.md, or requirements files (all "placeholder" hits are the intentional, provenance-labeled placeholder-model feature). No reimplemented preprocessing symbols in the serving path. No console-log-only or empty-return implementations.

### Additional Checks

- Full test suite: `python -m pytest -q` → **162 passed** in 10.15s (33 Phase 5 tests across 7 new test files).
- Smoke import: `python -c "import app"` builds Blocks in 5.2s, no server, port 7860 closed.
- TreeExplainer built once at init: memoized in `get_state()`; per-request path receives the memoized instance (`explain_decision(explainer=...)`); pinned by a counting-wrapper test.
- Serve-time anchoring: every `score()` call anchors on the application date (default today, confirmed `Timestamp('2026-07-10')`); future `earliest_cr_line` clamps to 0 with a "clamped" UserWarning (confirmed live).
- Provenance honesty: banner reads "**Model loaded:** placeholder (synthetic fixture). Placeholder model — ..." straight from artifact metadata.
- No raw data or large files ship: `data/raw/*.csv` gitignored (rc=0), only `data/README.md` tracked under data/, largest tracked file <5 MB (placeholder is 32 KB).
- `pip list` matches all nine requirements.txt pins exactly; local Python 3.11 matches `python_version: "3.11"` pin.

### Human Verification (Optional, Non-Blocking)

1. **Browser look-and-feel** — Run `python app.py`, open the local URL. Expected: three-section form, example buttons populate fields, Score renders verdict/waterfall/reasons/notice. Why human: visual layout quality cannot be grepped; all callback behavior is already test- and execution-verified.
2. **Actual HF Space push** — By design the user holds credentials and performs the push; the repo is verified push-ready.

### Gaps Summary

None. All 16 plan must-have truths, 11 artifacts (3-level checks), 11 key links, and 6 requirements verified against the actual codebase, with the three example callbacks executed live against the committed placeholder artifact.

---

_Verified: 2026-07-10T15:15:00Z_
_Verifier: Claude (gsd-verifier)_
