# Test Suite Map

`python -m pytest` runs the full suite (162+ tests) against a deterministic
synthetic fixture (`tests/fixtures/synthetic_lc.py`) — no dataset download
is needed; CI runs exactly this.

## Named test types (REPO-04)

| Test type | Where | What it proves |
|---|---|---|
| Leakage test | `tests/test_leakage.py` | Only allowlisted application-time features reach the model matrix; any single feature with suspiciously high standalone AUC fails the build; a positive control proves the guard fires on injected `total_pymnt` leakage |
| Pipeline round-trip | `tests/test_artifact.py`, `tests/test_run.py` | The one `{pipeline, calibrator, metadata}` joblib bundle saves, reloads standalone, and reproduces byte-identical calibrated predictions; the end-to-end orchestrator never touches the test slice |
| Serving regression | `tests/test_inference.py`, `tests/test_examples.py` | `inference.score()` is the single serving choke-point (no reimplemented preprocessing, source-guarded); the three demo example applicants are regression-pinned to their approve/decline/borderline outcomes against the committed placeholder artifact |
| SHAP sanity bounds | `tests/test_explain.py` | Aggregated SHAP contributions + base value reconstruct the raw booster margin (additivity bound); per-decision drivers cover all 18 features sorted by magnitude; the explainer is built on the raw booster, never the calibrated wrapper |

## Everything else

Data/target contracts (`test_load.py`, `test_target.py`, `test_config.py`),
feature selection and time-aware split (`test_features.py`, `test_split.py`),
training/calibration/threshold (`test_train.py`, `test_pipeline.py`,
`test_calibrate.py`, `test_threshold.py`), evaluation and fairness
(`test_metrics.py`, `test_business.py`, `test_fairness.py`, `test_report.py`),
explainability (`test_reason_codes.py`, `test_adverse_action.py`), and the
demo surface (`test_ui.py`, `test_app_smoke.py`, `test_waterfall.py`,
`test_serving_anchor.py`, `test_placeholder_artifact.py`).
