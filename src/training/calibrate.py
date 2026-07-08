"""Probability calibration that keeps the raw booster SHAP-addressable (D-06 / MODL-02).

Wraps an ALREADY-FITTED base pipeline (from `src.training.train.train_model`)
with `sklearn.calibration.CalibratedClassifierCV(cv="prefit")`, fit on the
Phase 1 held-out CALIBRATION slice. `cv="prefit"` is the load-bearing choice
here: it calibrates the SAME fitted estimator in place rather than refitting
an internal cross-validated ensemble of boosters, so
`base_pipeline.named_steps["classifier"].get_booster()` remains addressable
for Phase 4's `shap.TreeExplainer` (see `.planning/research/ARCHITECTURE.md`
Pattern 3 / Anti-Pattern 3 and shap/shap#899 in PITFALLS.md).

The calibration slice is used exactly as produced by
`src.training.split.time_aware_split` / `src.training.train.split_xy` — no
resampling/oversampling is applied here or anywhere upstream (D-05):
SMOTE-style synthetic oversampling on mixed categorical/numeric credit
features measurably distorts calibration, which would directly undermine
this project's "say 15% PD and be right ~15% of the time" core value.
"""

from sklearn.calibration import CalibratedClassifierCV


def calibrate(base_pipeline, X_calib, y_calib, method: str = "sigmoid"):
    """Wrap an ALREADY-FITTED base pipeline with Platt/isotonic calibration on a
    held-out calibration slice, without refitting the underlying booster.

    method="sigmoid" (Platt) is the default because it is stable on small
    calibration slices; use "isotonic" when the calibration slice is large
    (real data). cv="prefit" means the base_pipeline's fitted booster stays
    the single canonical estimator, so Phase 4 can still call
    shap.TreeExplainer on base_pipeline.named_steps["classifier"].get_booster()
    (see shap#899).

    Parameters
    ----------
    base_pipeline:
        A fitted `Pipeline` (e.g. `train_model(...)["pipeline"]`), fitted on
        the TRAIN slice only.
    X_calib, y_calib:
        The Phase 1 CALIBRATION slice (`slices_xy["calibration"]`), used
        as-is with no resampling.
    method:
        "sigmoid" (default, Platt scaling) or "isotonic".

    Returns
    -------
    CalibratedClassifierCV
        Fitted, `cv="prefit"` calibrator. `.predict_proba(X)[:, 1]` gives
        calibrated P(bad) in [0, 1].
    """
    calibrator = CalibratedClassifierCV(base_pipeline, method=method, cv="prefit")
    calibrator.fit(X_calib, y_calib)
    return calibrator
