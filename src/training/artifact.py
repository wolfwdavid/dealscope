"""The single train->serve artifact contract (D-07 / MODL-05).

Serializes ONE bundle dict `{"pipeline": ..., "calibrator": ..., "metadata": ...}`
via joblib, loadable standalone by `src/serving` (Phase 5) without re-running
any training code. This is the sole crossing point between the offline
training world and the online serving world (see
`.planning/research/ARCHITECTURE.md`).

joblib is correct here for the sklearn `Pipeline` + `CalibratedClassifierCV`
objects (`.planning/research/STACK.md`). STACK.md separately notes that
pickling the raw XGBoost booster is version-fragile across xgboost releases
if the training and serving environments ever pin different xgboost
versions -- this project pins one xgboost version across both (see
`requirements.txt`), so a single joblib bundle carrying the whole sklearn
Pipeline (preprocessor + sanitize + XGBClassifier) remains the simplest,
correct choice for this project's scope; the round-trip test in
`tests/test_artifact.py` proves reload safety within that pinned environment.
"""

from pathlib import Path

import joblib

from src import config


def build_metadata(
    chosen_params,
    threshold_info,
    train_vintages,
    val_auc=None,
    scale_pos_weight=None,
    feature_list=None,
    provenance="real-data (Lending Club CSV)",
):
    """Assemble the metadata sidecar carried INSIDE the bundle (D-07).

    Parameters
    ----------
    chosen_params:
        The winning XGBoost hyperparameter dict (`train_model(...)["chosen_params"]`).
    threshold_info:
        The dict returned by `src.training.threshold.expected_loss_threshold`
        (must contain "threshold", "lgd", "margin").
    train_vintages:
        `{"min": iso_date_str, "max": iso_date_str}` spanning the TRAIN slice's
        `config.SPLIT_COL` values.
    val_auc:
        Optional final validation-slice AUC (`train_model(...)["val_auc"]`).
    scale_pos_weight:
        Optional class-imbalance weight used to fit the pipeline.
    feature_list:
        Optional override of the model's input feature list. Defaults to
        `config.FEATURE_ALLOWLIST`.
    provenance:
        Human-readable label of WHAT the model was trained on, so the demo
        UI can honestly state which model is loaded (D-03). Defaults to
        "real-data (Lending Club CSV)"; the placeholder builder overrides it
        with "placeholder (synthetic fixture)".

    Returns
    -------
    dict
        The metadata sidecar: threshold, cost assumptions (lgd + margin),
        chosen hyperparameters, scale_pos_weight, val_auc, feature list,
        train vintages, the data snapshot date, and provenance.
    """
    return {
        "provenance": provenance,
        "threshold": threshold_info["threshold"],
        "cost_assumptions": {"lgd": threshold_info["lgd"], "margin": threshold_info["margin"]},
        "chosen_params": dict(chosen_params),
        "scale_pos_weight": scale_pos_weight,
        "val_auc": val_auc,
        "feature_list": list(feature_list if feature_list is not None else config.FEATURE_ALLOWLIST),
        "train_vintages": train_vintages,  # {"min": iso, "max": iso}
        "data_snapshot": config.DATA_SNAPSHOT,
    }


def _assert_calibrator_not_inverted(calibrator):
    """Refuse to ship a calibrator whose sigmoid map is not increasing.

    sklearn's Platt scaling predicts `expit(-(a_ * raw + b_))`, which is an
    INCREASING map of the raw booster score iff `a_ < 0`. On a tiny or
    anti-correlated calibration set the fit can produce `a_ >= 0`: a flat or
    INVERTED map where a riskier raw score yields a LOWER displayed P(bad) —
    silently reversing the model's ranking, the monotone constraints, and
    every SHAP direction downstream. Since save_artifact is the sole
    crossing point into the serving world, semantic corruption is rejected
    HERE, loudly, before it can ship (found via the 05-02 placeholder, whose
    ~7-row calibration slice fit a_=+0.70). Isotonic calibrators are
    increasing by construction and carry no `a_`, so they pass through.
    """
    for cc in getattr(calibrator, "calibrated_classifiers_", []):
        for cal in getattr(cc, "calibrators", []):
            a = getattr(cal, "a_", None)
            if a is not None and float(a) >= 0:
                raise ValueError(
                    f"Inverted/flat sigmoid calibration map (fitted slope a_={float(a):.4f} "
                    ">= 0): higher raw booster score would not increase calibrated "
                    "P(bad). The calibration data is too small or anti-correlated "
                    "with the labels — refusing to save this artifact. Use more "
                    "calibration rows (see build_full_artifact's calibration_slices)."
                )


def save_artifact(pipeline, calibrator, metadata, path=None):
    """Serialize the ONE bundle dict via joblib.

    Validates the calibrator before writing (see
    `_assert_calibrator_not_inverted`) — a semantically corrupt calibration
    map must never cross into the serving world.

    Parameters
    ----------
    pipeline:
        The fitted base `Pipeline` (preprocessor + sanitize + XGBClassifier),
        kept in the bundle so Phase 4's `shap.TreeExplainer` can address the
        raw booster via `pipeline.named_steps["classifier"].get_booster()`.
    calibrator:
        The fitted `CalibratedClassifierCV` (`cv="prefit"`) wrapping `pipeline`,
        used for the score shown to the user.
    metadata:
        The dict returned by `build_metadata`.
    path:
        Optional override path. Defaults to `config.ARTIFACT_PATH`
        (`models/pipeline.joblib`).

    Returns
    -------
    Path
        The path the bundle was written to.
    """
    _assert_calibrator_not_inverted(calibrator)
    path = Path(path) if path is not None else config.ARTIFACT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": pipeline, "calibrator": calibrator, "metadata": metadata}, path)
    return path


def load_artifact(path=None):
    """Load the ONE bundle dict via joblib, standalone (no training code needed).

    Parameters
    ----------
    path:
        Optional override path. Defaults to `config.ARTIFACT_PATH`.

    Returns
    -------
    dict
        `{"pipeline": ..., "calibrator": ..., "metadata": ...}`.

    Raises
    ------
    KeyError:
        If the loaded bundle is missing any of the three required keys —
        fail loud rather than let a malformed/partial artifact reach serving.
    """
    path = Path(path) if path is not None else config.ARTIFACT_PATH
    bundle = joblib.load(path)
    for k in ("pipeline", "calibrator", "metadata"):
        if k not in bundle:
            raise KeyError(f"Artifact bundle missing required key '{k}'")
    return bundle
