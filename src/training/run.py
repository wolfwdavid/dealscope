"""End-to-end training orchestrator: train -> calibrate -> threshold -> artifact (MODL-05).

`build_full_artifact(clean_df)` is the single entry point that assembles the
whole D-07 bundle from a cleaned dataframe: fit the monotone-constrained
XGBoost pipeline on TRAIN, calibrate it on the CALIBRATION slice, pick the
cost-based expected-loss threshold on the VALIDATION slice, and package
everything (pipeline + calibrator + metadata) via
`src.training.artifact.build_metadata`. It never reads the TEST slice —
Phase 3 evaluation owns test-slice reporting exclusively.

`main()` / `if __name__ == "__main__":` is the ONLY real-CSV code path in
this module (loads `data/raw/accepted_2007_to_2018Q4.csv`, raises
`FileNotFoundError` with download instructions if absent via
`src.data.load.load_raw`). Everything else in this module is exercised by
`tests/test_run.py` against the synthetic fixture, with no dependency on the
real CSV being present on disk.
"""

import numpy as np
import pandas as pd

from src import config
from src.training.artifact import build_metadata, save_artifact
from src.training.calibrate import calibrate
from src.training.split import time_aware_split
from src.training.threshold import expected_loss_threshold
from src.training.train import train_model

# Slices a calibrator may legally be fit on. The validation slice is reserved
# for threshold selection and the TEST slice is untouchable (Phase 3 owns it).
_CALIBRATABLE_SLICES = frozenset({"train", "calibration"})


def _train_vintages(clean_df):
    """Return `{"min": iso_date, "max": iso_date}` spanning the TRAIN slice's
    `config.SPLIT_COL` values (the vintages the model was actually fit on)."""
    tr = time_aware_split(clean_df)["train"]
    s = tr[config.SPLIT_COL]
    return {"min": str(s.min().date()), "max": str(s.max().date())}


def build_full_artifact(
    clean_df,
    search_space=None,
    method="sigmoid",
    lgd=None,
    margin=None,
    provenance="real-data (Lending Club CSV)",
    calibration_slices=("calibration",),
):
    """Train -> calibrate (on calibration slice) -> threshold (on validation
    slice) -> metadata. Returns (pipeline, calibrator, metadata).

    Does NOT touch the test slice (Phase 3 owns it exclusively).

    Parameters
    ----------
    clean_df:
        A cleaned, labeled frame (see `src.data.clean.clean`).
    search_space:
        Optional override hyperparameter grid (defaults to
        `config.XGB_SEARCH_SPACE` inside `train_model`).
    method:
        Calibration method, "sigmoid" (default) or "isotonic".
    lgd, margin:
        Optional cost-assumption overrides for the expected-loss threshold
        (default to `config.DEFAULT_LGD` / `config.DEFAULT_MARGIN`).
    provenance:
        Passed through to `build_metadata` so the artifact self-identifies
        what it was trained on (D-03). Default is the real-data label; the
        placeholder builder (`src.training.build_placeholder`) overrides it.
    calibration_slices:
        Which slices the calibrator is fit on. Default `("calibration",)` —
        the held-out Phase 1 calibration slice, the correct choice for the
        real-data retrain. The fixture-trained placeholder passes
        `("train", "calibration")` because its chronological calibration
        slice is ~7 rows and can be anti-correlated with the raw score,
        which fits an INVERTED sigmoid map (rejected at ship time by
        `src.training.artifact.save_artifact`). Only "train" and
        "calibration" are allowed: validation is reserved for threshold
        selection and the final evaluation slice is untouchable (Phase 3
        owns it).

    Returns
    -------
    (pipeline, calibrator, metadata)
    """
    invalid = set(calibration_slices) - _CALIBRATABLE_SLICES
    if invalid:
        raise ValueError(
            f"calibration_slices may only draw from {sorted(_CALIBRATABLE_SLICES)}, "
            f"got invalid slice name(s): {sorted(invalid)}"
        )

    res = train_model(clean_df, search_space=search_space)
    pipeline = res["pipeline"]
    slices = res["slices_xy"]

    X_cal = pd.concat([slices[name][0] for name in calibration_slices])
    y_cal = np.concatenate([np.asarray(slices[name][1]) for name in calibration_slices])
    calibrator = calibrate(pipeline, X_cal, y_cal, method=method)

    X_val, y_val = slices["validation"]
    p_val = calibrator.predict_proba(X_val)[:, 1]
    thr = expected_loss_threshold(y_val, p_val, lgd=lgd, margin=margin)

    tv = _train_vintages(clean_df)
    meta = build_metadata(
        res["chosen_params"],
        thr,
        tv,
        val_auc=res["val_auc"],
        scale_pos_weight=res["scale_pos_weight"],
        provenance=provenance,
    )
    return pipeline, calibrator, meta


def main():  # pragma: no cover - real-data entry point, exercised manually
    """Real-data CLI entry point: load + clean the actual Lending Club CSV,
    build the full artifact, and save it to `config.ARTIFACT_PATH`.

    `python -m src.training.run` is THE one documented retrain-and-swap
    command (D-03): it writes `config.ARTIFACT_PATH` (models/pipeline.joblib),
    which serving prefers over the committed placeholder
    (models/placeholder.joblib) whenever it is present — running this command
    swaps the served model in place, no other step needed.

    Raises `FileNotFoundError` (via `src.data.load.load_raw`) with download
    instructions if the CSV is not present at `data/raw/`.
    """
    from src.data.clean import clean
    from src.data.load import load_raw

    df = clean(load_raw())
    pipeline, calibrator, meta = build_full_artifact(df)
    path = save_artifact(pipeline, calibrator, meta)
    print(f"Artifact written to {path}")


if __name__ == "__main__":  # pragma: no cover
    main()
