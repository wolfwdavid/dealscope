"""Provenance metadata + committed fixture-trained placeholder artifact (D-03).

The demo must run immediately after clone: `models/placeholder.joblib` is the
ONE committed model file (fixture-trained, tiny), self-labeled via
`metadata["provenance"]` so the UI can honestly say which model is loaded.
Real-data retrains (`python -m src.training.run` -> models/pipeline.joblib)
stay gitignored.
"""

import subprocess

from src import config
from src.data.clean import clean
from src.data.load import _normalize
from src.features.select import select_features
from src.training import build_placeholder
from src.training.artifact import build_metadata, load_artifact
from tests.fixtures.synthetic_lc import make_synthetic_lc

_THRESHOLD_INFO = {"threshold": 0.3, "lgd": 0.6, "margin": 0.1}
_VINTAGES = {"min": "2012-01-01", "max": "2015-06-01"}


def test_build_metadata_provenance_kwarg_and_default():
    with_kwarg = build_metadata(
        {"max_depth": 2},
        _THRESHOLD_INFO,
        _VINTAGES,
        provenance="placeholder (synthetic fixture)",
    )
    assert with_kwarg["provenance"] == "placeholder (synthetic fixture)"

    default = build_metadata({"max_depth": 2}, _THRESHOLD_INFO, _VINTAGES)
    assert default["provenance"] == "real-data (Lending Club CSV)"


def test_build_placeholder_one_command(tmp_path):
    path = build_placeholder.build(path=tmp_path / "p.joblib")
    assert path == tmp_path / "p.joblib"

    bundle = load_artifact(path)
    assert bundle["metadata"]["provenance"].startswith("placeholder")

    X_model, _proxy = select_features(clean(_normalize(make_synthetic_lc())))
    p = bundle["calibrator"].predict_proba(X_model)[:, 1]
    assert ((p >= 0) & (p <= 1)).all()


def test_shipped_placeholder_artifact_loads():
    # Regression on the COMMITTED file itself — de-risks the live demo.
    bundle = load_artifact(config.PLACEHOLDER_ARTIFACT_PATH)
    assert set(bundle.keys()) == {"pipeline", "calibrator", "metadata"}
    assert bundle["metadata"]["provenance"].startswith("placeholder")
    threshold = bundle["metadata"]["threshold"]
    assert isinstance(threshold, float) and 0.0 < threshold < 1.0


def test_shipped_placeholder_calibration_not_inverted():
    """Regression for the inverted-calibration defect (05-02): the SHIPPED
    placeholder's calibrated P(bad) must move WITH the raw booster score —
    raising fico (monotone -1 constraint) must strictly lower the displayed
    probability, or the demo score contradicts every SHAP direction."""
    import pandas as pd

    bundle = load_artifact(config.PLACEHOLDER_ARTIFACT_PATH)
    feats = list(bundle["metadata"]["feature_list"])
    base = {
        "loan_amnt": 18000, "annual_inc": 62000, "dti": 18.0, "delinq_2yrs": 1,
        "inq_last_6mths": 2, "open_acc": 11, "pub_rec": 0, "revol_bal": 15000,
        "revol_util": 55.0, "total_acc": 18, "term": "36 months",
        "purpose": "debt_consolidation", "emp_length": "3 years",
        "home_ownership": "RENT", "verification_status": "Verified",
        "earliest_cr_line": "Mar-2010",
    }
    low_fico = {**base, "fico_range_low": 630, "fico_range_high": 634}
    high_fico = {**base, "fico_range_low": 760, "fico_range_high": 764}
    frame = pd.DataFrame(
        [[p[f] for f in feats] for p in (low_fico, high_fico)], columns=feats
    )
    p = bundle["calibrator"].predict_proba(frame)[:, 1]
    assert p[0] > p[1], (
        f"calibrated P(bad) must fall as fico rises: low-fico={p[0]:.4f} "
        f"high-fico={p[1]:.4f} — inverted calibration map in the shipped placeholder"
    )


def test_gitignore_placeholder_exception():
    root = config.PROJECT_ROOT
    ignored = subprocess.run(
        ["git", "check-ignore", "models/pipeline.joblib"], cwd=root, capture_output=True
    )
    assert ignored.returncode == 0  # real-data artifact stays ignored

    committed = subprocess.run(
        ["git", "check-ignore", "models/placeholder.joblib"], cwd=root, capture_output=True
    )
    assert committed.returncode == 1  # placeholder is NOT ignored
