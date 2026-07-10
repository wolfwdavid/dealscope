"""Single serving choke-point (D-04, DEMO-05). app.py and tests both call score().

Loads the artifact bundle ONCE per process (lazy singleton) and builds the
SHAP TreeExplainer ONCE alongside it. Resolution order: models/pipeline.joblib
(real retrain output, `python -m src.training.run`) if present, else the
committed models/placeholder.joblib — this is the D-03 swap-in-place
mechanism. NO preprocessing is reimplemented here: the payload becomes a
1-row raw allowlist frame and the artifact's own pipeline does the rest.

D-02: every score computes credit-history length relative to the APPLICATION
DATE (default: today), via set_serving_anchor on the fitted pipeline. The
calibrator wraps the SAME pipeline object (prefit, single joblib dump), so
the re-anchoring reaches the calibrated score the demo shows — pinned by
tests/test_inference.py's identity guard.
"""

import pandas as pd

from src import config
from src.explainability.adverse_action import adverse_action_notice, format_notice
from src.explainability.explain import build_explainer, explain_decision
from src.features.pipeline import set_serving_anchor
from src.training.artifact import load_artifact

_STATE = None


def resolve_artifact_path():
    """models/pipeline.joblib (real retrain) if present, else the committed
    placeholder — the D-03 swap-in-place resolution order."""
    return (
        config.ARTIFACT_PATH
        if config.ARTIFACT_PATH.exists()
        else config.PLACEHOLDER_ARTIFACT_PATH
    )


def reset_state() -> None:
    """Test hook: drop the process-level singleton so the next score() reloads."""
    global _STATE
    _STATE = None


def get_state() -> dict:
    """Lazy singleton: load the bundle and build the TreeExplainer exactly
    once per process (never per request — Phase 4 checker carry-over)."""
    global _STATE
    if _STATE is None:
        path = resolve_artifact_path()
        bundle = load_artifact(path)
        _STATE = {
            "bundle": bundle,
            "explainer": build_explainer(bundle["pipeline"]),
            "path": path,
        }
    return _STATE


def model_label(metadata: dict) -> str:
    """Honest, human-readable statement of WHICH model is loaded (D-03)."""
    prov = metadata.get("provenance", "unknown")
    if prov.startswith("placeholder"):
        return (
            "Placeholder model — trained on a tiny synthetic fixture so the demo "
            "runs out of the box. Run `python -m src.training.run` with the real "
            "Lending Club CSV in data/raw/ to swap in the real-data model."
        )
    return f"Real-data model — {prov} (validation AUC {metadata.get('val_auc')})"


def score_with_bundle(payload: dict, bundle: dict, explainer=None, asof=None) -> dict:
    """Score one applicant payload against an explicit bundle.

    The payload is validated against the artifact's own feature list (fail
    loud on any missing feature; unknown extra keys are ignored), turned into
    a 1-row raw allowlist frame, and everything downstream — preprocessing,
    calibrated scoring, SHAP attribution, adverse-action notice — is
    delegated to the frozen Phase 2/4 contracts. Nothing is re-derived here.
    """
    features = list(bundle["metadata"]["feature_list"])
    missing = [f for f in features if f not in payload]
    if missing:
        raise ValueError(f"payload missing required feature(s): {missing}")
    applicant = pd.DataFrame([{f: payload[f] for f in features}], columns=features)

    # D-02: anchor credit history on the application date (default: today).
    anchor = asof if asof is not None else pd.Timestamp.today().normalize()
    set_serving_anchor(bundle["pipeline"], anchor)

    explanation = explain_decision(applicant, bundle, explainer=explainer)
    notice = adverse_action_notice(explanation)
    return {
        **explanation,
        "notice_markdown": format_notice(notice),
        "model_provenance": bundle["metadata"].get("provenance", "unknown"),
        "model_label": model_label(bundle["metadata"]),
    }


def score(payload: dict, asof=None) -> dict:
    """THE serving entry point (D-04): one-time-loaded bundle + memoized
    explainer, shared verbatim by the Gradio app and the test suite."""
    state = get_state()
    return score_with_bundle(
        payload, state["bundle"], explainer=state["explainer"], asof=asof
    )
