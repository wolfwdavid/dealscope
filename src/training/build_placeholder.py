"""Fixture-trained PLACEHOLDER artifact builder (D-03, DEMO-05 support).

`python -m src.training.build_placeholder` trains a tiny XGBoost bundle on
the deterministic synthetic fixture (tests/fixtures/synthetic_lc.py) via the
SAME build_full_artifact orchestrator the real retrain uses — no second
training path — and writes it to config.PLACEHOLDER_ARTIFACT_PATH
(models/placeholder.joblib, the one COMMITTED model file). The demo loads
it when models/pipeline.joblib is absent; `python -m src.training.run`
retrains on the real CSV and swaps the served model in place.
"""

from src import config
from src.data.clean import clean
from src.data.load import _normalize
from src.training.artifact import save_artifact
from src.training.run import build_full_artifact
from tests.fixtures.synthetic_lc import make_synthetic_lc

PLACEHOLDER_SEARCH_SPACE = {
    "max_depth": [2],
    "learning_rate": [0.3],
    "n_estimators": [20],
    "min_child_weight": [1],
    "subsample": [1.0],
    "colsample_bytree": [1.0],
}
PLACEHOLDER_PROVENANCE = "placeholder (synthetic fixture)"


def build(path=None):
    """Build and save the placeholder bundle; returns the written Path.

    Defaults to `config.PLACEHOLDER_ARTIFACT_PATH` (models/placeholder.joblib).
    """
    clean_df = clean(_normalize(make_synthetic_lc()))
    pipeline, calibrator, meta = build_full_artifact(
        clean_df,
        search_space=PLACEHOLDER_SEARCH_SPACE,
        provenance=PLACEHOLDER_PROVENANCE,
    )
    return save_artifact(pipeline, calibrator, meta, path=path or config.PLACEHOLDER_ARTIFACT_PATH)


if __name__ == "__main__":
    print(f"Placeholder artifact written to {build()}")
