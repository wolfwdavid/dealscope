"""Tests for the per-decision SHAP waterfall PNG renderer (D-01, DEMO-03).

Uses a HAND-BUILT explanation dict in the frozen explain_decision shape —
no model, no display, no browser needed. Proves the renderer:

- writes a real PNG to the requested path (magic-byte check),
- defaults to a temp .png path when none is given,
- leaks no open matplotlib figures across requests,
- runs on the Agg backend (headless HF Space safe) and survives degenerate
  all-zero-driver input.
"""

import matplotlib
import matplotlib.pyplot as plt

import src.serving.waterfall  # noqa: F401  (import must pin the Agg backend)
from src import config
from src.serving.waterfall import render_waterfall

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _explanation(shap_values=None):
    """Hand-built explain_decision-shaped dict: 18 drivers, mixed signs."""
    features = list(config.FEATURE_ALLOWLIST)
    if shap_values is None:
        shap_values = [
            ((-1) ** i) * (0.5 - 0.025 * i) for i in range(len(features))
        ]
    drivers = sorted(
        (
            {
                "feature": f,
                "shap_value": float(v),
                "direction": "increases_risk" if v > 0 else "decreases_risk",
            }
            for f, v in zip(features, shap_values)
        ),
        key=lambda d: abs(d["shap_value"]),
        reverse=True,
    )
    return {
        "score": 0.62,
        "threshold": 0.30,
        "decision": "decline",
        "base_value": -0.4,
        "drivers": drivers,
        "top_reasons": [],
    }


def test_renders_png_to_requested_path(tmp_path):
    out = tmp_path / "w.png"
    result = render_waterfall(_explanation(), out_path=out)
    assert result == out
    assert out.exists()
    assert out.read_bytes()[:8] == PNG_MAGIC


def test_temp_path_default():
    result = render_waterfall(_explanation())
    assert result.suffix == ".png"
    assert result.exists()
    assert result.read_bytes()[:8] == PNG_MAGIC
    result.unlink()  # clean up the temp file


def test_no_figure_leak(tmp_path):
    render_waterfall(_explanation(), out_path=tmp_path / "a.png")
    render_waterfall(_explanation(), out_path=tmp_path / "b.png")
    assert plt.get_fignums() == []


def test_headless_agg_and_degenerate_input(tmp_path):
    assert "agg" in matplotlib.get_backend().lower()
    # Degenerate: no driver has |shap| > 0 — must still render a valid PNG.
    out = render_waterfall(
        _explanation(shap_values=[0.0] * 18), out_path=tmp_path / "zero.png"
    )
    assert out.exists()
    assert out.read_bytes()[:8] == PNG_MAGIC
