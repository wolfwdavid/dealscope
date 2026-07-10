"""Smoke tests for app.py — import-only, NO server, NO browser.

app.py must be a thin wrapper: importable without launching anything, all
behavior delegated to the gradio-free src/serving/ui.py layer (tested in
tests/test_ui.py).
"""

from pathlib import Path

import gradio as gr

import app


def _source() -> str:
    return Path(app.__file__).read_text(encoding="utf-8")


def test_import_builds_blocks():
    """Importing app.py builds the UI without starting a server."""
    assert isinstance(app.demo, gr.Blocks)


def test_launch_only_under_main_guard():
    """demo.launch() must live ONLY under the __main__ guard so imports
    (tests, HF Space builder) never open a port."""
    source = _source()
    guard = 'if __name__ == "__main__":'
    assert guard in source
    guard_idx = source.index(guard)
    assert "launch" not in source[:guard_idx]
    assert "demo.launch()" in source[guard_idx:]


def test_thin_wrapper_no_business_logic():
    """All scoring/preprocessing/SHAP logic stays behind ui/inference."""
    source = _source()
    for forbidden in ("predict_proba", "OneHotEncoder", "explain_decision"):
        assert forbidden not in source, f"app.py must not contain {forbidden!r}"
