"""Per-decision SHAP waterfall PNG (D-01, DEMO-03). Agg backend, no display.

Hand-rolled cumulative waterfall over the frozen explain_decision drivers —
robust and deterministic on HF Spaces (D-01 mandates a matplotlib PNG, not
shap's JS force plots). Consumes the explanation dict verbatim; no model,
no re-scoring, no display server required.
"""

import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # BEFORE pyplot import — headless HF Space safe
import matplotlib.pyplot as plt  # noqa: E402

_RED = "#d62728"  # positive SHAP: pushes margin toward decline
_GREEN = "#2ca02c"  # negative SHAP: pushes margin toward approve
_FOOTNOTE = "SHAP values describe what the model weighted, not real-world causation."


def render_waterfall(explanation: dict, out_path=None, max_display: int = 10) -> Path:
    """Render an explain_decision dict as a cumulative waterfall PNG.

    Keeps the top `max_display` drivers (already sorted |shap| desc) and
    collapses the remainder into one "( n other features )" bar so the
    cumulative series still ends exactly at the model's final margin.
    Returns the written Path; when `out_path` is None a temp .png is used.
    """
    drivers = list(explanation.get("drivers", []))
    kept = drivers[:max_display]
    rest = drivers[max_display:]

    labels = [d["feature"] for d in kept]
    values = [d["shap_value"] for d in kept]
    if rest:
        labels.append(f"( {len(rest)} other features )")
        values.append(sum(d["shap_value"] for d in rest))

    base_value = float(explanation["base_value"])
    final_margin = base_value + sum(values)

    rows = max(len(labels), 1)
    fig, ax = plt.subplots(figsize=(8, 0.45 * rows + 2))

    running = base_value
    for y, value in enumerate(values):
        ax.barh(
            y,
            value,
            left=running,
            color=_RED if value > 0 else _GREEN,
            edgecolor="none",
            height=0.7,
        )
        running += value

    ax.axvline(base_value, linestyle="--", color="gray", linewidth=1, label="baseline")
    ax.axvline(final_margin, linestyle="-", color="black", linewidth=1, label="final margin")

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()  # largest |shap| on top
    ax.set_xlabel("contribution to model margin (log-odds of default)")
    ax.set_title(
        f"{explanation['decision'].upper()} — P(bad) = {explanation['score']:.3f} "
        f"(threshold {explanation['threshold']:.3f})",
        fontsize=10,
    )
    ax.legend(loc="best", fontsize=7)
    fig.text(0.01, 0.01, _FOOTNOTE, fontsize=7, style="italic", color="gray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    if out_path is None:
        fd, name = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        out_path = Path(name)
    out_path = Path(out_path)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
