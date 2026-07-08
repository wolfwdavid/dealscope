"""Matplotlib plot rendering for the Phase 3 report (D-04): calibration
curve, confusion matrix, and an ROC/KS visual, saved as headless PNGs.

Forces the Agg backend at import time (before `pyplot` is imported) since
CI/servers have no display. Every function is degenerate-safe by
construction: on empty or single-class input it renders a minimal
placeholder figure with an explanatory title rather than raising, mirroring
the degenerate-slice safety precedent in `src.evaluation.metrics` /
`business` / `fairness`.
"""

import matplotlib

matplotlib.use("Agg")

from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402


def _save(fig, out_path) -> Path:
    """Save `fig` to `out_path` (creating parent dirs), close it, and
    return the Path — every plot function in this module funnels through
    here so no figure is ever left open across calls."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_calibration_curve(calibration_curve_points: dict, out_path) -> Path:
    """Scatter/line `prob_pred` vs `prob_true` plus the y=x diagonal
    reference. Degenerate-safe: an empty `calibration_curve_points` (e.g.
    from a zero-row test slice) renders the diagonal reference alone under
    a "(no data)" title rather than raising."""
    prob_pred = calibration_curve_points.get("prob_pred", [])
    prob_true = calibration_curve_points.get("prob_true", [])

    fig, ax = plt.subplots(figsize=(6, 6))
    if prob_pred:
        ax.plot(prob_pred, prob_true, marker="o", label="Model")
        ax.set_title("Calibration Curve")
    else:
        ax.set_title("Calibration Curve (no data)")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.set_xlabel("Predicted P(bad)")
    ax.set_ylabel("Observed bad rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    return _save(fig, out_path)


def plot_confusion_matrix(confusion: dict, out_path) -> Path:
    """2x2 heatmap from `{"tn", "fp", "fn", "tp"}` with cell-count
    annotations. Rows = actual outcome (Good/Bad), columns = decision
    (Approve/Decline), matching `src.evaluation.metrics.confusion_at_threshold`'s
    decision direction (APPROVE if p_bad <= threshold)."""
    tn = confusion.get("tn", 0)
    fp = confusion.get("fp", 0)
    fn = confusion.get("fn", 0)
    tp = confusion.get("tp", 0)
    matrix = np.array([[tn, fp], [fn, tp]])

    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Approve", "Decline"])
    ax.set_yticklabels(["Good", "Bad"])
    ax.set_xlabel("Decision")
    ax.set_ylabel("Actual outcome")
    ax.set_title("Confusion Matrix")
    vmax = matrix.max() if matrix.size else 0
    for i in range(2):
        for j in range(2):
            color = "white" if vmax and matrix[i, j] > vmax / 2 else "black"
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center", color=color)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, out_path)


def plot_roc_ks(y_true, p_bad, out_path) -> Path:
    """ROC curve via `sklearn.metrics.roc_curve`, annotating the KS point
    (max TPR-FPR); title includes AUC and KS. Degenerate-safe: a
    single-class `y_true` (undefined ROC/AUC/KS) renders a placeholder
    figure titled "ROC/KS unavailable (single-class test slice)" rather
    than raising."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_bad, dtype=float)

    fig, ax = plt.subplots(figsize=(6, 6))
    if len(np.unique(y)) < 2:
        ax.set_title("ROC/KS unavailable (single-class test slice)")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        return _save(fig, out_path)

    fpr, tpr, _ = roc_curve(y, p)
    auc = roc_auc_score(y, p)
    ks_idx = int(np.argmax(tpr - fpr))
    ks = float(tpr[ks_idx] - fpr[ks_idx])

    ax.plot(fpr, tpr, label="ROC")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.scatter([fpr[ks_idx]], [tpr[ks_idx]], color="red", zorder=5, label=f"KS point (KS={ks:.3f})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve (AUC={auc:.3f}, KS={ks:.3f})")
    ax.legend(loc="lower right")
    return _save(fig, out_path)
