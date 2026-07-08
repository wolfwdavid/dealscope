"""Pure, data-agnostic model-quality metrics computed on the TEST slice only (D-05 / EVAL-01, EVAL-02).

Every function here takes plain `(y_true, p_bad[, threshold])` arrays and
returns a dict with STABLE key names — no model loading, no file I/O, no
plotting (that lives in plan 03-03). Callers are responsible for ensuring
the arrays passed in come from the held-out TEST slice, never
train/calibration/validation (Pitfall 4 in `.planning/research/PITFALLS.md`).

KS is computed as `max(TPR - FPR)` from `sklearn.metrics.roc_curve` — no
extra dependency (per D-05 / STACK.md). Single-class slices (a degenerate
test slice with only one label present) yield `float('nan')` for AUC/KS
rather than raising, mirroring the `_safe_auc` precedent in
`src/training/train.py`. Empty/degenerate inputs elsewhere (zero predicted
positives, empty calibration bins) are also handled without raising.
"""

import numpy as np
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score, roc_curve


def _two_class(y_true) -> bool:
    """True iff at least two distinct classes are present in `y_true`."""
    return len(np.unique(np.asarray(y_true))) >= 2


def compute_auc(y_true, p_bad) -> float:
    """ROC-AUC on `(y_true, p_bad)`; `float('nan')` on a single-class slice."""
    if not _two_class(y_true):
        return float("nan")
    return float(roc_auc_score(np.asarray(y_true).astype(int), np.asarray(p_bad, dtype=float)))


def ks_statistic(y_true, p_bad) -> float:
    """Kolmogorov-Smirnov statistic = max(TPR - FPR) from `roc_curve` (D-05).

    `float('nan')` on a single-class slice (undefined, mirrors `compute_auc`).
    """
    if not _two_class(y_true):
        return float("nan")
    fpr, tpr, _ = roc_curve(np.asarray(y_true).astype(int), np.asarray(p_bad, dtype=float))
    return float(np.max(tpr - fpr))


def confusion_at_threshold(y_true, p_bad, threshold) -> dict:
    """Confusion matrix at `threshold`.

    Decision direction mirrors `src/training/threshold.py`: APPROVE if
    `p_bad <= threshold`, so predicted "bad" (decline, the positive class
    for precision/recall/confusion) = `p_bad > threshold`.

    Returns {"tn", "fp", "fn", "tp"} ints summing to `len(y_true)`.
    """
    y = np.asarray(y_true).astype(int)
    yhat = (np.asarray(p_bad, dtype=float) > float(threshold)).astype(int)
    cm = confusion_matrix(y, yhat, labels=[0, 1])  # [[tn, fp], [fn, tp]]
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def precision_recall_at_threshold(y_true, p_bad, threshold) -> dict:
    """Precision/recall at `threshold`; 0.0 (not ZeroDivisionError) when
    the denominator is zero (e.g. zero predicted positives)."""
    c = confusion_at_threshold(y_true, p_bad, threshold)
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {"precision": float(precision), "recall": float(recall)}


def calibration_curve_points(y_true, p_bad, n_bins: int = 10) -> dict:
    """Manual uniform-width calibration curve on `[0, 1]`.

    Degenerate-safe by construction (unlike `sklearn.calibration.calibration_curve`,
    which can raise/warn on tiny or empty input) and also returns per-bin
    counts, which sklearn's helper does not. Empty bins are dropped, so the
    three returned lists are always equal length and may be shorter than
    `n_bins` on a tiny test slice.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(p_bad, dtype=float)
    if len(y) == 0:
        return {"prob_pred": [], "prob_true": [], "counts": []}
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    prob_pred, prob_true, counts = [], [], []
    for b in range(n_bins):
        m = idx == b
        cnt = int(m.sum())
        if cnt == 0:
            continue
        prob_pred.append(float(p[m].mean()))
        prob_true.append(float(y[m].mean()))
        counts.append(cnt)
    return {"prob_pred": prob_pred, "prob_true": prob_true, "counts": counts}


def brier_score(y_true, p_bad) -> float:
    """Brier score (mean squared error of the predicted probability); matches
    `sklearn.metrics.brier_score_loss`."""
    return float(brier_score_loss(np.asarray(y_true).astype(int), np.asarray(p_bad, dtype=float)))


def compute_metrics(y_true, p_bad, threshold, n_bins: int = 10) -> dict:
    """Assemble the full STABLE-key metrics dict for the TEST slice (EVAL-01/02).

    Consumed downstream by plan 03-03's `metrics.json`, the Phase 5 demo, and
    the Phase 6 README — key names here are a contract, do not rename:
      {"auc", "ks", "brier", "threshold", "precision", "recall",
       "confusion_matrix": {"tn","fp","fn","tp"},
       "calibration_curve": {"prob_pred": [...], "prob_true": [...], "counts": [...]},
       "n_test", "test_bad_rate"}

    Never raises: on a single-class test slice, "auc"/"ks" are `float('nan')`
    but every other key is still populated.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_bad, dtype=float)
    pr = precision_recall_at_threshold(y, p, threshold)
    return {
        "auc": compute_auc(y, p),
        "ks": ks_statistic(y, p),
        "brier": brier_score(y, p),
        "threshold": float(threshold),
        "precision": pr["precision"],
        "recall": pr["recall"],
        "confusion_matrix": confusion_at_threshold(y, p, threshold),
        "calibration_curve": calibration_curve_points(y, p, n_bins=n_bins),
        "n_test": int(len(y)),
        "test_bad_rate": float(y.mean()) if len(y) else 0.0,
    }
