"""ML-to-fund-economics bridge: scenario table + headline expected-loss
reduction, on the TEST slice (D-06 / EVAL-03).

Reuses the SAME per-loan cost model as `src.training.threshold` verbatim —
does not reinvent it:
  - decision direction: APPROVE if p_bad <= threshold, else DECLINE
  - approving a loan that is actually bad (y==1): cost = lgd (loss given default)
  - declining a loan that is actually good (y==0): cost = margin (foregone net margin)

`principal` scales the unit-cost model into dollars; it defaults to 1.0
(plan 03-03's report layer is expected to pass the test slice's mean
`loan_amnt` for a dollar-denominated table). All cost assumptions (lgd,
margin, principal) are echoed back in `expected_loss_reduction`'s return so
the report layer can state them explicitly rather than let them be an
implicit, undocumented constant.
"""

import numpy as np

from src import config


def _approved_mask(p_bad, threshold) -> np.ndarray:
    """Boolean approve mask: APPROVE if p_bad <= threshold (mirrors threshold.py)."""
    return np.asarray(p_bad, dtype=float) <= float(threshold)


def _expected_loss(y_true, p_bad, threshold, lgd, margin, principal) -> float:
    """Full expected-cost-per-scenario per the threshold.py cost model:
    approved-bad loans cost lgd*principal each; declined-good loans cost
    margin*principal each (foregone net margin)."""
    y = np.asarray(y_true).astype(int)
    approve = _approved_mask(p_bad, threshold)
    approved_bad = int(np.sum(approve & (y == 1)))
    declined_good = int(np.sum((~approve) & (y == 0)))
    return float((approved_bad * lgd + declined_good * margin) * principal)


def scenario_table(y_true, p_bad, thresholds, lgd=None, margin=None, principal=1.0) -> list[dict]:
    """Build the D-06 scenario table: one row per candidate threshold.

    Each row: {"threshold", "approval_rate", "approved_bad_rate", "expected_loss"}.
    `approved_bad_rate` is 0.0 (not ZeroDivisionError) when a threshold
    approves nobody. `approval_rate` is non-decreasing as `threshold` rises
    (a higher p_bad cutoff can only approve a superset of loans).
    """
    lgd = config.DEFAULT_LGD if lgd is None else float(lgd)
    margin = config.DEFAULT_MARGIN if margin is None else float(margin)
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_bad, dtype=float)
    rows = []
    for t in thresholds:
        approve = _approved_mask(p, t)
        n_appr = int(approve.sum())
        approved_bad_rate = float(y[approve].mean()) if n_appr else 0.0
        rows.append(
            {
                "threshold": float(t),
                "approval_rate": float(approve.mean()) if len(y) else 0.0,
                "approved_bad_rate": approved_bad_rate,
                "expected_loss": _expected_loss(y, p, t, lgd, margin, principal),
            }
        )
    return rows


def expected_loss_reduction(y_true, p_bad, threshold, lgd=None, margin=None, principal=1.0) -> dict:
    """Headline (D-06): expected loss at the chosen threshold vs. an
    approve-EVERYONE baseline, both on the TEST slice.

    The comparable term on both sides is approved-bad-loan loss only
    (approve-all has zero declined-good cost by definition), so the
    reduction isolates the discriminative value of the model's threshold.
    Cost assumptions are echoed back for the report layer.
    """
    lgd = config.DEFAULT_LGD if lgd is None else float(lgd)
    margin = config.DEFAULT_MARGIN if margin is None else float(margin)
    y = np.asarray(y_true).astype(int)
    n_bad = int((y == 1).sum())
    approve_all = float(n_bad * lgd * principal)  # approve all -> only bad-loan losses
    approve = _approved_mask(p_bad, threshold)
    approved_bad = int(np.sum(approve & (y == 1)))
    model_loss = float(approved_bad * lgd * principal)  # comparable term: approved-bad losses only
    reduction_abs = approve_all - model_loss
    reduction_pct = (reduction_abs / approve_all) if approve_all else 0.0
    return {
        "chosen_threshold": float(threshold),
        "lgd": lgd,
        "margin": margin,
        "principal": float(principal),
        "approve_all_expected_loss": approve_all,
        "model_expected_loss": model_loss,
        "expected_loss_reduction_abs": float(reduction_abs),
        "expected_loss_reduction_pct": float(reduction_pct),
    }
