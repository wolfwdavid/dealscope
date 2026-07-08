"""Cost-based expected-loss approve/decline threshold selection (D-01/D-02 / MODL-04).

Converts calibrated P(bad) into an approve/decline decision by choosing the
cutoff that minimizes expected dollar loss per loan, given tunable cost
assumptions: the loss given default (LGD) incurred by approving a loan that
turns out bad, and the foregone net margin incurred by declining a loan that
would have been good. This is CREDD's interview showpiece — it ties the ML
score directly to fund economics rather than an arbitrary 0.5 cutoff.

The threshold and its cost assumptions are both returned so they can be
stored verbatim in the serialized artifact's metadata (D-02), keeping the
cutoff tunable and documented rather than a silent hardcoded constant.
"""

import numpy as np

from src import config


def expected_loss_threshold(y_true, p_bad, lgd: float = None, margin: float = None, grid=None):
    """Choose the approve/decline cutoff that minimizes expected dollar loss per loan.

    Decision rule at threshold t: APPROVE if p_bad <= t, else DECLINE.
    Per-loan cost model (unit principal):
      - approve a loan that is actually bad (y=1): cost = lgd    (loss given default)
      - decline a loan that is actually good (y=0): cost = margin (foregone net margin)

    In the real training run this is called with calibrated PDs on the
    VALIDATION slice (never the test slice), consistent with D-04's
    "tune on validation" discipline. The function itself is data-agnostic,
    so it is trivially unit-testable without a fitted model.

    Parameters
    ----------
    y_true:
        Array-like of {0, 1} ground-truth labels (1 == bad).
    p_bad:
        Array-like of calibrated P(bad) in [0, 1], same length as `y_true`.
    lgd:
        Loss given default, per unit principal. Defaults to
        `config.DEFAULT_LGD`.
    margin:
        Foregone net margin from declining a good loan, per unit principal.
        Defaults to `config.DEFAULT_MARGIN`.
    grid:
        Optional 1-D array-like of candidate thresholds to search. Defaults
        to `np.linspace(0.01, 0.99, 99)`.

    Returns
    -------
    dict
        {"threshold": float, "lgd": lgd, "margin": margin,
         "expected_cost_per_loan": float, "grid": list, "cost_curve": list}
        The cost assumptions are echoed back so they can be stored in the
        artifact metadata (D-02).

    Notes
    -----
    Ties on the cost curve resolve to the lowest threshold via argmin
    (stricter), which is the conservative choice for a lender.
    """
    lgd = config.DEFAULT_LGD if lgd is None else float(lgd)
    margin = config.DEFAULT_MARGIN if margin is None else float(margin)
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_bad, dtype=float)
    if grid is None:
        grid = np.linspace(0.01, 0.99, 99)
    grid = np.asarray(grid, dtype=float)
    n = max(len(y), 1)
    costs = []
    for t in grid:
        approve = p <= t
        approved_bad = int(np.sum(approve & (y == 1)))
        declined_good = int(np.sum((~approve) & (y == 0)))
        costs.append((approved_bad * lgd + declined_good * margin) / n)
    costs = np.asarray(costs)
    best_i = int(np.argmin(costs))
    return {
        "threshold": float(grid[best_i]),
        "lgd": lgd,
        "margin": margin,
        "expected_cost_per_loan": float(costs[best_i]),
        "grid": grid.tolist(),
        "cost_curve": costs.tolist(),
    }
