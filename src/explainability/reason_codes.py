"""Feature -> plain-language ECOA-style adverse-action reason codes (EXPL-03, D-02).

Maps EVERY model feature (all 18 `src.config.FEATURE_ALLOWLIST` entries) to a
plain-language adverse-action reason category, so no decision driver ever
surfaces without a friendly, compliant label.

Three contracts this module encodes:

(a) Wording follows the FCRA/ECOA adverse-action convention: each entry is
    phrased for the feature's TYPICAL adverse direction (e.g. "Debt-to-income
    ratio too high"), mirroring the standardized reason categories used on
    real adverse-action notices.

(b) All language is NON-CAUSAL (D-04; see `.planning/research/PITFALLS.md`
    Pitfall 5): phrases like "associated with higher predicted risk" or
    "too high relative to approved applications" describe what the model
    WEIGHTED, never real-world causation. A raw SHAP value is not a
    compliant adverse-action reason on its own — this mapping layer is what
    turns an attribution into a legible, defensible reason.

(c) This dict is the ONLY place reason wording lives. Plan 04-02's
    adverse-action notice and Phase 5's Gradio demo both import
    `REASON_CODES` / `reason_for` from here — never duplicate or inline
    reason strings elsewhere.

Note: `earliest_cr_line` surfaces in the model as the derived column
`credit_history_years` (see `src/features/pipeline.py`); the reason code is
keyed by the ORIGINAL allowlist feature name, and `src/explainability/
explain.py`'s feature-group map routes the derived column back to it.
"""

REASON_CODES: dict[str, str] = {
    # --- numeric (12) ---
    "loan_amnt": "Requested loan amount too high relative to approved applications",
    "annual_inc": "Income insufficient for the amount of credit requested",
    "dti": "Debt-to-income ratio too high",
    "delinq_2yrs": "Recent delinquencies on credit file",
    "inq_last_6mths": "Too many recent credit inquiries",
    "open_acc": "Too many open credit accounts",
    "pub_rec": "Derogatory public record(s) on credit file",
    "revol_bal": "Revolving account balances too high",
    "revol_util": "Revolving credit utilization too high relative to credit limits",
    "total_acc": "Limited overall credit account history",
    "fico_range_low": "Credit score too low",
    "fico_range_high": "Credit score too low",
    # --- categorical (5) ---
    "term": "Requested loan term associated with higher predicted risk",
    "purpose": "Purpose of the requested loan associated with higher predicted risk",
    "emp_length": "Length of employment too short",
    "home_ownership": "Housing status associated with higher predicted risk",
    "verification_status": "Income could not be verified",
    # --- date-derived (1); surfaces in the model as credit_history_years ---
    "earliest_cr_line": "Length of credit history too short",
}


def reason_for(feature: str) -> str:
    """Return the plain-language reason code for an ORIGINAL allowlist feature.

    Fails loud on an unknown feature — every model feature must be covered
    (D-02); silently inventing a reason would be a compliance bug.
    """
    try:
        return REASON_CODES[feature]
    except KeyError:
        raise KeyError(
            f"No reason code for feature '{feature}' — every model feature "
            "must be covered (D-02)"
        ) from None
