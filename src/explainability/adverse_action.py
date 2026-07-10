"""Adverse-action-notice preview for declined applicants (EXPL-04, D-01, D-02).

A declined applicant is owed specific principal reasons from the model that
actually decided (CFPB Circular 2022-03) — not from a simpler surrogate. Raw
SHAP output is NOT a compliant reason on its own (see
`.planning/research/PITFALLS.md` Pitfall 5): this module is the translation
layer from `src.explainability.explain.explain_decision` output to the
plain-language reason categories in `src.explainability.reason_codes`.

D-01: up to 4 principal reasons — the FCRA/ECOA adverse-action convention —
selected by most-adverse SHAP contribution (positive SHAP on the P(bad)
margin pushes toward decline). Fewer if fewer distinct adverse reasons
exist, possibly zero.

D-02: every reason string comes from REASON_CODES via `reason_for` — reason
wording is never invented or duplicated here. Because two model features
can map to the SAME reason category (fico_range_low and fico_range_high
both say "Credit score too low"), reasons are DEDUPLICATED: one category
occupies one principal-reason slot, keeping the highest-magnitude
occurrence.

All language stays non-causal (D-04): the disclosure states these are model
associations, not causal claims.

This is a demonstration preview, NOT a legal adverse-action notice.
Structured data + a markdown string only — no printing; Phase 5 renders.
"""

from src.explainability.reason_codes import reason_for

DISCLOSURE = (
    "These reasons describe factors the model associated with higher predicted "
    "risk for this application relative to its baseline. They are statements "
    "about the model's score and are not causal claims about default. "
    "Demonstration system only — not a production credit decision or a legal "
    "adverse-action notice."
)


def adverse_action_notice(explanation: dict, max_reasons: int = 4) -> dict:
    """Build an adverse-action-notice preview from explain_decision output.

    Parameters
    ----------
    explanation:
        The dict returned by `explain_decision` — must contain "decision",
        "score", "threshold", and "drivers" (the full 18-feature list; the
        full adverse pool is needed because dedup can consume candidates).
    max_reasons:
        Cap on principal reasons. Default 4 — the FCRA/ECOA up-to-4
        principal-reasons convention (D-01).

    Returns
    -------
    dict
        ``{"eligible": bool, "decision": str, "score": float,
        "threshold": float, "principal_reasons": [
            {"reason": str, "feature": str, "shap_value": float}, ...
        ], "disclosure": DISCLOSURE}``

        A notice only applies to declines: approved applications return
        ``eligible=False`` with an empty reason list. `feature` and
        `shap_value` are kept for Phase 5 tooltips/tests; the `reason`
        string is the compliant display text.
    """
    eligible = explanation["decision"] == "decline"
    if not eligible:
        return {
            "eligible": False,
            "decision": explanation["decision"],
            "score": explanation["score"],
            "threshold": explanation["threshold"],
            "principal_reasons": [],
            "disclosure": DISCLOSURE,
        }

    principal_reasons = []
    seen_reasons: set[str] = set()
    adverse = sorted(
        (d for d in explanation["drivers"] if d["shap_value"] > 0),
        key=lambda d: d["shap_value"],
        reverse=True,
    )
    for driver in adverse:
        reason = reason_for(driver["feature"])
        if reason in seen_reasons:
            # Dedup (D-02): fico_range_low + fico_range_high both map to
            # "Credit score too low" — one slot, keeping the first (highest
            # magnitude) occurrence.
            continue
        seen_reasons.add(reason)
        principal_reasons.append(
            {
                "reason": reason,
                "feature": driver["feature"],
                "shap_value": float(driver["shap_value"]),
            }
        )
        if len(principal_reasons) >= max_reasons:
            break

    return {
        "eligible": True,
        "decision": "decline",
        "score": explanation["score"],
        "threshold": explanation["threshold"],
        "principal_reasons": principal_reasons,
        "disclosure": DISCLOSURE,
    }


def format_notice(notice: dict) -> str:
    """Render an adverse_action_notice dict as a markdown string.

    For Phase 5 / README preview — returns the string, never prints.

    - Not eligible (approved): one short "No adverse action" paragraph with
      score and threshold to 3 decimals.
    - Eligible (declined): heading, decline statement, numbered principal
      reasons (or the no-factors line when the list is empty), and the
      non-causal disclosure as an italicized paragraph.
    """
    if not notice["eligible"]:
        return (
            f"**No adverse action** — this application was approved "
            f"(score {notice['score']:.3f} <= threshold {notice['threshold']:.3f})."
        )

    lines = [
        "## Adverse Action Notice (Preview)",
        "",
        "Your application for credit was declined. Principal reason(s) for this decision:",
        "",
    ]
    if notice["principal_reasons"]:
        lines.extend(
            f"{i}. {entry['reason']}"
            for i, entry in enumerate(notice["principal_reasons"], start=1)
        )
    else:
        lines.append("No individual adverse factors exceeded the reporting threshold.")
    lines.extend(["", f"*{notice['disclosure']}*"])
    return "\n".join(lines)
