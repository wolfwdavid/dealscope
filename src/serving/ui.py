"""Gradio-free callback layer (DEMO-01/02): plain functions tested directly;
app.py only wires these to components.

NO gradio import anywhere in this module — that is the testability
guarantee. Every demo behavior (verdict rendering, waterfall path, reasons,
adverse-action notice, model banner, example loading, dropdown choices)
lives here as an ordinary function so tests/test_ui.py exercises the exact
code the app runs, with zero server or browser involvement.

D-04: predict() calls inference.score() — the ONE serving choke-point — and
never touches the pipeline, calibrator, or SHAP machinery directly.
"""

from src import config
from src.serving import inference
from src.serving.examples import EXAMPLE_APPLICANTS
from src.serving.waterfall import render_waterfall

#: Single ordering source for form fields, predict(*values), and examples.
FIELD_ORDER = list(config.FEATURE_ALLOWLIST)

#: Plain-language labels for every model input (DEMO-01) — never raw
#: column names in the UI.
FIELD_LABELS: dict[str, str] = {
    "loan_amnt": "Loan amount requested ($)",
    "annual_inc": "Annual income ($)",
    "dti": "Debt-to-income ratio (%)",
    "delinq_2yrs": "Delinquencies in the past 2 years",
    "inq_last_6mths": "Credit inquiries in the past 6 months",
    "open_acc": "Open credit accounts",
    "pub_rec": "Derogatory public records",
    "revol_bal": "Revolving credit balance ($)",
    "revol_util": "Revolving credit utilization (%)",
    "total_acc": "Total credit accounts (all time)",
    "fico_range_low": "FICO score (range low)",
    "fico_range_high": "FICO score (range high)",
    "term": "Loan term",
    "purpose": "Purpose of the loan",
    "emp_length": "Length of employment",
    "home_ownership": "Housing status",
    "verification_status": "Income verification status",
    "earliest_cr_line": "Earliest credit line (e.g. Jun-2010)",
}

_NON_CAUSAL_FOOTNOTE = (
    "*These describe what the model weighted, not real-world causation.*"
)


def dropdown_choices() -> dict[str, list[str]]:
    """Categorical dropdown options read from the FITTED one-hot encoder.

    Dynamic on purpose (D-03 swap-in-place): the choices follow whichever
    artifact is loaded — placeholder today, the real-data model after
    `python -m src.training.run` — with no code change.
    """
    pipeline = inference.get_state()["bundle"]["pipeline"]
    ohe = (
        pipeline.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .named_steps["onehot"]
    )
    return {
        feature: [str(c) for c in cats]
        for feature, cats in zip(config.CATEGORICAL_FEATURES, ohe.categories_)
    }


def model_banner() -> str:
    """Honest which-model-is-loaded banner (D-03) shown at the top of the app."""
    metadata = inference.get_state()["bundle"]["metadata"]
    provenance = metadata.get("provenance", "unknown")
    label = inference.model_label(metadata)
    return f"**Model loaded:** {provenance}. {label}"


def example_values(name: str) -> list:
    """One-click example payload as a FIELD_ORDER-aligned value list (DEMO-04).

    KeyError propagates fail-loud on an unknown example name.
    """
    return [EXAMPLE_APPLICANTS[name][f] for f in FIELD_ORDER]


def predict(*values) -> tuple[str, str, str, str]:
    """THE submit callback: form values in, four rendered panels out (DEMO-02).

    Returns (verdict_md, waterfall_png_path, reasons_md, notice_md). The
    only scoring call in the UI layer is inference.score() (D-04).
    """
    payload = dict(zip(FIELD_ORDER, values))
    result = inference.score(payload)
    png_path = str(render_waterfall(result))

    verdict = "APPROVE" if result["decision"] == "approve" else "DECLINE"
    verdict_md = (
        f"# {verdict}\n\n"
        f"**P(bad) = {result['score']:.3f}** "
        f"(decision threshold {result['threshold']:.3f})\n\n"
        f"{result['model_label']}"
    )

    if result["top_reasons"]:
        reason_lines = "\n".join(
            f"{i}. {r['reason_code']} — `{r['feature']}` "
            f"(SHAP {r['shap_value']:+.3f})"
            for i, r in enumerate(result["top_reasons"], start=1)
        )
    else:
        reason_lines = "No factors pushed this application toward decline."
    reasons_md = (
        "### Top factors the model weighted toward decline\n\n"
        f"{reason_lines}\n\n{_NON_CAUSAL_FOOTNOTE}"
    )

    return verdict_md, png_path, reasons_md, result["notice_markdown"]
