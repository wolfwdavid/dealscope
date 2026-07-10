"""DealScope demo entry point. HF Spaces runs this file (app_file: app.py).

Thin wiring ONLY: every behavior — scoring, waterfall rendering, reason and
notice formatting, example payloads, dropdown choices, the provenance
banner — lives in src/serving/ui.py (gradio-free, unit-tested directly).
This file just binds those functions to Blocks components.
"""

import gradio as gr

from src import config
from src.explainability.adverse_action import DISCLOSURE
from src.serving import ui
from src.serving.examples import EXAMPLE_LABELS

_FIELD_GROUPS: dict[str, tuple[str, ...]] = {
    "Loan request": ("loan_amnt", "term", "purpose"),
    "Income & employment": (
        "annual_inc",
        "dti",
        "emp_length",
        "home_ownership",
        "verification_status",
    ),
    "Credit history": (
        "delinq_2yrs",
        "inq_last_6mths",
        "open_acc",
        "pub_rec",
        "revol_bal",
        "revol_util",
        "total_acc",
        "fico_range_low",
        "fico_range_high",
        "earliest_cr_line",
    ),
}

_ROW_WIDTH = 5  # components per row inside each accordion group

_ABOUT = f"""\
**Dataset:** trained on the Lending Club accepted-loans data
(2007–2018Q4, matured cohort only) using an application-time-only feature
allowlist — no post-origination or Lending-Club-decision columns.

**Placeholder vs real-data model:** the Space ships with a tiny placeholder
model trained on a synthetic fixture so the demo runs immediately. To serve
the real-data model, place the Lending Club CSV at
`data/raw/accepted_2007_to_2018Q4.csv` and run `python -m src.training.run` —
the app automatically prefers `models/pipeline.joblib` when present, and the
banner at the top always states which model is loaded.

**About the reasons shown:** {DISCLOSURE}

*Demonstration only — not a production lending system.*
"""


def _make_component(feature: str, choices: dict[str, list[str]]):
    """One form component per allowlist feature, plain-language label (DEMO-01)."""
    label = ui.FIELD_LABELS[feature]
    if feature in config.NUMERIC_FEATURES:
        return gr.Number(label=label)
    if feature == "term":
        return gr.Radio(choices=choices["term"], label=label)
    if feature in config.CATEGORICAL_FEATURES:
        return gr.Dropdown(choices=choices[feature], label=label)
    return gr.Textbox(label=label, placeholder="Jun-2010")


def build_demo() -> gr.Blocks:
    choices = ui.dropdown_choices()
    components: dict[str, object] = {}

    with gr.Blocks(title="DealScope — Explainable Credit Underwriting") as demo:
        gr.Markdown("# DealScope — Explainable Credit Decisions")
        gr.Markdown(ui.model_banner())  # D-03 provenance label

        gr.Markdown("Load a one-click example, or fill in the application yourself:")
        with gr.Row():  # example buttons (DEMO-04)
            btn_approve = gr.Button(EXAMPLE_LABELS["clear_approve"])
            btn_borderline = gr.Button(EXAMPLE_LABELS["borderline"])
            btn_decline = gr.Button(EXAMPLE_LABELS["clear_decline"])

        for title, features in _FIELD_GROUPS.items():
            with gr.Accordion(title, open=True):
                for start in range(0, len(features), _ROW_WIDTH):
                    with gr.Row():
                        for feature in features[start : start + _ROW_WIDTH]:
                            components[feature] = _make_component(feature, choices)

        # ORDER MATTERS: mirrors ui.predict(*values); KeyError here means a
        # feature was left out of _FIELD_GROUPS — fail loud at build time.
        inputs = [components[f] for f in ui.FIELD_ORDER]

        submit = gr.Button("Score this application", variant="primary")
        verdict = gr.Markdown()
        with gr.Row():
            waterfall_img = gr.Image(
                type="filepath", label="Why: per-decision SHAP waterfall"
            )
            with gr.Column():
                reasons = gr.Markdown()
                notice = gr.Markdown()
        with gr.Accordion("About this model", open=False):
            gr.Markdown(_ABOUT)

        submit.click(
            ui.predict,
            inputs=inputs,
            outputs=[verdict, waterfall_img, reasons, notice],
        )
        for name, btn in [
            ("clear_approve", btn_approve),
            ("borderline", btn_borderline),
            ("clear_decline", btn_decline),
        ]:
            # Double lambda binds `name` at definition time, not loop end.
            btn.click(
                (lambda n: (lambda: ui.example_values(n)))(name),
                inputs=[],
                outputs=inputs,
            )
    return demo


demo = build_demo()

if __name__ == "__main__":
    demo.launch()
