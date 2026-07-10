"""Three one-click demo applicants (D-05, DEMO-04).

Values are fixture-realistic and VERIFIED against the committed placeholder
model by tests/test_examples.py through the same inference.score_with_bundle
choke-point the Gradio app uses — the exact live-demo path. If the
placeholder artifact is ever regenerated, those regression tests are the
gate that the one-click buttons still produce approve / decline /
borderline.
"""

EXAMPLE_APPLICANTS: dict[str, dict] = {
    "clear_approve": {
        "loan_amnt": 8000,
        "annual_inc": 110000,
        "dti": 8.0,
        "delinq_2yrs": 0,
        "inq_last_6mths": 0,
        "open_acc": 8,
        "pub_rec": 0,
        "revol_bal": 4000,
        "revol_util": 15.0,
        "total_acc": 24,
        "fico_range_low": 760,
        "fico_range_high": 764,
        "term": "36 months",
        "purpose": "credit_card",
        "emp_length": "10+ years",
        "home_ownership": "MORTGAGE",
        "verification_status": "Source Verified",
        "earliest_cr_line": "Jun-2002",
    },
    "clear_decline": {
        "loan_amnt": 32000,
        "annual_inc": 32000,
        "dti": 27.0,
        "delinq_2yrs": 3,
        "inq_last_6mths": 4,
        "open_acc": 16,
        "pub_rec": 2,
        "revol_bal": 38000,
        "revol_util": 95.0,
        "total_acc": 12,
        "fico_range_low": 625,
        "fico_range_high": 629,
        "term": "60 months",
        "purpose": "debt_consolidation",
        "emp_length": "< 1 year",
        "home_ownership": "RENT",
        "verification_status": "Not Verified",
        "earliest_cr_line": "Jan-2016",
    },
    "borderline": {
        "loan_amnt": 18000,
        "annual_inc": 62000,
        "dti": 18.0,
        "delinq_2yrs": 1,
        "inq_last_6mths": 2,
        "open_acc": 11,
        "pub_rec": 0,
        "revol_bal": 15000,
        "revol_util": 55.0,
        "total_acc": 18,
        "fico_range_low": 650,
        "fico_range_high": 654,
        "term": "36 months",
        "purpose": "debt_consolidation",
        "emp_length": "3 years",
        "home_ownership": "RENT",
        "verification_status": "Verified",
        "earliest_cr_line": "Mar-2010",
    },
}

EXAMPLE_LABELS: dict[str, str] = {
    "clear_approve": "Strong applicant (clear approve)",
    "clear_decline": "High-risk applicant (clear decline)",
    "borderline": "Borderline applicant",
}
