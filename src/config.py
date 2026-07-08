"""Single source of truth for DealScope's leakage/proxy allowlist and target definition.

This module is the auditable, importable manifest every downstream Phase 1+ module
reads from. It encodes decisions D-04 through D-09 from
`.planning/phases/01-data-foundation-leakage-safe-feature-engineering/01-CONTEXT.md`:
  - D-04/D-05: an explicit application-time-only feature ALLOWLIST (not a denylist),
    excluding Lending Club's own decision-output columns (grade/sub_grade/int_rate).
  - D-06: redlining-adjacent proxy columns are excluded from the model but retained
    in a separate non-model frame for Phase 3 output-side fairness analysis only.
  - D-07: a matured/seasoned-cohort definition (loan term fully elapsed by the data
    snapshot date).
  - D-08/D-09: the binary bad/good target definition and dropped ambiguous statuses.

NOTE: FEATURE_ALLOWLIST must be re-verified against the actual downloaded CSV header
at load time (see plan 01-02, src/data/load.py) — column names/availability can vary
slightly by Lending Club export vintage.
"""

from pathlib import Path

RANDOM_SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_CSV_NAME = "accepted_2007_to_2018Q4.csv"  # D-01
RAW_CSV_PATH = DATA_RAW_DIR / RAW_CSV_NAME  # D-02 manual placement

TARGET_COL = "bad"
SPLIT_COL = "issue_d"  # used to split only, never a feature

# --- Target definition (D-08 / D-09) ---
BAD_STATUSES = frozenset({"Charged Off", "Default"})
GOOD_STATUSES = frozenset({"Fully Paid"})
DROP_STATUSES = frozenset(
    {
        "Current",
        "Issued",
        "In Grace Period",
        "Late (16-30 days)",
        "Late (31-120 days)",
        "Does not meet the credit policy. Status:Fully Paid",
        "Does not meet the credit policy. Status:Charged Off",
    }
)

# --- Seasoned/matured cohort (D-07) ---
TERM_MONTHS = {"36 months": 36, "60 months": 60}
DATA_SNAPSHOT = "2018-12-31"  # accepted_2007_to_2018Q4 snapshot boundary

# --- Feature allowlist (D-04 / D-05): application-time-only fields ONLY ---
NUMERIC_FEATURES = (
    "loan_amnt",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "fico_range_low",
    "fico_range_high",
)
CATEGORICAL_FEATURES = (
    "term",
    "purpose",
    "emp_length",
    "home_ownership",
    "verification_status",
)
DATE_FEATURES = ("earliest_cr_line",)
FEATURE_ALLOWLIST = NUMERIC_FEATURES + CATEGORICAL_FEATURES + DATE_FEATURES

# --- Excluded: Lending Club's OWN decision output (D-04) ---
EXCLUDED_LC_DECISION = ("grade", "sub_grade", "int_rate", "funded_amnt_inv")

# --- Excluded: post-origination performance leakage (Pitfall 1) ---
EXCLUDED_LEAKAGE = (
    "recoveries",
    "collection_recovery_fee",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "next_pymnt_d",
    "out_prncp",
    "out_prncp_inv",
    "pymnt_plan",
    "last_credit_pull_d",
    "debt_settlement_flag",
    "hardship_flag",
)

# --- Excluded from model, RETAINED in a separate non-model frame (D-06) ---
PROXY_COLS = ("zip_code", "addr_state", "emp_title")

# --- Time-aware chronological split fractions (D-06) ---
SPLIT_FRACTIONS = {"train": 0.60, "calibration": 0.15, "validation": 0.15, "test": 0.10}

# --- Leakage test standalone-AUC flag threshold (Claude discretion ~0.75, tunable) ---
LEAKAGE_AUC_THRESHOLD = 0.75
