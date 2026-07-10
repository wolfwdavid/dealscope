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

# --- Phase 2: Monotone constraints (D-03) ---
# +1 => feature increase must NOT decrease P(bad); -1 => must NOT increase P(bad).
# Keyed by the ORIGINAL feature name (preprocessor emits these names unprefixed).
MONOTONE_CONSTRAINTS = {
    "dti": 1,
    "fico_range_low": -1,
    "fico_range_high": -1,
    "delinq_2yrs": 1,
}

# --- Phase 2: Cost-based expected-loss threshold defaults (D-01/D-02) ---
# Per unit of principal: approving a bad loan costs DEFAULT_LGD (loss given default);
# declining a good loan costs DEFAULT_MARGIN (foregone net margin). Tunable at call time.
DEFAULT_LGD = 0.60
DEFAULT_MARGIN = 0.10

# --- Phase 2: XGBoost base params (D-04/D-05); scale_pos_weight set at fit time ---
XGB_BASE_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "tree_method": "hist",
    "random_state": RANDOM_SEED,
    "n_jobs": 1,
}

# --- Phase 2: small, documented hyperparameter search grid (D-04) ---
# 2x2x2 = 8 candidates; the other named params are fixed at sensible defaults and
# documented here as part of the search space. Selection is by VALIDATION-slice AUC
# (never the test slice) via a manual loop in src/training/train.py.
XGB_SEARCH_SPACE = {
    "max_depth": [3, 4],
    "learning_rate": [0.05, 0.1],
    "n_estimators": [200, 400],
    "min_child_weight": [5],
    "subsample": [0.9],
    "colsample_bytree": [0.9],
}

# --- Phase 2: credit-history feature anchor (Claude discretion) ---
# earliest_cr_line -> credit_history_years is computed relative to this fixed anchor so
# the transform is stateless and IDENTICAL at train and serve time (documented approximation;
# a real system would anchor on the application date).
CREDIT_HISTORY_ASOF = DATA_SNAPSHOT  # "2018-12-31"

# --- Phase 2: single serialized artifact bundle (D-07 / MODL-05) ---
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACT_PATH = MODELS_DIR / "pipeline.joblib"

# --- Phase 5: committed demo placeholder artifact (D-03) ---
# models/ build outputs stay gitignored; placeholder.joblib is the ONE
# committed exception (tiny, fixture-trained) so the demo runs on clone.
PLACEHOLDER_ARTIFACT_PATH = MODELS_DIR / "placeholder.joblib"

# --- Phase 3: fair-lending geographic parity (D-01/D-03) ---
SEGMENT_COL = "addr_state"        # geography PROXY dimension (never a model input)
FOUR_FIFTHS_RATIO = 0.80          # EEOC/fair-lending 80% adverse-impact-ratio rule
MIN_SEGMENT_COUNT = 20            # segments smaller than this are reported but not flagged/baseline-eligible

# --- Phase 3: report outputs (D-04); generated build artifacts, gitignored ---
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_JSON_PATH = REPORTS_DIR / "metrics.json"
EVALUATION_MD_PATH = REPORTS_DIR / "EVALUATION.md"
