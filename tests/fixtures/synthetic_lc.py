"""Deterministic, LC-shaped synthetic fixture used by every Phase 1 test.

`make_synthetic_lc()` returns a small (~70-row) DataFrame containing every raw
column referenced anywhere in `src.config` (the 18-column FEATURE_ALLOWLIST,
PROXY_COLS, EXCLUDED_LC_DECISION, EXCLUDED_LEAKAGE) plus `issue_d` and
`loan_status`, so the entire Phase 1 pipeline is testable without the ~1.6GB
Kaggle CSV present on disk.

No randomness is used anywhere — every value is derived from a row index via
fixed arithmetic, so the frame is byte-for-byte identical on every call.

Survivor-size / categorical-balance contract (see plan 01-01 Task 3):
A 48-row "core" of matured, finally-labeled loans is built first. Its
`bad`/term/home_ownership/verification_status/purpose assignments cycle with
coprime-ish periods (2, 3, 5, 7) so `bad` is decorrelated from every other
categorical, guaranteeing >=2 survivors of each outcome class in every
category once `src.data.clean.clean()` (plan 01-02) filters the frame down
to the matured, labeled cohort. All 48 core rows are, by construction,
already matured and finally labeled, so all 48 survive `clean()` untouched.
Extra rows (DROP_STATUSES + un-matured) are appended on top purely to
exercise the status/cohort filters — they are never relied on for balance.
"""

import pandas as pd

_TERMS = (" 36 months", " 60 months")
_HOME = ("RENT", "OWN", "MORTGAGE")
_VERIF = ("Verified", "Source Verified", "Not Verified")
_PURPOSE = ("debt_consolidation", "credit_card", "home_improvement")
_EMP_LENGTHS = ("< 1 year", "1 year", "2 years", "3 years", "5 years", "10+ years")
_STATES = ("CA", "TX", "NY", "FL", "IL", "PA", "OH", "GA", "NC", "MI")
_TITLES = (
    "Teacher",
    "Manager",
    "Nurse",
    "Driver",
    "Engineer",
    "Sales Associate",
    "Accountant",
    "Mechanic",
)
_GRADES = ("A", "B", "C", "D", "E", "F", "G")

# Matured vintages relative to src.config.DATA_SNAPSHOT ("2018-12-31"):
#   60-month loans must be issued on/before Dec-2013 to be fully seasoned.
#   36-month loans must be issued on/before Dec-2015 to be fully seasoned.
_V60_MATURED = ["Jan-2012", "Jun-2012", "Jan-2013", "Jun-2013"]
_V36_MATURED = ["Jan-2014", "Jun-2014", "Jan-2015", "Jun-2015"]


def _shift_years(month_year: str, years: int) -> str:
    """Return `month_year` ("%b-%Y") shifted back by `years` years."""
    mon, year = month_year.split("-")
    return f"{mon}-{int(year) - years}"


def _filler_fields(n: int, bad_like: int) -> dict:
    """Generic numeric/proxy/leakage columns shared by every row, derived
    purely from the row index `n` and a 0/1 `bad_like` flag (the real `bad`
    label for core rows, or a synthetic stand-in for non-surviving rows)."""
    # Deliberately mild bad_like offsets with wide jitter (jitter range >>
    # class-mean gap) so fico/dti carry a realistic, non-separable signal
    # (standalone AUC well under LEAKAGE_AUC_THRESHOLD) rather than an
    # accidentally-perfect one — see plan 01-03 leakage-test deviation notes.
    fico_low = (660 if bad_like else 680) + (n % 17) * 5 - 40
    dti = (19.0 if bad_like else 17.0) + (n % 13) * 1.3 - 7.8
    loan_amnt = 3000 + (n * 421) % 33000
    grade_idx = min(n % 7, 6)
    int_rate = round(6.0 + grade_idx * 2.0 + (n % 5) * 0.3, 2)
    revol_util = None if n == 4 else float(10 + (n * 13) % 90)
    # (n // 2) % 6, not n % 6: len(_EMP_LENGTHS)==6 shares a factor of 2 with
    # bad's period-2 cycle (n % 2), so a bare `n % 6` accidentally perfectly
    # confounds emp_length with the target. Hopping every 2 rows (matching
    # the coprime-period technique used for term/home/verif/purpose in
    # `_core_rows`) balances each category evenly across bad==0/1.
    emp_length = None if n == 7 else _EMP_LENGTHS[(n // 2) % len(_EMP_LENGTHS)]

    total_pymnt = round(loan_amnt * (1.15 if not bad_like else 0.35), 2)
    total_rec_prncp = round(loan_amnt * (1.0 if not bad_like else 0.30), 2)
    total_rec_int = round(total_pymnt - total_rec_prncp, 2)
    recoveries = round(loan_amnt * 0.05, 2) if bad_like else 0.0
    collection_recovery_fee = round(recoveries * 0.18, 2) if bad_like else 0.0

    return {
        # --- numeric allowlist ---
        "loan_amnt": loan_amnt,
        "annual_inc": 30000 + (n * 733) % 90000,
        "dti": round(dti, 2),
        # (n // 2) % 4, not n % 4: 4 shares a factor of 2 with bad's
        # period-2 cycle, so a bare `n % 4` accidentally perfectly
        # confounds delinq_2yrs with the target (see emp_length note above).
        "delinq_2yrs": (n // 2) % 4,
        "inq_last_6mths": n % 5,
        "open_acc": 4 + (n % 15),
        "pub_rec": n % 3,
        "revol_bal": 500 + (n * 257) % 40000,
        "revol_util": revol_util,
        "total_acc": 8 + (n % 30),
        "fico_range_low": fico_low,
        "fico_range_high": fico_low + 4,
        # --- categorical allowlist (emp_length only here; term/home/verif/purpose set by caller) ---
        "emp_length": emp_length,
        # --- proxy cols (D-06, excluded from model, kept for Phase 3 output-side fairness) ---
        "zip_code": f"{(100 + (n * 37) % 899):03d}xx",
        "addr_state": _STATES[n % len(_STATES)],
        "emp_title": _TITLES[n % len(_TITLES)],
        # --- LC decision output (excluded, D-04) ---
        "grade": _GRADES[grade_idx],
        "sub_grade": f"{_GRADES[grade_idx]}{1 + (n % 5)}",
        "int_rate": int_rate,
        "funded_amnt_inv": loan_amnt - (n % 50) * 10,
        # --- post-origination leakage (excluded, Pitfall 1) ---
        "recoveries": recoveries,
        "collection_recovery_fee": collection_recovery_fee,
        "total_pymnt": total_pymnt,
        "total_pymnt_inv": total_pymnt,
        "total_rec_prncp": total_rec_prncp,
        "total_rec_int": total_rec_int,
        "total_rec_late_fee": 15.0 if bad_like else 0.0,
        "last_pymnt_d": "Dec-2016",
        "last_pymnt_amnt": round(loan_amnt / (36 if bad_like else 30), 2),
        "next_pymnt_d": None,
        "out_prncp": 0.0,
        "out_prncp_inv": 0.0,
        "pymnt_plan": "n",
        "last_credit_pull_d": "Dec-2018",
        "debt_settlement_flag": "N",
        "hardship_flag": "N",
    }


def _core_rows() -> list[dict]:
    """The 48-row balanced, matured, finally-labeled core."""
    rows = []
    c36 = 0
    c60 = 0
    # Sprinkle a couple of Default statuses among the bad rows (D-08 requires
    # >=1 Default, not just Charged Off) without disturbing the bad=1 count.
    default_indices = {1, 25}
    for n in range(48):
        bad = n % 2
        term_cat = (n // 2) % 2
        home_cat = (n // 3) % 3
        verif_cat = (n // 5) % 3
        purpose_cat = (n // 7) % 3

        term = _TERMS[term_cat]
        if term_cat == 1:
            issue_d = _V60_MATURED[c60 % len(_V60_MATURED)]
            c60 += 1
        else:
            issue_d = _V36_MATURED[c36 % len(_V36_MATURED)]
            c36 += 1

        if bad:
            status = "Default" if n in default_indices else "Charged Off"
        else:
            status = "Fully Paid"

        row = {
            "term": term,
            "home_ownership": _HOME[home_cat],
            "verification_status": _VERIF[verif_cat],
            "purpose": _PURPOSE[purpose_cat],
            "issue_d": issue_d,
            "earliest_cr_line": _shift_years(issue_d, 5 + (n % 15)),
            "loan_status": status,
        }
        row.update(_filler_fields(n, bad))
        rows.append(row)
    return rows


def _extra_dropstatus_rows() -> list[dict]:
    """Rows with non-final DROP_STATUSES — otherwise-matured (Jan-2013,
    36 months) so the status filter, not the cohort filter, is what excludes
    them. 5 rows per status for a total of 20."""
    statuses = ("Current", "Issued", "In Grace Period", "Late (31-120 days)")
    rows = []
    n = 1000  # offset so these never collide with core-row filler values
    for status in statuses:
        for _ in range(5):
            row = {
                "term": _TERMS[n % 2],
                "home_ownership": _HOME[n % 3],
                "verification_status": _VERIF[n % 3],
                "purpose": _PURPOSE[n % 3],
                "issue_d": "Jan-2013",
                "earliest_cr_line": "Jan-2005",
                "loan_status": status,
            }
            filler = _filler_fields(n, bad_like=0)
            filler["out_prncp"] = 500.0
            filler["out_prncp_inv"] = 500.0
            filler["next_pymnt_d"] = "Jan-2019"
            row.update(filler)
            rows.append(row)
            n += 1
    return rows


def _extra_unmatured_rows() -> list[dict]:
    """Finally-labeled rows whose term has NOT fully elapsed by DATA_SNAPSHOT
    (2018-12-31) — exercises the D-07 cohort/seasoning filter independently
    of the status filter."""
    specs = [
        {
            "term": " 60 months",
            "home_ownership": "RENT",
            "verification_status": "Verified",
            "purpose": "debt_consolidation",
            "issue_d": "Mar-2015",  # 60mo -> matures Mar-2020, not seasoned
            "earliest_cr_line": "Mar-2008",
            "loan_status": "Fully Paid",
            "_bad_like": 0,
        },
        {
            "term": " 60 months",
            "home_ownership": "OWN",
            "verification_status": "Source Verified",
            "purpose": "credit_card",
            "issue_d": "Dec-2016",  # 60mo -> matures Dec-2021, not seasoned
            "earliest_cr_line": "Dec-2009",
            "loan_status": "Charged Off",
            "_bad_like": 1,
        },
        {
            "term": " 36 months",
            "home_ownership": "MORTGAGE",
            "verification_status": "Not Verified",
            "purpose": "home_improvement",
            "issue_d": "Jun-2016",  # 36mo -> matures Jun-2019, just past snapshot
            "earliest_cr_line": "Jun-2010",
            "loan_status": "Fully Paid",
            "_bad_like": 0,
        },
    ]
    rows = []
    n = 2000
    for spec in specs:
        bad_like = spec.pop("_bad_like")
        spec.update(_filler_fields(n, bad_like=bad_like))
        rows.append(spec)
        n += 1
    return rows


def make_synthetic_lc() -> pd.DataFrame:
    """Return a deterministic, LC-shaped synthetic DataFrame.

    ~71 raw rows: 48 balanced/matured/labeled core rows + 20 DROP_STATUSES
    rows + 3 un-matured (term not yet elapsed) rows. Every column referenced
    in `src.config` (allowlist, proxy, LC-decision, leakage) is present.
    """
    rows = _core_rows() + _extra_dropstatus_rows() + _extra_unmatured_rows()
    df = pd.DataFrame(rows)
    return df
