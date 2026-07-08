"""Output-side fair-lending / disparate-impact analysis (FAIR-01, FAIR-02, FAIR-03).

Strictly output-side (D-03): every function here reads the model's already-made
APPROVE/DECLINE decisions (``approved`` = 1 iff ``p_bad <= threshold``, matching
``src.training.threshold``'s exact decision direction) plus the separately-carved
proxy frame (``src.features.select.select_features``'s ``proxy_df``). Proxy
columns (``zip_code``, ``addr_state``, ``emp_title``) are NEVER fed to the model
— that structural exclusion is enforced upstream by Phase 1's feature allowlist
(``src.config.FEATURE_ALLOWLIST``) and is re-verified here at runtime by
``verify_model_inputs_exclude_proxies``.

The disparate-impact check applies the four-fifths (80%) rule (D-01) to
approval rates across geographic segments (``addr_state``): the highest-rate
segment among those with at least ``config.MIN_SEGMENT_COUNT`` observations is
the baseline; any eligible segment whose approval rate falls below
``config.FOUR_FIFTHS_RATIO`` (80%) of that baseline rate is flagged. Segments
below ``MIN_SEGMENT_COUNT`` are reported (n, approval_rate) but excluded from
the baseline computation and never flagged — this avoids tiny-segment noise
dominating the result. On the synthetic fixture's small test slice, most/all
addr_state segments fall below ``MIN_SEGMENT_COUNT``, so
``disparate_impact_report`` returns a valid, empty-flagged report rather than
crashing or fabricating a signal from a handful of rows.

``ecoa_posture_markdown`` returns fixed, honest prose (D-02): the Lending Club
dataset has no race/ethnicity/sex fields, so a genuine protected-class
disparate-impact test is impossible on this data, and the geographic
four-fifths check is disclosed as an illustrative GEOGRAPHY PROXY, not a true
protected-class audit. No protected-class labels are ever fabricated here.
"""

import numpy as np
import pandas as pd

from src import config


def approval_rate_by_segment(approved, segments) -> dict:
    """Per-segment approval counts/rate. ``approved`` is 1 iff APPROVE (p_bad <= threshold)."""
    approved = np.asarray(approved).astype(int)
    s = pd.Series(list(segments))
    out = {}
    for seg, idx in s.groupby(s).groups.items():
        a = approved[np.asarray(idx.tolist(), dtype=int)]
        n = int(len(a))
        n_appr = int(a.sum())
        out[str(seg)] = {
            "n": n,
            "n_approved": n_appr,
            "approval_rate": (n_appr / n) if n else 0.0,
        }
    return out


def four_fifths_flags(segment_rates: dict, ratio=None, min_count=None) -> dict:
    """Apply the four-fifths (80%) adverse-impact rule to per-segment approval rates.

    The baseline (``top_rate``) is the highest approval_rate among segments with
    ``n >= min_count``. An eligible segment is flagged when its approval_rate is
    strictly less than ``ratio * top_rate`` (exactly at ``ratio`` is NOT flagged).
    Segments below ``min_count``, an empty input, or a zero/None top_rate are all
    degenerate-safe: no flags, no crash, ``top_segment`` is ``None`` when no
    segment is eligible.
    """
    ratio = config.FOUR_FIFTHS_RATIO if ratio is None else float(ratio)
    min_count = config.MIN_SEGMENT_COUNT if min_count is None else int(min_count)

    eligible = {s: v for s, v in segment_rates.items() if v["n"] >= min_count}
    top_segment, top_rate = None, None
    if eligible:
        top_segment = max(eligible, key=lambda s: eligible[s]["approval_rate"])
        top_rate = eligible[top_segment]["approval_rate"]

    segments = {}
    flagged = []
    for s, v in segment_rates.items():
        if top_rate and v["n"] >= min_count:
            r = v["approval_rate"] / top_rate
            is_flagged = r < ratio
        else:
            r, is_flagged = None, False
        segments[s] = {**v, "ratio": r, "flagged": is_flagged}
        if is_flagged:
            flagged.append(s)

    return {
        "segment_col": config.SEGMENT_COL,
        "four_fifths_ratio": ratio,
        "top_segment": top_segment,
        "top_rate": top_rate,
        "flagged_segments": flagged,
        "segments": segments,
    }


def disparate_impact_report(approved, segments, ratio=None, min_count=None) -> dict:
    """Wire ``approval_rate_by_segment`` + ``four_fifths_flags`` into the STABLE dict contract.

    Consumed verbatim by plan 03-03's metrics.json / EVALUATION.md — key names
    (segment_col, four_fifths_ratio, top_segment, top_rate, flagged_segments,
    segments) must not be renamed.
    """
    return four_fifths_flags(
        approval_rate_by_segment(approved, segments), ratio=ratio, min_count=min_count
    )


def verify_model_inputs_exclude_proxies(feature_list=None, proxy_cols=None) -> dict:
    """Runtime proof that redlining-adjacent proxy columns never reach the model (D-03/FAIR-03).

    Asserts ``config.FEATURE_ALLOWLIST`` is disjoint from ``config.PROXY_COLS``
    by default; callers may pass an alternate feature/proxy list (e.g. to
    exercise the violation path in a test).
    """
    feats = list(config.FEATURE_ALLOWLIST if feature_list is None else feature_list)
    proxies = list(config.PROXY_COLS if proxy_cols is None else proxy_cols)
    violations = sorted(set(feats) & set(proxies))
    return {
        "clean": len(violations) == 0,
        "violations": violations,
        "proxy_cols_checked": proxies,
    }


def ecoa_posture_markdown() -> str:
    """Fixed, honest ECOA/Reg B fair-lending posture disclosure (D-02/FAIR-01).

    Pure prose, no data args — grep-testable. Discloses that the Lending Club
    dataset has no protected-class fields (so a genuine disparate-impact test
    is impossible), that no ECOA prohibited basis or redlining-adjacent proxy
    is used as a model input, and that the four-fifths geographic check is an
    illustrative GEOGRAPHY PROXY, not a true protected-class audit. Never
    fabricates a protected-class figure.
    """
    heading = "## Fair-Lending & ECOA/Reg B Posture"

    prohibited_bases = (
        "The Equal Credit Opportunity Act (ECOA) and its implementing Regulation B prohibit "
        "using race, color, religion, national origin, sex, marital status, age, or receipt of "
        "public assistance as a basis for a credit decision."
    )

    core_disclosure = (
        "The Lending Club public dataset contains no race, ethnicity, or sex fields, so a genuine "
        "protected-class disparate-impact test is impossible on this data — we disclose this rather "
        "than fabricate protected-class labels."
    )

    input_output_distinction = (
        "None of the ECOA prohibited bases are used as model inputs; redlining-adjacent proxies "
        "(zip_code, addr_state, emp_title) are excluded from the model and used only output-side."
    )

    four_fifths_caveat = (
        "As an illustrative methodology, we apply the four-fifths (80%) rule to approval rates "
        "across geographic segments (addr_state). This is a GEOGRAPHY PROXY, not a true "
        "protected-class audit; a production audit would require real protected-class data "
        "(e.g., BISG-style proxying), which is deliberately out of scope here."
    )

    return "\n\n".join(
        [heading, prohibited_bases, core_disclosure, input_output_distinction, four_fifths_caveat]
    )
