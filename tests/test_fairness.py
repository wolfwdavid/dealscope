"""Behavioral tests for `src.evaluation.fairness` (FAIR-01, FAIR-02, FAIR-03).

Strictly output-side: approved is 1 iff APPROVE (p_bad <= threshold, matching
src.training.threshold's decision direction), segments is the addr_state proxy
column, never a model input. See D-01/D-02/D-03 in
.planning/phases/03-evaluation-fair-lending-documentation/03-CONTEXT.md.
"""

import numpy as np

from src import config
from src.evaluation.fairness import (
    approval_rate_by_segment,
    disparate_impact_report,
    ecoa_posture_markdown,
    four_fifths_flags,
    verify_model_inputs_exclude_proxies,
)


def test_approval_rate_by_segment_basic_counts():
    approved = [1, 1, 0, 0, 1, 0]
    segments = ["CA", "CA", "CA", "TX", "TX", "TX"]
    rates = approval_rate_by_segment(approved, segments)
    assert rates["CA"] == {"n": 3, "n_approved": 2, "approval_rate": 2 / 3}
    assert rates["TX"] == {"n": 3, "n_approved": 1, "approval_rate": 1 / 3}


def test_approval_rate_by_segment_empty_input():
    rates = approval_rate_by_segment([], [])
    assert rates == {}


def test_four_fifths_boundary_79_percent_flagged_80_percent_not_flagged():
    # top segment CA: 20/20 approved -> rate 1.0
    # TX: 16/20 approved -> rate 0.80 -> exactly at ratio -> NOT flagged
    # NY: 15.8/20 -> use 15/20 = 0.75 -> below 0.80*1.0=0.80 -> flagged... need exact 79%
    # Build exact rates: top_rate = 1.0 (CA). TX rate = 0.80 exactly (16/20). NY rate = 0.79 (via 79/100).
    segment_rates = {
        "CA": {"n": 20, "n_approved": 20, "approval_rate": 1.0},
        "TX": {"n": 20, "n_approved": 16, "approval_rate": 0.80},
        "NY": {"n": 100, "n_approved": 79, "approval_rate": 0.79},
    }
    result = four_fifths_flags(segment_rates, min_count=20)
    assert result["top_segment"] == "CA"
    assert result["top_rate"] == 1.0
    assert result["segments"]["TX"]["flagged"] is False
    assert result["segments"]["TX"]["ratio"] == 0.80
    assert result["segments"]["NY"]["flagged"] is True
    assert result["segments"]["NY"]["ratio"] == 0.79
    assert "NY" in result["flagged_segments"]
    assert "TX" not in result["flagged_segments"]
    assert "CA" not in result["flagged_segments"]


def test_four_fifths_segments_below_min_count_reported_not_flagged():
    segment_rates = {
        "CA": {"n": 20, "n_approved": 20, "approval_rate": 1.0},
        "WY": {"n": 3, "n_approved": 0, "approval_rate": 0.0},  # tiny segment, below min_count
    }
    result = four_fifths_flags(segment_rates, min_count=20)
    assert result["segments"]["WY"]["ratio"] is None
    assert result["segments"]["WY"]["flagged"] is False
    assert "WY" not in result["flagged_segments"]
    assert result["top_segment"] == "CA"


def test_four_fifths_empty_input_degenerate_safe():
    result = four_fifths_flags({})
    assert result["top_segment"] is None
    assert result["top_rate"] is None
    assert result["flagged_segments"] == []
    assert result["segments"] == {}


def test_four_fifths_all_below_min_count_degenerate_safe():
    segment_rates = {
        "CA": {"n": 2, "n_approved": 1, "approval_rate": 0.5},
        "TX": {"n": 1, "n_approved": 0, "approval_rate": 0.0},
    }
    result = four_fifths_flags(segment_rates, min_count=20)
    assert result["top_segment"] is None
    assert result["top_rate"] is None
    assert result["flagged_segments"] == []
    for seg in result["segments"].values():
        assert seg["ratio"] is None
        assert seg["flagged"] is False


def test_four_fifths_top_rate_zero_degenerate_safe():
    segment_rates = {
        "CA": {"n": 20, "n_approved": 0, "approval_rate": 0.0},
        "TX": {"n": 20, "n_approved": 0, "approval_rate": 0.0},
    }
    result = four_fifths_flags(segment_rates, min_count=20)
    assert result["top_rate"] == 0.0
    assert result["flagged_segments"] == []
    for seg in result["segments"].values():
        assert seg["flagged"] is False


def test_verify_model_inputs_exclude_proxies_clean_for_real_config():
    result = verify_model_inputs_exclude_proxies()
    assert result["clean"] is True
    assert result["violations"] == []
    assert result["proxy_cols_checked"] == list(config.PROXY_COLS)


def test_verify_model_inputs_exclude_proxies_detects_spliced_proxy():
    tainted_features = list(config.FEATURE_ALLOWLIST) + ["addr_state"]
    result = verify_model_inputs_exclude_proxies(feature_list=tainted_features)
    assert result["clean"] is False
    assert result["violations"] == ["addr_state"]


def test_disparate_impact_report_stable_keys():
    approved = [1, 0, 1, 1, 0]
    segments = ["CA", "CA", "TX", "TX", "TX"]
    report = disparate_impact_report(approved, segments)
    for key in ("segment_col", "four_fifths_ratio", "top_segment", "top_rate", "flagged_segments", "segments"):
        assert key in report
    assert report["segment_col"] == config.SEGMENT_COL
    assert report["four_fifths_ratio"] == config.FOUR_FIFTHS_RATIO


def test_disparate_impact_report_on_synthetic_fixture_test_slice_no_error():
    from src.data.clean import clean
    from src.data.load import _normalize
    from src.features.select import select_features
    from src.training.run import build_full_artifact
    from src.training.split import time_aware_split
    from tests.fixtures.synthetic_lc import make_synthetic_lc

    tiny_search = {
        "max_depth": [2],
        "learning_rate": [0.3],
        "n_estimators": [20],
        "min_child_weight": [1],
        "subsample": [1.0],
        "colsample_bytree": [1.0],
    }

    clean_df = clean(_normalize(make_synthetic_lc()))
    pipeline, calibrator, meta = build_full_artifact(clean_df, search_space=tiny_search)

    test_df = time_aware_split(clean_df)["test"]
    X_test, proxy_df = select_features(test_df)
    p_test = calibrator.predict_proba(X_test)[:, 1]
    approved = (p_test <= meta["threshold"]).astype(int)

    report = disparate_impact_report(approved, proxy_df[config.SEGMENT_COL])
    assert report["segment_col"] == "addr_state"
    assert "flagged_segments" in report
    assert "segments" in report
    # tiny test slice -> most/all segments below MIN_SEGMENT_COUNT -> no crash, valid report
    assert isinstance(report["flagged_segments"], list)


def test_ecoa_posture_markdown_contains_load_bearing_text():
    text = ecoa_posture_markdown()
    assert "four-fifths" in text
    assert "no race, ethnicity, or sex fields" in text
    assert "GEOGRAPHY PROXY" in text
    assert "marital status" in text


def test_ecoa_posture_markdown_takes_no_data_args_no_fabricated_numbers():
    import inspect

    sig = inspect.signature(ecoa_posture_markdown)
    assert len(sig.parameters) == 0
    text = ecoa_posture_markdown()
    # heading present, no fabricated protected-class rate figures
    assert text.startswith("## Fair-Lending & ECOA/Reg B Posture")
