"""Phase 3 output assembler (D-04 / EVAL-04).

Loads the trained+calibrated artifact, scores the TEST slice only, and
writes all three Phase 3 output forms:
  1. `reports/metrics.json` — machine-readable, STABLE keys, consumed by
     the Phase 5 demo and the Phase 6 README.
  2. `reports/EVALUATION.md` — human-readable, with the ECOA/Reg B
     disclosure ordered BEFORE the geographic parity table (D-02).
  3. `reports/figures/*.png` — calibration curve, confusion matrix, ROC/KS.

`evaluate_on_test` performs its OWN `time_aware_split` (rather than
accepting pre-split arrays) so it can retain the `proxy_test` carve-out
from `src.features.select.select_features` alongside the model-input
frame. Every metric/business/fairness figure here is computed on the TEST
slice ONLY — never train/calibration/validation (Pitfall 4 in
`.planning/research/PITFALLS.md`).
"""

import json
import math
from pathlib import Path

from src import config
from src.evaluation.business import expected_loss_reduction, scenario_table
from src.evaluation.fairness import (
    disparate_impact_report,
    ecoa_posture_markdown,
    verify_model_inputs_exclude_proxies,
)
from src.evaluation.metrics import compute_metrics
from src.evaluation.plots import plot_calibration_curve, plot_confusion_matrix, plot_roc_ks
from src.features.select import select_features
from src.training.artifact import load_artifact
from src.training.split import time_aware_split


def _scenario_thresholds(t) -> list:
    """A few candidate cutoffs around the chosen threshold `t`, deduped and
    sorted to `(0, 1)`, guaranteeing the chosen threshold's own row is
    present in the business scenario table."""
    return sorted(x for x in {round(v, 2) for v in [0.05, 0.10, 0.20, t, 0.50]} if 0 < x < 1)


def _sanitize(obj):
    """Recursively replace float NaN/inf with `None` so `json.dump` always
    emits valid JSON — single-class test slices produce NaN auc/ks
    (`compute_auc`/`ks_statistic`), which `json.dump` would otherwise
    serialize as the non-standard, unparseable bareword `NaN`."""
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def evaluate_on_test(bundle, clean_df, n_bins: int = 10) -> dict:
    """Score `bundle["calibrator"]` on the TEST slice only and assemble the
    full STABLE-key metrics + business + fairness report dict.

    Does its own `time_aware_split(clean_df)["test"]` + `select_features`
    so the proxy carve-out (`addr_state`) is available for the fairness
    check without re-deriving the split elsewhere.

    Returns the report dict with an extra `"_raw"` key holding the raw
    `y_test`/`p_bad` arrays (not part of the STABLE contract — callers
    that write `metrics.json` must strip it; `write_metrics_json` does
    this automatically) so plots can be drawn without re-scoring.
    """
    test = time_aware_split(clean_df)["test"]
    X_test, proxy_test = select_features(test)
    y_test = test[config.TARGET_COL].to_numpy().astype(int)
    principal = float(X_test["loan_amnt"].mean())

    p_bad = bundle["calibrator"].predict_proba(X_test)[:, 1]
    threshold = bundle["metadata"]["threshold"]
    lgd = bundle["metadata"]["cost_assumptions"]["lgd"]
    margin = bundle["metadata"]["cost_assumptions"]["margin"]
    approved = p_bad <= threshold

    return {
        **compute_metrics(y_test, p_bad, threshold, n_bins=n_bins),
        "business": {
            **expected_loss_reduction(y_test, p_bad, threshold, lgd, margin, principal),
            "scenarios": scenario_table(
                y_test, p_bad, _scenario_thresholds(threshold), lgd, margin, principal
            ),
        },
        "fairness": {
            **disparate_impact_report(approved, proxy_test[config.SEGMENT_COL].to_numpy()),
            **verify_model_inputs_exclude_proxies(),
        },
        "_raw": {"y_test": y_test, "p_bad": p_bad},
    }


def write_metrics_json(report_dict, path=None) -> Path:
    """Write the machine-readable `metrics.json` (STABLE key contract:
    auc, ks, brier, threshold, precision, recall, confusion_matrix,
    calibration_curve, business, fairness). Strips the internal `"_raw"`
    key (if present) and sanitizes NaN/inf before dumping."""
    path = Path(path) if path is not None else config.METRICS_JSON_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in report_dict.items() if k != "_raw"}
    path.write_text(json.dumps(_sanitize(payload), indent=2), encoding="utf-8")
    return path


def _fmt_num(x, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "N/A"
    return f"{x:.{nd}f}"


def _fmt_pct(x) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "N/A"
    return f"{x:.1%}"


def write_evaluation_md(report_dict, figure_paths, path=None) -> Path:
    """Write the human-readable `EVALUATION.md`, in this order (D-02
    requires the ECOA disclosure BEFORE the parity table):

      1. Title + "computed on the held-out TEST slice only" note
      2. `## Model Quality` metrics table + confusion counts + figure links
      3. `## Business Framing` scenario table + expected-loss headline
      4. `ecoa_posture_markdown()` verbatim (the ECOA disclosure)
      5. `## Geographic Approval-Rate Parity (illustrative proxy)` table
    """
    path = Path(path) if path is not None else config.EVALUATION_MD_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    cm = report_dict["confusion_matrix"]
    business = report_dict["business"]
    fairness = report_dict["fairness"]
    threshold = report_dict["threshold"]

    lines = [
        "# DealScope — Model Evaluation",
        "",
        f"All metrics below are computed on the held-out TEST slice only "
        f"({report_dict['n_test']} loans, never train/calibration/validation).",
        "",
        "## Model Quality",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| AUC | {_fmt_num(report_dict['auc'])} |",
        f"| KS | {_fmt_num(report_dict['ks'])} |",
        f"| Brier | {_fmt_num(report_dict['brier'])} |",
        f"| Precision (at threshold {threshold:.2f}) | {_fmt_num(report_dict['precision'])} |",
        f"| Recall (at threshold {threshold:.2f}) | {_fmt_num(report_dict['recall'])} |",
        "",
        f"Confusion matrix at threshold {threshold:.2f}: "
        f"TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}.",
        "",
    ]

    if figure_paths:
        lines.append("Figures:")
        for label, key in (
            ("Calibration curve", "calibration"),
            ("Confusion matrix", "confusion_matrix"),
            ("ROC/KS", "roc_ks"),
        ):
            if key in figure_paths:
                lines.append(f"- [{label}]({figure_paths[key]})")
        lines.append("")

    lines += [
        "## Business Framing",
        "",
        "| Threshold | Approval Rate | Approved-Bad Rate | Expected $ Loss |",
        "|---|---|---|---|",
    ]
    for row in business["scenarios"]:
        lines.append(
            f"| {row['threshold']:.2f} | {_fmt_pct(row['approval_rate'])} | "
            f"{_fmt_pct(row['approved_bad_rate'])} | ${row['expected_loss']:,.0f} |"
        )
    lines += [
        "",
        f"Expected loss reduced by {business['expected_loss_reduction_pct']:.0%} "
        f"(${business['expected_loss_reduction_abs']:,.0f}) versus an approve-all baseline "
        f"at the chosen threshold.",
        "",
        ecoa_posture_markdown(),
        "",
        "## Geographic Approval-Rate Parity (illustrative proxy)",
        "",
        "| Segment | n | Approval Rate | Ratio to Top | Flagged |",
        "|---|---|---|---|---|",
    ]
    for seg, v in sorted(fairness["segments"].items()):
        ratio_str = f"{v['ratio']:.2f}" if v["ratio"] is not None else "N/A"
        lines.append(
            f"| {seg} | {v['n']} | {_fmt_pct(v['approval_rate'])} | {ratio_str} | "
            f"{'YES' if v['flagged'] else 'no'} |"
        )
    lines.append("")
    if fairness["flagged_segments"]:
        lines.append(
            f"Segments flagged under the four-fifths rule: {', '.join(fairness['flagged_segments'])}."
        )
    else:
        lines.append("No segments flagged under the four-fifths rule.")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def build_report(clean_df=None, bundle=None, out_dir=None, search_space=None) -> dict:
    """Orchestrate all three Phase 3 output forms.

    If `bundle` is None, load the saved artifact via `load_artifact()`. If
    `clean_df` is None, load+clean the real Lending Club CSV (the
    real-data path). `search_space` is accepted for interface symmetry
    with `src.training.run.build_full_artifact` but is unused here — this
    function always evaluates an already-built `bundle`, it never trains
    one.

    Returns `{"metrics_json": Path, "evaluation_md": Path, "figures": {...}}`.
    """
    del search_space  # unused: bundle is loaded/passed pre-built, never trained here

    if bundle is None:
        bundle = load_artifact()
    if clean_df is None:
        from src.data.clean import clean
        from src.data.load import load_raw

        clean_df = clean(load_raw())

    report = evaluate_on_test(bundle, clean_df)
    raw = report.pop("_raw")

    if out_dir is not None:
        out_dir = Path(out_dir)
        figures_dir = out_dir / "figures"
        metrics_path = out_dir / "metrics.json"
        eval_md_path = out_dir / "EVALUATION.md"
    else:
        figures_dir = config.FIGURES_DIR
        metrics_path = config.METRICS_JSON_PATH
        eval_md_path = config.EVALUATION_MD_PATH

    cal_path = plot_calibration_curve(report["calibration_curve"], figures_dir / "calibration_curve.png")
    cm_path = plot_confusion_matrix(report["confusion_matrix"], figures_dir / "confusion_matrix.png")
    roc_path = plot_roc_ks(raw["y_test"], raw["p_bad"], figures_dir / "roc_ks.png")

    figure_paths = {
        "calibration": Path("figures") / cal_path.name,
        "confusion_matrix": Path("figures") / cm_path.name,
        "roc_ks": Path("figures") / roc_path.name,
    }

    metrics_json_path = write_metrics_json(report, path=metrics_path)
    evaluation_md_path = write_evaluation_md(report, figure_paths, path=eval_md_path)

    return {
        "metrics_json": metrics_json_path,
        "evaluation_md": evaluation_md_path,
        "figures": {"calibration": cal_path, "confusion_matrix": cm_path, "roc_ks": roc_path},
    }


def main():  # pragma: no cover - real-data entry point, exercised manually
    """Real-data CLI entry point: load the saved artifact + the actual
    Lending Club CSV, build the full Phase 3 report, and print the written
    paths. Raises `FileNotFoundError` (via `src.data.load.load_raw`) with
    download instructions if the CSV is not present at `data/raw/`."""
    from src.data.clean import clean
    from src.data.load import load_raw

    bundle = load_artifact()
    clean_df = clean(load_raw())
    result = build_report(clean_df=clean_df, bundle=bundle)
    print(f"metrics.json written to {result['metrics_json']}")
    print(f"EVALUATION.md written to {result['evaluation_md']}")
    for name, fig_path in result["figures"].items():
        print(f"{name} figure written to {fig_path}")


if __name__ == "__main__":  # pragma: no cover
    main()
