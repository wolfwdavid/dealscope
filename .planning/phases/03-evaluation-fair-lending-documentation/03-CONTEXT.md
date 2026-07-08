# Phase 3: Evaluation & Fair-Lending Documentation - Context

**Gathered:** 2026-07-08
**Status:** Ready for planning

<domain>
## Phase Boundary

Measure the Phase 2 model's quality and document its fair-lending posture. Delivers: the full metrics suite (AUC, KS, precision/recall, confusion matrix, calibration curve, Brier), a business/expected-loss framing, a machine-readable `metrics.json`, an ECOA/Reg B posture document with the protected-class-data disclosure, and a caveated proxy (geographic) approval-rate parity check. SHAP explainability, the demo, and repo polish are later phases. Evaluation is measurement/documentation only — no model retraining and no fairness data fed back into the model.

</domain>

<decisions>
## Implementation Decisions

### Fair-lending / disparate-impact analysis (FAIR-01, FAIR-02, FAIR-03)
- **D-01:** Disparate-impact check = **geographic segment approval-rate parity with the four-fifths (80%) rule**. Compute approval rate per state/region segment; flag any segment whose rate is < 80% of the highest segment's rate. Explicitly caveated as a **geography proxy, NOT a true protected-class audit**.
- **D-02:** ECOA/Reg B posture doc must **explicitly disclose that the Lending Club dataset has no race/ethnicity/sex fields**, so a genuine protected-class disparate-impact test is impossible — the geographic check is illustrative only. This honesty is the point (matches the founder's "truth and fairness" value).
- **D-03:** The parity analysis is strictly **output-side**: it reads the model's decisions plus the separately-carved proxy frame (`zip_code`/`addr_state` from Phase 1's non-model frame). Proxies are NEVER fed into the model. Include a verification that redlining-adjacent fields are absent from model inputs.

### Metrics outputs (EVAL-01, EVAL-02, EVAL-04)
- **D-04:** Produce THREE forms: (1) machine-readable **`metrics.json`** (consumed by README + demo later), (2) a human-readable **`EVALUATION.md`** report, and (3) saved **plot images** — calibration curve, confusion matrix, and an ROC/KS visual.
- **D-05:** Metrics set = **AUC, KS statistic, precision/recall at the chosen threshold, confusion matrix, calibration curve, Brier score**. KS computed as `max(TPR - FPR)` from `roc_curve` (no extra dependency). All metrics computed on the **held-out test slice** (never train/validation/calibration).

### Business / expected-loss framing (EVAL-03)
- **D-06:** Present a **scenario table + one headline number**. Table rows = a few threshold (or LGD/margin) scenarios with columns: threshold, approval rate, approved-population bad rate, expected $ loss. Plus one headline figure: **expected loss reduced vs. an approve-all baseline** at the chosen threshold. Ties to iCred Capital's IRR/fund-performance framing.

### Claude's Discretion
- Exact segment granularity (state vs. Census region) for the parity check — pick what has enough volume per segment to be meaningful on the fixture and real data.
- Plotting library (matplotlib) and figure styling; where images are saved (e.g., `reports/figures/`).
- Exact scenario rows/LGD-margin values in the business table (reuse Phase 2 cost defaults).
- Whether `EVALUATION.md` and `metrics.json` live under `reports/` or repo root — keep consistent with the Phase 1 `data/`-tiered, ARCHITECTURE.md conventions.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

No external ADRs/specs — research + prior-phase code are canonical:

### Fair lending & metrics methodology
- `.planning/research/PITFALLS.md` — fair-lending proxy traps (measure disparate impact output-side, never use protected/proxy vars as inputs), KS-as-max(TPR-FPR), calibration/Brier, time-aware test-slice evaluation
- `.planning/research/FEATURES.md` — table-stakes metric set, ECOA/CFPB reason posture, the "LC has no protected-class fields → disclose, don't fabricate" honesty stance (explicit anti-feature: fabricating labels)
- `.planning/research/SUMMARY.md` §Phase 3 — split of fair-lending work (exclusion in P1, measurement here)

### Model + data inputs this phase consumes
- `src/training/run.py`, `src/training/artifact.py` — how to build/load the trained+calibrated model and its metadata (threshold, cost assumptions)
- `src/training/threshold.py` — expected-loss threshold + LGD/margin the business framing reuses
- `src/features/select.py` — returns `(X_model, proxy_df)`; the proxy_df feeds the output-side parity check
- `src/training/split.py` — the test slice metrics are computed on
- `src/config.py` — DEFAULT_LGD, DEFAULT_MARGIN, feature lists

### Requirements
- `.planning/REQUIREMENTS.md` — EVAL-01…04, FAIR-01…03

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- `src/training/artifact.py::load_artifact()` / `run.py::build_full_artifact()` — get a trained+calibrated model + metadata to evaluate.
- `src/training/threshold.py::expected_loss_threshold()` — reuse for the business scenario table; don't reimplement the cost model.
- `src/features/select.py` proxy carve-out — the `proxy_df` is exactly what the output-side parity check needs.
- `tests/fixtures/synthetic_lc.py` — evaluate a tiny model on the fixture so CI stays green without the real CSV.

### Established Patterns
- Test-slice-only evaluation (fit-only-on-train discipline extends to "measure only on test").
- Everything unit-testable on the synthetic fixture; metrics functions must handle the tiny/degenerate-slice edge cases gracefully.

### Integration Points
- `metrics.json` is consumed later by the README (Phase 6) and the demo "About" panel (Phase 5). The ECOA posture doc + EVALUATION.md feed the MODEL_CARD.md (Phase 6). Set stable key names here.

</code_context>

<specifics>
## Specific Ideas

- Honesty is the differentiator: openly stating "LC data has no protected-class fields, so this is a geography proxy, not a real audit" reads as *more* credible to a risk-literate ex-Wall Street founder than a fabricated fairness number. Research flags fabricating protected-class labels as an explicit anti-feature.
- Report a realistic AUC (~0.68–0.75 on real data) rather than chasing a suspiciously high number — a high AUC is a leakage smell for this audience.
- The expected-loss headline is the bridge from ML to fund economics — make the assumptions explicit.

</specifics>

<deferred>
## Deferred Ideas

- Score-vs-LC-grade benchmark (deferred here from Phase 1) — could be a nice comparison in EVALUATION.md if it fits cleanly; otherwise keep for later. Not a required deliverable.
- Full profit-curve analysis — chose the scenario-table + headline framing instead to stay focused.
- BISG-style race proxying — deliberately NOT chosen; geography-segment parity with clear caveats is the honest, lower-overclaim approach.

</deferred>

---

*Phase: 03-evaluation-fair-lending-documentation*
*Context gathered: 2026-07-08*
