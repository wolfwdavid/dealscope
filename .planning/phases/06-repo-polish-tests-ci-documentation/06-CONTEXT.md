# Phase 6: Repo Polish, Tests, CI & Documentation - Context

**Gathered:** 2026-07-10
**Status:** Ready for planning

<domain>
## Phase Boundary

Consolidate the finished system into a repository that reads as professionally engineered, reproducible, and honest about its scope. Delivers: the full README body (metrics table, architecture summary, data provenance, reproduction steps), MODEL_CARD.md, verified pytest coverage of the named test types, GitHub Actions CI (lint + tests + smoke train), LICENSE + demonstration-only disclaimer. No new modeling logic. The final push to GitHub/HF is the USER's action.

</domain>

<decisions>
## Implementation Decisions

### License (REPO-06)
- **D-01:** **MIT License.** Copyright line: use `git config user.name` if set; otherwise a clearly-marked placeholder the user updates before publishing. Never attribute to an AI assistant.

### CI (REPO-05)
- **D-02:** GitHub Actions on push/PR: **ruff lint + full pytest (fixture-only, no dataset needed) + a smoke training job** that rebuilds the placeholder artifact end-to-end (the same command as the documented retrain path, pointed at the fixture). ubuntu-latest, Python matching what the project actually supports.

### README (REPO-02)
- **D-03:** Fill the `PHASE6-BODY` marker in README.md WITHOUT breaking the HF YAML front matter from Phase 5. Contents: what DealScope is, metrics table sourced from metrics.json **with honest provenance labeling** (placeholder-model metrics until the user retrains on the real CSV; state the expected realistic AUC range ~0.68–0.75 on real data), architecture summary, data provenance (Kaggle file, manual placement), reproduction steps (env setup → optional real-data retrain → run demo), and the demonstration-only disclaimer.

### Model card (REPO-03)
- **D-04:** MODEL_CARD.md documents intended use (demonstration), training data, metrics, the fair-lending posture (link/ summarize the ECOA disclosure + four-fifths methodology and its proxy caveat), limitations (no protected-class fields in data; placeholder-model provenance; not a production lending system), and the explainability method (TreeExplainer on raw booster, reason codes, adverse-action preview).

### Consistency fixes in scope
- **D-05:** Reconcile the Python-version inconsistency: pyproject.toml pins >=3.12 but the project is developed, tested, and HF-configured on 3.11 — align pyproject (>=3.11) and note verified versions. Keep requirements pins consistent with the working env.
- **D-06:** No AI-assistant references anywhere in code, docs, commits, or the README (user's standing rule).

### Claude's Discretion
- README structure/tone; badge choices (CI badge fine; no fake badges).
- Test-suite gap-fill: if any REPO-04 named type (leakage, pipeline round-trip, serving regression, SHAP sanity bounds) lacks a clearly-identifiable test, add the missing one; otherwise document the mapping.
- CI matrix details and caching.

</decisions>

<canonical_refs>
## Canonical References

**Downstream agents MUST read these before planning or implementing.**

- `.planning/REQUIREMENTS.md` — REPO-01…06
- `README.md` — existing HF YAML front matter + PHASE6-BODY marker (do not break)
- `src/evaluation/report.py` — metrics.json generation (source for the README metrics table)
- `.planning/phases/*/**-SUMMARY.md` — what each phase built (feeds README architecture summary + model card)
- `.planning/research/FEATURES.md` §repo-credibility, `.planning/research/PITFALLS.md` §credibility traps (honesty framing)
- `pyproject.toml`, `requirements.txt`, `requirements-dev.txt` — version alignment (D-05)

</canonical_refs>

<code_context>
## Existing Code Insights

### Reusable Assets
- 162-test suite already green; `reports/` generation via `python -m src.evaluation.report`; placeholder artifact + swap command; HF-ready README front matter.

### Established Patterns
- Fixture-only CI (no dataset); honest provenance labeling; gsd-tools commits without AI attribution.

### Integration Points
- This is the final phase — output is the push-ready repo. After it: user downloads Kaggle CSV (optional), retrains, pushes to GitHub + HF Space.

</code_context>

<specifics>
## Specific Ideas

- The README is the first thing the CREDD interviewer sees — lead with what it does and the honest metrics story, not boilerplate.
- The model card's limitations section is a feature, not an apology — candor reads as senior to a risk-literate audience.

</specifics>

<deferred>
## Deferred Ideas

- Real-data metrics refresh in README — user action after downloading the CSV (document the one command that regenerates metrics.json + plots).
- v2 items (V2-01…06) — unchanged.

</deferred>

---

*Phase: 06-repo-polish-tests-ci-documentation*
*Context gathered: 2026-07-10*
