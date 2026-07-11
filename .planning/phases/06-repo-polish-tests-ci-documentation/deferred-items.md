# Deferred Items — Phase 06

## Found during 06-01 (out of scope for that plan)

- **Pre-existing ruff F401:** `tests/test_fairness.py:9` — `numpy` imported but unused.
  `ruff check .` fails on it. Not introduced by 06-01 (docs/license/pyproject only).
  Must be fixed by 06-02 (owns ruff lint + CI green).
