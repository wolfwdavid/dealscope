"""Raw Lending Club CSV ingestion.

Implements DATA-01: load the manually-placed Kaggle "accepted loans" CSV
from `data/raw/`, failing loudly with actionable download instructions if
it is absent, and normalizing the two fields every downstream module
depends on (`issue_d` parsed to a real datetime, `term` stripped of its
raw leading-space quirk).

See `.planning/phases/01-data-foundation-leakage-safe-feature-engineering/
01-CONTEXT.md` D-01/D-02 for the manual-placement rationale (no Kaggle-API
credential dependency in the pipeline).
"""

from pathlib import Path

import pandas as pd

from src import config


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a raw Lending Club frame into the shape every downstream
    module expects.

    - Parses `issue_d` (LC's raw `%b-%Y` format, e.g. "Jan-2012") to a real
      datetime64 column for later chronological splitting.
    - Strips the `term` string quirk (raw LC exports it as " 36 months"
      with a leading space) so it matches `config.TERM_MONTHS` keys.
    - Strips whitespace on other object/string columns defensively, without
      dropping any columns — leakage-column removal happens later via the
      feature allowlist (plan 01-03), not here, so the leakage test can
      still see them present on the loaded frame.
    - Drops rows where `issue_d` failed to parse (NaT) or `loan_status` is
      null: neither can be chronologically split nor labeled, and no
      feature-value imputation happens at this stage (deferred to Phase 2
      preprocessing per plan discretion).
    """
    df = df.copy()

    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    df["term"] = df["term"].astype("string").str.strip()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype("string").str.strip()

    df = df[df["issue_d"].notna() & df["loan_status"].notna()]

    return df


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw Lending Club accepted-loans CSV.

    Parameters
    ----------
    path:
        Optional override path. Defaults to `config.RAW_CSV_PATH`
        (`data/raw/accepted_2007_to_2018Q4.csv`).

    Raises
    ------
    FileNotFoundError:
        If the file is not present at `path`, with instructions to
        download it from Kaggle and place it in `data/raw/`.
    """
    if path is None:
        path = config.RAW_CSV_PATH
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Lending Club dataset not found at {path}. Download "
            f"'{config.RAW_CSV_NAME}' from Kaggle (wordsforthewise/lending-club) "
            f"and place it in data/raw/. See data/README.md."
        )

    df = pd.read_csv(path, low_memory=False)
    return _normalize(df)
