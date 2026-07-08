# Data Directory

This project uses a **manual-placement** data policy — no Kaggle API credentials are required by the pipeline.

## Source

Kaggle: wordsforthewise/lending-club — accepted_2007_to_2018Q4.csv

## Setup

1. Download `accepted_2007_to_2018Q4.csv` (~2.2M loans) from the Kaggle dataset above.
2. Place the file at `data/raw/accepted_2007_to_2018Q4.csv`.
3. Do not commit this file — `data/raw/` is gitignored. The loader (`src/data/load.py`) validates the file's presence and schema at runtime and raises a clear error with download instructions if the file is missing.

## Directory tiers

- `data/raw/` — the immutable original CSV, gitignored, never committed.
- `data/interim/` — cleaned/leakage-stripped intermediate artifacts, gitignored, never committed.
- `data/processed/` — small derived artifacts safe to commit (e.g. a sampled reference set); `*.parquet` files in this tier are gitignored by default.
