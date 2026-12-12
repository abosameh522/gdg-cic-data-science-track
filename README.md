# Weather & Climate Time-Series Pipeline

A multi-city meteorological ETL and climate analytics pipeline implementing a Medallion (`Bronze -> Silver -> Gold`) architecture on Parquet and DuckDB.

## Problem Statement

Historical weather observations from public APIs arrive with station-level outages, rate limits, missing daily averages, and irregular formats. This pipeline ingests 10 years of daily meteorological observations across 10 global cities, enforces schema and physical-bounds data quality gates, computes climatological baselines, and detects temperature anomalies and multi-day heatwave streaks.

## Architecture

```mermaid
flowchart LR
    A[Open-Meteo Archive API<br/>+ Deterministic Fallback] --> B[Bronze Layer<br/>Parquet]
    B --> C[Quality Gates<br/>Schema, Deduplication, Bounds]
    C --> D[Silver Layer<br/>Rolling 30d + DOY Z-Scores + Streaks]
    D --> E[Gold Marts<br/>DuckDB Views + Parquet]
```

- **Bronze (`src/weather_pipeline/ingest.py`):** Pulls daily temperature, precipitation, and wind observations from Open-Meteo with exponential backoff and deterministic fallback when rate-limited or offline.
- **Validation (`src/weather_pipeline/validate.py`):** Verifies required schema, parses timestamps, enforces configurable null-rate thresholds, deduplicates `(station_id, obs_date)`, imputes missing daily means from `(min + max) / 2`, and drops physical-bounds violations (`temp_min > temp_max`, impossible extremes).
- **Silver & Gold (`src/weather_pipeline/transform.py`):** Computes 30-day rolling averages, day-of-year z-score anomalies (`|z| >= 2.0`), and station-specific 95th-percentile heatwave streaks (`>= 3` consecutive days), then materializes `gold_monthly_climatology` and `gold_station_summary` in DuckDB and Parquet.

## Dataset Source & Scale

- **Source:** [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) (ERA5 reanalysis archive), with an explicit deterministic **synthetic fallback generator** (`src/weather_pipeline/ingest.py`) that activates automatically if the API rate-limits (`429`) or when `--synthetic` is passed for offline runs. Each row is tagged in the `source` column (`open-meteo` vs `synthetic-fallback`).
- **Scale:** 10 global cities (Cairo, Seattle, London, New York, Tokyo, Riyadh, Berlin, Sydney, Nairobi, Sao Paulo) across 10 years (`2015-01-01` to `2024-12-31`) = **36,530 daily station records**.
- Raw and generated datasets are excluded from Git via `.gitignore` and reproduced via `scripts/fetch_data.py`.

## Tech Stack

- **Language:** Python 3.11+
- **Storage & Compute:** DuckDB, PyArrow / Parquet, pandas, NumPy
- **Configuration & Logging:** PyYAML, typed dataclasses, structured JSON logging
- **Quality & CI:** pytest, Ruff, GitHub Actions

## Quickstart

```bash
# 1. Create virtual environment and install dependencies
make install

# 2. Fetch raw Bronze data (use --synthetic for offline mode)
.venv/bin/python scripts/fetch_data.py --config configs/pipeline.yaml

# 3. Run full Bronze -> Silver -> Gold pipeline
make run

# 4. Run tests and linter
make test
make lint
```

## Verified Results

Verified end-to-end on `2015-01-01` through `2024-12-31`:

| Metric | Value |
|---|---:|
| Bronze / Silver records processed | 36,530 |
| Stations processed | 10 |
| Gold monthly climatology rows | 1,200 |
| Duplicate / physical violations dropped | 0 / 0 |
| Detected temperature anomaly days (`\|z\| >= 2.0`) | 893 |
| Detected heatwave streak days (`>= 3d` at P95) | 1,056 |
| Automated tests (`pytest`) | 6 passed |
| Linter (`ruff check`) | 0 errors |
