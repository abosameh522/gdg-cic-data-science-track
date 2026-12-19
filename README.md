# Global Climate & Meteorological Lakehouse Pipeline

[![CI](https://github.com/abosameh522/gdg-cic-data-science-track/actions/workflows/ci.yml/badge.svg)](https://github.com/abosameh522/gdg-cic-data-science-track/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![DuckDB](https://img.shields.io/badge/DuckDB-SQL-FFF000.svg)](https://duckdb.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A production-grade **Bronze → Quarantine → Silver → Gold** Climate Lakehouse engineering repository analyzing **30 years (`1995–2024`)** of real historical meteorological reanalysis across **25 global cities (`273,950` daily station-days)** on **DuckDB SQL** and **Hive-partitioned Parquet**.

---

## Key Highlights

- **Real Multi-Decade Reanalysis at Scale:** `273,950` daily observations (`1995-01-01` to `2024-12-31`) across 25 cities spanning MENA, Europe, North America, Asia, Africa, South America, and Oceania — ingested from **Open-Meteo ERA5** (`131,496` rows, 12 cities) with automatic real-data failover to **NASA POWER MERRA-2** (`142,454` rows, 13 cities) when Open-Meteo hourly rate limits engage, plus a cross-process deterministic SHA-256 synthetic mode (`--synthetic`) for offline CI.
- **Climate Science Rigor:**
  - **Leave-One-Year-Out (LOYO) Circular ±7-Day DOY Climatology:** Zero self-inclusion leakage and ~435-sample baselines even on leap day (DOY 366) and year boundaries.
  - **Calendar-Aware Gaps-and-Islands Streaks:** Native DuckDB SQL (`obs_date - ROW_NUMBER()`) guarantees dropped or missing dates never merge into false multi-day heatwave or dry-spell streaks.
  - **OLS Decadal Warming Trends & ETCCDI Extreme Indices:** Per-city warming rate (`°C/decade`), two-sided p-value, `R²`, diurnal temperature range (DTR) trend, `TX90p` (% warm days > P90), `RX1day` (max 1-day precipitation), and `CDD` (max consecutive dry days, precip `< 1.0 mm`).
- **Vectorized DuckDB SQL vs Pandas Benchmark:** On the full `273,950`-row dataset, native DuckDB SQL runs **2.11× faster** (`0.436s` vs `0.921s`) with **28.9% lower peak RSS memory** (`688.0 MB` vs `967.9 MB`) and **100% exact numerical parity** (`12,319` anomaly days, `8,392` heatwave days).
- **Lakehouse Data Quality & Quarantine Sink:** Schema validation, null-rate gates, primary-key deduplication, physical-bounds enforcement, and an explicit **Quarantine Parquet** sink (`data/quarantine/rejected_weather.parquet`) tagging every rejected row with `rejection_reason` and `quarantined_at_utc`.

---

## Lakehouse Architecture

```mermaid
flowchart LR
    A[Open-Meteo ERA5 Archive<br/>+ NASA POWER MERRA-2 Failover<br/>+ SHA-256 Synthetic Mode] --> B[Bronze Layer<br/>Hive Parquet: station_id=ID/]
    B --> C[Quality Gates<br/>Schema, Dedup, Physical Bounds]
    C -->|Rejected Rows| Q[Quarantine Sink<br/>rejected_weather.parquet]
    C -->|Valid Rows| D[Silver Layer - DuckDB SQL<br/>LOYO +/-7d, Gaps-and-Islands, ETCCDI<br/>Hive Parquet: year=YYYY/]
    D --> E[Gold Marts - DuckDB + Parquet<br/>Monthly, Annual Anomalies,<br/>OLS Warming Trends, Station Summary]
    E --> F[Reports & Visuals<br/>pipeline_summary.json + 4 PNG Charts]
```

| Layer | Implementation | Storage Layout |
|---|---|---|
| **Bronze** | [`src/weather_pipeline/ingest.py`](src/weather_pipeline/ingest.py) | Hive-partitioned `data/raw/bronze/station_id=<ID>/data.parquet` with incremental per-station caching (`--force` to refresh) |
| **Quarantine** | [`src/weather_pipeline/validate.py`](src/weather_pipeline/validate.py) | `data/quarantine/rejected_weather.parquet` with explicit `rejection_reason` and `quarantined_at_utc` |
| **Silver** | [`src/weather_pipeline/transform.py`](src/weather_pipeline/transform.py) | Hive-partitioned `data/silver/weather_features/year=<YYYY>/` built natively in DuckDB SQL |
| **Gold** | [`src/weather_pipeline/transform.py`](src/weather_pipeline/transform.py) | DuckDB database (`weather_analytics.duckdb`) + Parquet marts (`gold_monthly_climatology`, `gold_annual_anomalies`, `gold_warming_trends`, `gold_station_summary`) |
| **Benchmark & Visuals** | [`src/weather_pipeline/benchmark.py`](src/weather_pipeline/benchmark.py), [`src/weather_pipeline/visualize.py`](src/weather_pipeline/visualize.py) | Isolated-subprocess wall-time & peak RSS benchmark (`reports/pipeline_summary.json`) + 4 publication-grade 200-DPI PNG charts (`docs/images/`) |

---

## Verified 30-Year Climate Findings (`1995–2024`, 25 Cities)

All metrics below are verified from [`reports/pipeline_summary.json`](reports/pipeline_summary.json) across **273,950 real daily station-days** (0 duplicates, 0 physical violations, 0 synthetic rows):

- **22 of 25 cities** exhibit statistically significant surface warming (`p < 0.05`).
- **25-city mean warming rate:** **`+0.38 °C/decade`**.
- **Global heatwave acceleration:** Total heatwave station-days across all 25 cities nearly doubled (**1.91×**), jumping from **`2,149`** (`1995–2004`) and **`2,135`** (`2005–2014`) to **`4,108`** (`2015–2024`).
- **MENA Spotlight:** **Cairo (`+0.75 °C/decade`, `p < 0.0001`)** is the fastest-warming city in the cohort, followed in MENA by **Riyadh (`+0.56 °C/decade`)**, **Aswan (`+0.52 °C/decade`)**, and **Alexandria (`+0.34 °C/decade`)**. Cairo's multi-day heatwave days surged **5.0×** (`43` → `214` days/decade), and Alexandria's surged **5.8×** (`31` → `181` days/decade).

### Top 10 Fastest-Warming Cities & MENA Highlights

| Rank | City | Country | Region | Warming Rate (°C/dec) | p-value | RX1day Max (mm) | CDD Max (days) | Heatwaves 1995–2004 | Heatwaves 2015–2024 |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **Cairo** | Egypt | MENA | **+0.75** | `<0.0001` | 40.6 | 700 | 43 | **214** |
| 2 | **Berlin** | Germany | Europe | **+0.68** | `0.0001` | 109.6 | 38 | 73 | **175** |
| 3 | **Rome** | Italy | Europe | **+0.58** | `<0.0001` | 75.8 | 42 | 68 | **265** |
| 4 | **Riyadh** | Saudi Arabia | MENA | **+0.56** | `<0.0001` | 65.0 | 320 | 77 | **227** |
| 5 | **Istanbul** | Turkey | Europe | **+0.54** | `<0.0001` | 58.2 | 67 | 52 | **185** |
| 6 | **São Paulo** | Brazil | South America | **+0.53** | `<0.0001` | 105.2 | 47 | 38 | **218** |
| 7 | **Aswan** | Egypt | MENA | **+0.52** | `<0.0001` | 11.6 | 3,569 | 60 | **215** |
| 8 | **Madrid** | Spain | Europe | **+0.51** | `0.0001` | 80.6 | 122 | 87 | **260** |
| 9 | **Athens** | Greece | Europe | **+0.49** | `<0.0001` | 96.1 | 101 | 91 | **137** |
| 10 | **Paris** | France | Europe | **+0.47** | `0.0004` | 54.6 | 50 | 83 | **160** |
| 17 | **Alexandria** | Egypt | MENA | **+0.34** | `<0.0001` | 33.2 | 270 | 31 | **181** |

### Global Surface Warming Rates (`1995–2024`)

![30-Year Surface Warming Rates Across 25 Global Cities](docs/images/global_warming_trends.png)

### Decadal Heatwave Frequency Acceleration

![Decadal Heatwave Frequency Comparison](docs/images/heatwave_frequency_by_decade.png)

### Cairo & MENA Warming Stripes + Annual Anomalies

![Cairo Warming Stripes and Annual Temperature Anomalies](docs/images/cairo_warming_stripes_and_anomalies.png)

---

## Engine Benchmark: DuckDB SQL vs Pandas (`273,950` Rows)

Measured in isolated Python subprocesses (to prevent allocator high-water-mark cross-contamination) executing the full Bronze Parquet → Silver Features (30d rolling, circular ±7d LOYO climatology, calendar-aware heatwave & dry-day streaks, TX90p) → Gold annual aggregation workflow:

| Engine | Dataset Rows | Wall-Clock Time | Peak RSS Memory | Detected Anomalies | Heatwave Days | Parity |
|---|---:|---:|---:|---:|---:|---|
| **DuckDB SQL** | 273,950 | **0.436 s** | **688.0 MB** | 12,319 | 8,392 | Exact |
| **Pandas** | 273,950 | 0.921 s | 967.9 MB | 12,319 | 8,392 | Exact |
| **Delta** | — | **2.11× faster** | **-28.9% RSS** | 0 diff | 0 diff | Verified |

![DuckDB SQL vs Pandas Benchmark](docs/images/engine_benchmark_duckdb_vs_pandas.png)

---

## Quickstart

### Local (uv + Makefile)

```bash
# 1. Create virtual environment and install dependencies
make install

# 2. Fetch real 30-year reanalysis data for all 25 cities (incremental per-station cache)
make fetch
# (Or run offline with deterministic SHA-256 synthetic data:
#  .venv/bin/python scripts/fetch_data.py --config configs/pipeline.yaml --synthetic)

# 3. Run full Bronze -> Quarantine -> Silver -> Gold pipeline
make run

# 4. Run DuckDB vs Pandas benchmark and regenerate all 4 PNG charts
make report

# 5. Run linter and pytest suite with >=85% coverage gate
make lint
make test
```

### Docker

```bash
docker build -t climate-lakehouse-pipeline .
docker run --rm climate-lakehouse-pipeline run --config configs/pipeline.yaml --synthetic
```

---

## Testing & Code Quality

- **CI Pipeline (`.github/workflows/ci.yml`):** Enforces `ruff check src scripts tests` (0 errors) and `pytest -v --cov=weather_pipeline --cov-fail-under=85`.
- **Coverage:** **35 automated tests**, **94.2% line coverage** covering Open-Meteo retry exhaustion & `RuntimeError` fallback, NASA POWER MERRA-2 failover, cross-process SHA-256 deterministic seeding, incremental caching, Quarantine Parquet sink, LOYO no-leakage & circular DOY wrapping, calendar-gap streak breaking, DuckDB/Pandas numerical parity, OLS warming trends, CLI E2E, and chart generation.

## License

MIT License — see [LICENSE](LICENSE).
