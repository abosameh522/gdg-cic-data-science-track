"""Integration and unit tests for Silver feature engineering and Gold DuckDB marts."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from weather_pipeline.config import (
    AnalyticsConfig,
    PathsConfig,
    PipelineConfig,
    QualityConfig,
    StationConfig,
)
from weather_pipeline.ingest import generate_synthetic_station
from weather_pipeline.transform import build_silver_features, materialize_gold_marts
from weather_pipeline.validate import validate_and_clean


def test_heatwave_streak_detection() -> None:
    dates = pd.date_range("2024-07-01", periods=100, freq="D")
    temps = [25.0] * 100
    # Inject a 4-day extreme heat spike well above 95th percentile
    for i in range(40, 44):
        temps[i] = 44.0

    df = pd.DataFrame(
        {
            "station_id": "CAI",
            "city": "Cairo",
            "country": "Egypt",
            "latitude": 30.04,
            "longitude": 31.23,
            "obs_date": dates,
            "temp_max_c": temps,
            "temp_min_c": [t - 10.0 for t in temps],
            "temp_mean_c": [t - 5.0 for t in temps],
            "precip_mm": 0.0,
            "wind_max_kmh": 15.0,
        }
    )
    analytics = AnalyticsConfig(
        rolling_window_days=30,
        anomaly_zscore_threshold=2.0,
        heatwave_percentile=0.95,
        heatwave_min_consecutive_days=3,
    )
    silver = build_silver_features(df, analytics)
    assert int(silver["is_heatwave_day"].sum()) == 4
    assert silver.loc[40:43, "heatwave_streak_days"].eq(4).all()


def test_end_to_end_silver_and_gold_materialization(tmp_path: Path) -> None:
    station = StationConfig("CAI", "Cairo", "Egypt", 30.0444, 31.2357)
    raw = generate_synthetic_station(station, "2022-01-01", "2024-12-31", seed=7)

    quality = QualityConfig(0.05, -60.0, 60.0, 500.0, 250.0)
    analytics = AnalyticsConfig(30, 2.0, 0.95, 3)

    cleaned, report = validate_and_clean(raw, quality)
    assert report.passed is True
    silver = build_silver_features(cleaned, analytics)

    cfg = PipelineConfig(
        start_date="2022-01-01",
        end_date="2024-12-31",
        api_base_url="https://example.invalid",
        request_timeout_seconds=5,
        allow_synthetic_fallback=True,
        random_seed=7,
        paths=PathsConfig(
            raw_dir=tmp_path / "raw",
            silver_dir=tmp_path / "silver",
            gold_dir=tmp_path / "gold",
            duckdb_path=tmp_path / "gold" / "weather.duckdb",
            report_path=tmp_path / "reports" / "summary.json",
        ),
        quality=quality,
        analytics=analytics,
        stations=(station,),
    )
    metrics = materialize_gold_marts(silver, cfg)
    assert metrics["stations_processed"] == 1
    assert metrics["monthly_climatology_rows"] == 36
    assert (tmp_path / "gold" / "gold_monthly_climatology.parquet").exists()

    con = duckdb.connect(str(cfg.paths.duckdb_path), read_only=True)
    count = con.execute("SELECT COUNT(*) FROM gold_station_summary").fetchone()[0]
    con.close()
    assert count == 1
