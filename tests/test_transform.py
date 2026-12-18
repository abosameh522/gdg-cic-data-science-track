"""Unit and integration tests for DuckDB/Pandas Silver transformations, LOYO climatology, and Gold marts."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from weather_pipeline.config import (
    AnalyticsConfig,
    PathsConfig,
    PipelineConfig,
    QualityConfig,
    StationConfig,
)
from weather_pipeline.ingest import generate_synthetic_station
from weather_pipeline.transform import (
    build_silver_features,
    compute_warming_trends,
    materialize_gold_marts,
)
from weather_pipeline.validate import validate_and_clean


@pytest.mark.parametrize("engine", ["duckdb", "pandas"])
def test_heatwave_streak_detection(engine: str) -> None:
    dates = pd.date_range("2024-07-01", periods=100, freq="D")
    temps = [25.0] * 100
    for i in range(40, 44):
        temps[i] = 44.0

    df = pd.DataFrame(
        {
            "station_id": "CAI",
            "city": "Cairo",
            "country": "Egypt",
            "region": "MENA",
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
    silver = build_silver_features(df, analytics, engine=engine)
    assert int(silver["is_heatwave_day"].sum()) == 4
    assert silver.loc[40:43, "heatwave_streak_days"].eq(4).all()


@pytest.mark.parametrize("engine", ["duckdb", "pandas"])
def test_calendar_gap_breaks_heatwave_streak(engine: str) -> None:
    """Dropped calendar days between hot days must NOT merge into a single heatwave streak."""
    dates = list(pd.date_range("2024-07-01", periods=100, freq="D"))
    temps = [25.0] * 100
    # Hot on index 40, 41, (42 dropped!), 43, 44 -> two separate 2-day runs, NOT a 4-day streak
    for idx in (40, 41, 43, 44):
        temps[idx] = 45.0

    df = pd.DataFrame(
        {
            "station_id": "CAI",
            "city": "Cairo",
            "country": "Egypt",
            "region": "MENA",
            "latitude": 30.04,
            "longitude": 31.23,
            "obs_date": dates,
            "temp_max_c": temps,
            "temp_min_c": [t - 10.0 for t in temps],
            "temp_mean_c": [t - 5.0 for t in temps],
            "precip_mm": 0.0,
            "wind_max_kmh": 15.0,
        }
    ).drop(index=42).reset_index(drop=True)

    analytics = AnalyticsConfig(30, 2.0, 0.95, 3)
    silver = build_silver_features(df, analytics, engine=engine)
    assert int(silver["is_heatwave_day"].sum()) == 0
    hot_streaks = silver.loc[silver["temp_max_c"] == 45.0, "heatwave_streak_days"]
    assert hot_streaks.eq(2).all()


@pytest.mark.parametrize("engine", ["duckdb", "pandas"])
def test_loyo_climatology_no_self_inclusion_leakage(engine: str) -> None:
    """Target year's extreme values must NEVER leak into its own LOYO DOY baseline."""
    dates = pd.date_range("2020-01-01", "2024-12-31", freq="D")
    temps = np.full(len(dates), 20.0)
    # Make all of July 2024 +20°C warmer (40°C)
    mask_2024_july = (dates.year == 2024) & (dates.month == 7)
    temps[mask_2024_july] = 40.0

    df = pd.DataFrame(
        {
            "station_id": "CAI",
            "city": "Cairo",
            "country": "Egypt",
            "region": "MENA",
            "latitude": 30.04,
            "longitude": 31.23,
            "obs_date": dates,
            "temp_max_c": temps + 5.0,
            "temp_min_c": temps - 5.0,
            "temp_mean_c": temps,
            "precip_mm": 0.0,
            "wind_max_kmh": 12.0,
        }
    )
    analytics = AnalyticsConfig(30, 2.0, 0.95, 3, doy_window_days=7)
    silver = build_silver_features(df, analytics, engine=engine)

    row_2024 = silver.loc[silver["obs_date"] == pd.Timestamp("2024-07-15")].iloc[0]
    row_2023 = silver.loc[silver["obs_date"] == pd.Timestamp("2023-07-15")].iloc[0]

    # 2024-07-15 baseline uses ONLY 2020-2023 (all 20.0°C) -> zero leakage!
    assert row_2024["doy_mean_c"] == pytest.approx(20.0, abs=1e-6)
    # 2023-07-15 baseline excludes 2023 and includes 2020, 2021, 2022 (20°C) + 2024 (40°C) -> mean 25.0°C
    assert row_2023["doy_mean_c"] == pytest.approx(25.0, abs=1e-6)


@pytest.mark.parametrize("engine", ["duckdb", "pandas"])
def test_loyo_circular_window_handles_year_wrap_and_leap_day(engine: str) -> None:
    """DOY 1, DOY 365, and leap-year DOY 366 must all receive circular +/-7-day LOYO baselines."""
    dates = pd.date_range("2020-01-01", "2024-12-31", freq="D")
    temps = np.where((dates.month == 12) | (dates.month == 1), 10.0, 25.0)
    df = pd.DataFrame(
        {
            "station_id": "LON",
            "city": "London",
            "country": "UK",
            "region": "Europe",
            "latitude": 51.5,
            "longitude": -0.1,
            "obs_date": dates,
            "temp_max_c": temps + 4.0,
            "temp_min_c": temps - 4.0,
            "temp_mean_c": temps,
            "precip_mm": 2.0,
            "wind_max_kmh": 18.0,
        }
    )
    silver = build_silver_features(df, AnalyticsConfig(30, 2.0, 0.95, 3, doy_window_days=7), engine=engine)
    leap_day = silver.loc[silver["obs_date"] == pd.Timestamp("2024-12-31")].iloc[0]
    jan_first = silver.loc[silver["obs_date"] == pd.Timestamp("2024-01-01")].iloc[0]
    assert leap_day["day_of_year"] == 366
    assert leap_day["doy_mean_c"] == pytest.approx(10.0, abs=1e-6)
    assert jan_first["doy_mean_c"] == pytest.approx(10.0, abs=1e-6)


def test_duckdb_and_pandas_engine_parity() -> None:
    """DuckDB SQL and Pandas Silver engines must produce numerically identical outputs."""
    stations = [
        StationConfig("CAI", "Cairo", "Egypt", 30.0444, 31.2357, region="MENA"),
        StationConfig("LON", "London", "UK", 51.5074, -0.1278, region="Europe"),
    ]
    raw = pd.concat(
        [generate_synthetic_station(s, "2020-01-01", "2024-12-31", seed=11) for s in stations],
        ignore_index=True,
    )
    cleaned, _ = validate_and_clean(raw, QualityConfig(0.05, -60.0, 60.0, 500.0, 250.0))
    analytics = AnalyticsConfig(30, 2.0, 0.95, 3, doy_window_days=7)

    s_duck = build_silver_features(cleaned, analytics, engine="duckdb")
    s_pd = build_silver_features(cleaned, analytics, engine="pandas")

    assert len(s_duck) == len(s_pd)
    for col in ("rolling_mean_30d", "doy_mean_c", "doy_std_c", "temp_anomaly_zscore"):
        np.testing.assert_allclose(
            s_duck[col].to_numpy(dtype=float),
            s_pd[col].to_numpy(dtype=float),
            rtol=1e-5,
            atol=1e-5,
            equal_nan=True,
        )
    for col in ("heatwave_streak_days", "is_heatwave_day", "dry_streak_days", "is_warm_day_tx90p"):
        assert (s_duck[col].to_numpy() == s_pd[col].to_numpy()).all()


def test_unsupported_engine_raises_value_error() -> None:
    station = StationConfig("CAI", "Cairo", "Egypt", 30.0444, 31.2357)
    raw = generate_synthetic_station(station, "2024-01-01", "2024-01-10", seed=1)
    cleaned, _ = validate_and_clean(raw, QualityConfig(0.5, -60.0, 60.0, 500.0, 250.0))
    with pytest.raises(ValueError, match="Unsupported engine"):
        build_silver_features(cleaned, AnalyticsConfig(30, 2.0, 0.95, 3), engine="spark")


def test_compute_warming_trends_ols_slope_and_significance() -> None:
    years = np.arange(1995, 2025)
    # Exact +0.40 °C/decade slope
    temps = 20.0 + 0.04 * (years - 1995)
    annual = pd.DataFrame(
        {
            "station_id": "CAI",
            "city": "Cairo",
            "country": "Egypt",
            "region": "MENA",
            "year": years,
            "annual_mean_temp_c": temps,
            "avg_diurnal_range_c": 10.0 - 0.01 * (years - 1995),
            "tx90p_pct": 10.0,
            "rx1day_mm": 12.5,
            "cdd_max_days": 90,
            "heatwave_days": [5] * 10 + [10] * 10 + [20] * 10,
        }
    )
    trends = compute_warming_trends(annual)
    row = trends.iloc[0]
    assert row["warming_rate_c_per_decade"] == pytest.approx(0.4, abs=1e-4)
    assert row["dtr_trend_c_per_decade"] == pytest.approx(-0.1, abs=1e-4)
    assert bool(row["is_significant_p05"]) is True
    assert row["p_value"] < 0.001
    assert row["heatwave_days_1995_2004"] == 50
    assert row["heatwave_days_2005_2014"] == 100
    assert row["heatwave_days_2015_2024"] == 200


def test_compute_warming_trends_short_series_edge_case() -> None:
    annual = pd.DataFrame(
        {
            "station_id": ["CAI", "CAI"],
            "city": ["Cairo", "Cairo"],
            "country": ["Egypt", "Egypt"],
            "region": ["MENA", "MENA"],
            "year": [2023, 2024],
            "annual_mean_temp_c": [22.0, 22.5],
            "avg_diurnal_range_c": [10.0, 10.0],
            "tx90p_pct": [10.0, 10.0],
            "rx1day_mm": [5.0, 6.0],
            "cdd_max_days": [30, 40],
            "heatwave_days": [3, 6],
        }
    )
    trends = compute_warming_trends(annual)
    assert trends.iloc[0]["warming_rate_c_per_decade"] == 0.0
    assert bool(trends.iloc[0]["is_significant_p05"]) is False


def test_end_to_end_silver_hive_and_gold_materialization(tmp_path: Path) -> None:
    station = StationConfig("CAI", "Cairo", "Egypt", 30.0444, 31.2357, region="MENA")
    raw = generate_synthetic_station(station, "2022-01-01", "2024-12-31", seed=7)

    quality = QualityConfig(0.05, -60.0, 60.0, 500.0, 250.0)
    analytics = AnalyticsConfig(30, 2.0, 0.95, 3)

    cleaned, report = validate_and_clean(raw, quality)
    assert report.passed is True
    silver = build_silver_features(cleaned, analytics, engine="duckdb")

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
            quarantine_dir=tmp_path / "quarantine",
            duckdb_path=tmp_path / "gold" / "weather.duckdb",
            report_path=tmp_path / "reports" / "summary.json",
            charts_dir=tmp_path / "images",
        ),
        quality=quality,
        analytics=analytics,
        stations=(station,),
    )
    metrics = materialize_gold_marts(silver, cfg)
    assert metrics["stations_processed"] == 1
    assert metrics["monthly_climatology_rows"] == 36
    assert metrics["annual_anomaly_rows"] == 3
    assert (tmp_path / "silver" / "weather_features" / "year=2024").exists()
    assert (tmp_path / "gold" / "gold_monthly_climatology.parquet").exists()
    assert (tmp_path / "gold" / "gold_annual_anomalies.parquet").exists()
    assert (tmp_path / "gold" / "gold_warming_trends.parquet").exists()
    assert (tmp_path / "gold" / "gold_station_summary.parquet").exists()

    con = duckdb.connect(str(cfg.paths.duckdb_path), read_only=True)
    count = con.execute("SELECT COUNT(*) FROM gold_station_summary").fetchone()[0]
    trends_count = con.execute("SELECT COUNT(*) FROM gold_warming_trends").fetchone()[0]
    con.close()
    assert count == 1
    assert trends_count == 1
