"""Silver and Gold transformations: rolling climatology, anomalies, heatwaves, and DuckDB marts."""

from __future__ import annotations

import logging
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from weather_pipeline.config import AnalyticsConfig, PipelineConfig

logger = logging.getLogger("weather_pipeline.transform")


def _compute_consecutive_streaks(flags: pd.Series) -> pd.Series:
    """Compute length of consecutive True runs for each row belonging to a run."""
    if flags.empty:
        return pd.Series(dtype="int64")
    groups = (flags != flags.shift()).cumsum()
    run_lengths = flags.groupby(groups).transform("sum")
    return np.where(flags, run_lengths, 0)


def build_silver_features(df: pd.DataFrame, analytics: AnalyticsConfig) -> pd.DataFrame:
    """Enrich cleaned daily records with rolling baselines, z-score anomalies, and heatwave flags."""
    silver = df.sort_values(["station_id", "obs_date"]).reset_index(drop=True).copy()
    silver["year"] = silver["obs_date"].dt.year
    silver["month"] = silver["obs_date"].dt.month
    silver["day_of_year"] = silver["obs_date"].dt.day_of_year
    silver["diurnal_range_c"] = (silver["temp_max_c"] - silver["temp_min_c"]).round(2)

    window = analytics.rolling_window_days
    grouped = silver.groupby("station_id", sort=False)["temp_mean_c"]
    silver["rolling_mean_30d"] = grouped.transform(
        lambda s: s.rolling(window=window, min_periods=7).mean()
    )
    silver["rolling_std_30d"] = grouped.transform(
        lambda s: s.rolling(window=window, min_periods=7).std()
    )

    # Climatological day-of-year baseline per station
    doy_stats = (
        silver.groupby(["station_id", "day_of_year"])["temp_mean_c"]
        .agg(doy_mean_c="mean", doy_std_c="std")
        .reset_index()
    )
    silver = silver.merge(doy_stats, on=["station_id", "day_of_year"], how="left")
    safe_std = silver["doy_std_c"].replace(0.0, np.nan)
    silver["temp_anomaly_zscore"] = ((silver["temp_mean_c"] - silver["doy_mean_c"]) / safe_std).fillna(0.0)
    silver["is_temp_anomaly"] = silver["temp_anomaly_zscore"].abs() >= analytics.anomaly_zscore_threshold

    # Station-specific 95th percentile heatwave threshold
    p_thresh = (
        silver.groupby("station_id")["temp_max_c"]
        .quantile(analytics.heatwave_percentile)
        .rename("heatwave_threshold_c")
        .reset_index()
    )
    silver = silver.merge(p_thresh, on="station_id", how="left")
    hot_day = silver["temp_max_c"] > silver["heatwave_threshold_c"]

    streak_lengths = (
        silver.assign(_hot=hot_day)
        .groupby("station_id", sort=False)["_hot"]
        .transform(_compute_consecutive_streaks)
    )
    silver["heatwave_streak_days"] = streak_lengths.astype(int)
    silver["is_heatwave_day"] = silver["heatwave_streak_days"] >= analytics.heatwave_min_consecutive_days

    return silver


def materialize_gold_marts(
    silver: pd.DataFrame,
    config: PipelineConfig,
) -> dict[str, Any]:
    """Write Silver Parquet, build Gold Parquet marts and DuckDB views, and return summary metrics."""
    config.paths.silver_dir.mkdir(parents=True, exist_ok=True)
    config.paths.gold_dir.mkdir(parents=True, exist_ok=True)

    silver_path = config.paths.silver_dir / "silver_weather_features.parquet"
    silver.to_parquet(silver_path, index=False)

    monthly_gold_path = config.paths.gold_dir / "gold_monthly_climatology.parquet"
    station_gold_path = config.paths.gold_dir / "gold_station_summary.parquet"

    con = duckdb.connect(str(config.paths.duckdb_path))
    try:
        con.execute(
            f"""
            CREATE OR REPLACE TABLE silver_weather AS
            SELECT * FROM read_parquet('{silver_path.as_posix()}');
            """
        )

        con.execute(
            """
            CREATE OR REPLACE VIEW gold_monthly_climatology AS
            SELECT
                station_id,
                city,
                country,
                year,
                month,
                COUNT(*) AS obs_days,
                ROUND(AVG(temp_mean_c), 2) AS avg_temp_c,
                ROUND(MAX(temp_max_c), 2) AS peak_temp_c,
                ROUND(MIN(temp_min_c), 2) AS min_temp_c,
                ROUND(SUM(precip_mm), 2) AS total_precip_mm,
                SUM(CASE WHEN is_temp_anomaly THEN 1 ELSE 0 END) AS anomaly_days,
                SUM(CASE WHEN is_heatwave_day THEN 1 ELSE 0 END) AS heatwave_days
            FROM silver_weather
            GROUP BY station_id, city, country, year, month
            ORDER BY station_id, year, month;
            """
        )

        con.execute(
            """
            CREATE OR REPLACE VIEW gold_station_summary AS
            SELECT
                station_id,
                city,
                country,
                COUNT(*) AS total_days,
                ROUND(AVG(temp_mean_c), 2) AS mean_temp_c,
                ROUND(MAX(temp_max_c), 2) AS max_temp_c,
                ROUND(MIN(temp_min_c), 2) AS min_temp_c,
                ROUND(SUM(precip_mm), 1) AS total_precip_mm,
                ROUND(AVG(diurnal_range_c), 2) AS avg_diurnal_range_c,
                SUM(CASE WHEN is_temp_anomaly THEN 1 ELSE 0 END) AS total_anomaly_days,
                SUM(CASE WHEN is_heatwave_day THEN 1 ELSE 0 END) AS total_heatwave_days
            FROM silver_weather
            GROUP BY station_id, city, country
            ORDER BY mean_temp_c DESC;
            """
        )

        con.execute(
            f"COPY (SELECT * FROM gold_monthly_climatology) TO '{monthly_gold_path.as_posix()}' (FORMAT PARQUET);"
        )
        con.execute(
            f"COPY (SELECT * FROM gold_station_summary) TO '{station_gold_path.as_posix()}' (FORMAT PARQUET);"
        )

        station_rows = con.execute("SELECT * FROM gold_station_summary").fetchdf()
        monthly_count = int(con.execute("SELECT COUNT(*) FROM gold_monthly_climatology").fetchone()[0])
    finally:
        con.close()

    logger.info(
        "Materialized Gold marts: %d station summaries, %d monthly climatology rows in %s",
        len(station_rows),
        monthly_count,
        config.paths.duckdb_path,
    )
    return {
        "silver_rows": len(silver),
        "stations_processed": len(station_rows),
        "monthly_climatology_rows": monthly_count,
        "total_anomaly_days": int(silver["is_temp_anomaly"].sum()),
        "total_heatwave_days": int(silver["is_heatwave_day"].sum()),
        "hottest_station": str(station_rows.iloc[0]["city"]),
        "hottest_station_mean_c": float(station_rows.iloc[0]["mean_temp_c"]),
    }
