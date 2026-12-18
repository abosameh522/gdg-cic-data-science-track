"""Silver and Gold transformations: DuckDB SQL engine, LOYO climatology, ETCCDI indices, and OLS warming trends."""

from __future__ import annotations

import logging
import shutil
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from weather_pipeline.config import AnalyticsConfig, PipelineConfig

logger = logging.getLogger("weather_pipeline.transform")


def _compute_consecutive_streaks(
    flags: pd.Series,
    dates: pd.Series | None = None,
) -> pd.Series:
    """Compute calendar-aware length of consecutive True runs (breaks across missing dates)."""
    if flags.empty:
        return pd.Series(dtype="int64", index=flags.index)

    flag_bool = flags.astype(bool)
    is_break = flag_bool != flag_bool.shift(fill_value=False)
    if dates is not None:
        obs_dates = pd.to_datetime(dates)
        date_gap = obs_dates.diff().ne(pd.Timedelta(days=1))
        is_break = is_break | date_gap

    groups = is_break.cumsum()
    run_lengths = flag_bool.groupby(groups).transform("sum")
    return pd.Series(np.where(flag_bool, run_lengths, 0), index=flags.index, dtype="int64")


def silver_features_sql(source_expr: str, analytics: AnalyticsConfig) -> str:
    """Return the native DuckDB SQL query for Silver feature engineering."""
    window = int(analytics.rolling_window_days)
    doy_w = int(analytics.doy_window_days)
    z_thresh = float(analytics.anomaly_zscore_threshold)
    hw_pct = float(analytics.heatwave_percentile)
    hw_min_days = int(analytics.heatwave_min_consecutive_days)
    tx90p_pct = float(analytics.tx90p_percentile)
    dry_mm = float(analytics.dry_day_precip_mm)

    return f"""
        WITH base AS (
            SELECT
                * REPLACE (CAST(obs_date AS DATE) AS obs_date),
                EXTRACT(YEAR FROM CAST(obs_date AS DATE))::INTEGER AS year,
                EXTRACT(MONTH FROM CAST(obs_date AS DATE))::INTEGER AS month,
                EXTRACT(DOY FROM CAST(obs_date AS DATE))::INTEGER AS day_of_year,
                LEAST(EXTRACT(DOY FROM CAST(obs_date AS DATE))::INTEGER, 365) AS doy_365,
                ROUND(temp_max_c - temp_min_c, 2) AS diurnal_range_c
            FROM {source_expr}
        ),
        offsets AS (
            SELECT UNNEST(RANGE(-{doy_w}, {doy_w + 1})) AS delta
        ),
        all_doy AS (
            SELECT
                station_id,
                doy_365,
                COUNT(temp_mean_c)::BIGINT AS cnt,
                SUM(temp_mean_c)::DOUBLE AS sx,
                SUM(temp_mean_c * temp_mean_c)::DOUBLE AS sx2
            FROM base
            GROUP BY station_id, doy_365
        ),
        all_win AS (
            SELECT
                a.station_id,
                (((a.doy_365 - 1 - o.delta) % 365 + 365) % 365) + 1 AS target_doy,
                SUM(a.cnt)::BIGINT AS win_cnt,
                SUM(a.sx)::DOUBLE AS win_sx,
                SUM(a.sx2)::DOUBLE AS win_sx2
            FROM all_doy a
            CROSS JOIN offsets o
            GROUP BY a.station_id, target_doy
        ),
        yr_doy AS (
            SELECT
                station_id,
                year,
                doy_365,
                COUNT(temp_mean_c)::BIGINT AS cnt,
                SUM(temp_mean_c)::DOUBLE AS sx,
                SUM(temp_mean_c * temp_mean_c)::DOUBLE AS sx2
            FROM base
            GROUP BY station_id, year, doy_365
        ),
        yr_win AS (
            SELECT
                y.station_id,
                y.year,
                (((y.doy_365 - 1 - o.delta) % 365 + 365) % 365) + 1 AS target_doy,
                SUM(y.cnt)::BIGINT AS yr_cnt,
                SUM(y.sx)::DOUBLE AS yr_sx,
                SUM(y.sx2)::DOUBLE AS yr_sx2
            FROM yr_doy y
            CROSS JOIN offsets o
            GROUP BY y.station_id, y.year, target_doy
        ),
        station_thresholds AS (
            SELECT
                station_id,
                QUANTILE_CONT(temp_max_c, {hw_pct}) AS heatwave_threshold_c,
                QUANTILE_CONT(temp_max_c, {tx90p_pct}) AS tx90p_threshold_c
            FROM base
            GROUP BY station_id
        ),
        with_rolling_and_loyo AS (
            SELECT
                b.*,
                CASE
                    WHEN COUNT(b.temp_mean_c) OVER (
                        PARTITION BY b.station_id
                        ORDER BY b.obs_date
                        ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW
                    ) >= 7
                    THEN AVG(b.temp_mean_c) OVER (
                        PARTITION BY b.station_id
                        ORDER BY b.obs_date
                        ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW
                    )
                    ELSE NULL
                END AS rolling_mean_30d,
                CASE
                    WHEN COUNT(b.temp_mean_c) OVER (
                        PARTITION BY b.station_id
                        ORDER BY b.obs_date
                        ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW
                    ) >= 7
                    THEN STDDEV_SAMP(b.temp_mean_c) OVER (
                        PARTITION BY b.station_id
                        ORDER BY b.obs_date
                        ROWS BETWEEN {window - 1} PRECEDING AND CURRENT ROW
                    )
                    ELSE NULL
                END AS rolling_std_30d,
                CASE
                    WHEN (aw.win_cnt - COALESCE(yw.yr_cnt, 0)) >= 1
                    THEN (aw.win_sx - COALESCE(yw.yr_sx, 0.0))
                         / (aw.win_cnt - COALESCE(yw.yr_cnt, 0))
                    ELSE NULL
                END AS doy_mean_c,
                CASE
                    WHEN (aw.win_cnt - COALESCE(yw.yr_cnt, 0)) >= 2
                    THEN SQRT(
                        GREATEST(
                            (
                                (aw.win_sx2 - COALESCE(yw.yr_sx2, 0.0))
                                - POWER(aw.win_sx - COALESCE(yw.yr_sx, 0.0), 2)
                                  / (aw.win_cnt - COALESCE(yw.yr_cnt, 0))
                            ) / ((aw.win_cnt - COALESCE(yw.yr_cnt, 0)) - 1),
                            0.0
                        )
                    )
                    ELSE NULL
                END AS doy_std_c,
                st.heatwave_threshold_c,
                st.tx90p_threshold_c
            FROM base b
            LEFT JOIN all_win aw
                ON b.station_id = aw.station_id AND b.doy_365 = aw.target_doy
            LEFT JOIN yr_win yw
                ON b.station_id = yw.station_id AND b.year = yw.year AND b.doy_365 = yw.target_doy
            LEFT JOIN station_thresholds st
                ON b.station_id = st.station_id
        ),
        hot_islands AS (
            SELECT
                station_id,
                obs_date,
                obs_date
                    - CAST(ROW_NUMBER() OVER (PARTITION BY station_id ORDER BY obs_date) AS INTEGER)
                    AS island_key
            FROM with_rolling_and_loyo
            WHERE temp_max_c > heatwave_threshold_c
        ),
        hot_streaks AS (
            SELECT
                station_id,
                obs_date,
                COUNT(*) OVER (PARTITION BY station_id, island_key)::INTEGER AS heatwave_streak_days
            FROM hot_islands
        ),
        dry_islands AS (
            SELECT
                station_id,
                obs_date,
                obs_date
                    - CAST(ROW_NUMBER() OVER (PARTITION BY station_id ORDER BY obs_date) AS INTEGER)
                    AS island_key
            FROM with_rolling_and_loyo
            WHERE precip_mm < {dry_mm}
        ),
        dry_streaks AS (
            SELECT
                station_id,
                obs_date,
                COUNT(*) OVER (PARTITION BY station_id, island_key)::INTEGER AS dry_streak_days
            FROM dry_islands
        )
        SELECT
            w.* EXCLUDE (doy_365),
            COALESCE(
                (w.temp_mean_c - w.doy_mean_c) / NULLIF(w.doy_std_c, 0.0),
                0.0
            ) AS temp_anomaly_zscore,
            ABS(
                COALESCE(
                    (w.temp_mean_c - w.doy_mean_c) / NULLIF(w.doy_std_c, 0.0),
                    0.0
                )
            ) >= {z_thresh} AS is_temp_anomaly,
            COALESCE(hs.heatwave_streak_days, 0)::INTEGER AS heatwave_streak_days,
            COALESCE(hs.heatwave_streak_days, 0) >= {hw_min_days} AS is_heatwave_day,
            (w.temp_max_c > w.tx90p_threshold_c) AS is_warm_day_tx90p,
            COALESCE(ds.dry_streak_days, 0)::INTEGER AS dry_streak_days
        FROM with_rolling_and_loyo w
        LEFT JOIN hot_streaks hs
            ON w.station_id = hs.station_id AND w.obs_date = hs.obs_date
        LEFT JOIN dry_streaks ds
            ON w.station_id = ds.station_id AND w.obs_date = ds.obs_date
        ORDER BY w.station_id, w.obs_date
    """


def build_silver_features_duckdb(
    df: pd.DataFrame,
    analytics: AnalyticsConfig,
) -> pd.DataFrame:
    """Build Silver meteorological features natively in DuckDB SQL.

    Implements:
    - 30-day rolling mean and standard deviation per station
    - Circular +/-doy_window_days Leave-One-Year-Out (LOYO) climatology (zero self-leakage)
    - Calendar-aware gaps-and-islands heatwave streaks (obs_date - ROW_NUMBER)
    - ETCCDI TX90p warm-day flags and calendar-aware Consecutive Dry Days (CDD) streaks
    """
    input_df = df if "region" in df.columns else df.assign(region="Global")

    con = duckdb.connect(":memory:")
    try:
        con.register("cleaned_weather", input_df)
        query = silver_features_sql("cleaned_weather", analytics)
        silver = con.execute(query).fetchdf()
    finally:
        con.close()

    silver["obs_date"] = pd.to_datetime(silver["obs_date"])
    return silver


def build_silver_features_pandas(
    df: pd.DataFrame,
    analytics: AnalyticsConfig,
) -> pd.DataFrame:
    """Equivalent Pandas implementation of Silver feature engineering (used for engine benchmarking)."""
    silver = df.sort_values(["station_id", "obs_date"]).reset_index(drop=True).copy()
    if "region" not in silver.columns:
        silver["region"] = "Global"
    silver["obs_date"] = pd.to_datetime(silver["obs_date"])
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

    # Circular +/-doy_window_days Leave-One-Year-Out (LOYO) climatology
    doy_w = analytics.doy_window_days
    doy_365 = np.minimum(silver["day_of_year"].to_numpy(), 365)
    silver["_doy_365"] = doy_365
    silver["_x2"] = silver["temp_mean_c"] ** 2

    offsets = np.arange(-doy_w, doy_w + 1)

    all_doy = (
        silver.groupby(["station_id", "_doy_365"], as_index=False)
        .agg(cnt=("temp_mean_c", "count"), sx=("temp_mean_c", "sum"), sx2=("_x2", "sum"))
    )
    all_expanded = pd.concat(
        [
            all_doy.assign(
                target_doy=(((all_doy["_doy_365"] - 1 - delta) % 365 + 365) % 365) + 1
            )
            for delta in offsets
        ],
        ignore_index=True,
    )
    all_win = (
        all_expanded.groupby(["station_id", "target_doy"], as_index=False)
        .agg(win_cnt=("cnt", "sum"), win_sx=("sx", "sum"), win_sx2=("sx2", "sum"))
    )

    yr_doy = (
        silver.groupby(["station_id", "year", "_doy_365"], as_index=False)
        .agg(cnt=("temp_mean_c", "count"), sx=("temp_mean_c", "sum"), sx2=("_x2", "sum"))
    )
    yr_expanded = pd.concat(
        [
            yr_doy.assign(
                target_doy=(((yr_doy["_doy_365"] - 1 - delta) % 365 + 365) % 365) + 1
            )
            for delta in offsets
        ],
        ignore_index=True,
    )
    yr_win = (
        yr_expanded.groupby(["station_id", "year", "target_doy"], as_index=False)
        .agg(yr_cnt=("cnt", "sum"), yr_sx=("sx", "sum"), yr_sx2=("sx2", "sum"))
    )

    silver = silver.merge(
        all_win, left_on=["station_id", "_doy_365"], right_on=["station_id", "target_doy"], how="left"
    ).drop(columns=["target_doy"])
    silver = silver.merge(
        yr_win,
        left_on=["station_id", "year", "_doy_365"],
        right_on=["station_id", "year", "target_doy"],
        how="left",
    ).drop(columns=["target_doy"])

    loyo_cnt = silver["win_cnt"] - silver["yr_cnt"].fillna(0)
    loyo_sx = silver["win_sx"] - silver["yr_sx"].fillna(0.0)
    loyo_sx2 = silver["win_sx2"] - silver["yr_sx2"].fillna(0.0)

    silver["doy_mean_c"] = np.where(loyo_cnt >= 1, loyo_sx / np.maximum(loyo_cnt, 1), np.nan)
    var_num = np.maximum(loyo_sx2 - (loyo_sx**2) / np.maximum(loyo_cnt, 1), 0.0)
    silver["doy_std_c"] = np.where(
        loyo_cnt >= 2, np.sqrt(var_num / np.maximum(loyo_cnt - 1, 1)), np.nan
    )
    silver = silver.drop(
        columns=["_doy_365", "_x2", "win_cnt", "win_sx", "win_sx2", "yr_cnt", "yr_sx", "yr_sx2"]
    )

    safe_std = silver["doy_std_c"].replace(0.0, np.nan)
    silver["temp_anomaly_zscore"] = (
        (silver["temp_mean_c"] - silver["doy_mean_c"]) / safe_std
    ).fillna(0.0)
    silver["is_temp_anomaly"] = (
        silver["temp_anomaly_zscore"].abs() >= analytics.anomaly_zscore_threshold
    )

    # Station-specific P95 heatwave and P90 TX90p thresholds
    thresholds = (
        silver.groupby("station_id")["temp_max_c"]
        .agg(
            heatwave_threshold_c=lambda s: float(np.quantile(s, analytics.heatwave_percentile)),
            tx90p_threshold_c=lambda s: float(np.quantile(s, analytics.tx90p_percentile)),
        )
        .reset_index()
    )
    silver = silver.merge(thresholds, on="station_id", how="left")

    hot_day = silver["temp_max_c"] > silver["heatwave_threshold_c"]
    dry_day = silver["precip_mm"] < analytics.dry_day_precip_mm

    hw_streaks = np.zeros(len(silver), dtype="int64")
    dry_streaks = np.zeros(len(silver), dtype="int64")
    for _, grp in silver.groupby("station_id", sort=False):
        idx = grp.index
        hw_streaks[idx] = _compute_consecutive_streaks(hot_day.loc[idx], grp["obs_date"]).to_numpy()
        dry_streaks[idx] = _compute_consecutive_streaks(
            dry_day.loc[idx], grp["obs_date"]
        ).to_numpy()

    silver["heatwave_streak_days"] = hw_streaks
    silver["is_heatwave_day"] = (
        silver["heatwave_streak_days"] >= analytics.heatwave_min_consecutive_days
    )
    silver["is_warm_day_tx90p"] = silver["temp_max_c"] > silver["tx90p_threshold_c"]
    silver["dry_streak_days"] = dry_streaks
    return silver


def build_silver_features(
    df: pd.DataFrame,
    analytics: AnalyticsConfig,
    engine: str = "duckdb",
) -> pd.DataFrame:
    """Build Silver meteorological features using the selected engine ('duckdb' or 'pandas')."""
    if engine == "duckdb":
        return build_silver_features_duckdb(df, analytics)
    if engine == "pandas":
        return build_silver_features_pandas(df, analytics)
    raise ValueError(f"Unsupported engine '{engine}'. Expected 'duckdb' or 'pandas'.")


def compute_warming_trends(annual_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-station OLS decadal warming trends, p-values, and ETCCDI climate indices."""
    records: list[dict[str, Any]] = []
    for station_id, grp in annual_df.groupby("station_id", sort=False):
        grp_sorted = grp.sort_values("year")
        years = grp_sorted["year"].to_numpy(dtype=float)
        temps = grp_sorted["annual_mean_temp_c"].to_numpy(dtype=float)
        dtrs = grp_sorted["avg_diurnal_range_c"].to_numpy(dtype=float)

        if len(years) >= 3 and np.std(years) > 0:
            reg = stats.linregress(years, temps)
            warming_per_decade = float(reg.slope * 10.0)
            p_value = float(reg.pvalue)
            r_squared = float(reg.rvalue**2)
            std_err_per_decade = float(reg.stderr * 10.0)

            dtr_reg = stats.linregress(years, dtrs)
            dtr_trend_per_decade = float(dtr_reg.slope * 10.0)
            dtr_p_value = float(dtr_reg.pvalue)
        else:
            warming_per_decade = 0.0
            p_value = 1.0
            r_squared = 0.0
            std_err_per_decade = 0.0
            dtr_trend_per_decade = 0.0
            dtr_p_value = 1.0

        hw_95_04 = int(
            grp_sorted.loc[grp_sorted["year"].between(1995, 2004), "heatwave_days"].sum()
        )
        hw_05_14 = int(
            grp_sorted.loc[grp_sorted["year"].between(2005, 2014), "heatwave_days"].sum()
        )
        hw_15_24 = int(
            grp_sorted.loc[grp_sorted["year"].between(2015, 2024), "heatwave_days"].sum()
        )
        total_hw = int(grp_sorted["heatwave_days"].sum())
        n_years = len(grp_sorted)

        records.append(
            {
                "station_id": str(station_id),
                "city": str(grp_sorted["city"].iloc[0]),
                "country": str(grp_sorted["country"].iloc[0]),
                "region": str(grp_sorted["region"].iloc[0]),
                "years_observed": n_years,
                "mean_temp_c": round(float(np.mean(temps)), 2),
                "warming_rate_c_per_decade": round(warming_per_decade, 4),
                "std_err_c_per_decade": round(std_err_per_decade, 4),
                "p_value": round(p_value, 6),
                "r_squared": round(r_squared, 4),
                "is_significant_p05": bool(p_value < 0.05),
                "dtr_trend_c_per_decade": round(dtr_trend_per_decade, 4),
                "dtr_p_value": round(dtr_p_value, 6),
                "tx90p_pct": round(float(grp_sorted["tx90p_pct"].mean()), 2),
                "rx1day_max_mm": round(float(grp_sorted["rx1day_mm"].max()), 2),
                "cdd_max_days": int(grp_sorted["cdd_max_days"].max()),
                "heatwave_days_1995_2004": hw_95_04,
                "heatwave_days_2005_2014": hw_05_14,
                "heatwave_days_2015_2024": hw_15_24,
                "heatwave_days_per_decade": round(total_hw / max(n_years / 10.0, 0.1), 2),
                "total_heatwave_days": total_hw,
            }
        )

    trends_df = pd.DataFrame(records).sort_values(
        "warming_rate_c_per_decade", ascending=False
    ).reset_index(drop=True)
    return trends_df


def materialize_gold_marts(
    silver: pd.DataFrame,
    config: PipelineConfig,
) -> dict[str, Any]:
    """Write Hive-partitioned Silver Parquet, build Gold Parquet marts and DuckDB views."""
    config.paths.silver_dir.mkdir(parents=True, exist_ok=True)
    config.paths.gold_dir.mkdir(parents=True, exist_ok=True)

    silver_hive_dir = config.paths.silver_dir / "weather_features"
    if silver_hive_dir.exists():
        shutil.rmtree(silver_hive_dir)
    silver_hive_dir.mkdir(parents=True, exist_ok=True)

    monthly_gold_path = config.paths.gold_dir / "gold_monthly_climatology.parquet"
    annual_gold_path = config.paths.gold_dir / "gold_annual_anomalies.parquet"
    trends_gold_path = config.paths.gold_dir / "gold_warming_trends.parquet"
    station_gold_path = config.paths.gold_dir / "gold_station_summary.parquet"

    con = duckdb.connect(str(config.paths.duckdb_path))
    try:
        con.register("silver_input", silver)
        con.execute("CREATE OR REPLACE TABLE silver_weather AS SELECT * FROM silver_input;")

        # Write Hive-partitioned Silver Parquet by year=YYYY/
        con.execute(
            f"""
            COPY silver_weather
            TO '{silver_hive_dir.as_posix()}'
            (FORMAT PARQUET, PARTITION_BY (year), OVERWRITE_OR_IGNORE 1);
            """
        )

        con.execute(
            """
            CREATE OR REPLACE VIEW gold_monthly_climatology AS
            SELECT
                station_id,
                city,
                country,
                region,
                year,
                month,
                COUNT(*) AS obs_days,
                ROUND(AVG(temp_mean_c), 2) AS avg_temp_c,
                ROUND(MAX(temp_max_c), 2) AS peak_temp_c,
                ROUND(MIN(temp_min_c), 2) AS min_temp_c,
                ROUND(SUM(precip_mm), 2) AS total_precip_mm,
                ROUND(MAX(precip_mm), 2) AS rx1day_mm,
                ROUND(AVG(diurnal_range_c), 2) AS avg_diurnal_range_c,
                SUM(CASE WHEN is_temp_anomaly THEN 1 ELSE 0 END) AS anomaly_days,
                SUM(CASE WHEN is_heatwave_day THEN 1 ELSE 0 END) AS heatwave_days,
                SUM(CASE WHEN is_warm_day_tx90p THEN 1 ELSE 0 END) AS warm_days_tx90p
            FROM silver_weather
            GROUP BY station_id, city, country, region, year, month
            ORDER BY station_id, year, month;
            """
        )

        con.execute(
            """
            CREATE OR REPLACE VIEW gold_annual_anomalies AS
            WITH station_baseline AS (
                SELECT
                    station_id,
                    AVG(temp_mean_c) AS baseline_mean_temp_c
                FROM silver_weather
                GROUP BY station_id
            )
            SELECT
                s.station_id,
                s.city,
                s.country,
                s.region,
                s.year,
                COUNT(*) AS obs_days,
                ROUND(AVG(s.temp_mean_c), 3) AS annual_mean_temp_c,
                ROUND(b.baseline_mean_temp_c, 3) AS baseline_mean_temp_c,
                ROUND(AVG(s.temp_mean_c) - b.baseline_mean_temp_c, 3) AS annual_temp_anomaly_c,
                ROUND(100.0 * AVG(CASE WHEN s.is_warm_day_tx90p THEN 1.0 ELSE 0.0 END), 2) AS tx90p_pct,
                ROUND(MAX(s.precip_mm), 2) AS rx1day_mm,
                MAX(s.dry_streak_days)::INTEGER AS cdd_max_days,
                SUM(CASE WHEN s.is_heatwave_day THEN 1 ELSE 0 END)::INTEGER AS heatwave_days,
                SUM(CASE WHEN s.is_temp_anomaly THEN 1 ELSE 0 END)::INTEGER AS anomaly_days,
                ROUND(AVG(s.diurnal_range_c), 3) AS avg_diurnal_range_c
            FROM silver_weather s
            JOIN station_baseline b ON s.station_id = b.station_id
            GROUP BY s.station_id, s.city, s.country, s.region, s.year, b.baseline_mean_temp_c
            ORDER BY s.station_id, s.year;
            """
        )

        annual_df = con.execute("SELECT * FROM gold_annual_anomalies").fetchdf()
        trends_df = compute_warming_trends(annual_df)

        con.register("trends_input", trends_df)
        con.execute("CREATE OR REPLACE TABLE gold_warming_trends AS SELECT * FROM trends_input;")

        con.execute(
            """
            CREATE OR REPLACE VIEW gold_station_summary AS
            SELECT
                s.station_id,
                s.city,
                s.country,
                s.region,
                COUNT(*) AS total_days,
                ROUND(AVG(s.temp_mean_c), 2) AS mean_temp_c,
                ROUND(MAX(s.temp_max_c), 2) AS max_temp_c,
                ROUND(MIN(s.temp_min_c), 2) AS min_temp_c,
                ROUND(SUM(s.precip_mm), 1) AS total_precip_mm,
                ROUND(AVG(s.diurnal_range_c), 2) AS avg_diurnal_range_c,
                SUM(CASE WHEN s.is_temp_anomaly THEN 1 ELSE 0 END) AS total_anomaly_days,
                SUM(CASE WHEN s.is_heatwave_day THEN 1 ELSE 0 END) AS total_heatwave_days,
                t.warming_rate_c_per_decade,
                t.p_value AS warming_p_value,
                t.is_significant_p05,
                t.tx90p_pct,
                t.rx1day_max_mm,
                t.cdd_max_days,
                t.dtr_trend_c_per_decade
            FROM silver_weather s
            JOIN gold_warming_trends t ON s.station_id = t.station_id
            GROUP BY
                s.station_id, s.city, s.country, s.region,
                t.warming_rate_c_per_decade, t.p_value, t.is_significant_p05,
                t.tx90p_pct, t.rx1day_max_mm, t.cdd_max_days, t.dtr_trend_c_per_decade
            ORDER BY t.warming_rate_c_per_decade DESC;
            """
        )

        con.execute(
            f"COPY (SELECT * FROM gold_monthly_climatology) TO '{monthly_gold_path.as_posix()}' (FORMAT PARQUET);"
        )
        con.execute(
            f"COPY (SELECT * FROM gold_annual_anomalies) TO '{annual_gold_path.as_posix()}' (FORMAT PARQUET);"
        )
        con.execute(
            f"COPY (SELECT * FROM gold_warming_trends) TO '{trends_gold_path.as_posix()}' (FORMAT PARQUET);"
        )
        con.execute(
            f"COPY (SELECT * FROM gold_station_summary) TO '{station_gold_path.as_posix()}' (FORMAT PARQUET);"
        )

        station_rows = con.execute("SELECT * FROM gold_station_summary").fetchdf()
        monthly_count = int(
            con.execute("SELECT COUNT(*) FROM gold_monthly_climatology").fetchone()[0]
        )
    finally:
        con.close()

    fastest = trends_df.iloc[0]
    hottest = station_rows.sort_values("mean_temp_c", ascending=False).iloc[0]
    significant_count = int(trends_df["is_significant_p05"].sum())

    logger.info(
        "Materialized Gold marts: %d stations (%d significant warming p<0.05), %d monthly rows in %s",
        len(station_rows),
        significant_count,
        monthly_count,
        config.paths.duckdb_path,
    )
    return {
        "silver_rows": len(silver),
        "silver_hive_dir": str(silver_hive_dir),
        "stations_processed": len(station_rows),
        "monthly_climatology_rows": monthly_count,
        "annual_anomaly_rows": len(annual_df),
        "total_anomaly_days": int(silver["is_temp_anomaly"].sum()),
        "total_heatwave_days": int(silver["is_heatwave_day"].sum()),
        "heatwave_days_by_decade": {
            "1995_2004": int(trends_df["heatwave_days_1995_2004"].sum()),
            "2005_2014": int(trends_df["heatwave_days_2005_2014"].sum()),
            "2015_2024": int(trends_df["heatwave_days_2015_2024"].sum()),
        },
        "significant_warming_stations_p05": significant_count,
        "global_mean_warming_c_per_decade": round(
            float(trends_df["warming_rate_c_per_decade"].mean()), 4
        ),
        "fastest_warming_city": str(fastest["city"]),
        "fastest_warming_c_per_decade": float(fastest["warming_rate_c_per_decade"]),
        "hottest_station": str(hottest["city"]),
        "hottest_station_mean_c": float(hottest["mean_temp_c"]),
        "top_warming_cities": trends_df[
            [
                "station_id",
                "city",
                "country",
                "region",
                "warming_rate_c_per_decade",
                "p_value",
                "is_significant_p05",
                "tx90p_pct",
                "rx1day_max_mm",
                "cdd_max_days",
                "heatwave_days_1995_2004",
                "heatwave_days_2005_2014",
                "heatwave_days_2015_2024",
            ]
        ].to_dict(orient="records"),
    }
