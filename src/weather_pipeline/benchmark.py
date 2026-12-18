"""Wall-time and peak-RSS benchmark comparing native DuckDB SQL vs Pandas Lakehouse execution."""

from __future__ import annotations

import json
import logging
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from weather_pipeline.config import PipelineConfig, load_config

logger = logging.getLogger("weather_pipeline.benchmark")


def _peak_rss_mb() -> float:
    ru_maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(
        ru_maxrss / (1024.0 * 1024.0) if sys.platform == "darwin" else ru_maxrss / 1024.0,
        2,
    )


def _run_duckdb_native(config_path: str) -> dict[str, Any]:
    """Run Bronze Parquet -> Silver SQL -> Gold Aggregation natively in DuckDB (zero Pandas)."""
    import duckdb

    from weather_pipeline.transform import silver_features_sql

    config = load_config(config_path)
    bronze_glob = (config.paths.raw_dir / "bronze" / "station_id=*" / "data.parquet").as_posix()
    source_expr = f"read_parquet('{bronze_glob}', hive_partitioning=true)"

    t0 = time.perf_counter()
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            f"CREATE TEMP TABLE silver_bench AS {silver_features_sql(source_expr, config.analytics)}"
        )
        rows, anomalies, heatwaves = con.execute(
            """
            SELECT
                COUNT(*)::BIGINT,
                SUM(CASE WHEN is_temp_anomaly THEN 1 ELSE 0 END)::BIGINT,
                SUM(CASE WHEN is_heatwave_day THEN 1 ELSE 0 END)::BIGINT
            FROM silver_bench
            """
        ).fetchone()
        _ = con.execute(
            """
            SELECT
                station_id, year,
                AVG(temp_mean_c) AS annual_mean,
                MAX(precip_mm) AS rx1day,
                MAX(dry_streak_days) AS cdd,
                SUM(CASE WHEN is_heatwave_day THEN 1 ELSE 0 END) AS hw_days
            FROM silver_bench
            GROUP BY station_id, year
            """
        ).fetchall()
    finally:
        con.close()
    elapsed = time.perf_counter() - t0

    return {
        "engine": "duckdb",
        "rows": int(rows),
        "wall_time_seconds": round(elapsed, 4),
        "peak_rss_mb": _peak_rss_mb(),
        "anomaly_days": int(anomalies),
        "heatwave_days": int(heatwaves),
    }


def _run_pandas_native(config_path: str) -> dict[str, Any]:
    """Run Bronze Parquet -> Silver Features -> Gold Aggregation natively in Pandas."""
    from weather_pipeline.ingest import read_bronze_dataset
    from weather_pipeline.transform import build_silver_features_pandas
    from weather_pipeline.validate import validate_and_clean

    config = load_config(config_path)
    bronze_dir = config.paths.raw_dir / "bronze"

    t0 = time.perf_counter()
    raw_df = read_bronze_dataset(bronze_dir)
    cleaned_df, _ = validate_and_clean(raw_df, config.quality)
    silver_df = build_silver_features_pandas(cleaned_df, config.analytics)
    _ = (
        silver_df.groupby(["station_id", "year"], as_index=False)
        .agg(
            annual_mean=("temp_mean_c", "mean"),
            rx1day=("precip_mm", "max"),
            cdd=("dry_streak_days", "max"),
            hw_days=("is_heatwave_day", "sum"),
        )
    )
    elapsed = time.perf_counter() - t0

    return {
        "engine": "pandas",
        "rows": len(silver_df),
        "wall_time_seconds": round(elapsed, 4),
        "peak_rss_mb": _peak_rss_mb(),
        "anomaly_days": int(silver_df["is_temp_anomaly"].sum()),
        "heatwave_days": int(silver_df["is_heatwave_day"].sum()),
    }


def _run_engine_subprocess(config_path: Path, engine: str) -> dict[str, Any]:
    """Run one engine in an isolated Python subprocess for uncontaminated peak RSS measurement."""
    fn = "_run_duckdb_native" if engine == "duckdb" else "_run_pandas_native"
    code = (
        "import json; "
        f"from weather_pipeline.benchmark import {fn}; "
        f"print(json.dumps({fn}({str(config_path)!r})))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    last_line = proc.stdout.strip().splitlines()[-1]
    return json.loads(last_line)


def run_engine_benchmark(
    config_path: str | Path,
    config: PipelineConfig | None = None,
    repeats: int = 2,
) -> dict[str, Any]:
    """Benchmark native DuckDB SQL vs Pandas on the Bronze Parquet dataset."""
    cfg_path = Path(config_path)
    cfg = config or load_config(cfg_path)
    bronze_dir = cfg.paths.raw_dir / "bronze"
    if not bronze_dir.exists():
        raise FileNotFoundError(
            f"Bronze dataset not found at {bronze_dir}. Run ingestion first."
        )

    duckdb_runs = [_run_engine_subprocess(cfg_path, "duckdb") for _ in range(repeats)]
    pandas_runs = [_run_engine_subprocess(cfg_path, "pandas") for _ in range(repeats)]

    duck_best = min(duckdb_runs, key=lambda r: r["wall_time_seconds"])
    pandas_best = min(pandas_runs, key=lambda r: r["wall_time_seconds"])

    speedup = round(
        pandas_best["wall_time_seconds"] / max(duck_best["wall_time_seconds"], 1e-6), 2
    )
    memory_savings_pct = round(
        100.0
        * (pandas_best["peak_rss_mb"] - duck_best["peak_rss_mb"])
        / max(pandas_best["peak_rss_mb"], 1e-6),
        1,
    )

    result = {
        "dataset_rows": duck_best["rows"],
        "repeats": repeats,
        "duckdb": duck_best,
        "pandas": pandas_best,
        "duckdb_speedup_x": speedup,
        "memory_savings_pct": memory_savings_pct,
        "parity_verified": (
            duck_best["anomaly_days"] == pandas_best["anomaly_days"]
            and duck_best["heatwave_days"] == pandas_best["heatwave_days"]
        ),
    }
    logger.info(
        "Benchmark (%d rows): DuckDB=%.3fs (%.1f MB) vs Pandas=%.3fs (%.1f MB) -> %.2fx speedup, %.1f%% less RSS",
        result["dataset_rows"],
        duck_best["wall_time_seconds"],
        duck_best["peak_rss_mb"],
        pandas_best["wall_time_seconds"],
        pandas_best["peak_rss_mb"],
        speedup,
        memory_savings_pct,
    )
    return result
