"""End-to-end CLI, benchmark, visualization, and structured logging tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml

from weather_pipeline.cli import main as cli_main
from weather_pipeline.logging_setup import JsonFormatter, configure_logging


def _write_test_config(tmp_path: Path) -> Path:
    cfg = {
        "pipeline": {
            "start_date": "2020-01-01",
            "end_date": "2024-12-31",
            "api_base_url": "https://example.invalid",
            "request_timeout_seconds": 5,
            "rate_limit_seconds": 0.0,
            "max_retries": 1,
            "allow_synthetic_fallback": True,
            "random_seed": 42,
        },
        "paths": {
            "raw_dir": str(tmp_path / "data" / "raw"),
            "silver_dir": str(tmp_path / "data" / "silver"),
            "gold_dir": str(tmp_path / "data" / "gold"),
            "quarantine_dir": str(tmp_path / "data" / "quarantine"),
            "duckdb_path": str(tmp_path / "data" / "gold" / "weather.duckdb"),
            "report_path": str(tmp_path / "reports" / "pipeline_summary.json"),
            "charts_dir": str(tmp_path / "docs" / "images"),
        },
        "quality": {
            "max_null_rate": 0.05,
            "min_temp_c": -60.0,
            "max_temp_c": 60.0,
            "max_precip_mm": 500.0,
            "max_wind_kmh": 250.0,
        },
        "analytics": {
            "rolling_window_days": 30,
            "doy_window_days": 7,
            "anomaly_zscore_threshold": 2.0,
            "heatwave_percentile": 0.95,
            "heatwave_min_consecutive_days": 3,
            "tx90p_percentile": 0.90,
            "dry_day_precip_mm": 1.0,
        },
        "stations": [
            {
                "station_id": "CAI",
                "city": "Cairo",
                "country": "Egypt",
                "region": "MENA",
                "latitude": 30.0444,
                "longitude": 31.2357,
            },
            {
                "station_id": "LON",
                "city": "London",
                "country": "UK",
                "region": "Europe",
                "latitude": 51.5074,
                "longitude": -0.1278,
            },
        ],
    }
    cfg_path = tmp_path / "pipeline.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


def test_cli_run_e2e_synthetic_benchmark_and_charts(tmp_path: Path) -> None:
    cfg_path = _write_test_config(tmp_path)
    exit_code = cli_main(
        ["run", "--config", str(cfg_path), "--synthetic", "--benchmark", "--charts"]
    )
    assert exit_code == 0

    summary_path = tmp_path / "reports" / "pipeline_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["engine"] == "duckdb"
    assert summary["gold_metrics"]["stations_processed"] == 2
    assert summary["benchmark"]["parity_verified"] is True
    assert (tmp_path / "data" / "quarantine" / "rejected_weather.parquet").exists()

    charts_dir = tmp_path / "docs" / "images"
    for name in (
        "global_warming_trends.png",
        "heatwave_frequency_by_decade.png",
        "cairo_warming_stripes_and_anomalies.png",
        "engine_benchmark_duckdb_vs_pandas.png",
    ):
        chart = charts_dir / name
        assert chart.exists()
        assert chart.stat().st_size > 10_000


def test_cli_benchmark_and_report_subcommands(tmp_path: Path) -> None:
    cfg_path = _write_test_config(tmp_path)
    assert cli_main(["run", "--config", str(cfg_path), "--synthetic"]) == 0
    assert cli_main(["benchmark", "--config", str(cfg_path), "--repeats", "1"]) == 0
    assert cli_main(["report", "--config", str(cfg_path)]) == 0


def test_json_logging_formatter() -> None:
    logger = configure_logging("DEBUG")
    assert logger.level == logging.DEBUG
    fmt = JsonFormatter()
    record = logging.LogRecord("test", logging.INFO, __file__, 1, "hello", (), None)
    parsed = json.loads(fmt.format(record))
    assert parsed["message"] == "hello"
    assert parsed["level"] == "INFO"

    try:
        raise ValueError("boom")
    except ValueError:
        import sys

        exc_record = logging.LogRecord("test", logging.ERROR, __file__, 2, "fail", (), sys.exc_info())
        parsed_exc = json.loads(fmt.format(exc_record))
        assert "ValueError: boom" in parsed_exc["exception"]
