"""Unit tests for Bronze ingestion, retry/fallback behavior, caching, and deterministic seeding."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests

from weather_pipeline.config import (
    AnalyticsConfig,
    PathsConfig,
    PipelineConfig,
    QualityConfig,
    StationConfig,
    load_config,
)
from weather_pipeline.ingest import (
    _fetch_open_meteo_station,
    deterministic_station_seed,
    generate_synthetic_station,
    ingest_all_stations,
    read_bronze_dataset,
)


def _make_config(tmp_path: Path, allow_fallback: bool = True) -> PipelineConfig:
    station = StationConfig("CAI", "Cairo", "Egypt", 30.0444, 31.2357, region="MENA")
    return PipelineConfig(
        start_date="2023-01-01",
        end_date="2023-01-10",
        api_base_url="https://archive-api.open-meteo.com/v1/archive",
        request_timeout_seconds=5,
        rate_limit_seconds=0.0,
        max_retries=2,
        allow_synthetic_fallback=allow_fallback,
        random_seed=42,
        paths=PathsConfig(
            raw_dir=tmp_path / "raw",
            silver_dir=tmp_path / "silver",
            gold_dir=tmp_path / "gold",
            quarantine_dir=tmp_path / "quarantine",
            duckdb_path=tmp_path / "gold" / "weather.duckdb",
            report_path=tmp_path / "reports" / "summary.json",
            charts_dir=tmp_path / "images",
        ),
        quality=QualityConfig(0.05, -60.0, 60.0, 500.0, 250.0),
        analytics=AnalyticsConfig(30, 2.0, 0.95, 3),
        stations=(station,),
    )


def test_deterministic_station_seed_across_processes() -> None:
    """SHA-256 station seeding must be identical across different PYTHONHASHSEED processes."""
    code = (
        "from weather_pipeline.ingest import deterministic_station_seed; "
        "print(deterministic_station_seed(42, 'CAI'))"
    )
    out1 = subprocess.check_output(
        [sys.executable, "-c", code],
        env={"PYTHONHASHSEED": "1", "PYTHONPATH": "src"},
        text=True,
    ).strip()
    out2 = subprocess.check_output(
        [sys.executable, "-c", code],
        env={"PYTHONHASHSEED": "99999", "PYTHONPATH": "src"},
        text=True,
    ).strip()
    assert out1 == out2
    assert int(out1) == deterministic_station_seed(42, "CAI")
    assert deterministic_station_seed(42, "CAI") != deterministic_station_seed(42, "LON")


def test_fetch_open_meteo_station_success() -> None:
    station = StationConfig("CAI", "Cairo", "Egypt", 30.0444, 31.2357, region="MENA")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "daily": {
            "time": ["2024-01-01", "2024-01-02"],
            "temperature_2m_max": [22.1, 23.4],
            "temperature_2m_min": [11.0, 12.2],
            "temperature_2m_mean": [16.5, 17.8],
            "precipitation_sum": [0.0, 0.4],
            "wind_speed_10m_max": [14.2, 18.0],
        }
    }
    with patch("weather_pipeline.ingest.requests.get", return_value=mock_resp):
        df = _fetch_open_meteo_station(
            station, "2024-01-01", "2024-01-02", "https://example.invalid", 5, max_retries=2
        )
    assert len(df) == 2
    assert set(df["source"]) == {"open-meteo-era5"}
    assert set(df["region"]) == {"MENA"}


def test_fetch_open_meteo_handles_429_retry_after() -> None:
    station = StationConfig("CAI", "Cairo", "Egypt", 30.0444, 31.2357, region="MENA")
    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "0.01"})
    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {
        "daily": {
            "time": ["2024-01-01"],
            "temperature_2m_max": [22.0],
            "temperature_2m_min": [12.0],
            "temperature_2m_mean": [17.0],
            "precipitation_sum": [0.0],
            "wind_speed_10m_max": [10.0],
        }
    }
    with (
        patch("weather_pipeline.ingest.requests.get", side_effect=[resp_429, resp_ok]),
        patch("weather_pipeline.ingest.time.sleep") as mock_sleep,
    ):
        df = _fetch_open_meteo_station(
            station, "2024-01-01", "2024-01-01", "https://example.invalid", 5, max_retries=2
        )
    assert len(df) == 1
    mock_sleep.assert_called_once()


def test_fetch_open_meteo_raises_runtime_error_on_retry_exhaustion() -> None:
    station = StationConfig("CAI", "Cairo", "Egypt", 30.0444, 31.2357)
    with (
        patch(
            "weather_pipeline.ingest.requests.get",
            side_effect=requests.Timeout("timed out"),
        ),
        patch("weather_pipeline.ingest.time.sleep"),
        pytest.raises(RuntimeError, match="Failed fetching CAI after 2 attempts"),
    ):
        _fetch_open_meteo_station(
            station, "2024-01-01", "2024-01-02", "https://example.invalid", 5, max_retries=2
        )


def test_fetch_open_meteo_malformed_payload_raises_runtime_error() -> None:
    station = StationConfig("CAI", "Cairo", "Egypt", 30.0444, 31.2357)
    bad_resp = MagicMock(status_code=200)
    bad_resp.json.return_value = {"unexpected": {}}
    with (
        patch("weather_pipeline.ingest.requests.get", return_value=bad_resp),
        patch("weather_pipeline.ingest.time.sleep"),
        pytest.raises(RuntimeError, match="Failed fetching CAI"),
    ):
        _fetch_open_meteo_station(
            station, "2024-01-01", "2024-01-02", "https://example.invalid", 5, max_retries=2
        )


def test_ingest_falls_back_cleanly_on_runtime_error(tmp_path: Path) -> None:
    """Regression test for BUG 1: RuntimeError from retry exhaustion must trigger fallback."""
    cfg = _make_config(tmp_path, allow_fallback=True)
    with (
        patch(
            "weather_pipeline.ingest.requests.get",
            side_effect=requests.ConnectionError("offline"),
        ),
        patch("weather_pipeline.ingest.time.sleep"),
    ):
        bronze_dir = ingest_all_stations(cfg, force_synthetic=False)

    df = read_bronze_dataset(bronze_dir)
    assert len(df) == 10
    assert set(df["source"]) == {"synthetic-fallback"}
    assert set(df["station_id"]) == {"CAI"}


def test_ingest_reraises_runtime_error_when_fallback_disabled(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, allow_fallback=False)
    with (
        patch(
            "weather_pipeline.ingest.requests.get",
            side_effect=requests.ConnectionError("offline"),
        ),
        patch("weather_pipeline.ingest.time.sleep"),
        pytest.raises(RuntimeError, match="Failed fetching CAI"),
    ):
        ingest_all_stations(cfg, force_synthetic=False)


def test_ingest_incremental_cache_skips_api_unless_forced(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, allow_fallback=False)
    mock_resp = MagicMock(status_code=200)
    dates = pd.date_range(cfg.start_date, cfg.end_date, freq="D").strftime("%Y-%m-%d").tolist()
    mock_resp.json.return_value = {
        "daily": {
            "time": dates,
            "temperature_2m_max": [25.0] * len(dates),
            "temperature_2m_min": [15.0] * len(dates),
            "temperature_2m_mean": [20.0] * len(dates),
            "precipitation_sum": [0.0] * len(dates),
            "wind_speed_10m_max": [12.0] * len(dates),
        }
    }
    with patch("weather_pipeline.ingest.requests.get", return_value=mock_resp) as mock_get:
        ingest_all_stations(cfg, force_synthetic=False, force=False)
        assert mock_get.call_count == 1
        # Second run should hit cache and skip HTTP call
        ingest_all_stations(cfg, force_synthetic=False, force=False)
        assert mock_get.call_count == 1
        # Forced run must re-fetch
        ingest_all_stations(cfg, force_synthetic=False, force=True)
        assert mock_get.call_count == 2


def test_synthetic_generator_is_reproducible() -> None:
    station = StationConfig("SYD", "Sydney", "Australia", -33.8688, 151.2093, region="Oceania")
    df1 = generate_synthetic_station(station, "2022-01-01", "2022-12-31", seed=99)
    df2 = generate_synthetic_station(station, "2022-01-01", "2022-12-31", seed=99)
    pd.testing.assert_frame_equal(df1, df2)


def test_ingest_fails_over_to_nasa_power_when_open_meteo_rate_limited(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, allow_fallback=False)
    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "600"})
    dates = pd.date_range(cfg.start_date, cfg.end_date, freq="D").strftime("%Y%m%d").tolist()
    nasa_resp = MagicMock(status_code=200)
    nasa_resp.json.return_value = {
        "properties": {
            "parameter": {
                "T2M_MAX": {d: 26.0 for d in dates},
                "T2M_MIN": {d: 14.0 for d in dates},
                "T2M": {d: 20.0 for d in dates},
                "PRECTOTCORR": {d: 0.0 for d in dates},
                "WS10M_MAX": {d: 5.0 for d in dates},
            }
        }
    }
    with patch("weather_pipeline.ingest.requests.get", side_effect=[resp_429, nasa_resp]):
        bronze_dir = ingest_all_stations(cfg, force_synthetic=False)
    df = read_bronze_dataset(bronze_dir)
    assert len(df) == len(dates)
    assert set(df["source"]) == {"nasa-power-merra2"}
    assert df["wind_max_kmh"].iloc[0] == pytest.approx(18.0)


def test_load_config_and_env_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEATHER_DATA_DIR", str(tmp_path / "custom_data"))
    monkeypatch.setenv("WEATHER_ALLOW_SYNTHETIC_FALLBACK", "false")
    cfg = load_config("configs/pipeline.yaml")
    assert len(cfg.stations) == 25
    assert cfg.paths.raw_dir == tmp_path / "custom_data" / "raw"
    assert cfg.paths.quarantine_dir == tmp_path / "custom_data" / "quarantine"
    assert cfg.allow_synthetic_fallback is False

    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nonexistent.yaml")
