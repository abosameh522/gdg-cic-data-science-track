"""Typed configuration loader for the weather time-series pipeline."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class StationConfig:
    """Metadata for a single meteorological observation station."""

    station_id: str
    city: str
    country: str
    latitude: float
    longitude: float
    region: str = "Global"


@dataclass(frozen=True)
class QualityConfig:
    """Physical bounds and completeness thresholds for data quality gates."""

    max_null_rate: float
    min_temp_c: float
    max_temp_c: float
    max_precip_mm: float
    max_wind_kmh: float


@dataclass(frozen=True)
class AnalyticsConfig:
    """Parameters governing anomaly detection, LOYO climatology, and extreme indices."""

    rolling_window_days: int
    anomaly_zscore_threshold: float
    heatwave_percentile: float
    heatwave_min_consecutive_days: int
    doy_window_days: int = 7
    tx90p_percentile: float = 0.90
    dry_day_precip_mm: float = 1.0


@dataclass(frozen=True)
class PathsConfig:
    """Filesystem layout for Bronze/Silver/Gold/Quarantine layers and reports."""

    raw_dir: Path
    silver_dir: Path
    gold_dir: Path
    duckdb_path: Path
    report_path: Path
    quarantine_dir: Path = Path("data/quarantine")
    charts_dir: Path = Path("docs/images")


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level pipeline configuration."""

    start_date: str
    end_date: str
    api_base_url: str
    request_timeout_seconds: int
    allow_synthetic_fallback: bool
    random_seed: int
    paths: PathsConfig
    quality: QualityConfig
    analytics: AnalyticsConfig
    stations: tuple[StationConfig, ...]
    rate_limit_seconds: float = 0.35
    max_retries: int = 3


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_config(config_path: str | Path) -> PipelineConfig:
    """Load and validate pipeline configuration from YAML with optional env overrides."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    pipe = raw["pipeline"]
    paths_raw = raw["paths"]
    qual = raw["quality"]
    ana = raw["analytics"]

    base_data_dir = os.getenv("WEATHER_DATA_DIR")
    if base_data_dir:
        base = Path(base_data_dir)
        paths = PathsConfig(
            raw_dir=base / "raw",
            silver_dir=base / "silver",
            gold_dir=base / "gold",
            quarantine_dir=base / "quarantine",
            duckdb_path=base / "gold" / "weather_analytics.duckdb",
            report_path=Path(paths_raw["report_path"]),
            charts_dir=Path(paths_raw.get("charts_dir", "docs/images")),
        )
    else:
        paths = PathsConfig(
            raw_dir=Path(paths_raw["raw_dir"]),
            silver_dir=Path(paths_raw["silver_dir"]),
            gold_dir=Path(paths_raw["gold_dir"]),
            quarantine_dir=Path(paths_raw.get("quarantine_dir", "data/quarantine")),
            duckdb_path=Path(paths_raw["duckdb_path"]),
            report_path=Path(paths_raw["report_path"]),
            charts_dir=Path(paths_raw.get("charts_dir", "docs/images")),
        )

    fallback_env = os.getenv("WEATHER_ALLOW_SYNTHETIC_FALLBACK")
    allow_fallback = (
        _parse_bool(fallback_env)
        if fallback_env is not None
        else bool(pipe.get("allow_synthetic_fallback", True))
    )

    stations = tuple(
        StationConfig(
            station_id=s["station_id"],
            city=s["city"],
            country=s["country"],
            latitude=float(s["latitude"]),
            longitude=float(s["longitude"]),
            region=str(s.get("region", "Global")),
        )
        for s in raw["stations"]
    )
    if not stations:
        raise ValueError("Configuration must define at least one station.")

    return PipelineConfig(
        start_date=str(pipe["start_date"]),
        end_date=str(pipe["end_date"]),
        api_base_url=str(pipe["api_base_url"]),
        request_timeout_seconds=int(pipe.get("request_timeout_seconds", 30)),
        rate_limit_seconds=float(pipe.get("rate_limit_seconds", 0.35)),
        max_retries=int(pipe.get("max_retries", 3)),
        allow_synthetic_fallback=allow_fallback,
        random_seed=int(pipe.get("random_seed", 42)),
        paths=paths,
        quality=QualityConfig(
            max_null_rate=float(qual["max_null_rate"]),
            min_temp_c=float(qual["min_temp_c"]),
            max_temp_c=float(qual["max_temp_c"]),
            max_precip_mm=float(qual["max_precip_mm"]),
            max_wind_kmh=float(qual["max_wind_kmh"]),
        ),
        analytics=AnalyticsConfig(
            rolling_window_days=int(ana["rolling_window_days"]),
            doy_window_days=int(ana.get("doy_window_days", 7)),
            anomaly_zscore_threshold=float(ana["anomaly_zscore_threshold"]),
            heatwave_percentile=float(ana["heatwave_percentile"]),
            heatwave_min_consecutive_days=int(ana["heatwave_min_consecutive_days"]),
            tx90p_percentile=float(ana.get("tx90p_percentile", 0.90)),
            dry_day_precip_mm=float(ana.get("dry_day_precip_mm", 1.0)),
        ),
        stations=stations,
    )
