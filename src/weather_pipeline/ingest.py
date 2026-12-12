"""Bronze-layer ingestion from Open-Meteo Archive API with deterministic fallback."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from weather_pipeline.config import PipelineConfig, StationConfig

logger = logging.getLogger("weather_pipeline.ingest")

DAILY_VARIABLES = (
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
)


def _fetch_open_meteo_station(
    station: StationConfig,
    start_date: str,
    end_date: str,
    api_base_url: str,
    timeout_seconds: int,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Fetch daily historical weather for one station from Open-Meteo Archive API."""
    params = {
        "latitude": station.latitude,
        "longitude": station.longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": "UTC",
    }

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(api_base_url, params=params, timeout=timeout_seconds)
            response.raise_for_status()
            payload = response.json()
            daily = payload.get("daily")
            if not daily or "time" not in daily:
                raise ValueError(f"Malformed Open-Meteo payload for {station.station_id}")

            df = pd.DataFrame(
                {
                    "station_id": station.station_id,
                    "city": station.city,
                    "country": station.country,
                    "latitude": station.latitude,
                    "longitude": station.longitude,
                    "obs_date": daily["time"],
                    "temp_max_c": daily["temperature_2m_max"],
                    "temp_min_c": daily["temperature_2m_min"],
                    "temp_mean_c": daily["temperature_2m_mean"],
                    "precip_mm": daily["precipitation_sum"],
                    "wind_max_kmh": daily["wind_speed_10m_max"],
                    "source": "open-meteo",
                }
            )
            return df
        except (requests.RequestException, ValueError, KeyError) as exc:
            last_exc = exc
            if attempt < max_retries:
                backoff = 1.5 * attempt
                logger.warning(
                    "Open-Meteo request failed for %s (attempt %d/%d): %s; retrying in %.1fs",
                    station.station_id,
                    attempt,
                    max_retries,
                    exc,
                    backoff,
                )
                time.sleep(backoff)

    raise RuntimeError(f"Failed fetching {station.station_id} after {max_retries} attempts") from last_exc


def generate_synthetic_station(
    station: StationConfig,
    start_date: str,
    end_date: str,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic multi-year meteorological series with seasonal cycles and sensor noise."""
    rng = np.random.default_rng(seed + abs(hash(station.station_id)) % 10_000)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(dates)
    doy = dates.day_of_year.to_numpy(dtype=float)

    # Hemisphere-aware seasonal temperature profile based on latitude
    lat_abs = abs(station.latitude)
    base_temp = 27.0 - 0.36 * lat_abs
    amplitude = 4.0 + 0.18 * lat_abs
    phase = 200.0 if station.latitude >= 0 else 20.0
    warming_trend = np.linspace(0.0, 0.45, n)

    seasonal = base_temp + amplitude * np.cos(2.0 * np.pi * (doy - phase) / 365.25) + warming_trend
    # AR(1) weather persistence
    noise = np.zeros(n)
    for idx in range(1, n):
        noise[idx] = 0.65 * noise[idx - 1] + rng.normal(0.0, 2.2)

    temp_mean = seasonal + noise
    diurnal_spread = rng.uniform(5.5, 11.5, size=n)
    temp_max = temp_mean + 0.55 * diurnal_spread
    temp_min = temp_mean - 0.45 * diurnal_spread

    # Zero-inflated precipitation
    rain_prob = np.clip(0.12 + 0.005 * lat_abs, 0.08, 0.45)
    is_rain = rng.random(n) < rain_prob
    precip = np.where(is_rain, rng.gamma(shape=1.4, scale=6.5, size=n), 0.0)
    wind = np.clip(rng.gamma(shape=3.2, scale=6.0, size=n), 1.0, 120.0)

    # Inject small realistic sensor dropout (~0.3%)
    dropout_mask = rng.random(n) < 0.003
    temp_mean = np.where(dropout_mask, np.nan, np.round(temp_mean, 2))
    temp_max = np.round(temp_max, 2)
    temp_min = np.round(temp_min, 2)

    return pd.DataFrame(
        {
            "station_id": station.station_id,
            "city": station.city,
            "country": station.country,
            "latitude": station.latitude,
            "longitude": station.longitude,
            "obs_date": dates.strftime("%Y-%m-%d"),
            "temp_max_c": temp_max,
            "temp_min_c": temp_min,
            "temp_mean_c": temp_mean,
            "precip_mm": np.round(precip, 2),
            "wind_max_kmh": np.round(wind, 2),
            "source": "synthetic-fallback",
        }
    )


def ingest_all_stations(config: PipelineConfig, force_synthetic: bool = False) -> Path:
    """Ingest raw daily weather data for all configured stations into Bronze Parquet."""
    config.paths.raw_dir.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []

    for station in config.stations:
        if force_synthetic:
            df = generate_synthetic_station(
                station, config.start_date, config.end_date, seed=config.random_seed
            )
            logger.info("Generated synthetic Bronze series for %s (%d rows)", station.station_id, len(df))
        else:
            try:
                df = _fetch_open_meteo_station(
                    station=station,
                    start_date=config.start_date,
                    end_date=config.end_date,
                    api_base_url=config.api_base_url,
                    timeout_seconds=config.request_timeout_seconds,
                )
                logger.info("Fetched Open-Meteo Bronze series for %s (%d rows)", station.station_id, len(df))
            except (requests.RequestException, ValueError, KeyError) as exc:
                if not config.allow_synthetic_fallback:
                    raise
                logger.warning(
                    "Falling back to deterministic synthetic generator for %s: %s",
                    station.station_id,
                    exc,
                )
                df = generate_synthetic_station(
                    station, config.start_date, config.end_date, seed=config.random_seed
                )
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    output_path = config.paths.raw_dir / "bronze_weather_daily.parquet"
    combined.to_parquet(output_path, index=False)
    logger.info(
        "Wrote Bronze dataset to %s (%d total rows across %d stations)",
        output_path,
        len(combined),
        len(config.stations),
    )
    return output_path
