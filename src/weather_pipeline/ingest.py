"""Bronze-layer ingestion from Open-Meteo ERA5 Archive API with Hive partitioning and deterministic fallback."""

from __future__ import annotations

import hashlib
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


def deterministic_station_seed(base_seed: int, station_id: str) -> int:
    """Derive a cross-process deterministic RNG seed using SHA-256."""
    digest = hashlib.sha256(f"{base_seed}:{station_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**32 - 1)


NASA_POWER_BASE_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"


def _fetch_nasa_power_station(
    station: StationConfig,
    start_date: str,
    end_date: str,
    timeout_seconds: int = 45,
) -> pd.DataFrame:
    """Fetch daily historical MERRA-2 reanalysis weather from NASA POWER API (secondary real source)."""
    params = {
        "parameters": "T2M_MAX,T2M_MIN,T2M,PRECTOTCORR,WS10M_MAX",
        "community": "RE",
        "longitude": station.longitude,
        "latitude": station.latitude,
        "start": start_date.replace("-", ""),
        "end": end_date.replace("-", ""),
        "format": "JSON",
    }
    response = requests.get(NASA_POWER_BASE_URL, params=params, timeout=max(timeout_seconds, 45))
    response.raise_for_status()
    payload = response.json()
    props = payload.get("properties", {}).get("parameter")
    if not props or "T2M" not in props:
        raise ValueError(f"Malformed NASA POWER payload for {station.station_id}")

    date_keys = sorted(props["T2M"].keys())

    def _clean(series_map: dict[str, float], scale: float = 1.0) -> list[float]:
        out: list[float] = []
        for k in date_keys:
            val = float(series_map[k])
            out.append(float("nan") if val <= -900.0 else round(val * scale, 2))
        return out

    obs_dates = [f"{k[:4]}-{k[4:6]}-{k[6:8]}" for k in date_keys]
    return pd.DataFrame(
        {
            "station_id": station.station_id,
            "city": station.city,
            "country": station.country,
            "region": station.region,
            "latitude": station.latitude,
            "longitude": station.longitude,
            "obs_date": obs_dates,
            "temp_max_c": _clean(props["T2M_MAX"]),
            "temp_min_c": _clean(props["T2M_MIN"]),
            "temp_mean_c": _clean(props["T2M"]),
            "precip_mm": _clean(props["PRECTOTCORR"]),
            "wind_max_kmh": _clean(props["WS10M_MAX"], scale=3.6),
            "source": "nasa-power-merra2",
        }
    )


def _fetch_open_meteo_station(
    station: StationConfig,
    start_date: str,
    end_date: str,
    api_base_url: str,
    timeout_seconds: int,
    max_retries: int = 3,
) -> pd.DataFrame:
    """Fetch daily historical ERA5 weather for one station from Open-Meteo Archive API."""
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
            if response.status_code == 429:
                retry_after = float(response.headers.get("Retry-After", 5.0 * attempt))
                exc_429 = requests.HTTPError(
                    f"429 Too Many Requests (retry after {retry_after}s)",
                    response=response,
                )
                exc_429.retry_after = retry_after  # type: ignore[attr-defined]
                raise exc_429
            response.raise_for_status()
            payload = response.json()
            daily = payload.get("daily")
            if not daily or "time" not in daily:
                raise ValueError(f"Malformed Open-Meteo payload for {station.station_id}")

            return pd.DataFrame(
                {
                    "station_id": station.station_id,
                    "city": station.city,
                    "country": station.country,
                    "region": station.region,
                    "latitude": station.latitude,
                    "longitude": station.longitude,
                    "obs_date": daily["time"],
                    "temp_max_c": daily["temperature_2m_max"],
                    "temp_min_c": daily["temperature_2m_min"],
                    "temp_mean_c": daily["temperature_2m_mean"],
                    "precip_mm": daily["precipitation_sum"],
                    "wind_max_kmh": daily["wind_speed_10m_max"],
                    "source": "open-meteo-era5",
                }
            )
        except (requests.RequestException, ValueError, KeyError) as exc:
            last_exc = exc
            if attempt < max_retries:
                backoff = 1.5 * (2 ** (attempt - 1))
                retry_after = getattr(exc, "retry_after", None)
                if retry_after is not None and float(retry_after) > 90.0:
                    logger.warning(
                        "Open-Meteo hourly quota exhausted for %s (Retry-After=%.0fs); failing fast",
                        station.station_id,
                        float(retry_after),
                    )
                    break
                sleep_seconds = (
                    min(max(float(retry_after) + 1.0, backoff), 65.0)
                    if retry_after is not None
                    else backoff
                )
                logger.warning(
                    "Open-Meteo request failed for %s (attempt %d/%d): %s; retrying in %.1fs",
                    station.station_id,
                    attempt,
                    max_retries,
                    exc,
                    sleep_seconds,
                )
                time.sleep(sleep_seconds)

    raise RuntimeError(
        f"Failed fetching {station.station_id} after {max_retries} attempts"
    ) from last_exc


def generate_synthetic_station(
    station: StationConfig,
    start_date: str,
    end_date: str,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic multi-year meteorological series with seasonal cycles and sensor noise."""
    rng = np.random.default_rng(deterministic_station_seed(seed, station.station_id))
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n = len(dates)
    doy = dates.day_of_year.to_numpy(dtype=float)

    # Hemisphere-aware seasonal temperature profile based on latitude
    lat_abs = abs(station.latitude)
    base_temp = 27.0 - 0.36 * lat_abs
    amplitude = 4.0 + 0.18 * lat_abs
    phase = 200.0 if station.latitude >= 0 else 20.0
    warming_trend = np.linspace(0.0, 0.90, n)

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
            "region": station.region,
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


def _is_cache_valid(
    partition_file: Path,
    start_date: str,
    end_date: str,
    force_synthetic: bool,
) -> bool:
    """Return True if a cached station partition covers the requested date range and source mode."""
    if not partition_file.exists():
        return False
    try:
        cached = pd.read_parquet(partition_file, columns=["obs_date", "source"])
    except (OSError, ValueError, KeyError):
        return False
    if cached.empty:
        return False
    min_date = str(cached["obs_date"].min())[:10]
    max_date = str(cached["obs_date"].max())[:10]
    if min_date > start_date or max_date < end_date:
        return False
    sources = set(cached["source"].dropna().unique())
    if force_synthetic:
        return sources == {"synthetic-fallback"}
    return sources.issubset({"open-meteo-era5", "open-meteo", "nasa-power-merra2"}) and bool(sources)


def _write_station_partition(df: pd.DataFrame, bronze_dir: Path, station_id: str) -> Path:
    """Write a single station DataFrame as a Hive-partitioned Parquet file."""
    part_dir = bronze_dir / f"station_id={station_id}"
    part_dir.mkdir(parents=True, exist_ok=True)
    part_file = part_dir / "data.parquet"
    # Exclude partition key from file body so PyArrow/DuckDB Hive partitioning reads cleanly
    payload = df.drop(columns=["station_id"], errors="ignore")
    payload.to_parquet(part_file, index=False)
    return part_file


def read_bronze_dataset(bronze_path: Path) -> pd.DataFrame:
    """Read Hive-partitioned Bronze directory or legacy single Parquet file into a DataFrame."""
    df = pd.read_parquet(bronze_path)
    if "station_id" in df.columns:
        df["station_id"] = df["station_id"].astype(str)
    if "region" not in df.columns:
        df["region"] = "Global"
    return df


def ingest_all_stations(
    config: PipelineConfig,
    force_synthetic: bool = False,
    force: bool = False,
) -> Path:
    """Ingest raw daily weather for all configured stations into Hive-partitioned Bronze Parquet."""
    bronze_dir = config.paths.raw_dir / "bronze"
    bronze_dir.mkdir(parents=True, exist_ok=True)

    fetched_count = 0
    cached_count = 0
    synthetic_count = 0
    total_rows = 0

    for idx, station in enumerate(config.stations):
        part_file = bronze_dir / f"station_id={station.station_id}" / "data.parquet"
        if not force and _is_cache_valid(
            part_file, config.start_date, config.end_date, force_synthetic=force_synthetic
        ):
            cached_df = pd.read_parquet(part_file, columns=["obs_date"])
            cached_count += 1
            total_rows += len(cached_df)
            logger.info(
                "Using cached Bronze partition for %s (%d rows)", station.station_id, len(cached_df)
            )
            continue

        if force_synthetic:
            df = generate_synthetic_station(
                station, config.start_date, config.end_date, seed=config.random_seed
            )
            synthetic_count += 1
            logger.info(
                "Generated synthetic Bronze partition for %s (%d rows)", station.station_id, len(df)
            )
        else:
            if fetched_count > 0 and config.rate_limit_seconds > 0:
                time.sleep(config.rate_limit_seconds)
            try:
                df = _fetch_open_meteo_station(
                    station=station,
                    start_date=config.start_date,
                    end_date=config.end_date,
                    api_base_url=config.api_base_url,
                    timeout_seconds=config.request_timeout_seconds,
                    max_retries=config.max_retries,
                )
                fetched_count += 1
                logger.info(
                    "[%d/%d] Fetched Open-Meteo ERA5 for %s (%s, %d rows)",
                    idx + 1,
                    len(config.stations),
                    station.station_id,
                    station.city,
                    len(df),
                )
            except (requests.RequestException, ValueError, KeyError, RuntimeError) as exc:
                logger.warning(
                    "Open-Meteo unavailable for %s (%s); trying NASA POWER MERRA-2 archive",
                    station.station_id,
                    exc,
                )
                try:
                    df = _fetch_nasa_power_station(
                        station=station,
                        start_date=config.start_date,
                        end_date=config.end_date,
                        timeout_seconds=config.request_timeout_seconds,
                    )
                    fetched_count += 1
                    logger.info(
                        "[%d/%d] Fetched NASA POWER MERRA-2 for %s (%s, %d rows)",
                        idx + 1,
                        len(config.stations),
                        station.station_id,
                        station.city,
                        len(df),
                    )
                except (requests.RequestException, ValueError, KeyError, RuntimeError) as nasa_exc:
                    if not config.allow_synthetic_fallback:
                        raise exc from nasa_exc
                    logger.warning(
                        "Falling back to deterministic synthetic generator for %s: %s",
                        station.station_id,
                        nasa_exc,
                    )
                    df = generate_synthetic_station(
                        station, config.start_date, config.end_date, seed=config.random_seed
                    )
                    synthetic_count += 1

        _write_station_partition(df, bronze_dir, station.station_id)
        total_rows += len(df)

    logger.info(
        "Bronze ingestion ready at %s (%d rows across %d stations; fetched=%d, cached=%d, synthetic=%d)",
        bronze_dir,
        total_rows,
        len(config.stations),
        fetched_count,
        cached_count,
        synthetic_count,
    )
    return bronze_dir
