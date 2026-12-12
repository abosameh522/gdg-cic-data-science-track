"""Data quality validation gates between Bronze and Silver layers."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from weather_pipeline.config import QualityConfig

logger = logging.getLogger("weather_pipeline.validate")

REQUIRED_COLUMNS: tuple[str, ...] = (
    "station_id",
    "city",
    "country",
    "latitude",
    "longitude",
    "obs_date",
    "temp_max_c",
    "temp_min_c",
    "temp_mean_c",
    "precip_mm",
    "wind_max_kmh",
)


@dataclass(frozen=True)
class ValidationReport:
    """Summary of data quality gate checks and quarantine counts."""

    total_rows: int
    duplicate_rows_dropped: int
    physical_violations_dropped: int
    null_rates: dict[str, float]
    passed: bool


class DataQualityError(ValueError):
    """Raised when a mandatory data quality contract fails."""


def validate_and_clean(df: pd.DataFrame, quality: QualityConfig) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate schema, check null rates, deduplicate keys, and enforce physical bounds."""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DataQualityError(f"Missing required columns: {missing_cols}")

    if df.empty:
        raise DataQualityError("Input DataFrame is empty.")

    cleaned = df.copy()
    cleaned["obs_date"] = pd.to_datetime(cleaned["obs_date"], errors="coerce")
    if cleaned["obs_date"].isna().any():
        bad_dates = int(cleaned["obs_date"].isna().sum())
        raise DataQualityError(f"Found {bad_dates} unparseable observation dates.")

    total_rows = len(cleaned)
    numeric_cols = ["temp_max_c", "temp_min_c", "temp_mean_c", "precip_mm", "wind_max_kmh"]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    null_rates = {col: round(float(cleaned[col].isna().mean()), 5) for col in numeric_cols}
    excessive_nulls = {c: r for c, r in null_rates.items() if r > quality.max_null_rate}
    if excessive_nulls:
        raise DataQualityError(
            f"Null rate exceeds threshold ({quality.max_null_rate:.2%}): {excessive_nulls}"
        )

    # Deduplicate primary key (station_id, obs_date)
    before_dedup = len(cleaned)
    cleaned = cleaned.sort_values(["station_id", "obs_date"]).drop_duplicates(
        subset=["station_id", "obs_date"], keep="last"
    )
    duplicates_dropped = before_dedup - len(cleaned)

    # Impute missing temp_mean_c from midpoint where min/max exist
    missing_mean = cleaned["temp_mean_c"].isna() & cleaned["temp_max_c"].notna() & cleaned["temp_min_c"].notna()
    cleaned.loc[missing_mean, "temp_mean_c"] = (
        cleaned.loc[missing_mean, "temp_max_c"] + cleaned.loc[missing_mean, "temp_min_c"]
    ) / 2.0

    # Physical bounds check
    valid_mask = (
        cleaned["temp_min_c"].between(quality.min_temp_c, quality.max_temp_c)
        & cleaned["temp_max_c"].between(quality.min_temp_c, quality.max_temp_c)
        & (cleaned["temp_min_c"] <= cleaned["temp_max_c"])
        & cleaned["precip_mm"].between(0.0, quality.max_precip_mm)
        & cleaned["wind_max_kmh"].between(0.0, quality.max_wind_kmh)
    )
    physical_violations = int((~valid_mask).sum())
    cleaned = cleaned.loc[valid_mask].reset_index(drop=True)

    report = ValidationReport(
        total_rows=total_rows,
        duplicate_rows_dropped=duplicates_dropped,
        physical_violations_dropped=physical_violations,
        null_rates=null_rates,
        passed=True,
    )
    logger.info(
        "Validation passed: total=%d, duplicates_dropped=%d, physical_violations_dropped=%d",
        report.total_rows,
        report.duplicate_rows_dropped,
        report.physical_violations_dropped,
    )
    return cleaned, report
