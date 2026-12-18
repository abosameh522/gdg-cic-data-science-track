"""Data quality validation gates and Quarantine Parquet sink between Bronze and Silver layers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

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
    valid_rows: int
    duplicate_rows_dropped: int
    physical_violations_dropped: int
    quarantined_rows: int
    null_rates: dict[str, float]
    passed: bool
    quarantine_path: str | None = None


class DataQualityError(ValueError):
    """Raised when a mandatory data quality contract fails."""


def _classify_physical_violation(df: pd.DataFrame, quality: QualityConfig) -> pd.Series:
    """Assign an explicit rejection_reason string for every physically invalid row."""
    reasons = pd.Series("", index=df.index, dtype="object")

    missing_mask = (
        df["temp_min_c"].isna()
        | df["temp_max_c"].isna()
        | df["temp_mean_c"].isna()
        | df["precip_mm"].isna()
        | df["wind_max_kmh"].isna()
    )
    inverted_temp = df["temp_min_c"] > df["temp_max_c"]
    temp_oob = (~df["temp_min_c"].between(quality.min_temp_c, quality.max_temp_c)) | (
        ~df["temp_max_c"].between(quality.min_temp_c, quality.max_temp_c)
    )
    precip_oob = ~df["precip_mm"].between(0.0, quality.max_precip_mm)
    wind_oob = ~df["wind_max_kmh"].between(0.0, quality.max_wind_kmh)

    reasons = reasons.mask(wind_oob, "wind_out_of_bounds")
    reasons = reasons.mask(precip_oob, "precip_out_of_bounds")
    reasons = reasons.mask(temp_oob, "temp_out_of_bounds")
    reasons = reasons.mask(inverted_temp, "temp_min_gt_temp_max")
    reasons = reasons.mask(missing_mask, "missing_required_metric")
    return reasons


def validate_and_clean(
    df: pd.DataFrame,
    quality: QualityConfig,
    quarantine_path: Path | None = None,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate schema, check null rates, deduplicate keys, enforce physical bounds, and quarantine rejects."""
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DataQualityError(f"Missing required columns: {missing_cols}")

    if df.empty:
        raise DataQualityError("Input DataFrame is empty.")

    cleaned = df.copy()
    cleaned["station_id"] = cleaned["station_id"].astype(str)
    if "region" not in cleaned.columns:
        cleaned["region"] = "Global"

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

    quarantine_frames: list[pd.DataFrame] = []

    # Deduplicate primary key (station_id, obs_date) — quarantine dropped duplicates
    cleaned = cleaned.sort_values(["station_id", "obs_date"]).reset_index(drop=True)
    dup_mask = cleaned.duplicated(subset=["station_id", "obs_date"], keep="last")
    duplicates_dropped = int(dup_mask.sum())
    if duplicates_dropped > 0:
        dup_rows = cleaned.loc[dup_mask].copy()
        dup_rows["rejection_reason"] = "duplicate_station_date"
        quarantine_frames.append(dup_rows)
        cleaned = cleaned.loc[~dup_mask].reset_index(drop=True)

    # Impute missing temp_mean_c from midpoint where min/max exist
    missing_mean = (
        cleaned["temp_mean_c"].isna()
        & cleaned["temp_max_c"].notna()
        & cleaned["temp_min_c"].notna()
    )
    cleaned.loc[missing_mean, "temp_mean_c"] = (
        cleaned.loc[missing_mean, "temp_max_c"] + cleaned.loc[missing_mean, "temp_min_c"]
    ) / 2.0

    # Physical bounds check — quarantine violating rows with explicit reason
    valid_mask = (
        cleaned["temp_min_c"].between(quality.min_temp_c, quality.max_temp_c)
        & cleaned["temp_max_c"].between(quality.min_temp_c, quality.max_temp_c)
        & cleaned["temp_mean_c"].notna()
        & (cleaned["temp_min_c"] <= cleaned["temp_max_c"])
        & cleaned["precip_mm"].between(0.0, quality.max_precip_mm)
        & cleaned["wind_max_kmh"].between(0.0, quality.max_wind_kmh)
    )
    physical_violations = int((~valid_mask).sum())
    if physical_violations > 0:
        viol_rows = cleaned.loc[~valid_mask].copy()
        viol_rows["rejection_reason"] = _classify_physical_violation(viol_rows, quality)
        quarantine_frames.append(viol_rows)

    cleaned = cleaned.loc[valid_mask].reset_index(drop=True)

    quarantined_rows = duplicates_dropped + physical_violations
    written_quarantine: str | None = None
    if quarantine_path is not None:
        quarantine_path.parent.mkdir(parents=True, exist_ok=True)
        if quarantine_frames:
            quarantined_df = pd.concat(quarantine_frames, ignore_index=True)
        else:
            quarantined_df = cleaned.iloc[0:0].copy()
            quarantined_df["rejection_reason"] = pd.Series(dtype="object")
        quarantined_df["quarantined_at_utc"] = datetime.now(UTC).isoformat()
        quarantined_df.to_parquet(quarantine_path, index=False)
        written_quarantine = str(quarantine_path)

    report = ValidationReport(
        total_rows=total_rows,
        valid_rows=len(cleaned),
        duplicate_rows_dropped=duplicates_dropped,
        physical_violations_dropped=physical_violations,
        quarantined_rows=quarantined_rows,
        null_rates=null_rates,
        passed=True,
        quarantine_path=written_quarantine,
    )
    logger.info(
        "Validation passed: total=%d, valid=%d, duplicates_dropped=%d, physical_violations_dropped=%d",
        report.total_rows,
        report.valid_rows,
        report.duplicate_rows_dropped,
        report.physical_violations_dropped,
    )
    return cleaned, report
