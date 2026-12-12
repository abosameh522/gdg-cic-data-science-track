"""Unit tests for data quality validation gates."""

from __future__ import annotations

import pandas as pd
import pytest

from weather_pipeline.config import QualityConfig
from weather_pipeline.validate import DataQualityError, validate_and_clean


def _sample_quality() -> QualityConfig:
    return QualityConfig(
        max_null_rate=0.5,
        min_temp_c=-60.0,
        max_temp_c=60.0,
        max_precip_mm=500.0,
        max_wind_kmh=250.0,
    )


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": ["CAI", "CAI", "CAI"],
            "city": ["Cairo", "Cairo", "Cairo"],
            "country": ["Egypt", "Egypt", "Egypt"],
            "latitude": [30.04, 30.04, 30.04],
            "longitude": [31.23, 31.23, 31.23],
            "obs_date": ["2024-01-01", "2024-01-02", "2024-01-02"],
            "temp_max_c": [22.0, 24.0, 25.0],
            "temp_min_c": [12.0, 14.0, 15.0],
            "temp_mean_c": [17.0, None, 20.0],
            "precip_mm": [0.0, 1.2, 0.5],
            "wind_max_kmh": [15.0, 18.0, 19.0],
        }
    )


def test_validate_deduplicates_primary_key() -> None:
    cleaned, report = validate_and_clean(_sample_df(), _sample_quality())
    assert len(cleaned) == 2
    assert report.duplicate_rows_dropped == 1
    assert report.passed is True


def test_validate_drops_physical_violations() -> None:
    df = _sample_df().iloc[:2].copy()
    # min > max violates physical bounds
    df.loc[1, "temp_min_c"] = 35.0
    df.loc[1, "temp_max_c"] = 20.0
    cleaned, report = validate_and_clean(df, _sample_quality())
    assert len(cleaned) == 1
    assert report.physical_violations_dropped == 1


def test_validate_raises_on_missing_columns() -> None:
    df = _sample_df().drop(columns=["precip_mm"])
    with pytest.raises(DataQualityError, match="Missing required columns"):
        validate_and_clean(df, _sample_quality())


def test_validate_raises_on_excessive_nulls() -> None:
    df = _sample_df().iloc[:2].copy()
    df["precip_mm"] = [None, None]
    with pytest.raises(DataQualityError, match="Null rate exceeds threshold"):
        validate_and_clean(df, _sample_quality())
