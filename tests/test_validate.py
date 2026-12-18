"""Unit tests for data quality validation gates and Quarantine Parquet sink."""

from __future__ import annotations

from pathlib import Path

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


def test_validate_deduplicates_primary_key_and_quarantines(tmp_path: Path) -> None:
    q_path = tmp_path / "quarantine" / "rejected_weather.parquet"
    cleaned, report = validate_and_clean(_sample_df(), _sample_quality(), quarantine_path=q_path)
    assert len(cleaned) == 2
    assert report.valid_rows == 2
    assert report.duplicate_rows_dropped == 1
    assert report.quarantined_rows == 1
    assert report.passed is True
    assert q_path.exists()

    q_df = pd.read_parquet(q_path)
    assert len(q_df) == 1
    assert q_df.loc[0, "rejection_reason"] == "duplicate_station_date"
    assert "quarantined_at_utc" in q_df.columns


def test_validate_drops_physical_violations_with_explicit_reasons(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "station_id": ["CAI"] * 6,
            "city": ["Cairo"] * 6,
            "country": ["Egypt"] * 6,
            "latitude": [30.04] * 6,
            "longitude": [31.23] * 6,
            "obs_date": pd.date_range("2024-01-01", periods=6, freq="D").strftime("%Y-%m-%d"),
            "temp_max_c": [22.0, 20.0, 95.0, 25.0, 25.0, 25.0],
            "temp_min_c": [12.0, 35.0, 10.0, 15.0, 15.0, 15.0],
            "temp_mean_c": [17.0, 27.5, 50.0, 20.0, 20.0, 20.0],
            "precip_mm": [0.0, 0.0, 0.0, -5.0, 0.0, None],
            "wind_max_kmh": [15.0, 15.0, 15.0, 15.0, 400.0, 15.0],
        }
    )
    q_path = tmp_path / "rejected.parquet"
    cleaned, report = validate_and_clean(df, _sample_quality(), quarantine_path=q_path)
    assert len(cleaned) == 1
    assert report.physical_violations_dropped == 5
    q_df = pd.read_parquet(q_path)
    assert set(q_df["rejection_reason"]) == {
        "temp_min_gt_temp_max",
        "temp_out_of_bounds",
        "precip_out_of_bounds",
        "wind_out_of_bounds",
        "missing_required_metric",
    }


def test_validate_imputes_missing_temp_mean() -> None:
    df = _sample_df().iloc[:2].copy()
    cleaned, report = validate_and_clean(df, _sample_quality())
    assert len(cleaned) == 2
    assert cleaned.loc[1, "temp_mean_c"] == pytest.approx(19.0)
    assert report.physical_violations_dropped == 0


def test_validate_writes_empty_quarantine_parquet_when_clean(tmp_path: Path) -> None:
    df = _sample_df().iloc[:2].copy()
    q_path = tmp_path / "rejected_empty.parquet"
    _, report = validate_and_clean(df, _sample_quality(), quarantine_path=q_path)
    assert report.quarantined_rows == 0
    assert q_path.exists()
    q_df = pd.read_parquet(q_path)
    assert len(q_df) == 0
    assert "rejection_reason" in q_df.columns


def test_validate_raises_on_missing_columns() -> None:
    df = _sample_df().drop(columns=["precip_mm"])
    with pytest.raises(DataQualityError, match="Missing required columns"):
        validate_and_clean(df, _sample_quality())


def test_validate_raises_on_empty_dataframe() -> None:
    df = _sample_df().iloc[0:0].copy()
    with pytest.raises(DataQualityError, match="empty"):
        validate_and_clean(df, _sample_quality())


def test_validate_raises_on_unparseable_dates() -> None:
    df = _sample_df().iloc[:2].copy()
    df.loc[0, "obs_date"] = "not-a-date"
    with pytest.raises(DataQualityError, match="unparseable observation dates"):
        validate_and_clean(df, _sample_quality())


def test_validate_raises_on_excessive_nulls() -> None:
    df = _sample_df().iloc[:2].copy()
    df["precip_mm"] = [None, None]
    with pytest.raises(DataQualityError, match="Null rate exceeds threshold"):
        validate_and_clean(df, _sample_quality())
