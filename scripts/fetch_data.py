#!/usr/bin/env python3
"""Standalone Bronze ingestion script to fetch multi-city historical ERA5 weather data."""

from __future__ import annotations

import argparse

from weather_pipeline.config import load_config
from weather_pipeline.ingest import ingest_all_stations
from weather_pipeline.logging_setup import configure_logging


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Fetch raw daily ERA5 weather data into Hive-partitioned Bronze Parquet."
    )
    parser.add_argument("--config", default="configs/pipeline.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate deterministic synthetic data instead of calling Open-Meteo.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch all stations even if valid cached Bronze partitions already exist.",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    output_path = ingest_all_stations(
        config, force_synthetic=args.synthetic, force=args.force
    )
    print(f"Bronze Hive-partitioned dataset ready at: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
