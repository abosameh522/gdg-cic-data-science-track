#!/usr/bin/env python3
"""Standalone Bronze ingestion script to fetch multi-city historical weather data."""

from __future__ import annotations

import argparse

from weather_pipeline.config import load_config
from weather_pipeline.ingest import ingest_all_stations
from weather_pipeline.logging_setup import configure_logging


def main() -> int:
    configure_logging()
    parser = argparse.ArgumentParser(description="Fetch raw daily weather data into Bronze Parquet.")
    parser.add_argument("--config", default="configs/pipeline.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate deterministic synthetic data instead of calling Open-Meteo.",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    output_path = ingest_all_stations(config, force_synthetic=args.synthetic)
    print(f"Bronze dataset ready at: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
