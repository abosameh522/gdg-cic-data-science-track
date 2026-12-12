"""Command-line interface for running the Bronze -> Silver -> Gold weather pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from weather_pipeline.config import load_config
from weather_pipeline.ingest import ingest_all_stations
from weather_pipeline.logging_setup import configure_logging
from weather_pipeline.transform import build_silver_features, materialize_gold_marts
from weather_pipeline.validate import validate_and_clean

logger = logging.getLogger("weather_pipeline.cli")


def run_pipeline(config_path: str | Path, force_synthetic: bool = False) -> dict:
    """Execute end-to-end Bronze ingestion, validation, Silver enrichment, and Gold marts."""
    config = load_config(config_path)
    bronze_path = ingest_all_stations(config, force_synthetic=force_synthetic)

    raw_df = pd.read_parquet(bronze_path)
    cleaned_df, validation_report = validate_and_clean(raw_df, config.quality)
    silver_df = build_silver_features(cleaned_df, config.analytics)
    gold_summary = materialize_gold_marts(silver_df, config)

    summary = {
        "date_range": {"start": config.start_date, "end": config.end_date},
        "sources": raw_df["source"].value_counts().to_dict(),
        "validation": asdict(validation_report),
        "gold_metrics": gold_summary,
    }

    config.paths.report_path.parent.mkdir(parents=True, exist_ok=True)
    with config.paths.report_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logger.info("Pipeline completed successfully. Summary written to %s", config.paths.report_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-city Weather Time-Series Pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Run full Bronze -> Silver -> Gold pipeline")
    run_cmd.add_argument("--config", default="configs/pipeline.yaml", help="Path to YAML config")
    run_cmd.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic synthetic generator instead of Open-Meteo API",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    if args.command == "run":
        summary = run_pipeline(args.config, force_synthetic=args.synthetic)
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
