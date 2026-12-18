"""Command-line interface for running the Bronze -> Silver -> Gold climate lakehouse pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

from weather_pipeline.benchmark import run_engine_benchmark
from weather_pipeline.config import load_config
from weather_pipeline.ingest import ingest_all_stations, read_bronze_dataset
from weather_pipeline.logging_setup import configure_logging
from weather_pipeline.transform import build_silver_features, materialize_gold_marts
from weather_pipeline.validate import validate_and_clean
from weather_pipeline.visualize import generate_all_charts

logger = logging.getLogger("weather_pipeline.cli")


def run_pipeline(
    config_path: str | Path,
    force_synthetic: bool = False,
    force_fetch: bool = False,
    engine: str = "duckdb",
    with_benchmark: bool = False,
    with_charts: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end Bronze ingestion, validation/quarantine, Silver enrichment, and Gold marts."""
    config = load_config(config_path)
    bronze_dir = ingest_all_stations(
        config, force_synthetic=force_synthetic, force=force_fetch
    )

    raw_df = read_bronze_dataset(bronze_dir)
    quarantine_path = config.paths.quarantine_dir / "rejected_weather.parquet"
    cleaned_df, validation_report = validate_and_clean(
        raw_df, config.quality, quarantine_path=quarantine_path
    )
    silver_df = build_silver_features(cleaned_df, config.analytics, engine=engine)
    gold_summary = materialize_gold_marts(silver_df, config)

    summary: dict[str, Any] = {
        "engine": engine,
        "date_range": {"start": config.start_date, "end": config.end_date},
        "sources": {str(k): int(v) for k, v in raw_df["source"].value_counts().items()},
        "validation": asdict(validation_report),
        "gold_metrics": gold_summary,
    }

    if with_benchmark:
        summary["benchmark"] = run_engine_benchmark(config_path, config=config)

    if with_charts:
        charts = generate_all_charts(config, benchmark=summary.get("benchmark"))
        summary["charts"] = [str(p) for p in charts]

    config.paths.report_path.parent.mkdir(parents=True, exist_ok=True)
    with config.paths.report_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logger.info("Pipeline completed successfully. Summary written to %s", config.paths.report_path)
    return summary


def run_report(config_path: str | Path, include_benchmark: bool = True) -> dict[str, Any]:
    """Run engine benchmark (optional), regenerate all 4 charts, and update pipeline_summary.json."""
    config = load_config(config_path)
    summary: dict[str, Any] = {}
    if config.paths.report_path.exists():
        with config.paths.report_path.open("r", encoding="utf-8") as fh:
            summary = json.load(fh)

    if include_benchmark:
        summary["benchmark"] = run_engine_benchmark(config_path, config=config)

    charts = generate_all_charts(config, benchmark=summary.get("benchmark"))
    summary["charts"] = [str(p) for p in charts]

    config.paths.report_path.parent.mkdir(parents=True, exist_ok=True)
    with config.paths.report_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logger.info("Report and charts updated. Summary written to %s", config.paths.report_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Climate & Meteorological Lakehouse Pipeline CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="Run full Bronze -> Silver -> Gold pipeline")
    run_cmd.add_argument("--config", default="configs/pipeline.yaml", help="Path to YAML config")
    run_cmd.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic synthetic generator instead of Open-Meteo API",
    )
    run_cmd.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch Bronze partitions even if cached data exists",
    )
    run_cmd.add_argument(
        "--engine",
        choices=("duckdb", "pandas"),
        default="duckdb",
        help="Silver transformation engine (default: duckdb)",
    )
    run_cmd.add_argument(
        "--benchmark",
        action="store_true",
        help="Run DuckDB vs Pandas benchmark after materializing Gold marts",
    )
    run_cmd.add_argument(
        "--charts",
        action="store_true",
        help="Generate publication-grade PNG charts in docs/images/",
    )

    bench_cmd = sub.add_parser("benchmark", help="Benchmark DuckDB SQL vs Pandas on Bronze data")
    bench_cmd.add_argument("--config", default="configs/pipeline.yaml", help="Path to YAML config")
    bench_cmd.add_argument("--repeats", type=int, default=2, help="Number of runs per engine")

    report_cmd = sub.add_parser("report", help="Run benchmark and generate all 4 PNG charts")
    report_cmd.add_argument("--config", default="configs/pipeline.yaml", help="Path to YAML config")
    report_cmd.add_argument(
        "--no-benchmark",
        action="store_true",
        help="Skip re-running benchmark and reuse existing report benchmark metrics",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    args = build_parser().parse_args(argv)
    if args.command == "run":
        summary = run_pipeline(
            args.config,
            force_synthetic=args.synthetic,
            force_fetch=args.force,
            engine=args.engine,
            with_benchmark=args.benchmark,
            with_charts=args.charts,
        )
        print(json.dumps(summary, indent=2))
    elif args.command == "benchmark":
        result = run_engine_benchmark(args.config, repeats=args.repeats)
        print(json.dumps(result, indent=2))
    elif args.command == "report":
        result = run_report(args.config, include_benchmark=not args.no_benchmark)
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
