"""Publication-grade climate and benchmark visualizations saved to docs/images/."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from weather_pipeline.config import PipelineConfig

logger = logging.getLogger("weather_pipeline.visualize")

REGION_COLORS: dict[str, str] = {
    "MENA": "#d95f02",
    "Europe": "#1b9e77",
    "North America": "#7570b3",
    "Asia": "#e7298a",
    "Africa": "#66a61e",
    "South America": "#e6ab02",
    "Oceania": "#1f78b4",
    "Global": "#4d4d4d",
}


def _significance_stars(p_value: float) -> str:
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def plot_global_warming_trends(trends_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot ranked 30-year OLS warming rates (°C/decade) across all cities with p-value markers."""
    df = trends_df.sort_values("warming_rate_c_per_decade", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(11, 8.5), dpi=200)
    y_pos = np.arange(len(df))
    colors = [REGION_COLORS.get(r, "#4d4d4d") for r in df["region"]]

    ax.barh(y_pos, df["warming_rate_c_per_decade"], color=colors, height=0.68, alpha=0.9)
    ax.axvline(0.0, color="#333333", linewidth=0.9)

    global_mean = float(df["warming_rate_c_per_decade"].mean())
    ax.axvline(
        global_mean,
        color="#b2182b",
        linestyle="--",
        linewidth=1.4,
        label=f"25-City Mean ({global_mean:+.2f} °C/decade)",
    )

    x_max = float(df["warming_rate_c_per_decade"].max())
    for idx, row in df.iterrows():
        val = float(row["warming_rate_c_per_decade"])
        stars = _significance_stars(float(row["p_value"]))
        offset = 0.012 if val >= 0 else -0.012
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            idx,
            f"{val:+.2f} ({stars})",
            va="center",
            ha=ha,
            fontsize=8.2,
            fontweight="bold" if stars != "ns" else "normal",
            color="#222222",
        )

    labels = [f"{r['city']} ({r['country']})" for _, r in df.iterrows()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("OLS Warming Rate (°C per decade, 1995–2024)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        "30-Year Surface Warming Rates Across 25 Global Cities (ERA5 Archive, 1995–2024)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlim(min(-0.08, float(df["warming_rate_c_per_decade"].min()) - 0.12), x_max + 0.16)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Region legend
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=REGION_COLORS[reg], label=reg)
        for reg in REGION_COLORS
        if reg in set(df["region"])
    ]
    line_handles, _ = ax.get_legend_handles_labels()
    ax.legend(
        handles=line_handles + handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor="#dddddd",
        fontsize=8.5,
    )

    fig.text(
        0.01,
        0.01,
        "Significance (two-sided OLS): *** p<0.001, ** p<0.01, * p<0.05, ns = not significant",
        fontsize=8,
        color="#555555",
    )
    plt.tight_layout(rect=(0, 0.025, 1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_heatwave_frequency_by_decade(trends_df: pd.DataFrame, output_path: Path) -> Path:
    """Plot decadal heatwave days comparison (1995-2004 vs 2005-2014 vs 2015-2024)."""
    df = trends_df.copy()
    df["delta_hw"] = df["heatwave_days_2015_2024"] - df["heatwave_days_1995_2004"]
    top = df.sort_values("heatwave_days_2015_2024", ascending=False).head(12).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 6.2), dpi=200, gridspec_kw={"width_ratios": [2.2, 1.0]}
    )

    x = np.arange(len(top))
    width = 0.26
    ax1.bar(x - width, top["heatwave_days_1995_2004"], width, label="1995–2004", color="#4575b4")
    ax1.bar(x, top["heatwave_days_2005_2014"], width, label="2005–2014", color="#fdae61")
    ax1.bar(x + width, top["heatwave_days_2015_2024"], width, label="2015–2024", color="#d73027")

    ax1.set_xticks(x)
    ax1.set_xticklabels(top["city"], rotation=35, ha="right", fontsize=9)
    ax1.set_ylabel("Heatwave Days (P95, >=3 consecutive days)", fontsize=10, fontweight="bold")
    ax1.set_title("Top 12 Cities by Recent-Decade Heatwave Days", fontsize=11.5, fontweight="bold")
    ax1.legend(frameon=True, facecolor="white")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Aggregate panel across all cities
    decades = ["1995–2004", "2005–2014", "2015–2024"]
    totals = [
        int(df["heatwave_days_1995_2004"].sum()),
        int(df["heatwave_days_2005_2014"].sum()),
        int(df["heatwave_days_2015_2024"].sum()),
    ]
    bars = ax2.bar(decades, totals, color=["#4575b4", "#fdae61", "#d73027"], width=0.55)
    for bar, val in zip(bars, totals, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(totals) * 0.02,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ratio = totals[2] / max(totals[0], 1)
    ax2.set_title(
        f"All {len(df)} Cities Total ({ratio:.2f}x since 1995–2004)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax2.set_ylabel("Total Heatwave Station-Days", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, max(totals) * 1.18)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Decadal Acceleration of Multi-Day Heatwave Frequency (ERA5, 1995–2024)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_cairo_warming_stripes_and_anomalies(
    annual_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot Ed Hawkins-style warming stripes + annual anomaly time series for Cairo & MENA."""
    cairo = annual_df[annual_df["station_id"] == "CAI"].sort_values("year")
    if cairo.empty:
        first_sid = str(annual_df["station_id"].iloc[0])
        cairo = annual_df[annual_df["station_id"] == first_sid].sort_values("year")
    city_name = str(cairo["city"].iloc[0])

    mena = (
        annual_df[annual_df["region"] == "MENA"]
        .groupby("year", as_index=False)["annual_temp_anomaly_c"]
        .mean()
        .sort_values("year")
    )

    years = cairo["year"].to_numpy(dtype=float)
    anoms = cairo["annual_temp_anomaly_c"].to_numpy(dtype=float)

    fig, (ax_stripe, ax_ts) = plt.subplots(
        2, 1, figsize=(11.5, 6.8), dpi=200, gridspec_kw={"height_ratios": [1.0, 2.4]}
    )

    # Top panel: Warming Stripes
    vmax = max(abs(float(np.min(anoms))), abs(float(np.max(anoms))), 0.8)
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = plt.get_cmap("RdBu_r")
    ax_stripe.imshow(
        anoms.reshape(1, -1),
        aspect="auto",
        cmap=cmap,
        norm=norm,
        extent=[years.min() - 0.5, years.max() + 0.5, 0, 1],
    )
    ax_stripe.set_yticks([])
    ax_stripe.set_xlim(years.min() - 0.5, years.max() + 0.5)
    ax_stripe.set_title(
        f"{city_name} Warming Stripes & Annual Temperature Anomalies (1995–2024 vs 30-Year Mean)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax_stripe.spines["top"].set_visible(False)
    ax_stripe.spines["right"].set_visible(False)
    ax_stripe.spines["left"].set_visible(False)

    # Bottom panel: Anomaly bars + OLS trend + MENA overlay
    bar_colors = ["#d73027" if a >= 0 else "#4575b4" for a in anoms]
    ax_ts.bar(years, anoms, color=bar_colors, width=0.72, alpha=0.82, label=f"{city_name} Anomaly")
    ax_ts.axhline(0.0, color="#333333", linewidth=0.9)

    if len(years) >= 3:
        reg = stats.linregress(years, anoms)
        trend_line = reg.intercept + reg.slope * years
        ax_ts.plot(
            years,
            trend_line,
            color="#111111",
            linewidth=2.2,
            linestyle="-",
            label=(
                f"{city_name} OLS Trend: {reg.slope * 10:+.2f} °C/decade "
                f"(p={reg.pvalue:.4f}, R²={reg.rvalue**2:.2f})"
            ),
        )

    if not mena.empty and len(mena) == len(years):
        ax_ts.plot(
            mena["year"].to_numpy(dtype=float),
            mena["annual_temp_anomaly_c"].to_numpy(dtype=float),
            color="#ff7f00",
            linewidth=1.8,
            linestyle="--",
            marker="o",
            markersize=3.5,
            label="MENA 5-City Mean Anomaly",
        )

    ax_ts.set_xlim(years.min() - 0.7, years.max() + 0.7)
    ax_ts.set_xlabel("Year", fontsize=10.5, fontweight="bold")
    ax_ts.set_ylabel("Annual Temperature Anomaly (°C)", fontsize=10.5, fontweight="bold")
    ax_ts.grid(axis="y", linestyle=":", alpha=0.5)
    ax_ts.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9)
    ax_ts.spines["top"].set_visible(False)
    ax_ts.spines["right"].set_visible(False)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def plot_engine_benchmark(benchmark: dict[str, Any], output_path: Path) -> Path:
    """Plot DuckDB SQL vs Pandas wall-clock time and peak RSS memory benchmark."""
    duck = benchmark["duckdb"]
    pd_res = benchmark["pandas"]
    n_rows = int(benchmark["dataset_rows"])
    speedup = float(benchmark["duckdb_speedup_x"])

    engines = ["DuckDB SQL\n(Vectorized CTEs)", "Pandas\n(DataFrame Ops)"]
    times = [float(duck["wall_time_seconds"]), float(pd_res["wall_time_seconds"])]
    mem = [float(duck["peak_rss_mb"]), float(pd_res["peak_rss_mb"])]
    colors = ["#1b9e77", "#7570b3"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.2), dpi=200)

    bars1 = ax1.bar(engines, times, color=colors, width=0.5)
    for bar, val in zip(bars1, times, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(times) * 0.025,
            f"{val:.3f} s",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
    ax1.set_title(f"Wall-Clock Execution Time ({speedup:.2f}x DuckDB Speedup)", fontweight="bold")
    ax1.set_ylabel("Seconds (lower is better)", fontweight="bold")
    ax1.set_ylim(0, max(times) * 1.22)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    bars2 = ax2.bar(engines, mem, color=colors, width=0.5)
    for bar, val in zip(bars2, mem, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(mem) * 0.025,
            f"{val:.1f} MB",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
    ax2.set_title("Isolated Process Peak RSS Memory", fontweight="bold")
    ax2.set_ylabel("Peak RSS (MB, lower is better)", fontweight="bold")
    ax2.set_ylim(0, max(mem) * 1.22)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"Silver Feature Engineering Benchmark: DuckDB SQL vs Pandas ({n_rows:,} ERA5 Station-Days)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def generate_all_charts(
    config: PipelineConfig,
    benchmark: dict[str, Any] | None = None,
) -> list[Path]:
    """Generate all 4 publication-grade PNG charts from Gold Parquet marts and benchmark metrics."""
    trends_path = config.paths.gold_dir / "gold_warming_trends.parquet"
    annual_path = config.paths.gold_dir / "gold_annual_anomalies.parquet"

    trends_df = pd.read_parquet(trends_path)
    annual_df = pd.read_parquet(annual_path)

    charts_dir = config.paths.charts_dir
    charts_dir.mkdir(parents=True, exist_ok=True)

    generated: list[Path] = [
        plot_global_warming_trends(trends_df, charts_dir / "global_warming_trends.png"),
        plot_heatwave_frequency_by_decade(
            trends_df, charts_dir / "heatwave_frequency_by_decade.png"
        ),
        plot_cairo_warming_stripes_and_anomalies(
            annual_df, charts_dir / "cairo_warming_stripes_and_anomalies.png"
        ),
    ]
    if benchmark is not None:
        generated.append(
            plot_engine_benchmark(benchmark, charts_dir / "engine_benchmark_duckdb_vs_pandas.png")
        )

    logger.info("Generated %d climate charts in %s", len(generated), charts_dir)
    return generated
