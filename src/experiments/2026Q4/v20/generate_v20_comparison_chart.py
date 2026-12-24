"""Create a reproducible V20-vs-V12 backtest comparison figure."""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from compare_v12_reference import rolling_windows


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / "logs" / "v20_backtest_visualization.png"
DEFAULT_REPORT = ROOT / "outputs" / "v20_v12_optimization" / "v12_reference_comparison.json"
DEFAULT_DATA = ROOT / "outputs" / "v20_v12_optimization" / "oos_top20_candidate"

COLORS = {
    "standard": "#2563eb",
    "stress": "#0f766e",
    "drawdown": "#dc2626",
    "reference": "#b45309",
    "neutral": "#475569",
    "grid": "#cbd5e1",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    return rows


def load_curve(path: Path) -> dict:
    rows = read_csv(path)
    dates = [datetime.strptime(row["date"], "%Y%m%d") for row in rows]
    values = np.asarray([float(row["value"]) for row in rows], dtype=np.float64)
    initial_cash = float(rows[0]["initial_cash"])
    if len(values) < 379 or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError(f"invalid or too-short equity curve: {path}")

    # Include initial capital so the curve and first-day return use the same base.
    dates.insert(0, dates[0] - timedelta(days=1))
    equity = np.concatenate(([initial_cash], values))
    returns = equity[1:] / equity[:-1] - 1.0
    drawdown = equity / np.maximum.accumulate(equity) - 1.0
    rolling = rolling_windows(
        [{"date": row["date"], "value": value} for row, value in zip(rows, values)],
        window=379,
        initial_cash=initial_cash,
    )
    return {
        "dates": dates,
        "equity": equity,
        "returns": returns,
        "drawdown": drawdown,
        "rolling_returns": np.asarray([row["total_return"] for row in rolling]),
        "initial_cash": initial_cash,
    }


def yearly_returns(path: Path) -> tuple[list[int], np.ndarray]:
    rows = read_csv(path)
    years = [int(row["period"]) for row in rows]
    values = np.asarray([float(row["return"]) for row in rows], dtype=np.float64)
    return years, values


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def build_figure(data_dir: Path, report_path: Path, output: Path) -> dict:
    standard = load_curve(data_dir / "rebalance_10d_exports" / "equity_curve.csv")
    stress = load_curve(data_dir / "rebalance_10d_stress_exports" / "equity_curve.csv")
    if standard["dates"] != stress["dates"]:
        raise ValueError("standard and stress-cost curves must have matching dates")
    std_years, std_yearly = yearly_returns(data_dir / "rebalance_10d_exports" / "yearly_returns.csv")
    stress_years, stress_yearly = yearly_returns(
        data_dir / "rebalance_10d_stress_exports" / "yearly_returns.csv"
    )
    if std_years != stress_years:
        raise ValueError("standard and stress-cost yearly returns must match")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    reference = report["reference"]["metrics"]
    std_metrics = report["strategies"]["standard"]["summary"]
    stress_metrics = report["strategies"]["stress_cost"]["summary"]
    rolling_reference = reference["total_return"]

    # Reject stale/mismatched exports instead of silently charting the wrong run.
    for curve, metrics, label in (
        (standard, std_metrics, "standard"),
        (stress, stress_metrics, "stress-cost"),
    ):
        observed_return = curve["equity"][-1] / curve["initial_cash"] - 1.0
        if not np.isclose(observed_return, metrics["total_return"], atol=1e-8):
            raise ValueError(f"{label} curve does not match the comparison report")
        if not np.isclose(np.min(curve["drawdown"]), metrics["max_drawdown"], atol=1e-8):
            raise ValueError(f"{label} drawdown does not match the comparison report")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#94a3b8",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.alpha": 0.6,
        "grid.linewidth": 0.6,
        "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(18, 12), constrained_layout=False)
    grid = fig.add_gridspec(
        3, 4, left=0.065, right=0.985, top=0.88, bottom=0.08,
        height_ratios=(1.25, 1.0, 1.25), hspace=0.43, wspace=0.42,
    )
    ax_equity = fig.add_subplot(grid[0, :])
    ax_drawdown = fig.add_subplot(grid[1, :], sharex=ax_equity)
    ax_daily = fig.add_subplot(grid[2, 0])
    ax_rolling = fig.add_subplot(grid[2, 1])
    ax_yearly = fig.add_subplot(grid[2, 2])
    ax_metrics = fig.add_subplot(grid[2, 3])

    for key, series, label in (
        ("standard", standard, "Standard costs"),
        ("stress", stress, "Stress costs"),
    ):
        index = series["equity"] / series["initial_cash"]
        ax_equity.plot(series["dates"], index, color=COLORS[key], lw=1.8, label=label)
    ax_equity.fill_between(
        standard["dates"], 1.0, standard["equity"] / standard["initial_cash"],
        color=COLORS["standard"], alpha=0.08,
    )
    ax_equity.axhline(1.0, color=COLORS["neutral"], ls="--", lw=0.9, alpha=0.75)
    ax_equity.set_ylabel("Portfolio value (initial = 1.00)")
    ax_equity.set_title("Out-of-sample portfolio growth · 1,212 trading days · 2021–2025", loc="left", pad=8)
    ax_equity.legend(loc="upper left", ncol=2, frameon=True)
    ax_equity.xaxis.set_major_locator(mdates.YearLocator())
    ax_equity.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_equity.tick_params(labelbottom=False)

    ax_drawdown.fill_between(
        standard["dates"], standard["drawdown"] * 100, 0,
        color=COLORS["drawdown"], alpha=0.16,
    )
    ax_drawdown.plot(
        standard["dates"], standard["drawdown"] * 100,
        color=COLORS["drawdown"], lw=1.35, label="Standard costs",
    )
    ax_drawdown.plot(
        stress["dates"], stress["drawdown"] * 100,
        color=COLORS["stress"], lw=1.2, ls="--", label="Stress costs",
    )
    dd_idx = int(np.argmin(standard["drawdown"]))
    ax_drawdown.scatter(
        [standard["dates"][dd_idx]], [standard["drawdown"][dd_idx] * 100],
        color=COLORS["drawdown"], s=28, zorder=4,
    )
    ax_drawdown.annotate(
        f"Max drawdown {standard['drawdown'][dd_idx] * 100:.2f}%",
        (standard["dates"][dd_idx], standard["drawdown"][dd_idx] * 100),
        xytext=(9, -15), textcoords="offset points", color=COLORS["drawdown"],
        fontsize=9, fontweight="bold",
    )
    ax_drawdown.set_ylabel("Drawdown (%)")
    ax_drawdown.set_title("Peak-to-trough loss", loc="left", pad=7)
    ax_drawdown.xaxis.set_major_locator(mdates.YearLocator())
    ax_drawdown.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_drawdown.legend(loc="lower left", ncol=2, frameon=True)
    ax_drawdown.set_xlabel("Date")

    bins = np.linspace(
        min(float(np.min(standard["returns"])), float(np.min(stress["returns"]))) * 100,
        max(float(np.max(standard["returns"])), float(np.max(stress["returns"]))) * 100,
        31,
    )
    ax_daily.hist(
        standard["returns"] * 100, bins=bins, color=COLORS["standard"], alpha=0.45,
        label="Standard", edgecolor="white", linewidth=0.3,
    )
    ax_daily.hist(
        stress["returns"] * 100, bins=bins, color=COLORS["stress"], alpha=0.42,
        label="Stress", edgecolor="white", linewidth=0.3,
    )
    ax_daily.axvline(0, color=COLORS["neutral"], lw=0.9)
    ax_daily.set_title("Daily return distribution", loc="left", pad=7)
    ax_daily.set_xlabel("Daily return (%)")
    ax_daily.set_ylabel("Trading days")
    ax_daily.legend(frameon=False, loc="upper left")

    roll_bins = np.linspace(
        min(float(np.min(standard["rolling_returns"])), float(np.min(stress["rolling_returns"])), rolling_reference) * 100,
        max(float(np.max(standard["rolling_returns"])), float(np.max(stress["rolling_returns"])), rolling_reference) * 100,
        29,
    )
    ax_rolling.hist(
        standard["rolling_returns"] * 100, bins=roll_bins, density=True,
        histtype="step", color=COLORS["standard"], lw=1.8, label="Standard",
    )
    ax_rolling.hist(
        stress["rolling_returns"] * 100, bins=roll_bins, density=True,
        histtype="step", color=COLORS["stress"], lw=1.8, label="Stress",
    )
    ax_rolling.axvline(
        rolling_reference * 100, color=COLORS["reference"], ls="--", lw=1.5,
        label=f"V12 synthetic: {rolling_reference:.2%}",
    )
    ax_rolling.set_title("379-day return (834 overlapping windows)", loc="left", pad=7)
    ax_rolling.set_xlabel("Window return (%)")
    ax_rolling.set_ylabel("Density")
    ax_rolling.legend(frameon=False, loc="upper left")

    x = np.arange(len(std_years))
    bar_width = 0.36
    ax_yearly.bar(x - bar_width / 2, std_yearly * 100, bar_width, color=COLORS["standard"], label="Standard")
    ax_yearly.bar(x + bar_width / 2, stress_yearly * 100, bar_width, color=COLORS["stress"], label="Stress")
    ax_yearly.axhline(0, color=COLORS["neutral"], lw=0.85)
    ax_yearly.set_xticks(x)
    ax_yearly.set_xticklabels([str(year) for year in std_years])
    ax_yearly.set_title("Calendar-year return", loc="left", pad=7)
    ax_yearly.set_ylabel("Return (%)")
    ax_yearly.legend(frameon=False, loc="upper left")

    ax_metrics.axis("off")
    ax_metrics.set_title("Full-period metrics", loc="left", pad=7)
    metrics = [
        ("Total return", pct(reference["total_return"]), pct(std_metrics["total_return"]), pct(stress_metrics["total_return"])),
        ("Annual return", pct(reference["annualized_return"]), pct(std_metrics["annualized_return"]), pct(stress_metrics["annualized_return"])),
        ("Sharpe (3% RF)", f"{reference['sharpe_3pct_rf']:.3f}", f"{std_metrics['sharpe_3pct_rf']:.3f}", f"{stress_metrics['sharpe_3pct_rf']:.3f}"),
        ("Max drawdown", pct(reference["max_drawdown"]), pct(std_metrics["max_drawdown"]), pct(stress_metrics["max_drawdown"])),
        ("Win rate", pct(reference["win_rate"]), pct(std_metrics["win_rate"]), pct(stress_metrics["win_rate"])),
    ]
    table = ax_metrics.table(
        cellText=metrics,
        colLabels=("Metric", "V12*", "V20", "V20 stress"),
        colWidths=(0.38, 0.19, 0.19, 0.24),
        cellLoc="right", colLoc="right", loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.6)
    table.scale(1.0, 1.8)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#e2e8f0")
        cell.set_linewidth(0.5)
        if row == 0:
            cell.set_text_props(weight="bold", color="#0f172a")
            cell.set_facecolor("#f1f5f9")
        elif col == 0:
            cell.set_text_props(ha="left")
            cell.set_facecolor("#f8fafc")

    std_roll = standard["rolling_returns"]
    fraction_beat = float(np.mean(std_roll > rolling_reference))
    stress_fraction_beat = float(np.mean(stress["rolling_returns"] > rolling_reference))
    fig.suptitle(
        "V20 Top-20 Low-Volatility + Liquidity | Historical Backtest",
        x=0.065, y=0.965, ha="left", fontsize=18, fontweight="bold",
    )
    fig.text(
        0.065, 0.928,
        "V20: actual 2021–2025 backtest, 1,212 trading days.  V12*: seeded synthetic 379-day illustration, not historical performance; full-period totals are not like-for-like.",
        ha="left", va="center", fontsize=9.5, color=COLORS["neutral"],
    )
    fig.text(
        0.065, 0.035,
        f"Same-horizon check: {fraction_beat:.1%} of standard-cost and {stress_fraction_beat:.1%} of stress-cost overlapping 379-day windows exceeded V12*'s 13.11% total return. "
        "Rolling windows overlap; these percentages are descriptive, not independent-test probabilities.  *V12 reference metrics are synthetic.",
        ha="left", va="bottom", fontsize=8.5, color=COLORS["neutral"], wrap=True,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return {
        "output": str(output),
        "days": len(standard["returns"]),
        "rolling_windows": len(std_roll),
        "standard_fraction_above_v12_total_return": fraction_beat,
        "stress_fraction_above_v12_total_return": stress_fraction_beat,
        "standard_median_379d_return": float(np.median(std_roll)),
        "stress_median_379d_return": float(np.median(stress["rolling_returns"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = build_figure(args.data_dir, args.report, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
