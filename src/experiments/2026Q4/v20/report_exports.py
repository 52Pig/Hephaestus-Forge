"""Export V20 daily states to readable annual/monthly and curve files."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

V19_ROOT = Path(__file__).parents[1] / "v19"
if str(V19_ROOT) not in sys.path:
    sys.path.insert(0, str(V19_ROOT))

try:
    from plot_curves import plot_backtest, plot_period_returns
except ImportError:  # pragma: no cover - optional plotting dependency
    plot_backtest = None
    plot_period_returns = None


def load_daily(path: Path) -> tuple[dict, list[dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("summary", {}), payload.get("daily", [])


def period_returns(daily: list[dict], initial_value: float) -> tuple[dict[str, float], dict[str, float]]:
    previous = initial_value
    compounded: dict[str, float] = {}
    for row in daily:
        value = float(row["value"])
        daily_return = value / previous - 1.0 if previous > 0 else 0.0
        for period in (str(row["date"])[:4], str(row["date"])[:6]):
            compounded[period] = compounded.get(period, 1.0) * (1.0 + daily_return)
        previous = value
    yearly = {key: value - 1.0 for key, value in compounded.items() if len(key) == 4}
    monthly = {key: value - 1.0 for key, value in compounded.items() if len(key) == 6}
    return yearly, monthly


def export_report(report: Path, output_dir: Path) -> dict:
    summary, daily = load_daily(report)
    initial_value = float(daily[0]["value"]) / (1.0 + 0.0) if daily else 0.0
    # The backtest starts with one million cash; use the first row's value as
    # the initial mark because its first-day return is included in the curve.
    initial_value = 1_000_000.0 if daily else 0.0
    yearly, monthly = period_returns(daily, initial_value)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in (("yearly_returns", yearly), ("monthly_returns", monthly)):
        with (output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["period", "return"])
            writer.writerows((period, f"{value:.12f}") for period, value in sorted(values.items()))
    equity_path = output_dir / "equity_curve.csv"
    with equity_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "initial_cash", "value", "cash", "positions_value", "turnover"])
        for row in daily:
            writer.writerow([row["date"], initial_value, row["value"], row["cash"],
                             row["positions_value"], row.get("turnover", 0.0)])
    plots = []
    if plot_backtest is not None:
        equity_plot = output_dir / "equity_curve.png"
        plot_backtest(equity_path, equity_plot,
                      title="V20 A-share Backtest: NAV, Return and Drawdown")
        plots.append(str(equity_plot))
    if plot_period_returns is not None:
        period_plot = output_dir / "period_returns.png"
        plot_period_returns(yearly, monthly, period_plot)
        plots.append(str(period_plot))
    return {"days": len(daily), "yearly_periods": len(yearly), "monthly_periods": len(monthly),
            "output_dir": str(output_dir), "plots": plots, "summary": summary}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(export_report(args.report, args.output_dir), ensure_ascii=False, indent=2))
