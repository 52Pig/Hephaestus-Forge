"""Compare V20 out-of-sample results with the synthetic V12 chart reference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


V12_REFERENCE = {
    "total_return": 0.1311,
    "annualized_return": 0.0854,
    "sharpe_3pct_rf": 0.323,
    "max_drawdown": -0.1726,
    "win_rate": 0.532,
    "days": 379,
}


def rolling_windows(daily: list[dict], window: int = 379,
                    initial_cash: float = 1_000_000.0) -> list[dict]:
    """Summarize every trailing window using the V12 chart's annualization rules."""
    if window <= 0:
        raise ValueError("window must be positive")
    values = np.asarray([float(row["value"]) for row in daily], dtype=np.float64)
    if values.size < window or not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("daily values are too short or invalid")
    returns = values / np.concatenate(([initial_cash], values[:-1])) - 1.0
    result = []
    for start in range(values.size - window + 1):
        sample = returns[start:start + window]
        curve = np.concatenate(([1.0], np.cumprod(1.0 + sample)))
        total_return = float(curve[-1] - 1.0)
        annualized_return = float(curve[-1] ** (252.0 / window) - 1.0)
        annualized_volatility = float(np.std(sample) * np.sqrt(252.0))
        sharpe = ((annualized_return - 0.03) / annualized_volatility
                  if annualized_volatility > 0 else 0.0)
        drawdown = curve / np.maximum.accumulate(curve) - 1.0
        result.append({
            "start_date": daily[start]["date"],
            "end_date": daily[start + window - 1]["date"],
            "total_return": total_return,
            "annualized_return": annualized_return,
            "sharpe_3pct_rf": float(sharpe),
            "max_drawdown": float(np.min(drawdown)),
            "win_rate": float(np.mean(sample > 0)),
        })
    return result


def summarize_windows(windows: list[dict]) -> dict:
    if not windows:
        raise ValueError("no rolling windows to summarize")
    fields = ("total_return", "annualized_return", "sharpe_3pct_rf", "max_drawdown", "win_rate")
    metrics = {}
    for field in fields:
        values = np.asarray([item[field] for item in windows], dtype=np.float64)
        metrics[field] = {
            "median": float(np.median(values)),
            "p10": float(np.quantile(values, 0.10)),
            "p90": float(np.quantile(values, 0.90)),
        }
    checks = {
        "total_return": lambda row: row["total_return"] > V12_REFERENCE["total_return"],
        "annualized_return": lambda row: row["annualized_return"] > V12_REFERENCE["annualized_return"],
        "sharpe_3pct_rf": lambda row: row["sharpe_3pct_rf"] > V12_REFERENCE["sharpe_3pct_rf"],
        "max_drawdown": lambda row: row["max_drawdown"] > V12_REFERENCE["max_drawdown"],
    }
    beats = {name: sum(predicate(row) for row in windows) / len(windows)
             for name, predicate in checks.items()}
    beats["all_four"] = sum(all(predicate(row) for predicate in checks.values())
                            for row in windows) / len(windows)
    return {"count": len(windows), "metrics": metrics, "fraction_beating_v12": beats}


def load_strategy(path: Path, window: int) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    daily = payload.get("daily", [])
    if not daily:
        raise ValueError(f"report contains no daily rows: {path}")
    summary = payload.get("summary", {})
    windows = rolling_windows(daily, window)
    volatility = float(summary.get("annualized_volatility", 0.0))
    result = {
        "source": str(path),
        "period": [daily[0]["date"], daily[-1]["date"]],
        "days": len(daily),
        "summary": {
            "total_return": summary.get("total_return"),
            "annualized_return": summary.get("annualized_return"),
            "annualized_volatility": volatility,
            "sharpe_3pct_rf": ((float(summary["annualized_return"]) - 0.03) / volatility
                                if volatility > 0 else 0.0),
            "max_drawdown": summary.get("max_drawdown"),
            "win_rate": summary.get("win_rate"),
        },
        "rolling_same_horizon": summarize_windows(windows),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--standard", type=Path, required=True)
    parser.add_argument("--stress", type=Path, required=True)
    parser.add_argument("--window", type=int, default=V12_REFERENCE["days"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "reference": {
            "source": "artifacts/logs/v12_backtest_visualization.png",
            "generator": "experiments/legacy/root/generate_backtest_chart.py",
            "is_synthetic_demo": True,
            "period_is_comparable": False,
            "metrics": V12_REFERENCE,
            "comparison_note": "The V12 chart is generated from seeded synthetic returns, not actual market backtest rows.",
        },
        "strategies": {
            "standard": load_strategy(args.standard, args.window),
            "stress_cost": load_strategy(args.stress, args.window),
        },
        "window_days": args.window,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "standard": report["strategies"]["standard"]["rolling_same_horizon"],
        "stress_cost": report["strategies"]["stress_cost"]["rolling_same_horizon"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
