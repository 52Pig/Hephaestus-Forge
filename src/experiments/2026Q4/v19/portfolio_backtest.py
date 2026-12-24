"""Top-N portfolio backtest built on the conservative A-share executor."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from execution_simulator import AShareExecutionSimulator, Bar, Order


@dataclass
class DailyResult:
    date: str
    initial_cash: float
    value: float
    cash: float
    turnover: float
    filled: int
    rejected: int
    rejected_reasons: dict[str, int]


def _bar_from_arrays(right: Path, date: str, row: int) -> Bar:
    """Use cache-compatible fields; missing executable prices are rejected."""
    close_path = right / f"{date}_close.npy"
    open_path = right / f"{date}_open.npy"
    volume_path = right / f"{date}_volume.npy"
    if not close_path.exists() or not open_path.exists() or not volume_path.exists():
        raise FileNotFoundError(
            f"{date}: execution cache requires close.npy, open.npy and volume.npy"
        )
    close = float(np.load(close_path, mmap_mode="r")[row])
    open_ = float(np.load(open_path, mmap_mode="r")[row])
    volume = int(np.load(volume_path, mmap_mode="r")[row])
    limit_up_path = right / f"{date}_limit_up.npy"
    limit_down_path = right / f"{date}_limit_down.npy"
    limit_up = float(np.load(limit_up_path, mmap_mode="r")[row]) if limit_up_path.exists() else None
    limit_down = float(np.load(limit_down_path, mmap_mode="r")[row]) if limit_down_path.exists() else None
    return Bar(close=close, open=open_, high=close, low=close, volume=volume,
               amount=close * volume, limit_up=limit_up, limit_down=limit_down)


def run_backtest(days: list[dict], initial_cash: float, top_k: int,
                 participation: float) -> list[DailyResult]:
    """Run against normalized day dictionaries, keeping only current-day arrays."""
    sim = AShareExecutionSimulator(initial_cash, participation=participation)
    results: list[DailyResult] = []
    previous_value = initial_cash
    last_marks: dict[str, float] = {}
    for day in days:
        scores = np.asarray(day["scores"], dtype=np.float64)
        codes = list(day["codes"])
        bars: dict[str, Bar] = day["bars"]
        valid = np.isfinite(scores)
        ranked = np.argsort(np.where(valid, scores, -np.inf))[-top_k:][::-1]
        selected = [i for i in ranked if valid[i] and codes[i] in bars]
        selected_codes = {codes[i] for i in selected}
        # Rebalance in two phases. Selling first releases cash for new names;
        # positions bought today remain protected by the simulator's T+1 rule.
        target_value = previous_value / max(1, len(selected))
        target_quantities = {
            codes[i]: int(target_value / (bars[codes[i]].reference_price or bars[codes[i]].open)
                          // sim.lot_size) * sim.lot_size
            for i in selected if (bars[codes[i]].reference_price or bars[codes[i]].open) > 0
        }
        sell_orders = []
        for code, quantity in list(sim.positions.items()):
            bar = bars.get(code)
            if quantity <= 0 or bar is None:
                continue
            excess = max(0, quantity - target_quantities.get(code, 0))
            excess = excess // sim.lot_size * sim.lot_size
            if excess:
                sell_orders.append(Order(code, "sell", excess, bar.open))
        fills = sim.execute_many(sell_orders, bars)
        buy_orders = []
        for i in selected:
            price = bars[codes[i]].open
            desired = target_quantities.get(codes[i], 0)
            current = sim.positions.get(codes[i], 0)
            qty = max(0, desired - current)
            qty = qty // sim.lot_size * sim.lot_size
            if qty:
                buy_orders.append(Order(codes[i], "buy", qty, price))
        fills.extend(sim.execute_many(buy_orders, bars))
        turnover = sum(f.filled * f.price for f in fills) / max(previous_value, 1.0)
        reasons: dict[str, int] = {}
        for fill in fills:
            reasons[fill.reason.value] = reasons.get(fill.reason.value, 0) + 1
        for code, bar in bars.items():
            if bar.close > 0:
                last_marks[code] = bar.close
        marked = sim.cash + sum(quantity * last_marks.get(code, 0.0)
                                for code, quantity in sim.positions.items())
        results.append(DailyResult(day["date"], initial_cash, marked, sim.cash, turnover,
                                   sum(f.filled > 0 for f in fills),
                                   sum(f.filled == 0 for f in fills), reasons))
        previous_value = marked
        sim.next_trading_day()
    return results


def summarize(results: list[DailyResult]) -> dict:
    values = np.asarray([r.value for r in results], dtype=np.float64)
    if len(values) < 2:
        return {"days": len(values)}
    initial_value = results[0].initial_cash
    returns = values / np.concatenate(([initial_value], values[:-1])) - 1.0
    peak = np.maximum.accumulate(np.maximum(values, initial_value))
    drawdown = values / peak - 1.0
    sharpe = float(np.mean(returns) / (np.std(returns) + 1e-12) * np.sqrt(252))
    annualized_return = float((values[-1] / initial_value) ** (252 / len(returns)) - 1)
    volatility = float(np.std(returns) * np.sqrt(252))
    max_drawdown = float(drawdown.min())
    yearly_returns, monthly_returns = period_returns(results)
    return {
        "days": len(values), "final_value": float(values[-1]),
        "total_return": float(values[-1] / initial_value - 1),
        "annualized_return": float((values[-1] / initial_value) ** (252 / len(returns)) - 1),
        "annualized_volatility": volatility,
        "sharpe": sharpe,
        "calmar": float(annualized_return / abs(max_drawdown)) if max_drawdown < 0 else None,
        "max_drawdown": max_drawdown,
        "win_rate": float(np.mean(returns > 0)),
        "best_day": float(np.max(returns)),
        "worst_day": float(np.min(returns)),
        "avg_turnover": float(np.mean([r.turnover for r in results])),
        "total_filled": int(sum(r.filled for r in results)),
        "total_rejected": int(sum(r.rejected for r in results)),
        "rejected_reasons": {k: int(sum(r.rejected_reasons.get(k, 0) for r in results))
                             for k in sorted({k for r in results for k in r.rejected_reasons})},
        "yearly_returns": yearly_returns,
        "monthly_returns": monthly_returns,
    }


def period_returns(results: list[DailyResult]) -> tuple[dict[str, float], dict[str, float]]:
    """Compound daily returns into calendar-year and calendar-month returns."""
    if not results:
        return {}, {}
    initial = results[0].initial_cash
    previous = initial
    period_start: dict[str, float] = {}
    period_end: dict[str, float] = {}
    for row in results:
        daily_return = row.value / previous - 1.0 if previous > 0 else 0.0
        year = row.date[:4]
        month = row.date[:6]
        period_start.setdefault(year, 1.0)
        period_start.setdefault(month, 1.0)
        period_end[year] = period_end.get(year, 1.0) * (1.0 + daily_return)
        period_end[month] = period_end.get(month, 1.0) * (1.0 + daily_return)
        previous = row.value
    yearly = {key: value - 1.0 for key, value in period_end.items() if len(key) == 4}
    monthly = {key: value - 1.0 for key, value in period_end.items() if len(key) == 6}
    return yearly, monthly


def compare_scenarios(scenarios: dict[str, list[DailyResult]]) -> dict:
    """Summarize ideal/conservative/stress runs with identical signal dates."""
    return {name: summarize(results) for name, results in scenarios.items()}


def save_report(results: list[DailyResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {"summary": summarize(results), "daily": [asdict(r) for r in results]}
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    yearly, monthly = period_returns(results)
    period_path = path.with_name(path.stem + "_period_returns.csv")
    period_lines = ["period,return\n"]
    period_lines.extend(f"{period},{value:.10f}\n" for period, value in sorted(yearly.items()))
    period_lines.extend(f"{period},{value:.10f}\n" for period, value in sorted(monthly.items()))
    period_path.write_text("".join(period_lines), encoding="utf-8")
    yearly_path = path.with_name(path.stem + "_yearly_returns.csv")
    yearly_path.write_text("year,return\n" + "".join(
        f"{period},{value:.10f}\n" for period, value in sorted(yearly.items())), encoding="utf-8")
    monthly_path = path.with_name(path.stem + "_monthly_returns.csv")
    monthly_path.write_text("month,return\n" + "".join(
        f"{period},{value:.10f}\n" for period, value in sorted(monthly.items())), encoding="utf-8")
    period_png = path.with_name(path.stem + "_period_returns.png")
    try:
        from plot_curves import plot_period_returns
        plot_period_returns(yearly, monthly, period_png)
    except ImportError:
        pass
    curve_path = path.with_name(path.stem + "_equity_curve.csv")
    lines = ["date,initial_cash,value,cash,turnover\n"]
    lines.extend(f"{r.date},{r.initial_cash:.6f},{r.value:.6f},{r.cash:.6f},{r.turnover:.8f}\n" for r in results)
    curve_path.write_text("".join(lines), encoding="utf-8")
    try:
        from plot_curves import plot_backtest
        plot_backtest(curve_path, path.with_name(path.stem + "_equity_curve.png"))
    except ImportError:
        pass


def load_days(path: Path):
    """Load JSONL feeds one day at a time to bound peak memory."""
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                raw = json.loads(line)
                bars = {code: Bar(**payload) for code, payload in raw["bars"].items()}
                yield {"date": raw["date"], "codes": raw["codes"],
                       "scores": raw["scores"], "bars": bars}
        return
    for raw in json.loads(path.read_text(encoding="utf-8")):
        bars = {code: Bar(**payload) for code, payload in raw["bars"].items()}
        yield {"date": raw["date"], "codes": raw["codes"],
               "scores": raw["scores"], "bars": bars}
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run V19 portfolio backtest from a JSON day feed")
    parser.add_argument("--days-json", required=True, help="JSON list of normalized days")
    parser.add_argument("--initial-cash", type=float, default=1_000_000)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--participation", type=float, default=0.1)
    parser.add_argument("--output", default="artifacts/outputs/v19_portfolio_backtest.json")
    args = parser.parse_args()
    results = run_backtest(load_days(Path(args.days_json)), args.initial_cash,
                           args.top_k, args.participation)
    save_report(results, Path(args.output))
    print(json.dumps(summarize(results), ensure_ascii=False, indent=2))
