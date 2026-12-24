"""Run V20 rebalance frequencies from a year-partitioned execution feed."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent / "v19"))

from execution_simulator import Bar

from acceptance_report import evaluate
from constrained_backtest import run_detailed
from report_exports import export_report
from state_audit import audit_report

SCENARIO_NAMES = ("daily", "rebalance_5d", "rebalance_10d",
                  "rebalance_10d_defensive", "rebalance_10d_stress",
                  "rebalance_10d_defensive_stress",
                  "rebalance_10d_daily_defensive",
                  "rebalance_10d_daily_defensive_stress")


def execution_paths(execution_dir: Path, start_year: int, end_year: int) -> list[Path]:
    """Return execution feeds in chronological year order."""
    paths = [execution_dir / f"execution_{year}.jsonl"
             for year in range(start_year, end_year + 1)]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing execution feeds: " + ", ".join(missing))
    return paths


def stream_days(paths: Iterable[Path], start_date: str | None = None,
                end_date: str | None = None):
    """Stream one day at a time so the full multi-year feed stays off RAM."""
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError("start_date must not be after end_date")
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                raw = json.loads(line)
                if start_date is not None and raw["date"] < start_date:
                    continue
                if end_date is not None and raw["date"] > end_date:
                    continue
                bars = {}
                for code, payload in raw["bars"].items():
                    # Historical feeds may have a `suspended` flag derived
                    # from the same day's close.  Normalize it from open-only
                    # information at the execution boundary so that a close
                    # observed later cannot affect an opening order.
                    open_price = float(payload.get("open", 0.0) or 0.0)
                    normalized = {**payload, "suspended": open_price <= 0.0}
                    bars[code] = Bar(**normalized)
                yield {
                    "date": raw["date"],
                    "signal_date": raw.get("signal_date"),
                    "codes": raw["codes"],
                    "scores": raw["scores"],
                    "bars": bars,
                    "market_regime": raw.get("market_regime", {}),
                }


def run_scenario(paths: list[Path], output_dir: Path, name: str,
                 rebalance_every: int, participation: float,
                 commission_rate: float, stamp_tax_rate: float,
                 transfer_rate: float, top_k: int, max_turnover: float,
                 keep_rank: int, minimum_days: int,
                 exposure_mode: str = "none", exposure_floor: float = 0.35,
                 exposure_sensitivity: float = 4.0,
                 start_date: str | None = None,
                 end_date: str | None = None) -> dict:
    """Run one constrained portfolio scenario and export its artifacts."""
    report_path = output_dir / f"{name}.json"
    result = run_detailed(
        stream_days(paths, start_date=start_date, end_date=end_date),
        initial_cash=1_000_000.0,
        top_k=top_k,
        max_turnover=max_turnover,
        keep_rank=keep_rank,
        minimum_days=minimum_days,
        report_path=report_path,
        rebalance_every=rebalance_every,
        participation=participation,
        commission_rate=commission_rate,
        stamp_tax_rate=stamp_tax_rate,
        transfer_rate=transfer_rate,
        exposure_mode=exposure_mode,
        exposure_floor=exposure_floor,
        exposure_sensitivity=exposure_sensitivity,
    )
    exports = export_report(report_path, output_dir / f"{name}_exports")
    return {
        "summary": result["summary"],
        "state_audit": audit_report(report_path),
        "acceptance": evaluate(result["summary"]),
        "exports": exports,
        "configuration": {
            "rebalance_every": rebalance_every,
            "participation": participation,
            "commission_rate": commission_rate,
            "stamp_tax_rate": stamp_tax_rate,
            "transfer_rate": transfer_rate,
            "top_k": top_k,
            "max_turnover": max_turnover,
            "keep_rank": keep_rank,
            "minimum_days": minimum_days,
            "exposure_mode": exposure_mode,
            "exposure_floor": exposure_floor,
            "exposure_sensitivity": exposure_sensitivity,
        },
    }


def run_suite(execution_dir: Path, output_dir: Path, start_year: int,
              end_year: int, top_k: int, max_turnover: float,
              keep_rank: int, minimum_days: int,
              selected_names: list[str] | None = None,
              defensive_floor: float = 0.35,
              defensive_sensitivity: float = 4.0,
              start_date: str | None = None,
              end_date: str | None = None) -> dict:
    """Run normal daily/5-day/10-day and 10-day stress scenarios."""
    paths = execution_paths(execution_dir, start_year, end_year)
    output_dir.mkdir(parents=True, exist_ok=True)
    common = {
        "top_k": top_k,
        "max_turnover": max_turnover,
        "keep_rank": keep_rank,
        "minimum_days": minimum_days,
        "participation": 0.1,
        "commission_rate": 0.0003,
        "stamp_tax_rate": 0.0005,
        "transfer_rate": 0.00001,
    }
    scenarios = {
        "daily": {"rebalance_every": 1},
        "rebalance_5d": {"rebalance_every": 5},
        "rebalance_10d": {"rebalance_every": 10},
        "rebalance_10d_defensive": {
            "rebalance_every": 10,
            "exposure_mode": "defensive",
            "exposure_floor": defensive_floor,
            "exposure_sensitivity": defensive_sensitivity,
        },
        "rebalance_10d_stress": {
            "rebalance_every": 10,
            "participation": 0.05,
            "commission_rate": 0.0006,
            "stamp_tax_rate": 0.001,
            "transfer_rate": 0.00002,
        },
        "rebalance_10d_defensive_stress": {
            "rebalance_every": 10,
            "participation": 0.05,
            "commission_rate": 0.0006,
            "stamp_tax_rate": 0.001,
            "transfer_rate": 0.00002,
            "exposure_mode": "defensive",
            "exposure_floor": defensive_floor,
            "exposure_sensitivity": defensive_sensitivity,
        },
        "rebalance_10d_daily_defensive": {
            "rebalance_every": 10,
            "exposure_mode": "daily_defensive",
            "exposure_floor": defensive_floor,
            "exposure_sensitivity": defensive_sensitivity,
        },
        "rebalance_10d_daily_defensive_stress": {
            "rebalance_every": 10,
            "participation": 0.05,
            "commission_rate": 0.0006,
            "stamp_tax_rate": 0.001,
            "transfer_rate": 0.00002,
            "exposure_mode": "daily_defensive",
            "exposure_floor": defensive_floor,
            "exposure_sensitivity": defensive_sensitivity,
        },
    }
    names = selected_names or list(scenarios)
    unknown = sorted(set(names) - set(scenarios))
    if unknown:
        raise ValueError("unknown scenarios: " + ", ".join(unknown))
    results = {}
    for name in names:
        overrides = scenarios[name]
        parameters = {**common, **overrides}
        results[name] = run_scenario(paths, output_dir, name, **parameters,
                                     start_date=start_date, end_date=end_date)
    summary = {
        "execution_dir": str(execution_dir),
        "start_year": start_year,
        "end_year": end_year,
        "start_date": start_date,
        "end_date": end_date,
        "scenarios": results,
    }
    (output_dir / "rebalance_suite_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--start-year", type=int, default=2021)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-turnover", type=float, default=0.5)
    parser.add_argument("--keep-rank", type=int, default=20)
    parser.add_argument("--minimum-days", type=int, default=0)
    parser.add_argument("--defensive-floor", type=float, default=0.35,
                        help="minimum exposure used by defensive scenarios")
    parser.add_argument("--defensive-sensitivity", type=float, default=4.0,
                        help="market-stress sensitivity used by defensive scenarios")
    parser.add_argument("--start-date", help="inclusive YYYYMMDD backtest start")
    parser.add_argument("--end-date", help="inclusive YYYYMMDD backtest end")
    parser.add_argument("--scenario", action="append", choices=SCENARIO_NAMES,
                        help="run only the selected scenario; repeat for multiple scenarios")
    args = parser.parse_args()
    print(json.dumps(run_suite(
        args.execution_dir, args.output_dir, args.start_year, args.end_year,
        args.top_k, args.max_turnover, args.keep_rank, args.minimum_days,
        args.scenario, args.defensive_floor, args.defensive_sensitivity,
        args.start_date, args.end_date,
    ), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
