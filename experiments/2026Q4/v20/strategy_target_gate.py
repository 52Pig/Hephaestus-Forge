"""Evaluate the user-specified strategy targets independently of chart layout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


TARGETS = {
    "required_start_date": "20180129",
    "required_end_date": "20260529",
    "minimum_final_value_multiple": 10.3,
    "minimum_annualized_return": 0.3229,
    "maximum_drawdown": -0.1131,
    "minimum_sharpe": 1.0,
}


def evaluate(summary: dict, *, start_date: str | None = None,
             end_date: str | None = None,
             initial_cash: float = 1_000_000.0) -> dict:
    """Return hard target checks for a backtest summary and date interval."""
    final_value = float(summary.get("final_value", 0.0))
    final_multiple = final_value / initial_cash if initial_cash > 0 else 0.0
    checks = {
        "period_start": start_date == TARGETS["required_start_date"],
        "period_end": end_date == TARGETS["required_end_date"],
        "final_value_multiple": final_multiple >= TARGETS["minimum_final_value_multiple"],
        "annualized_return": float(summary.get("annualized_return", -1.0))
        > TARGETS["minimum_annualized_return"],
        "maximum_drawdown": float(summary.get("max_drawdown", -1.0))
        > TARGETS["maximum_drawdown"],
        "sharpe": float(summary.get("sharpe", -1.0))
        > TARGETS["minimum_sharpe"],
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "targets": TARGETS,
        "observed": {
            "start_date": start_date,
            "end_date": end_date,
            "final_value": final_value,
            "final_value_multiple": final_multiple,
            "annualized_return": summary.get("annualized_return"),
            "max_drawdown": summary.get("max_drawdown"),
            "sharpe": summary.get("sharpe"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--initial-cash", type=float, default=1_000_000.0)
    args = parser.parse_args()
    payload = json.loads(args.report.read_text(encoding="utf-8"))
    summary = payload.get("summary", payload)
    print(json.dumps(evaluate(summary, start_date=args.start_date,
                              end_date=args.end_date,
                              initial_cash=args.initial_cash),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
