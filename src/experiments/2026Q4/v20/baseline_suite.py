"""Compare the fixed V20 strategy report with a cash baseline."""
from __future__ import annotations

import json
from pathlib import Path


def build(strategy_report: Path) -> dict:
    payload = json.loads(strategy_report.read_text(encoding="utf-8"))
    strategy = payload.get("summary", payload)
    cash = {"days": strategy.get("days", 0), "total_return": 0.0,
            "annualized_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}
    return {"strategy": strategy, "cash_baseline": cash,
            "strategy_beats_cash": strategy.get("total_return", -1.0) > 0.0}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("strategy_report", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = build(args.strategy_report)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
