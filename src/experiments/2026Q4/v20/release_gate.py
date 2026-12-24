"""Deterministic production-readiness gate for a backtest report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def evaluate(summary: dict, *, min_sharpe: float = 0.8,
             max_drawdown: float = -0.25, max_rejection_rate: float = 0.02) -> dict:
    checks = {
        "positive_return": summary.get("total_return", 0.0) > 0,
        "minimum_sharpe": (summary.get("sharpe") is not None and
                           summary["sharpe"] >= min_sharpe),
        "maximum_drawdown": summary.get("max_drawdown", -1.0) >= max_drawdown,
        "rejection_rate": summary.get("rejection_rate", 1.0) <= max_rejection_rate,
    }
    return {"checks": checks, "passed": all(checks.values()),
            "go_live": False, "thresholds": {"min_sharpe": min_sharpe,
                                               "max_drawdown": max_drawdown,
                                               "max_rejection_rate": max_rejection_rate}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report = json.loads(a.report.read_text(encoding="utf-8"))
    result = {name: evaluate(value) for name, value in report["out_of_sample"].items()}
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
