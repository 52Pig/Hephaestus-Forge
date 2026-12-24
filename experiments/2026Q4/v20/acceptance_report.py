"""Evaluate V20 results against explicit go/no-go gates."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def evaluate(result: dict, baseline: dict | None = None) -> dict:
    checks = {
        "positive_total_return": result.get("total_return", -1) > 0,
        "positive_sharpe": result.get("sharpe", -1) > 0,
        "drawdown_below_50pct": result.get("max_drawdown", -1) > -0.5,
    }
    if baseline:
        checks["sharpe_beats_baseline"] = result.get("sharpe", -1) > baseline.get("sharpe", -1)
    return {"checks": checks, "passed": all(checks.values()), "result": result}

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("result", type=Path); p.add_argument("--baseline", type=Path); a=p.parse_args()
    result=json.loads(a.result.read_text(encoding="utf-8")); result=result.get("summary", result)
    baseline=json.loads(a.baseline.read_text(encoding="utf-8")) if a.baseline else None
    baseline=baseline.get("summary", baseline) if baseline else None
    print(json.dumps(evaluate(result, baseline), ensure_ascii=False, indent=2))
