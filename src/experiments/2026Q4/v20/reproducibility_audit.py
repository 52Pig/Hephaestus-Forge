"""Compare two V20 backtest reports for deterministic replay."""
from __future__ import annotations

import json
from pathlib import Path


def _load(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("summary", payload)


def compare_reports(left: Path, right: Path, tolerance: float = 1e-10) -> dict:
    first, second = _load(left), _load(right)
    keys = ("days", "final_value", "total_return", "sharpe", "max_drawdown",
            "avg_turnover", "total_filled", "total_rejected")
    differences = {}
    for key in keys:
        left_value, right_value = first.get(key), second.get(key)
        if isinstance(left_value, (int, float)) and isinstance(right_value, (int, float)):
            if abs(float(left_value) - float(right_value)) > tolerance:
                differences[key] = {"left": left_value, "right": right_value}
        elif left_value != right_value:
            differences[key] = {"left": left_value, "right": right_value}
    return {"passed": not differences, "differences": differences}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_reports(args.left, args.right), ensure_ascii=False, indent=2))
