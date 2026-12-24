"""Export a continuous 2017-2025 research backtest for chart inspection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from run_rebalance_suite import execution_paths
from walk_forward_benchmark import run_candidate
from protocol_manifest import manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=30)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = run_candidate(
        execution_paths(args.execution_dir, 2017, 2025), args.top_k,
        report_path=args.output_dir / "full_history_2017_2025.json")
    result = {"protocol": {**manifest(), "period": [2017, 2025], "top_k": args.top_k,
                           "purpose": "continuous research replay; not an independent holdout"},
              "summary": summary, "go_live": False}
    (args.output_dir / "full_history_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"period": [2017, 2025], "top_k": args.top_k,
                     "total_return": summary["total_return"],
                     "sharpe": summary["sharpe"],
                     "max_drawdown": summary["max_drawdown"],
                     "exports": summary["exports"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
