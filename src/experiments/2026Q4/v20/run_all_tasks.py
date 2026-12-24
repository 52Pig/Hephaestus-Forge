"""Run the reproducible V20 validation pipeline and record unsupported inputs."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def run(command: list[str], root: Path) -> dict:
    completed = subprocess.run(command, cwd=root, text=True, capture_output=True)
    return {"command": command, "returncode": completed.returncode,
            "stdout_tail": completed.stdout[-2000:], "stderr_tail": completed.stderr[-1000:]}


def inspect_feed(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        row = json.loads(next(stream))
    bar = next(iter(row["bars"].values()), {})
    return {"has_industry": "industry" in row or "industry" in bar,
            "has_market_cap": "market_cap" in row or "market_cap" in bar,
            "has_features": bool(row.get("features")),
            "execution_fields": sorted(bar.keys())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[3])
    parser.add_argument("--execution-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    commands = [
        [sys.executable, "experiments/2026Q4/v20/rolling_topk_audit.py", "--execution-dir", str(args.execution_dir), "--output-dir", str(args.output_dir / "rolling")],
        [sys.executable, "experiments/2026Q4/v20/walk_forward_benchmark.py", "--execution-dir", str(args.execution_dir), "--output-dir", str(args.output_dir / "walk_forward")],
        [sys.executable, "experiments/2026Q4/v20/bootstrap_audit.py", "--monthly-csv", str(args.output_dir / "walk_forward/oos_standard_daily_exports/monthly_returns.csv"), "--output", str(args.output_dir / "standard_bootstrap.json")],
        [sys.executable, "experiments/2026Q4/v20/bootstrap_audit.py", "--monthly-csv", str(args.output_dir / "walk_forward/oos_stress_daily_exports/monthly_returns.csv"), "--output", str(args.output_dir / "stress_bootstrap.json")],
        [sys.executable, "experiments/2026Q4/v20/release_gate.py", str(args.output_dir / "walk_forward/walk_forward_report.json"), "--output", str(args.output_dir / "release_gate.json")],
    ]
    results = []
    for command in commands:
        result = run(command, args.root)
        results.append(result)
        if result["returncode"]:
            break
    feed = next(args.execution_dir.glob("execution_*.jsonl"))
    report = {"started_at": datetime.now(timezone.utc).isoformat(),
              "feed_capabilities": inspect_feed(feed), "commands": results,
              "unsupported_until_data_added": [
                  "industry exposure", "market-cap exposure", "factor exposure",
                  "MLP training", "paper trading", "post-2025 independent holdout"
              ], "go_live": False,
              "all_commands_passed": all(x["returncode"] == 0 for x in results)}
    (args.output_dir / "pipeline_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
