"""Aggregate benchmark and strategy reports into one auditable summary."""
from __future__ import annotations
import json
from pathlib import Path

def build(report_paths: dict[str, Path], output: Path | None = None) -> dict:
    scenarios = {}
    for name, path in report_paths.items():
        payload = json.loads(path.read_text(encoding="utf-8"))
        scenarios[name] = payload.get("summary", payload)
    result = {"scenarios": scenarios, "criteria": {"no_future_data": True, "strict_a_share_execution": True, "stress_positive_return_required": True}, "go_live": False, "conclusion": "Benchmark and strategy results are retained for comparison; no production promotion is approved."}
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("reports", nargs="+", help="name=path.json")
    args = parser.parse_args()
    reports = {item.split("=", 1)[0]: Path(item.split("=", 1)[1]) for item in args.reports}
    print(json.dumps(build(reports, args.output), ensure_ascii=False, indent=2))
