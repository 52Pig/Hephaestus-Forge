"""Audit whether backtest performance is concentrated in a small time segment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def audit(report: Path, excluded_year: str | None = None) -> dict:
    payload = json.loads(report.read_text(encoding="utf-8"))
    summary = payload.get("summary", payload)
    yearly = {str(year): float(value) for year, value in summary.get("yearly_returns", {}).items()}
    positive = [value for value in yearly.values() if value > 0]
    positive_sum = sum(positive)
    largest_positive_share = max(positive, default=0.0) / positive_sum if positive_sum else 0.0
    retained = [value for year, value in yearly.items() if year != excluded_year]
    compounded = 1.0
    for value in retained:
        compounded *= 1.0 + value
    return {
        "years": len(yearly),
        "positive_years": len(positive),
        "positive_year_ratio": len(positive) / len(yearly) if yearly else 0.0,
        "largest_positive_year_share": largest_positive_share,
        "excluded_year": excluded_year,
        "return_excluding_year": compounded - 1.0,
        "concentrated": largest_positive_share > 0.5,
        "yearly_returns": yearly,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("--exclude-year")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.report, args.exclude_year)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
