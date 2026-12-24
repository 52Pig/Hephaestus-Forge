"""Run continuous, strict GBDT walk-forward evaluation for V20."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "v19"))

from build_execution_feed import build as build_execution_feed
from constrained_backtest import run_detailed
from gbdt_tradable_labels import _codes
from score_gbdt_feed import score_year
from state_audit import audit_report
import portfolio_backtest
from acceptance_report import evaluate


def _years(cache: Path) -> list[str]:
    dates = json.loads((cache / "dates.json").read_text(encoding="utf-8"))
    return sorted({str(date)[:4] for date in dates})


def run(cache: Path, output_dir: Path, start_test_year: int, end_test_year: int,
        initial_cash: float, top_k: int, max_turnover: float, keep_rank: int,
        minimum_days: int, max_rows: int) -> dict:
    years = _years(cache)
    selected_years = [str(year) for year in range(start_test_year, end_test_year + 1)
                      if str(year) in years and str(year - 1) in years]
    output_dir.mkdir(parents=True, exist_ok=True)
    fold_metrics = []

    def day_stream():
        for test_year in selected_years:
            validation_year = str(int(test_year) - 1)
            train_years = {year for year in years if int(year) < int(validation_year)}
            if not train_years:
                continue
            signal_path = output_dir / f"signals_{test_year}.jsonl"
            execution_path = output_dir / f"execution_{test_year}.jsonl"
            metrics = score_year(cache, train_years, validation_year, test_year,
                                 signal_path, horizon=10, lookback=20,
                                 max_rows=max_rows, embargo=10)
            build_execution_feed(signal_path, cache, execution_path)
            fold_metrics.append(metrics)
            yield from portfolio_backtest.load_days(execution_path)

    report_path = output_dir / "continuous_report.json"
    result = run_detailed(day_stream(), initial_cash, top_k, max_turnover,
                          keep_rank, minimum_days, report_path)
    state = audit_report(report_path)
    acceptance = evaluate(result["summary"])
    final = {"summary": result["summary"], "folds": fold_metrics,
             "state_audit": state, "acceptance": acceptance,
             "output_dir": str(output_dir)}
    (output_dir / "walk_forward_summary.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/outputs/v20_walk_forward"))
    parser.add_argument("--start-test-year", type=int, default=2021)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--initial-cash", type=float, default=1_000_000.0)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-turnover", type=float, default=0.5)
    parser.add_argument("--keep-rank", type=int, default=20)
    parser.add_argument("--minimum-days", type=int, default=0)
    parser.add_argument("--max-rows", type=int, default=500)
    args = parser.parse_args()
    print(json.dumps(run(args.cache, args.output_dir, args.start_test_year, args.end_test_year,
                         args.initial_cash, args.top_k, args.max_turnover, args.keep_rank,
                         args.minimum_days, args.max_rows), ensure_ascii=False, indent=2))
