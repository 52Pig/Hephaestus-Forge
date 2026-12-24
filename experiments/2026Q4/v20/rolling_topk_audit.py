"""Expanding-window Top-K selection with one-year out-of-sample tests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from run_rebalance_suite import execution_paths
from walk_forward_benchmark import TOP_K_CANDIDATES, run_candidate, select_top_k


def run_rolling(execution_dir: Path, output_dir: Path, first_test_year: int = 2021,
                last_test_year: int = 2025) -> dict:
    rows = []
    for year in range(first_test_year, last_test_year + 1):
        calibration = {k: run_candidate(execution_paths(execution_dir, 2017, year - 1), k)
                       for k in TOP_K_CANDIDATES}
        selected = select_top_k(calibration)
        test = run_candidate(execution_paths(execution_dir, year, year), selected)
        rows.append({"test_year": year, "selected_top_k": selected,
                     "calibration": {str(k): {x: v[x] for x in
                                                ("sharpe", "max_drawdown", "total_return")}
                                         for k, v in calibration.items()},
                     "test": {x: test[x] for x in
                              ("sharpe", "max_drawdown", "total_return", "annualized_return",
                               "rejection_rate", "yearly_returns")}})
    report = {"protocol": {"window": "expanding 2017 through year before test",
                            "test_years": [first_test_year, last_test_year],
                            "candidate_top_k": list(TOP_K_CANDIDATES),
                            "selection_rule": "shared select_top_k drawdown gate and Sharpe rule",
                            "go_live": False}, "years": rows}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "rolling_topk_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--execution-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    r = run_rolling(a.execution_dir, a.output_dir)
    print(json.dumps({"selected": [(x["test_year"], x["selected_top_k"]) for x in r["years"]],
                     "test": [{"year": x["test_year"], **x["test"]} for x in r["years"]]},
                    ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
