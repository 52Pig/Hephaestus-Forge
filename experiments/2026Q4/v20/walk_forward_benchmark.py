"""Select Top-K on 2017-2020, then evaluate once on continuous 2021-2025 OOS."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from run_rebalance_suite import execution_paths, stream_days
from constrained_backtest import run_detailed
from report_exports import export_report


TOP_K_CANDIDATES = (5, 10, 20, 30)
CALIBRATION_DRAWDOWN_FLOOR = -0.25


def select_top_k(calibration: dict[int, dict]) -> int:
    """Choose the best calibration Sharpe under a fixed drawdown limit."""
    eligible = [k for k, summary in calibration.items()
                if summary["max_drawdown"] >= CALIBRATION_DRAWDOWN_FLOOR]
    if not eligible:
        return max(calibration, key=lambda k: (calibration[k]["max_drawdown"], -k))
    return max(eligible, key=lambda k: (calibration[k]["sharpe"], -k))


def run_candidate(paths: list[Path], top_k: int, *, stress: bool = False,
                  report_path: Path | None = None) -> dict:
    result = run_detailed(
        stream_days(paths), initial_cash=1_000_000.0, top_k=top_k,
        max_turnover=0.5, keep_rank=max(20, top_k), minimum_days=0,
        rebalance_every=10, participation=0.05 if stress else 0.1,
        commission_rate=0.0006 if stress else 0.0003,
        stamp_tax_rate=0.001 if stress else 0.0005,
        transfer_rate=0.00002 if stress else 0.00001,
        report_path=report_path,
    )
    summary = result["summary"]
    if report_path is not None:
        summary["exports"] = export_report(report_path, report_path.parent / f"{report_path.stem}_exports")
    return summary


def run_walk_forward(execution_dir: Path, output_dir: Path) -> dict:
    calibration_paths = execution_paths(execution_dir, 2017, 2020)
    test_paths = execution_paths(execution_dir, 2021, 2025)
    calibration = {k: run_candidate(calibration_paths, k) for k in TOP_K_CANDIDATES}
    selected = select_top_k(calibration)
    test_standard = run_candidate(
        test_paths, selected,
        report_path=output_dir / "oos_standard_daily.json")
    test_stress = run_candidate(
        test_paths, selected, stress=True,
        report_path=output_dir / "oos_stress_daily.json")
    report = {
        "protocol": {
            "calibration_years": [2017, 2020],
            "out_of_sample_years": [2021, 2025],
            "candidate_top_k": list(TOP_K_CANDIDATES),
            "selection_rule": "highest calibration Sharpe among max drawdown >= -25%; ties choose smaller K",
            "rebalance_every": 10,
            "max_turnover": 0.5,
            "keep_rank": "max(20, top_k)",
            "cash_reset": "once at the start of each calibration/OOS partition; positions and cash carry continuously within each partition",
            "signal_execution": "signal at T close, execute at T+1 open",
        },
        "calibration": {str(k): summary for k, summary in calibration.items()},
        "selected_top_k": selected,
        "out_of_sample": {"standard": test_standard, "stress": test_stress},
        "go_live": False,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "walk_forward_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run_walk_forward(args.execution_dir, args.output_dir)
    compact = {
        "selected_top_k": report["selected_top_k"],
        "calibration": {k: {name: values[name] for name in
                            ("total_return", "sharpe", "max_drawdown")}
                        for k, values in report["calibration"].items()},
        "out_of_sample": {name: {key: values[key] for key in
                                  ("total_return", "annualized_return", "sharpe",
                                   "max_drawdown", "rejection_rate", "exports")}
                          for name, values in report["out_of_sample"].items()},
        "report": str(args.output_dir / "walk_forward_report.json"),
        "go_live": False,
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
