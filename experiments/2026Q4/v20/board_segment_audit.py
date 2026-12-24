"""Segment V20 execution feeds by Chinese A-share board and date regime."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from constrained_backtest import run_detailed
from run_rebalance_suite import execution_paths, stream_days
from protocol_manifest import manifest


def board(code: str) -> str:
    code = str(code)
    if code.startswith("300"):
        return "chinext"
    if code.startswith("688"):
        return "star"
    if code.startswith(("000", "001", "002", "003", "600", "601", "603", "605")):
        return "main"
    return "other"


def filtered_days(paths, segment: str, before: str | None = None,
                  after: str | None = None):
    for day in stream_days(paths):
        if before and day["date"] >= before:
            continue
        if after and day["date"] < after:
            continue
        keep = [i for i, code in enumerate(day["codes"]) if segment == "all" or board(code) == segment]
        if not keep:
            continue
        codes = [day["codes"][i] for i in keep]
        yield {**day, "codes": codes,
               "scores": [day["scores"][i] for i in keep],
               "bars": {code: day["bars"][code] for code in codes if code in day["bars"]}}


def run_segment(paths, segment: str, before=None, after=None):
    return run_detailed(filtered_days(paths, segment, before, after),
                        initial_cash=1_000_000.0, top_k=30, max_turnover=0.5,
                        keep_rank=30, minimum_days=0, rebalance_every=10,
                        participation=0.1, commission_rate=0.0003,
                        stamp_tax_rate=0.0005, transfer_rate=0.00001)["summary"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execution-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = execution_paths(args.execution_dir, 2017, 2025)
    segments = {name: run_segment(paths, name) for name in ("all", "main", "chinext", "star")}
    segments["chinext_before_20200824"] = run_segment(paths, "chinext", before="2020-08-24")
    segments["chinext_after_20200824"] = run_segment(paths, "chinext", after="2020-08-24")
    report = {"protocol": {**manifest(), "period": [2017, 2025],
                            "cutoff": "2020-08-24", "go_live": False},
              "segments": segments}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {x: round(v[x], 6) for x in ("days", "total_return", "sharpe", "max_drawdown", "rejection_rate")}
                      for k, v in segments.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
