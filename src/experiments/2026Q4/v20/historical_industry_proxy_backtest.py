"""Long-history point-in-time industry-momentum proxy (not KPL themes).

Signals use dated Baostock CSRC industry snapshots and adjusted daily closes.
An industry snapshot is eligible only from the session after its as-of date;
portfolio holdings are equal-weight and held for a fixed odd number of
sessions. This deliberately simple research baseline avoids hidden intraday
execution assumptions and uses no future membership or price data.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


def load_inputs(metadata_root: Path, prices_root: Path):
    prices: dict[str, pd.DataFrame] = {}
    for path in prices_root.glob("[0-9][0-9][0-9][0-9][0-9][0-9].csv"):
        try:
            frame = pd.read_csv(path, usecols=["date", "close"])
            frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
            frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
        except (ValueError, OSError, pd.errors.ParserError):
            continue
        frame = frame.dropna(subset=["date", "close"]).sort_values("date")
        # The source is the separate BaoStock qfq download, not raw csv_data.
        frame = frame[frame["close"] > 0]
        if len(frame) >= 2:
            prices[path.stem[:6]] = frame.set_index("date")["close"]

    snapshots: dict[pd.Timestamp, dict[str, str]] = {}
    quality = []
    for path in sorted(metadata_root.glob("*/metadata_*.jsonl")):
        try:
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, json.JSONDecodeError):
            continue
        if not rows:
            continue
        snap_day = pd.Timestamp(rows[0]["asof_date"])
        if snap_day.year > 2021:
            continue
        members = {str(r.get("code", "")): str(r.get("industry", "")).strip()
                   for r in rows if str(r.get("code", "")).isdigit()}
        members = {code: group for code, group in members.items() if group}
        matching = sum(code in prices for code in members)
        snapshots[snap_day] = members
        quality.append({"date": snap_day.strftime("%Y-%m-%d"), "rows": len(rows),
                        "industry_nonempty": len(members),
                        "nonempty_pct": round(100 * len(members) / max(1, len(rows)), 2),
                        "matched_price_files": matching,
                        "matched_pct": round(100 * matching / max(1, len(members)), 2)})
    return prices, snapshots, quality


def run(prices: dict[str, pd.Series], snapshots: dict[pd.Timestamp, dict[str, str]],
        min_members: int, hold_days: int, lookback: int, skip: int,
        top_industries: int, costs_bps: float):
    calendar = pd.DatetimeIndex(sorted(set().union(*(set(s.index) for s in prices.values()))))
    close = pd.DataFrame({code: s.reindex(calendar).to_numpy() for code, s in prices.items()}, index=calendar)
    returns = close.pct_change(fill_method=None)
    snap_days = sorted(snapshots)
    active: dict[str, str] = {}
    active_asof: pd.Timestamp | None = None
    next_snap = 0
    held: list[str] = []
    held_weights: dict[str, float] = {}
    last_rebalance = -10**9
    daily = []
    chosen_detail = []
    cost_due = 0.0
    # Periodic rebalance on a fixed odd cadence. At T, all factors use closes
    # no later than T; holding return begins T+1.
    for i, day in enumerate(calendar):
        # Realize the basket formed at the previous close before consuming
        # today's snapshot or signal.
        members = list(held_weights) if i > 0 else []
        gross = float(sum(held_weights[code] * (returns.iloc[i][code]
                                                if np.isfinite(returns.iloc[i][code]) else 0.0)
                          for code in members)) if members else 0.0
        daily.append((day, gross - cost_due, gross, len(members)))
        cost_due = 0.0
        while next_snap < len(snap_days) and snap_days[next_snap] < day:
            active = snapshots[snap_days[next_snap]]
            active_asof = snap_days[next_snap]
            next_snap += 1
        if active_asof is None or (day - active_asof).days > 20:
            active = {}
        # Membership is only refreshed from dated snapshots. Whenever a fresh
        # snapshot changes the selected basket, rebuild weights at today's
        # close and charge the resulting turnover for the next close-to-close
        # return interval.
        active_codes = {code for code, group in active.items() if group in held}
        current_code_weights = dict(held_weights)
        if set(current_code_weights) != active_codes and held:
            old_weights = held_weights
            held_weights = {}
            for group in held:
                group_codes = [code for code, value in active.items()
                               if value == group and code in close.columns
                               and np.isfinite(close.iloc[i][code])]
                if group_codes:
                    group_weight = 1.0 / len(held)
                    weight = group_weight / len(group_codes)
                    held_weights.update({code: weight for code in group_codes})
            union = set(old_weights) | set(held_weights)
            turnover = 0.5 * sum(abs(held_weights.get(code, 0.0)
                                     - old_weights.get(code, 0.0))
                                 for code in union)
            cost_due = turnover * costs_bps / 10000.0
        if i - last_rebalance >= hold_days and i >= lookback + 1:
            old_weights = held_weights
            start_i, end_i = i - lookback, i - skip
            momentum = close.iloc[end_i] / close.iloc[start_i] - 1.0
            group_values: dict[str, list[float]] = defaultdict(list)
            for code, group in active.items():
                value = momentum.get(code, np.nan)
                if np.isfinite(value):
                    group_values[group].append(float(value))
            eligible = [(group, float(np.median(vals)), len(vals))
                        for group, vals in group_values.items() if len(vals) >= min_members]
            eligible.sort(key=lambda item: item[1], reverse=True)
            held = [g for g, _, _ in eligible[:top_industries]]
            held_weights = {}
            for group in held:
                group_codes = [code for code, value in active.items()
                               if value == group and code in close.columns
                               and np.isfinite(close.iloc[i][code])]
                if group_codes:
                    weight = 1.0 / len(held) / len(group_codes)
                    held_weights.update({code: weight for code in group_codes})
            cost_codes = set(old_weights) | set(held_weights)
            turnover = 0.5 * sum(abs(held_weights.get(code, 0.0)
                                     - old_weights.get(code, 0.0))
                                 for code in cost_codes)
            cost_due = turnover * costs_bps / 10000.0
            chosen_detail.append({"signal_date": day.strftime("%Y-%m-%d"),
                                  "industries": [{"industry": g, "momentum": round(v, 6), "members": n}
                                                 for g, v, n in eligible[:top_industries]]})
            last_rebalance = i
    frame = pd.DataFrame(daily, columns=["date", "net_return", "gross_return", "members"]).set_index("date")
    frame = frame.loc[frame.index >= pd.Timestamp("2017-01-01")]
    frame["equity"] = (1 + frame.net_return).cumprod()
    frame["drawdown"] = frame.equity / frame.equity.cummax() - 1
    return frame, chosen_detail


def metrics(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {}
    frame = frame.copy()
    frame["equity_local"] = (1 + frame.net_return).cumprod()
    frame["drawdown_local"] = frame.equity_local / frame.equity_local.cummax() - 1
    n = len(frame)
    total = float(frame.equity_local.iloc[-1] - 1)
    years = n / 252
    vol = float(frame.net_return.std(ddof=1) * math.sqrt(252)) if n > 1 else 0.0
    return {"start": frame.index[0].strftime("%Y-%m-%d"),
            "end": frame.index[-1].strftime("%Y-%m-%d"), "sessions": n,
            "total_return": total,
            "annualized_return": float(frame.equity_local.iloc[-1] ** (1 / years) - 1) if years > 0 and frame.equity_local.iloc[-1] > 0 else None,
            "max_drawdown": float(frame.drawdown_local.min()),
            "sharpe": float(frame.net_return.mean() / frame.net_return.std(ddof=1) * math.sqrt(252)) if n > 1 and frame.net_return.std(ddof=1) > 0 else None,
            "positive_session_pct": float((frame.net_return > 0).mean()),
            "invested_session_pct": float((frame.members > 0).mean()),
            "average_members": float(frame.members.mean())}


def snapshot_coverage(metadata_root: Path, prices_root: Path) -> list[dict]:
    have = {path.stem for path in prices_root.glob("[0-9][0-9][0-9][0-9][0-9][0-9].csv")}
    yearly: dict[int, dict] = {}
    for path in metadata_root.glob("*/metadata_*.jsonl"):
        if not path.parent.name.isdigit():
            continue
        year = int(path.parent.name)
        if year < 2017 or year > 2021:
            continue
        row = yearly.setdefault(year, {"snapshot_files": 0, "codes": set(), "industry_codes": set()})
        row["snapshot_files"] += 1
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                code = str(record.get("code", ""))
                if len(code) == 6 and code.isdigit():
                    row["codes"].add(code)
                    if str(record.get("industry", "")).strip():
                        row["industry_codes"].add(code)
    result = []
    for year, row in sorted(yearly.items()):
        codes = row["industry_codes"]
        result.append({"year": year, "snapshot_files": row["snapshot_files"],
                       "snapshot_codes": len(row["codes"]), "industry_codes": len(codes),
                       "downloaded_industry_codes": len(codes & have),
                       "industry_member_coverage": len(codes & have) / max(1, len(codes))})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metadata", type=Path, default=Path(r"D:\tool\dataset\a_share_metadata"))
    p.add_argument("--prices", type=Path, default=Path(r"D:\tool\dataset\baostock_qfq_daily_2017_2021"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--hold-days", type=int, default=7)
    p.add_argument("--lookback", type=int, default=63)
    p.add_argument("--skip", type=int, default=5)
    p.add_argument("--top-industries", type=int, default=3)
    p.add_argument("--min-members", type=int, default=8)
    p.add_argument("--costs-bps", type=float, default=10.0)
    a = p.parse_args()
    if min(a.hold_days, a.lookback, a.top_industries, a.min_members) <= 0 or a.hold_days % 2 == 0 or a.lookback % 2 == 0 or a.skip % 2 == 0:
        raise SystemExit("hold-days, lookback, and skip must be positive odd integers")
    prices, snapshots, quality = load_inputs(a.metadata, a.prices)
    coverage_by_year = snapshot_coverage(a.metadata, a.prices)
    required_codes = {str(json.loads(line).get("code", ""))
                      for path in a.metadata.glob("*/metadata_*.jsonl")
                      if path.parent.name.isdigit() and 2017 <= int(path.parent.name) <= 2021
                      for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    coverage = len(prices) / max(1, len(required_codes))
    frame, picks = run(prices, snapshots, a.min_members, a.hold_days, a.lookback,
                       a.skip, a.top_industries, a.costs_bps)
    overall = metrics(frame)
    yearly = {str(year): metrics(frame.loc[frame.index.year == year])
              for year in sorted(frame.index.year.unique())}
    sensitivity = {}
    for cost in (0.0, 5.0, 10.0, 20.0):
        if cost == a.costs_bps:
            candidate_frame = frame
        else:
            candidate_frame, _ = run(prices, snapshots, a.min_members,
                                     a.hold_days, a.lookback, a.skip,
                                     a.top_industries, cost)
        sensitivity[str(cost)] = metrics(candidate_frame)
    # Clearly separated contiguous coverage blocks; no filling across missing
    # PIT industry snapshots.
    snapshot_dates = sorted(snapshots)
    blocks = []
    for snap in snapshot_dates:
        if not blocks or (snap - blocks[-1]["last"] > pd.Timedelta(days=20)):
            blocks.append({"first": snap, "last": snap, "count": 1})
        else:
            blocks[-1]["last"] = snap
            blocks[-1]["count"] += 1
    report = {"title": "Dated industry momentum proxy; NOT KPL theme strategy",
              "valid_for_strategy_decision": coverage >= 0.95,
              "invalidity_reason": None if coverage >= 0.95 else f"Only {len(prices)}/{len(required_codes)} ({coverage:.1%}) of the PIT stock universe has downloaded prices; incomplete coverage can bias the portfolio.",
              "data_scope": {"price_files": len(prices), "required_pit_codes": len(required_codes), "price_universe_coverage": coverage, "coverage_by_year": coverage_by_year, "snapshot_count": len(snapshots),
                             "snapshot_blocks": [{"start": b["first"].strftime("%Y-%m-%d"), "end": b["last"].strftime("%Y-%m-%d"), "snapshots": b["count"]} for b in blocks],
                             "snapshot_quality_first": quality[:1], "snapshot_quality_last": quality[-1:]},
              "protocol": {"membership": "Baostock dated CSRC industry snapshots; apply only after the snapshot as-of date; never carry through gaps over 20 days",
                           "signal": f"median industry constituent {a.lookback}-session close momentum skipping {a.skip} latest sessions; rank using only available historical data",
                           "portfolio": f"top {a.top_industries} industries, equal weight across available members; rebalance/hold every {a.hold_days} sessions",
                           "cost_assumption": f"{a.costs_bps} bps per one-way turnover at rebalance (approximation)",
                           "lookahead": "daily close signal starts accruing from the next session; no future membership, no label fitting",
                           "parameters_predeclared": True,
                           "limitations": ["Baostock CSRC industries are not KPL themes", "2017 begins only on first available dated snapshot", "2021 snapshots stop in July; 2022-2025 PIT membership snapshots absent", "no continuity claims or performance are reported across missing PIT membership years", "this is an industry-momentum proxy, not the trained theme-sustainability model"]},
              "parameters": {"hold_days": a.hold_days, "lookback": a.lookback, "skip": a.skip, "top_industries": a.top_industries, "min_members": a.min_members, "costs_bps_per_one_way_turnover": a.costs_bps},
              "overall_available_segments": overall, "yearly": yearly,
              "cost_sensitivity_bps_per_turnover": sensitivity,
              "rebalance_picks": picks}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    frame.to_csv(a.output.with_name(a.output.stem + "_daily.csv"), encoding="utf-8-sig")
    print(json.dumps({"overall": overall, "yearly": yearly,
                      "snapshots": len(snapshots), "price_files": len(prices),
                      "report": str(a.output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
