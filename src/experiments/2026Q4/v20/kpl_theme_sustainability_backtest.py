"""Point-in-time KPL theme sustainability -> Top-1 theme -> stock backtest.

The KPL company/theme mapping is static.  Daily theme observations come from
the dated Dabanke ladder files.  A signal is formed after T close and traded
at T+1 open; no future status or T+1 close is used in selection.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def norm_code(x: str) -> str:
    return str(x).split(".")[0].zfill(6)


def load_prices(price_dir: Path, wanted: set[str] | None = None) -> dict[str, pd.DataFrame]:
    out = {}
    for path in price_dir.glob("*.csv"):
        if wanted is not None and norm_code(path.stem) not in wanted:
            continue
        try:
            df = pd.read_csv(path)
            required = {"date", "open", "close", "volume", "amount"}
            if not required.issubset(df.columns):
                continue
            df["date"] = df["date"].astype(str).str.replace("-", "", regex=False)
            for col in ("open", "close", "volume", "amount"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            out[norm_code(path.stem)] = df.set_index("date").sort_index()
        except Exception:
            continue
    return out


def load_static_themes(path: Path) -> dict[str, set[str]]:
    # Existing export is UTF-8 despite some older tools displaying mojibake.
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    cols = list(df.columns)
    if "题材名称" not in cols or "股票代码" not in cols:
        raise ValueError(f"static KPL mapping has unexpected columns: {cols}")
    result: dict[str, set[str]] = defaultdict(set)
    for _, row in df.iterrows():
        theme = str(row.get("题材名称", "")).strip()
        code = norm_code(row.get("股票代码", ""))
        if theme and code and code != "000000":
            result[theme].add(code)
    return dict(result)


def load_ladder(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    for col in ("change_pct", "rate_pct"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["code"] = df["stock_code"].map(norm_code)
    rows = []
    for _, row in df.iterrows():
        concepts = str(row.get("concepts", ""))
        for theme in concepts.replace("+", "|").split("|"):
            theme = theme.strip()
            if theme:
                rows.append((str(row["date"]), theme, row["code"],
                             row["change_pct"], row["rate_pct"]))
    return pd.DataFrame(rows, columns=["date", "theme", "code", "change", "rate"])


def theme_scores(history: pd.DataFrame, date: str) -> pd.DataFrame:
    """Score themes using only observations before or on signal date."""
    current = history[history.date == date]
    if current.empty:
        return pd.DataFrame()
    past = history[history.date <= date]
    stats = []
    for theme, grp in past.groupby("theme"):
        daily = grp.groupby("date")["change"].mean().sort_index()
        if len(daily) < 2:
            continue
        recent = daily.tail(10).to_numpy(dtype=float)
        positive = float(np.mean(recent > 0))
        trend = float(np.mean(recent[-5:]))
        stability = float(1.0 / (1.0 + np.std(recent)))
        breadth = float(grp[grp.date == date].code.nunique())
        # Persistence dominates one-day heat; breadth prevents one-stock noise.
        score = 0.45 * positive + 0.30 * (1.0 / (1.0 + math.exp(-trend / 2.0))) \
                + 0.15 * stability + 0.10 * min(1.0, breadth / 8.0)
        stats.append((theme, score, len(daily), positive, trend, int(breadth)))
    return pd.DataFrame(stats, columns=["theme", "score", "days", "positive_rate",
                                        "trend", "breadth"]).sort_values("score", ascending=False)


def rank_stock(code: str, date: str, prices: dict[str, pd.DataFrame]) -> float | None:
    df = prices.get(code)
    if df is None or date not in df.index:
        return None
    ix = df.index.get_loc(date)
    if isinstance(ix, slice) or ix < 20:
        return None
    hist = df.iloc[:ix + 1]
    close = hist["close"]
    current = float(close.iloc[-1])
    old = float(close.iloc[-21])
    if current <= 0 or old <= 0:
        return None
    ret = current / old - 1.0
    vol = float(close.pct_change().tail(20).std())
    amount = float(hist["amount"].tail(10).median())
    if amount <= 0 or not np.isfinite(vol):
        return None
    return float(ret / (vol + 1e-6) * min(1.0, amount / 2e7))


def run(args: argparse.Namespace) -> dict:
    mapping = load_static_themes(args.mapping)
    files = sorted(args.ladder_dir.glob("20*.csv"))
    ladder = pd.concat([load_ladder(p) for p in files], ignore_index=True)
    # First determine the daily Top-1 theme.  Only its static constituents
    # need price history; this keeps the research run bounded in memory.
    top_by_date = {}
    for date in sorted(d for d in ladder.date.unique() if args.start <= d <= args.end):
        scores = theme_scores(ladder, date)
        if not scores.empty:
            top_by_date[date] = str(scores.iloc[0].theme)
    wanted = set().union(*(mapping.get(theme, set()) for theme in top_by_date.values()))
    wanted &= set(ladder.code)
    prices = load_prices(args.price_dir, wanted)
    dates = sorted(top_by_date)
    calendar_df = prices.get("000001")
    if calendar_df is None:
        calendar_df = next(iter(prices.values()), pd.DataFrame())
    price_dates = sorted(calendar_df.index) if not calendar_df.empty else []
    next_date = {a: b for a, b in zip(price_dates, price_dates[1:])}
    cash, equity = args.initial_cash, args.initial_cash
    curve, trades = [], []
    for date in dates:
        trade_date = next_date.get(date)
        scores = theme_scores(ladder, date)
        if not trade_date or scores.empty:
            curve.append((date, equity)); continue
        top = str(scores.iloc[0].theme)
        candidates = mapping.get(top, set())
        ranked = [(rank_stock(c, date, prices), c) for c in candidates]
        ranked = sorted(((s, c) for s, c in ranked if s is not None), reverse=True)
        if not ranked:
            curve.append((date, equity)); continue
        code = ranked[0][1]
        df = prices[code]
        if trade_date not in df.index:
            curve.append((date, equity)); continue
        entry = float(df.loc[trade_date, "open"])
        exit_price = float(df.loc[trade_date, "close"])
        if entry <= 0 or exit_price <= 0:
            curve.append((date, equity)); continue
        ret = exit_price / entry - 1.0 - args.cost
        equity *= 1.0 + ret
        trades.append({"signal_date": date, "trade_date": trade_date, "theme": top,
                       "code": code, "theme_score": float(scores.iloc[0].score),
                       "stock_score": float(ranked[0][0]), "return": ret})
        curve.append((date, equity))
    values = np.asarray([x[1] for x in curve], dtype=float)
    rets = values[1:] / values[:-1] - 1 if len(values) > 1 else np.array([])
    peak = np.maximum.accumulate(np.r_[args.initial_cash, values])
    dd = values / peak[1:] - 1 if len(values) else np.array([])
    years = max(len(values) / 252.0, 1 / 252.0)
    summary = {"signal_days": len(curve), "trades": len(trades),
               "final_value": float(values[-1]) if len(values) else args.initial_cash,
               "total_return": float(values[-1] / args.initial_cash - 1) if len(values) else 0.0,
               "annualized_return": float((values[-1] / args.initial_cash) ** (1 / years) - 1) if len(values) else 0.0,
               "max_drawdown": float(dd.min()) if len(dd) else 0.0,
               "sharpe": float(np.mean(rets) / (np.std(rets) + 1e-12) * np.sqrt(252)) if len(rets) else 0.0}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(trades).to_csv(args.output / "trades.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(curve, columns=["date", "value"]).to_csv(args.output / "equity_curve.csv", index=False)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ladder-dir", type=Path, default=Path(r"D:\tool\dataset\dabanke"))
    p.add_argument("--price-dir", type=Path, default=Path(r"D:\tool\dataset\csv_data"))
    p.add_argument("--mapping", type=Path, default=Path(r"D:\tool\dataset\kpl_all_sector_stocks_details.csv"))
    p.add_argument("--output", type=Path, default=Path("artifacts/outputs/kpl_theme_sustainability_v1"))
    p.add_argument("--start", default="20260105")
    p.add_argument("--end", default="20260930")
    p.add_argument("--initial-cash", type=float, default=1_000_000)
    p.add_argument("--cost", type=float, default=0.001)
    print(json.dumps(run(p.parse_args()), ensure_ascii=False, indent=2))
