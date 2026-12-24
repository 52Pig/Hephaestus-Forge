from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


METHOD_NAMES = {
    "api_first": "模型首选",
    "ml_top1": "模型题材 Top-1",
    "ml_top1_gated": "模型题材 Top-1（置信过滤）",
    "trailing_5d_top1": "近5日题材 Top-1",
    "external_lambdarank": "LambdaRank 个股排序",
    "positive_momentum_low_vol": "正动量 + 低波动",
    "positive_momentum_low_vol_volcap25": "正动量 + 低波动（波动上限2.5%）",
    "positive_momentum_low_vol_volcap20": "正动量 + 低波动（波动上限2.0%）",
    "positive_momentum_low_vol_m5": "正动量至少5% + 低波动",
    "positive_momentum_low_vol_m10": "正动量至少10% + 低波动",
    "positive_momentum_low_vol_m5_volcap25": "正动量至少5% + 低波动（波动上限2.5%）",
    "momentum_20d": "20日动量",
    "momentum60_n9_q080_s02": "60日动量组合",
    "momentum_60d_skip5": "60日动量（跳过最近5日）",
    "momentum_60d_skip5_raw": "60日原始动量（跳过最近5日）",
    "risk_adjusted_20d": "20日风险调整动量",
    "risk_adjusted_60d_skip5": "60日风险调整动量（跳过最近5日）",
    "low_volatility20": "20日低波动",
    "low_volatility_20d": "20日低波动",
    "liquidity20": "20日流动性",
    "liquidity_20d": "20日流动性",
    "momentum_liquidity": "动量 + 流动性",
    "liquid_momentum": "流动性加权动量",
    "breakout_20d": "20日突破",
}

THEME_NAMES = {
    "ml_top1": "模型题材 Top-1",
    "ml_top1_gated": "模型题材 Top-1（置信过滤）",
    "trailing_5d_top1": "近5日题材 Top-1",
    "api_first": "模型首选题材",
}


def _float(value: Any, default: float | None = None) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _int(value: Any, default: int = 0) -> int:
    try:
        result = int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default
    return result


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _stable_id(relative_path: str, variant: str) -> str:
    return hashlib.blake2s(f"{relative_path}\0{variant}".encode("utf-8"), digest_size=10).hexdigest()


def _method_name(value: Any) -> str:
    raw = str(value or "未知策略")
    return METHOD_NAMES.get(raw, raw.replace("_", " "))


def _pct_label(value: Any) -> str:
    number = _float(value)
    return f"{number:.1%}" if number is not None else ""


def _build_title(path: Path, kind: str, row: dict[str, Any], variant: str = "") -> str:
    config = row
    if kind == "basket":
        stock_method = _method_name(config.get("stock_method"))
        count = _int(config.get("stock_count"))
        stop = _float(config.get("stop_loss"))
        hold = _int(config.get("hold_days", config.get("holding_horizon_odd_sessions")))
        quantile = _float(config.get("market_momentum_quantile"))
        pieces = []
        if quantile is not None and quantile >= 0:
            pieces.append(f"市场动量 {quantile:.0%} 分位")
        pieces.append(stock_method)
        if count:
            pieces.append(f"{count}只等权" if config.get("weighting", "equal") == "equal"
                          else f"{count}只组合")
        if stop is not None and stop > 0:
            pieces.append(f"止损{stop:.1%}")
        if hold:
            pieces.append(f"持有{hold}日")
        return " · ".join(pieces)
    if kind == "portfolio":
        method = _method_name(config.get("method"))
        count = _int(config.get("stock_count"))
        stop = _float(config.get("stop_loss"))
        hold = _int(config.get("holding_horizon_odd_sessions",
                               config.get("hold_days")))
        interval = _int(config.get("rebalance_every_odd_sessions",
                                  config.get("rebalance_every")))
        pieces = [method]
        if count:
            pieces.append(f"{count}只持仓")
        if stop is not None and stop > 0:
            pieces.append(f"止损{stop:.1%}")
        if hold:
            pieces.append(f"持有{hold}日")
        if interval:
            pieces.append(f"每{interval}日调仓")
        return " · ".join(pieces)
    if kind == "comparison":
        theme = THEME_NAMES.get(str(config.get("theme_method")),
                                str(config.get("theme_method", "题材策略")))
        return f"{theme} · {_method_name(config.get('stock_method'))}"
    return variant or path.name


def _date_range_from_frame(frame: pd.DataFrame, date_col: str = "date") -> tuple[str, str]:
    if date_col not in frame:
        return "", ""
    values = frame[date_col].dropna().astype(str).str.replace(r"\.0$", "", regex=True)
    if values.empty:
        return "", ""
    return values.min()[:8], values.max()[:8]


def _row_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "trades": _int(summary.get("trades")),
        "annualized_return": _float(summary.get("annualized_return")),
        "total_return": _float(summary.get("total_return")),
        "max_drawdown": _float(summary.get("max_drawdown_daily", summary.get("max_drawdown"))),
        "sharpe": _float(summary.get("sharpe_daily", summary.get("sharpe"))),
        "win_rate": _float(summary.get("win_rate")),
        "invested_day_ratio": _float(summary.get("invested_day_ratio")),
        "trading_days": _int(summary.get("trading_days")),
        "active_trade_days": _int(summary.get("active_trade_days")),
        "mean_trade_return": _float(summary.get("mean_trade_return")),
    }


def _daily_metrics(equity: np.ndarray, dates: list[str], invested: np.ndarray | None,
                   trades: pd.DataFrame | None = None) -> dict[str, Any]:
    values = np.asarray(equity, dtype=np.float64)
    valid = np.isfinite(values) & (values > 0)
    values = values[valid]
    if len(values) == 0:
        return {}
    clean_dates = [date for date, keep in zip(dates, valid) if keep]
    returns = np.diff(values, prepend=values[0]) / np.r_[values[0], values[:-1]]
    # If the first row is the initial 1.0 NAV, this makes its return neutral.
    returns[0] = 0.0
    peak = np.maximum.accumulate(np.r_[1.0, values])[1:]
    drawdowns = values / peak - 1.0
    years = len(values) / 252.0
    total_return = float(values[-1] / values[0] - 1.0)
    # Use initial NAV = 1 when the series includes its starting observation.
    if np.isclose(values[0], 1.0):
        total_return = float(values[-1] - 1.0)
    annualized = ((1.0 + total_return) ** (1.0 / years) - 1.0
                  if years > 0 and total_return > -1 else -1.0)
    volatility = float(np.std(returns, ddof=0))
    sharpe = float(np.mean(returns) / volatility * np.sqrt(252.0)) if volatility > 0 else 0.0
    result: dict[str, Any] = {
        "trades": int(len(trades)) if trades is not None else None,
        "annualized_return": annualized,
        "total_return": total_return,
        "max_drawdown": float(np.min(drawdowns)),
        "sharpe": sharpe,
        "win_rate": (float((pd.to_numeric(trades["return"], errors="coerce") > 0).mean())
                     if trades is not None and len(trades) and "return" in trades else None),
        "invested_day_ratio": (float(np.asarray(invested, dtype=bool)[valid].mean())
                               if invested is not None and len(invested) == len(valid) else None),
        "trading_days": len(values),
        "active_trade_days": (int(np.asarray(invested, dtype=bool)[valid].sum())
                              if invested is not None and len(invested) == len(valid) else None),
        "mean_trade_return": (float(pd.to_numeric(trades["return"], errors="coerce").mean())
                              if trades is not None and len(trades) and "return" in trades else None),
        "start_date": clean_dates[0] if clean_dates else "",
        "end_date": clean_dates[-1] if clean_dates else "",
    }
    return result


def _portfolio_series_path(folder: Path, metric: dict[str, Any]) -> Path | None:
    method = str(metric.get("method", ""))
    count = _int(metric.get("stock_count"))
    stop = _float(metric.get("stop_loss"), 0.0) or 0.0
    hold = _int(metric.get("holding_horizon_odd_sessions",
                           metric.get("hold_days", 0)))
    interval = _int(metric.get("rebalance_every_odd_sessions",
                               metric.get("rebalance_every", 0)))
    candidates = [
        folder / f"portfolio_daily_{method}_n{count}_stop{stop:.3f}.csv",
        folder / f"portfolio_daily_{method}_n{count}_stop{stop:.2f}.csv",
    ]
    if hold and interval:
        candidates.insert(0, folder / f"portfolio_daily_{method}_n{count}_stop{stop:.3f}_h{hold}_r{interval}.csv")
    return next((path for path in candidates if path.exists()), None)


@dataclass
class DashboardCatalog:
    output_root: Path

    def __post_init__(self) -> None:
        self.output_root = self.output_root.resolve()
        self.records: dict[str, dict[str, Any]] = {}
        self.excluded = 0
        self.errors: list[str] = []
        self._year_cache: dict[Path, list[int]] = {}
        self._date_range_cache: dict[Path, tuple[str, str]] = {}
        self._build()

    def _relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.output_root).as_posix()
        except ValueError:
            return path.name

    def _add(self, record: dict[str, Any]) -> None:
        self.records[record["id"]] = record

    def _build(self) -> None:
        for summary_path in sorted(self.output_root.rglob("summary.json")):
            summary = _read_json(summary_path)
            if summary is None:
                self.excluded += 1
                self.errors.append(self._relative(summary_path))
                continue
            folder = summary_path.parent
            rel = self._relative(folder)
            self._add_basket_records(summary, folder, rel)
            self._add_portfolio_records(summary, folder, rel)
            self._add_comparison_records(summary, folder, rel)

    def _add_basket_records(self, summary: dict[str, Any], folder: Path, rel: str) -> None:
        segment_rows = summary.get("summary")
        daily_path = folder / "daily_equity.csv"
        if not isinstance(segment_rows, list) or not daily_path.exists():
            return
        metric = next((row for row in segment_rows if isinstance(row, dict) and row.get("segment") == "all"), None)
        if not metric:
            return
        config = summary.get("configuration") if isinstance(summary.get("configuration"), dict) else {}
        key = "basket:all"
        strategy_id = _stable_id(rel, key)
        trades_path = folder / "basket_trades.csv"
        start_date, end_date = self._series_date_range(daily_path)
        source = {
            "kind": "basket",
            "daily_path": str(daily_path),
            "trades_path": str(trades_path) if trades_path.exists() else None,
        }
        record = {
            "id": strategy_id,
            "name": _build_title(folder, "basket", {**config, **metric}),
            "family": "题材组合回测",
            "family_key": "basket",
            "run": rel,
            "period": self._period_label_from_dates(start_date, end_date, metric),
            "start_date": start_date,
            "end_date": end_date,
            "metrics": _row_metrics(metric),
            "source": source,
            "caveats": self._caveats(config, summary),
        }
        self._add(record)

    def _series_date_range(self, path: Path) -> tuple[str, str]:
        path = path.resolve()
        if path in self._date_range_cache:
            return self._date_range_cache[path]
        try:
            columns = pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns
            date_col = next((name for name in ("date", "dates") if name in columns), None)
            if date_col is None:
                result = ("", "")
            else:
                values = pd.read_csv(path, usecols=[date_col], dtype=str,
                                     encoding="utf-8-sig")[date_col]
                normalized = (values.dropna().astype(str).str.replace(r"\.0$", "", regex=True)
                              .str.replace(r"\D", "", regex=True).str.zfill(8))
                normalized = normalized[normalized.str.len() == 8]
                result = (str(normalized.min()), str(normalized.max())) if not normalized.empty else ("", "")
        except Exception:
            result = ("", "")
        self._date_range_cache[path] = result
        return result

    @staticmethod
    def _period_label_from_dates(start: str, end: str, metric: dict[str, Any]) -> str:
        if start and end:
            return start[:4] if start[:4] == end[:4] else f"{start[:4]}—{end[:4]}"
        return "区间未标注" if not metric.get("trading_days") else f"{metric['trading_days']}个交易日"

    def _trade_years(self, path: Path) -> list[int]:
        path = path.resolve()
        if path in self._year_cache:
            return self._year_cache[path]
        if not path.exists():
            self._year_cache[path] = []
            return []
        try:
            frame = pd.read_csv(path, usecols=lambda name: name in {"entry_date", "date"},
                                dtype=str, encoding="utf-8-sig")
            col = "entry_date" if "entry_date" in frame else "date" if "date" in frame else None
            if col is None:
                years = []
            else:
                years = sorted({int(value[:4]) for value in frame[col].dropna().astype(str)
                                if len(value) >= 4 and value[:4].isdigit()})
        except Exception:
            years = []
        self._year_cache[path] = years
        return years

    @staticmethod
    def _period_label(years: list[int], metric: dict[str, Any]) -> str:
        if years:
            return str(years[0]) if years[0] == years[-1] else f"{years[0]}—{years[-1]}"
        return "区间未标注" if not metric.get("trading_days") else f"{metric['trading_days']}个交易日"

    @staticmethod
    def _caveats(config: dict[str, Any], summary: dict[str, Any]) -> list[str]:
        caveats: list[str] = []
        if config.get("stock_score_file"):
            caveats.append("使用外部个股排序分数")
        if summary.get("configuration", {}).get("future_price_policy"):
            caveats.append("持有期异常价格会终止该次评估")
        return caveats

    def _add_portfolio_records(self, summary: dict[str, Any], folder: Path, rel: str) -> None:
        metrics = summary.get("portfolio_metrics")
        if not isinstance(metrics, list):
            return
        for index, metric in enumerate(metrics):
            if not isinstance(metric, dict):
                continue
            series_path = _portfolio_series_path(folder, metric)
            if series_path is None:
                self.excluded += 1
                continue
            key = f"portfolio:{index}:{metric.get('method')}:{metric.get('stock_count')}:{metric.get('stop_loss')}"
            strategy_id = _stable_id(rel, key)
            start_date, end_date = self._series_date_range(series_path)
            years = ([int(start_date[:4]), int(end_date[:4])] if start_date and end_date
                     else self._trade_years(folder / "stock_trades.csv"))
            source = {"kind": "portfolio", "daily_path": str(series_path),
                      "trades_path": None}
            record = {
                "id": strategy_id,
                "name": _build_title(folder, "portfolio", metric),
                "family": "题材内选股组合",
                "family_key": "portfolio",
                "run": rel,
                "period": self._period_label_from_dates(start_date, end_date, metric),
                "start_date": start_date,
                "end_date": end_date,
                "metrics": _row_metrics(metric),
                "source": source,
                "caveats": ["指标沿用该实验报告口径"],
            }
            self._add(record)

    def _add_comparison_records(self, summary: dict[str, Any], folder: Path, rel: str) -> None:
        comparison = summary.get("backtest", {}).get("stock_selection_comparison", [])
        curve_path = folder / "equity_curves.csv"
        if not isinstance(comparison, list) or not curve_path.exists():
            return
        try:
            curves = pd.read_csv(curve_path, dtype={"date": str}, encoding="utf-8-sig")
            if not {"theme_method", "stock_method", "date", "equity"}.issubset(curves.columns):
                return
            trades_path = folder / "trades.csv"
            trade_frame = (pd.read_csv(trades_path, dtype={"entry_date": str, "exit_date": str},
                                       encoding="utf-8-sig") if trades_path.exists() else pd.DataFrame())
            for row in comparison:
                if not isinstance(row, dict):
                    continue
                theme_method, stock_method = str(row.get("theme_method", "")), str(row.get("stock_method", ""))
                selected = curves[(curves["theme_method"].astype(str) == theme_method) &
                                  (curves["stock_method"].astype(str) == stock_method)]
                if selected.empty:
                    self.excluded += 1
                    continue
                selected = selected.sort_values("date")
                equity = pd.to_numeric(selected["equity"], errors="coerce").to_numpy(dtype=np.float64)
                dates = selected["date"].astype(str).tolist()
                variant_trades = pd.DataFrame()
                if not trade_frame.empty and {"theme_method", "stock_method"}.issubset(trade_frame.columns):
                    variant_trades = trade_frame[(trade_frame["theme_method"].astype(str) == theme_method) &
                                                 (trade_frame["stock_method"].astype(str) == stock_method)].copy()
                    if "return" not in variant_trades and "net_return" in variant_trades:
                        variant_trades["return"] = variant_trades["net_return"]
                metrics = _daily_metrics(equity, dates, None,
                                         variant_trades if not variant_trades.empty else None)
                metrics["trades"] = _int(row.get("trades"), len(variant_trades))
                metrics["win_rate"] = _float(row.get("win_rate"), metrics.get("win_rate"))
                metrics["annualized_return"] = _float(row.get("annualized_return"), metrics.get("annualized_return"))
                metrics["total_return"] = _float(row.get("total_return"), metrics.get("total_return"))
                metrics["max_drawdown"] = _float(row.get("max_drawdown_daily"), metrics.get("max_drawdown"))
                invested_ratio, active_days = self._exposure_from_trades(dates, variant_trades)
                metrics["invested_day_ratio"] = invested_ratio
                metrics["active_trade_days"] = active_days
                key = f"comparison:{theme_method}:{stock_method}"
                strategy_id = _stable_id(rel, key)
                start_date, end_date = _date_range_from_frame(selected)
                self._add({
                    "id": strategy_id,
                    "name": _build_title(folder, "comparison", row),
                    "family": "题材与选股对比",
                    "family_key": "comparison",
                    "run": rel,
                    "period": f"{start_date[:4]}—{end_date[:4]}" if start_date and end_date else "区间未标注",
                    "search_terms": f"{theme_method} {stock_method}",
                    "start_date": start_date,
                    "end_date": end_date,
                    "metrics": metrics,
                    "source": {"kind": "comparison", "daily_path": str(curve_path),
                               "trades_path": str(trades_path) if trades_path.exists() else None,
                               "theme_method": theme_method, "stock_method": stock_method},
                    "caveats": ["夏普与投入日比例由每日净值曲线重新计算"],
                })
        except Exception as error:
            self.errors.append(f"{rel}/equity_curves.csv: {type(error).__name__}")

    @staticmethod
    def _exposure_from_trades(dates: list[str], trades: pd.DataFrame) -> tuple[float | None, int | None]:
        if trades.empty or not {"entry_date", "exit_date"}.issubset(trades.columns) or not dates:
            return None, None
        position = {date: index for index, date in enumerate(dates)}
        active = np.zeros(len(dates), dtype=bool)
        for row in trades.itertuples(index=False):
            entry = str(getattr(row, "entry_date", ""))[:8]
            exit_ = str(getattr(row, "exit_date", ""))[:8]
            if entry not in position or exit_ not in position:
                continue
            left, right = position[entry], position[exit_]
            if right >= left:
                active[left:right + 1] = True
        return float(active.mean()), int(active.sum())

    def list(self, search: str = "", family: str = "all", sort: str = "sharpe",
             direction: str = "desc", page: int = 1, page_size: int = 50) -> dict[str, Any]:
        rows = list(self.records.values())
        if family != "all":
            rows = [row for row in rows if row["family_key"] == family]
        query = search.strip().casefold()
        if query:
            rows = [row for row in rows if query in " ".join(
                [row["name"], row["family"], row["run"], row["period"],
                 row.get("search_terms", "")]).casefold()]
        metric_key = {
            "sharpe": "sharpe", "annualized_return": "annualized_return",
            "max_drawdown": "max_drawdown", "trades": "trades",
            "win_rate": "win_rate", "invested_day_ratio": "invested_day_ratio",
            "name": None,
        }.get(sort, "sharpe")
        reverse = direction != "asc"
        if metric_key is None:
            rows.sort(key=lambda row: row["name"].casefold(), reverse=reverse)
        else:
            if reverse:
                rows.sort(key=lambda row: (
                    row["metrics"].get(metric_key) is None,
                    -float(row["metrics"].get(metric_key)
                           if row["metrics"].get(metric_key) is not None else 0),
                ))
            else:
                rows.sort(key=lambda row: (
                    row["metrics"].get(metric_key) is None,
                    float(row["metrics"].get(metric_key)
                          if row["metrics"].get(metric_key) is not None else 0),
                ))
        page = max(1, page)
        page_size = min(100, max(10, page_size))
        start = (page - 1) * page_size
        items = [{key: value for key, value in row.items()
                  if key not in {"source", "search_terms"}}
                 for row in rows[start:start + page_size]]
        return {"items": items, "total": len(rows),
                "page": page, "page_size": page_size,
                "pages": max(1, math.ceil(len(rows) / page_size)),
                "families": self.family_counts(), "excluded": self.excluded}

    def overview(self) -> dict[str, Any]:
        rows = list(self.records.values())
        required = ("sharpe", "annualized_return", "max_drawdown", "trades",
                    "win_rate", "invested_day_ratio")
        complete = sum(all(row["metrics"].get(key) is not None for key in required)
                       for row in rows)
        return {
            "strategies": len(rows), "runs": len({row["run"] for row in rows}),
            "families": len(self.family_counts()), "complete_metrics": complete,
            "metric_coverage": complete / len(rows) if rows else 0.0,
            "start_date": min((row["start_date"] for row in rows if row["start_date"]), default=""),
            "end_date": max((row["end_date"] for row in rows if row["end_date"]), default=""),
            "family_counts": self.family_counts(), "excluded": self.excluded,
        }

    def family_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in self.records.values():
            counts[row["family_key"]] = counts.get(row["family_key"], 0) + 1
        return counts

    def detail(self, strategy_id: str) -> dict[str, Any] | None:
        record = self.records.get(strategy_id)
        if record is None:
            return None
        source = record["source"]
        path = Path(source["daily_path"])
        try:
            frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
        except Exception as error:
            raise RuntimeError(f"读取回测曲线失败：{path.name}") from error
        kind = source["kind"]
        if kind == "basket":
            date_col = "date"
            if not {"date", "equity"}.issubset(frame.columns):
                raise RuntimeError("日度净值文件缺少 date/equity 字段")
            frame["date"] = frame["date"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(8)
            year_start, year_end = record["start_date"], record["end_date"]
            frame = frame[(frame[date_col] >= year_start) & (frame[date_col] <= year_end)].copy()
            frame["daily_return"] = pd.to_numeric(frame.get("daily_return"), errors="coerce").fillna(0.0)
            frame["equity"] = pd.to_numeric(frame["equity"], errors="coerce")
            invested = frame.get("invested", pd.Series(False, index=frame.index)).astype(str).str.lower().isin(["true", "1"])
        elif kind == "portfolio":
            date_col = "dates" if "dates" in frame.columns else "date"
            if date_col not in frame or "daily_return" not in frame:
                raise RuntimeError("组合日度文件缺少日期或收益字段")
            frame[date_col] = frame[date_col].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(8)
            frame["daily_return"] = pd.to_numeric(frame["daily_return"], errors="coerce").fillna(0.0)
            frame["equity"] = pd.to_numeric(frame.get("equity"), errors="coerce")
            if frame["equity"].isna().all():
                frame["equity"] = (1.0 + frame["daily_return"]).cumprod()
            invested = frame.get("invested", pd.Series(False, index=frame.index)).astype(str).str.lower().isin(["true", "1"])
        else:
            date_col = "date"
            theme_method, stock_method = source["theme_method"], source["stock_method"]
            frame = frame[(frame["theme_method"].astype(str) == theme_method) &
                          (frame["stock_method"].astype(str) == stock_method)].copy()
            frame[date_col] = (frame[date_col].astype(str)
                               .str.replace(r"\.0$", "", regex=True).str.zfill(8))
            frame = frame.sort_values(date_col)
            frame["equity"] = pd.to_numeric(frame["equity"], errors="coerce")
            frame["daily_return"] = frame["equity"].pct_change().fillna(0.0)
            trades = self._load_trades(record)
            invested = pd.Series(False, index=frame.index)
            if not trades.empty:
                exposure, _ = self._exposure_from_trades(
                    frame[date_col].astype(str).tolist(), trades)
                if exposure is not None and {"entry_date", "exit_date"}.issubset(trades.columns):
                    positions = {date: index for index, date in enumerate(frame[date_col].astype(str))}
                    flags = np.zeros(len(frame), dtype=bool)
                    for trade in trades.itertuples(index=False):
                        left = positions.get(str(getattr(trade, "entry_date", ""))[:8])
                        right = positions.get(str(getattr(trade, "exit_date", ""))[:8])
                        if left is not None and right is not None and right >= left:
                            flags[left:right + 1] = True
                    invested = pd.Series(flags, index=frame.index)
        frame = frame.dropna(subset=["equity"]).sort_values(date_col)
        frame = frame[np.isfinite(frame["equity"]) & (frame["equity"] > 0)]
        frame["drawdown"] = frame["equity"] / frame["equity"].cummax() - 1.0
        monthly = self._monthly_returns(frame, date_col)
        if kind != "comparison":
            trades = self._load_trades(record)
        metrics = dict(record["metrics"])
        return {"strategy": {key: value for key, value in record.items() if key != "source"},
                "metrics": metrics,
                "daily": [{"date": str(row[date_col]), "return": float(row["daily_return"]),
                           "equity": float(row["equity"]), "drawdown": float(row["drawdown"]),
                           "invested": bool(flag)}
                          for (_, row), flag in zip(frame.iterrows(), invested.loc[frame.index].tolist())],
                "monthly": monthly,
                "trades": trades.to_dict(orient="records"),
                "trade_detail_label": self._trade_label(kind, trades),
                "notes": record.get("caveats", [])}

    @staticmethod
    def _monthly_returns(frame: pd.DataFrame, date_col: str) -> list[dict[str, Any]]:
        dates = pd.to_datetime(frame[date_col].astype(str), format="%Y%m%d", errors="coerce")
        work = frame.assign(_month=dates.dt.strftime("%Y-%m"))
        result = []
        for month, group in work.dropna(subset=["_month"]).groupby("_month", sort=True):
            values = pd.to_numeric(group["daily_return"], errors="coerce").fillna(0.0).to_numpy(float)
            result.append({"month": month, "return": float(np.prod(1.0 + values) - 1.0),
                           "trading_days": int(len(group))})
        return result

    @staticmethod
    def _load_trades(record: dict[str, Any]) -> pd.DataFrame:
        path_value = record["source"].get("trades_path")
        if not path_value:
            return pd.DataFrame()
        path = Path(path_value)
        if not path.exists():
            return pd.DataFrame()
        try:
            frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        except Exception:
            return pd.DataFrame()
        source = record["source"]
        if source["kind"] == "comparison" and {"theme_method", "stock_method"}.issubset(frame.columns):
            frame = frame[(frame["theme_method"].astype(str) == source["theme_method"]) &
                          (frame["stock_method"].astype(str) == source["stock_method"])]
        if "return" not in frame:
            for candidate in ("net_return", "net_return_pct"):
                if candidate in frame:
                    frame["return"] = frame[candidate]
                    break
        return frame.fillna("")

    @staticmethod
    def _trade_label(kind: str, trades: pd.DataFrame) -> str:
        if trades.empty:
            return "本实验未保存可对应到该策略的逐笔明细；日度与月度净值仍可查看。"
        if kind == "comparison":
            return "该对比策略对应的 walk-forward 选股记录。"
        if kind == "basket":
            return "组合持仓交易记录。"
        return "该实验单股信号记录；组合收益以日度净值曲线为准。"

