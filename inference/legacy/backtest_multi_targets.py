# -*- coding: utf-8 -*-
"""
基于每日预测结果进行回测：
    持仓周期 2 天，每日选取 pred_next_2d_7d_log_return > threshold 且 composite_score 最高的 top_k 只股票，
    等权买入，持有 2 个交易日后卖出。考虑涨停买不进、停牌等情况。

用法：
    python backtest_multi_targets.py `
        --predictions all_predictions.csv `
        --data_dir D:/tool/dataset/quant_data `
        --start_date 2016-01-01 `
        --end_date 2026-04-27 `
        --output_dir ./backtest_results `
        --threshold 0.5
"""

import os
import json
import re
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from collections import deque
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


# ======================================================================
#  股票代码规范化
# ======================================================================
def normalize_stock_code(code):
    if not isinstance(code, str):
        return str(code)
    code = code.strip().upper()
    if "." in code:
        parts = code.split(".")
        if len(parts) == 2 and len(parts[0]) == 6 and parts[0].isdigit():
            return parts[0] + "." + parts[1]
    for prefix in ("SH", "SZ", "BJ"):
        if code.startswith(prefix):
            rest = code[len(prefix):]
            if rest.isdigit() and len(rest) == 6:
                return rest + "." + prefix
    if len(code) == 6 and code.isdigit():
        c0 = code[0]
        if c0 in ("6", "9", "5", "8"):
            return code + ".SH"
        elif c0 in ("0", "3", "2"):
            return code + ".SZ"
        elif c0 == "4":
            return code + ".BJ"
        else:
            return code + ".SH"
    return code


def is_valid_stock_code(code):
    if not isinstance(code, str):
        return False
    c = code.strip().upper()
    return bool(re.match(r"^\d{6}(\.[A-Z]{2})?$", c) or re.match(r"^(SH|SZ|BJ)\d{6}$", c))


# ======================================================================
#  JSONL 解析 & OHLCV 提取
# ======================================================================
def _parse_jsonl_file(fpath):
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    merged = {}
    try:
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        merged.update(obj)
                except Exception:
                    continue
    except Exception:
        pass
    return merged


def _extract_ohlcv_records(data, date_s):
    if not isinstance(data, dict):
        return []
    for wk in ("data", "stocks", "items", "result", "stock_data"):
        if wk in data and isinstance(data[wk], dict):
            inner = data[wk]
            if any(is_valid_stock_code(k) for k in list(inner.keys())[:5]):
                data = inner
                break
    records = []
    for code, payload in data.items():
        if not is_valid_stock_code(code) or not isinstance(payload, dict):
            continue
        stock_code = payload.get("code", "")
        if not stock_code or not isinstance(stock_code, str):
            stock_code = normalize_stock_code(code)
        else:
            stock_code = normalize_stock_code(stock_code)
        minute_list = payload.get("d")
        if not isinstance(minute_list, list) or not minute_list:
            continue
        opens, closes, highs, lows, vols = [], [], [], [], []
        for rec in minute_list:
            if not isinstance(rec, (list, tuple)) or len(rec) < 6:
                continue
            try:
                opens.append(float(rec[1]))
                closes.append(float(rec[2]))
                highs.append(float(rec[3]))
                lows.append(float(rec[4]))
                vols.append(float(rec[5]))
            except (ValueError, TypeError, IndexError):
                continue
        if not opens:
            continue
        records.append((
            stock_code, date_s,
            opens[0], max(highs), min(lows), closes[-1], sum(vols)
        ))
    return records


# ======================================================================
#  缓存构建 & 加载
# ======================================================================
def get_cache_path():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cache_dir = os.path.join(script_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, "daily_prices_cache.pkl")


def build_daily_price_cache(data_dir, cache_path):
    print("正在从原始 JSON 构建价格缓存（首次运行需等待几分钟）...")
    files = []
    for fname in os.listdir(data_dir):
        if fname.startswith("hs_quant_base_") and fname.endswith(".json"):
            date_str = fname.split("_")[-1].split(".")[0]
            try:
                dt = datetime.strptime(date_str, "%Y%m%d")
                files.append((dt, os.path.join(data_dir, fname)))
            except ValueError:
                continue
    files.sort()
    print(f"共扫描到 {len(files)} 个 JSON 文件")
    if not files:
        print(f"警告：未找到 hs_quant_base_*.json，请检查 data_dir: {data_dir}")
        empty = pd.DataFrame(columns=["date", "stock_code", "open", "high", "low", "close", "volume"])
        empty.to_pickle(cache_path)
        return empty
    rows = []
    error_count = 0
    for dt, fpath in files:
        date_s = dt.strftime("%Y-%m-%d")
        try:
            data = _parse_jsonl_file(fpath)
            if data:
                rows.extend(_extract_ohlcv_records(data, date_s))
        except Exception as e:
            error_count += 1
            if error_count <= 3:
                print(f"  解析失败 {os.path.basename(fpath)}: {e}")
    df = pd.DataFrame(rows, columns=["stock_code", "date", "open", "high", "low", "close", "volume"])
    df.to_pickle(cache_path)
    print(f"缓存已保存至 {cache_path}，共 {len(df)} 条日线记录")
    if not df.empty:
        sample = sorted(df["stock_code"].unique())[:5]
        print(f"示例股票代码: {sample}")
    else:
        print("警告：未能解析出任何 OHLCV 记录！")
    return df


def load_daily_prices(data_dir, start_date=None, end_date=None):
    if isinstance(start_date, str):
        start_date = datetime.strptime(start_date, "%Y-%m-%d")
    if isinstance(end_date, str):
        end_date = datetime.strptime(end_date, "%Y-%m-%d")
    cache_path = get_cache_path()
    if not os.path.exists(cache_path):
        build_daily_price_cache(data_dir, cache_path)
    print("正在加载价格缓存...")
    df = pd.read_pickle(cache_path)
    need_rebuild = False
    if isinstance(df, pd.DataFrame) and df.empty:
        need_rebuild = True
    elif not isinstance(df, pd.DataFrame) or "date" not in df.columns or "stock_code" not in df.columns:
        need_rebuild = True
    if need_rebuild:
        print("缓存为空或格式异常，删除并重新构建...")
        if os.path.exists(cache_path):
            os.remove(cache_path)
        build_daily_price_cache(data_dir, cache_path)
        df = pd.read_pickle(cache_path)
        if df.empty:
            raise ValueError(f"无法从 {data_dir} 构建有效的价格缓存。")
    df["stock_code"] = df["stock_code"].astype(str).apply(normalize_stock_code)
    df["date"] = pd.to_datetime(df["date"])
    if start_date:
        df = df[df["date"] >= start_date]
    if end_date:
        df = df[df["date"] <= end_date]
    if df.empty:
        raise ValueError(f"在 {start_date} ~ {end_date} 日期范围内无价格数据。")
    df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
    stocks = sorted(df["stock_code"].unique())
    trading_dates = sorted(df["date_str"].unique())
    print(f"价格数据: {len(trading_dates)} 个交易日, {len(stocks)} 只股票, {len(df)} 条记录")
    open_prices  = df.pivot(index="date_str", columns="stock_code", values="open")  .reindex(index=trading_dates, columns=stocks)
    close_prices = df.pivot(index="date_str", columns="stock_code", values="close").reindex(index=trading_dates, columns=stocks)
    high_prices  = df.pivot(index="date_str", columns="stock_code", values="high")  .reindex(index=trading_dates, columns=stocks)
    low_prices   = df.pivot(index="date_str", columns="stock_code", values="low")   .reindex(index=trading_dates, columns=stocks)
    volumes      = df.pivot(index="date_str", columns="stock_code", values="volume").reindex(index=trading_dates, columns=stocks)
    prev_close   = close_prices.shift(1)
    all_dates = [datetime.strptime(d, "%Y-%m-%d") for d in trading_dates]
    return open_prices, close_prices, high_prices, low_prices, volumes, prev_close, all_dates


# ======================================================================
#  涨停判断
# ======================================================================
def is_limit_up(stock, date, open_prices, prev_close, high_prices, low_prices):
    try:
        if stock not in prev_close.columns or date not in prev_close.index:
            return False
        prev = prev_close.loc[date, stock]
        if pd.isna(prev) or prev <= 0:
            return False
        limit = prev * 1.1
        if stock not in open_prices.columns or date not in open_prices.index:
            return True   # 没有开盘价数据 → 视为买不进
        op = open_prices.loc[date, stock]
        if pd.isna(op):
            return True   # 停牌
        if op >= limit * 0.995:
            return True   # 开盘涨停
        if stock in low_prices.columns and date in low_prices.index:
            lp = low_prices.loc[date, stock]
            if not pd.isna(lp) and lp >= limit * 0.995:
                return True   # 最低价也在涨停价之上
        return False
    except Exception:
        return False


# ======================================================================
#  回测核心
# ======================================================================
def run_backtest(predictions_df, open_prices, close_prices, high_prices, low_prices,
                 prev_close, start_date, end_date,
                 holding_days=2, top_k=5, threshold=0.9, commission=0.0003, stamp_tax=0.001):
    """回测主函数。"""
    pred = predictions_df.copy()
    pred["stock_code"] = pred["stock_code"].astype(str).apply(normalize_stock_code)

    available = set(open_prices.columns) & set(close_prices.columns)
    mask = pred["stock_code"].isin(available)
    n_missing = (~mask).sum()
    if n_missing > 0:
        missing = pred.loc[~mask, "stock_code"].unique()
        print(f"警告：预测数据中 {n_missing} 只股票在价格数据中缺失，将被忽略。")
        print(f"   缺失示例: {list(missing[:10])}")
    pred = pred[mask].copy()
    if pred.empty:
        raise ValueError("过滤后预测数据为空，无股票可回测。")

    def _fix_date(s):
        s = str(s).strip()
        if len(s) == 8 and s.isdigit():
            return f"{s[:4]}-{s[4:6]}-{s[6:]}"
        return s

    pred["date"] = pred["date"].apply(_fix_date)
    print(f"预测日期示例: '{pred['date'].iloc[0]}' | 价格日期示例: '{open_prices.index[0]}'")

    trading_dates = sorted(pred["date"].unique())

    start_str = start_date.strftime("%Y-%m-%d") if isinstance(start_date, datetime) else str(start_date)
    end_str   = end_date.strftime("%Y-%m-%d")   if isinstance(end_date, datetime)   else str(end_date)
    trading_dates = [d for d in trading_dates if start_str <= d <= end_str]
    if not trading_dates:
        raise ValueError("无有效交易日")

    date_to_idx = {d: i for i, d in enumerate(trading_dates)}

    # ---- 诊断：打印 pred_next_2d_7d_log_return 分布 ----
    ret_col = "pred_next_2d_7d_log_return"
    if ret_col in pred.columns:
        vals = pred[ret_col]
        print(f"\n{'='*50}")
        print(f"  pred_next_2d_7d_log_return 分布诊断")
        print(f"{'='*50}")
        print(f"  样本数:   {len(vals):,}")
        print(f"  均值:     {vals.mean():.6f}")
        print(f"  标准差:   {vals.std():.6f}")
        print(f"  最小值:   {vals.min():.6f}")
        print(f"  5%分位:   {vals.quantile(0.05):.6f}")
        print(f"  25%分位:  {vals.quantile(0.25):.6f}")
        print(f"  中位数:   {vals.quantile(0.50):.6f}")
        print(f"  75%分位:  {vals.quantile(0.75):.6f}")
        print(f"  95%分位:  {vals.quantile(0.95):.6f}")
        print(f"  最大值:   {vals.max():.6f}")
        for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            n_pass = (vals > t).sum()
            n_days_pass = pred[vals > t]["date"].nunique()
            print(f"  > {t}:     {n_pass:>8,} 条 ({n_pass/len(vals)*100:5.1f}%)  覆盖 {n_days_pass} 个交易日")
        print(f"  当前阈值: > {threshold}")
        n_pass = (vals > threshold).sum()
        print(f"  通过阈值: {n_pass:>8,} 条 ({n_pass/len(vals)*100:5.1f}%)")
        print(f"{'='*50}\n")

    cash = 1.0
    holdings = {}
    buy_queue = deque()
    equity_curve = []
    daily_positions = []
    total_buy_signals = 0
    total_buy_executed = 0
    total_limit_up_skipped = 0

    for idx, today in enumerate(trading_dates):

        # 1. 卖出到期持仓
        to_sell = [
            s for s, info in holdings.items()
            if (idx - date_to_idx.get(info["buy_date"], idx)) >= holding_days
        ]
        for stock in to_sell:
            sp = None
            # 优先使用当日开盘价
            if stock in open_prices.columns and today in open_prices.index:
                sp = open_prices.loc[today, stock]
            # 若无开盘价，尝试用前一日收盘价
            if sp is None or pd.isna(sp) or sp <= 0:
                if idx > 0:
                    prev_d = trading_dates[idx - 1]
                    if stock in close_prices.columns and prev_d in close_prices.index:
                        sp = close_prices.loc[prev_d, stock]
            # 🔧修复：若仍然无法获得任何有效价格，推迟卖出，保留持仓
            if sp is None or pd.isna(sp) or sp <= 0:
                continue   # 不删除持仓，下个交易日继续尝试卖出

            amt = holdings[stock]["shares"] * sp
            cash += amt * (1 - commission - stamp_tax)
            # >>> 诊断日志：打印前20笔卖出的收益率 <<<
            if total_buy_executed <= 20:
                buy_p = holdings[stock]["buy_price"]
                trade_ret = (sp / buy_p - 1)
                print(f"  卖出日志 [{total_buy_executed}]: {today} 卖出 {stock} | "
                      f"买入价 {buy_p:.2f} -> 卖出价 {sp:.2f} | 单笔收益 {trade_ret:.4%}")
            del holdings[stock]

        # 2. 执行队列中的买入
        if buy_queue and buy_queue[0][0] == today:
            _, buy_list = buy_queue.popleft()
            if buy_list:
                position_ratio = 0.2
                cap = (cash * position_ratio) / len(buy_list)
                # cap = cash / len(buy_list)
                for stock in buy_list:
                    if stock not in open_prices.columns or today not in open_prices.index:
                        continue
                    bp = open_prices.loc[today, stock]
                    if pd.isna(bp) or bp <= 0:
                        continue
                    if is_limit_up(stock, today, open_prices, prev_close, high_prices, low_prices):
                        total_limit_up_skipped += 1
                        continue
                    shares = cap / (bp * (1 + commission))
                    cost = shares * bp * (1 + commission)
                    if cost > cash:
                        shares = cash / (bp * (1 + commission))
                        cost = shares * bp * (1 + commission)
                    cash -= cost
                    holdings[stock] = {"buy_price": bp, "shares": shares, "buy_date": today}
                    total_buy_executed += 1

        # 3. 生成明日买入信号
        day_pred = pred[pred["date"] == today]
        qualified = day_pred[day_pred[ret_col] > threshold]
        top = qualified.nlargest(top_k, "composite_score")["stock_code"].tolist()
        # top = day_pred.nsmallest(top_k, ret_col)["stock_code"].tolist()
        top = [s for s in top if s in open_prices.columns]
        if idx + 1 < len(trading_dates) and top:
            buy_queue.append((trading_dates[idx + 1], top))
            total_buy_signals += len(top)

        # 4. 计算权益
        equity = cash
        for stock, info in holdings.items():
            cp = info["buy_price"]
            if stock in close_prices.columns and today in close_prices.index:
                val = close_prices.loc[today, stock]
                if not pd.isna(val):
                    cp = val
            equity += info["shares"] * cp
        equity_curve.append((today, equity))
        daily_positions.append(len(holdings))

    # 5. 统计
    print(f"交易统计: 买入信号 {total_buy_signals} 次, 实际成交 {total_buy_executed} 次, "
          f"涨停跳过 {total_limit_up_skipped} 次")

    eq_df = pd.DataFrame(equity_curve, columns=["date", "equity"])
    eq_df["date"] = pd.to_datetime(eq_df["date"])
    eq_df.set_index("date", inplace=True)
    eq_df["returns"] = eq_df["equity"].pct_change().fillna(0)

    n_days = len(eq_df)
    total_ret = eq_df["equity"].iloc[-1] - 1
    ann_ret = (1 + total_ret) ** (252 / n_days) - 1 if n_days > 0 else 0
    peak = eq_df["equity"].cummax()
    max_dd = ((peak - eq_df["equity"]) / peak).max()
    std = eq_df["returns"].std()
    sharpe = np.sqrt(252) * eq_df["returns"].mean() / std if std > 0 else 0
    win_rate = (eq_df["returns"] > 0).mean()
    calmar = ann_ret / max_dd if max_dd > 0 else 0

    stats = {
        "总收益率":     float(total_ret),
        "年化收益率":   float(ann_ret),
        "最大回撤":     float(max_dd),
        "夏普比率":     float(sharpe),
        "Calmar比率":   float(calmar),
        "胜率":         float(win_rate),
        "日均持仓数":   float(np.mean(daily_positions)) if daily_positions else 0.0,
        "交易天数":     int(n_days),
        "买入信号次数": total_buy_signals,
        "实际成交次数": total_buy_executed,
        "涨停跳过次数": total_limit_up_skipped,
    }
    return eq_df, stats


# ======================================================================
#  主函数
# ======================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions",  required=True)
    parser.add_argument("--data_dir",     required=True)
    parser.add_argument("--start_date",   required=True)
    parser.add_argument("--end_date",     required=True)
    parser.add_argument("--output_dir",   default="./backtest_results")
    parser.add_argument("--holding_days", type=int, default=3)
    parser.add_argument("--top_k",        type=int, default=5)
    parser.add_argument("--threshold",    type=float, default=0.5,
                        help="pred_next_2d_7d_log_return 选股阈值，默认 0.9")
    parser.add_argument("--commission",   type=float, default=0.0003)
    parser.add_argument("--stamp_tax",    type=float, default=0.001)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("加载预测数据...")
    pred_df = pd.read_csv(args.predictions)
    print(f"预测数据行数: {len(pred_df)}")

    print("加载每日价格数据...")
    open_p, close_p, high_p, low_p, vol_p, prev_c, all_dates = load_daily_prices(
        args.data_dir, args.start_date, args.end_date,
    )
    print("价格数据加载完成")
    # print(f'all_dates={all_dates}, open={open_p} , close_p={close_p}, high_p={high_p}, low_p={low_p}, vol_p={vol_p}, prev={prev_c}')

    equity, stats = run_backtest(
        pred_df, open_p, close_p, high_p, low_p, prev_c,
        args.start_date, args.end_date,
        holding_days=args.holding_days,
        top_k=args.top_k,
        threshold=args.threshold,
        commission=args.commission,
        stamp_tax=args.stamp_tax,
    )

    print("\n" + "=" * 40)
    print("          回测绩效")
    print("=" * 40)
    for k, v in stats.items():
        if "率" in k or "比率" in k:
            print(f"  {k}:\t{v:.4%}")
        elif "次数" in k or "天数" in k:
            print(f"  {k}:\t{v}")
        elif k == "日均持仓数":
            print(f"  {k}:\t{v:.1f}")
        else:
            print(f"  {k}:\t{v:.4f}")
    print("=" * 40)

    equity.to_csv(os.path.join(args.output_dir, "equity_curve.csv"))

    fig, axes = plt.subplots(2, 1, figsize=(14, 10),
                              gridspec_kw={"height_ratios": [2, 1]})
    ax1 = axes[0]
    equity["equity"].plot(ax=ax1, title="Portfolio Equity Curve",
                           grid=True, color="#2196F3", linewidth=1.2)
    ax1.set_ylabel("Equity")
    ax1.axhline(y=1.0, color="gray", linestyle="--", alpha=0.5)

    ax2 = axes[1]
    peak = equity["equity"].cummax()
    dd = (peak - equity["equity"]) / peak
    dd.plot(ax=ax2, title="Drawdown", grid=True, color="#F44336", linewidth=0.8)
    ax2.set_ylabel("Drawdown")
    ax2.set_xlabel("Date")
    ax2.invert_yaxis()

    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "equity_curve.png"), dpi=150)
    plt.close()

    with open(os.path.join(args.output_dir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存至 {args.output_dir}")


if __name__ == "__main__":
    main()