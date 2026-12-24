# -*- coding: utf-8 -*-
"""
基于每日预测结果进行回测：
    持仓周期 2 天，每日选取 pred_next_2d_7d_log_return > 0.9 且 composite_score 最高的 5 只股票，
    等权买入，持有 2 个交易日后卖出。考虑涨停买不进、停牌等情况。
    使用原始 quant 数据获取开盘价/收盘价，评估回测绩效。

用法：
    python backtest_multi_target.py `
        --predictions all_predictions.csv `
        --data_dir D:/tool/dataset/quant_data `
        --start_date 2016-01-01 `
        --end_date 2026-04-27 `
        --output_dir ./backtest_results
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import defaultdict, deque
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ==================== 数据加载函数（带缓存与回退） ====================
def get_cache_path():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    cache_dir = os.path.join(script_dir, 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, 'daily_prices_cache.pkl')

def build_daily_price_cache(data_dir, cache_path):
    """
    遍历 data_dir 下所有 hs_quant_base_*.json，提取每日 OHLCV 数据，
    保存为 Pickle 文件。返回构建的 DataFrame（可能为空）。
    """
    print("正在从原始 JSON 构建价格缓存（首次运行需等待几分钟）...")
    files = []
    for f in os.listdir(data_dir):
        if f.startswith('hs_quant_base_') and f.endswith('.json'):
            try:
                date_str = f.split('_')[3].split('.')[0]
                date = datetime.strptime(date_str, '%Y%m%d')
                files.append((date, os.path.join(data_dir, f)))
            except Exception as e:
                print(f"跳过无法解析日期的文件: {f}, 错误: {e}")
                continue
    files.sort(key=lambda x: x[0])
    print(f"找到 {len(files)} 个交易日文件")

    if len(files) == 0:
        print("警告：未找到任何符合条件的 JSON 文件，请检查 data_dir 路径和文件命名。")
        return pd.DataFrame()

    records = []
    for date, fpath in files:
        date_s = date.strftime('%Y-%m-%d')
        with open(fpath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except:
                    continue
                for code, stock_data in data.items():
                    if len(code) != 8:   # 只保留标准 8 位代码，如 600000.SH
                        continue
                    minute_list = stock_data.get('d', [])
                    if not minute_list:
                        continue
                    opens, closes, highs, lows, vols = [], [], [], [], []
                    for rec in minute_list:
                        if len(rec) < 6:
                            continue
                        opens.append(rec[1])
                        closes.append(rec[2])
                        highs.append(rec[3])
                        lows.append(rec[4])
                        vols.append(rec[5])
                    if not opens:
                        continue
                    records.append({
                        'date': date_s,
                        'stock_code': code,
                        'open': opens[0],
                        'high': max(highs),
                        'low': min(lows),
                        'close': closes[-1],
                        'volume': sum(vols)
                    })

    df = pd.DataFrame(records)
    print(f"共提取 {len(df)} 条日线记录")
    if len(df) > 0:
        print(f"示例数据:\n{df.head(2)}")
        df.to_pickle(cache_path)
        print(f"缓存已保存至 {cache_path}")
    else:
        print("错误：未提取到任何有效记录，缓存未保存。")
    return df

def load_daily_prices_without_cache(data_dir, start_date=None, end_date=None):
    """
    旧版逐文件读取方法（备选方案，当缓存无效时使用）。
    返回 open_prices, close_prices, high_prices, low_prices, volumes, prev_close, all_dates
    """
    print("回退到无缓存模式，逐文件加载（速度较慢）...")
    # 原版逻辑，但做了整合
    if isinstance(start_date, str):
        start_date = datetime.strptime(start_date, '%Y-%m-%d')
    if isinstance(end_date, str):
        end_date = datetime.strptime(end_date, '%Y-%m-%d')

    files = []
    for f in os.listdir(data_dir):
        if f.startswith('hs_quant_base_') and f.endswith('.json'):
            try:
                date_str = f.split('_')[3].split('.')[0]
                date = datetime.strptime(date_str, '%Y%m%d')
                if start_date and date < start_date:
                    continue
                if end_date and date > end_date:
                    continue
                files.append((date, os.path.join(data_dir, f)))
            except:
                continue
    files.sort(key=lambda x: x[0])

    all_dates = sorted(list(set([d for d, _ in files])))
    stocks = set()
    for _, fpath in files:
        with open(fpath, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    for code in data.keys():
                        if len(code) == 8:
                            stocks.add(code)
                except:
                    continue
    stocks = sorted(stocks)
    dates_str = [d.strftime('%Y-%m-%d') for d in all_dates]

    open_prices = pd.DataFrame(np.nan, index=dates_str, columns=stocks)
    close_prices = pd.DataFrame(np.nan, index=dates_str, columns=stocks)
    high_prices = pd.DataFrame(np.nan, index=dates_str, columns=stocks)
    low_prices = pd.DataFrame(np.nan, index=dates_str, columns=stocks)
    volumes = pd.DataFrame(np.nan, index=dates_str, columns=stocks)

    for date, fpath in files:
        date_s = date.strftime('%Y-%m-%d')
        with open(fpath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except:
                    continue
                for code, stock_data in data.items():
                    if code not in stocks:
                        continue
                    minute_list = stock_data.get('d', [])
                    if not minute_list:
                        continue
                    opens_list, closes_list, highs_list, lows_list, vol_list = [], [], [], [], []
                    for rec in minute_list:
                        if len(rec) < 6:
                            continue
                        opens_list.append(rec[1])
                        closes_list.append(rec[2])
                        highs_list.append(rec[3])
                        lows_list.append(rec[4])
                        vol_list.append(rec[5])
                    if not opens_list:
                        continue
                    open_prices.at[date_s, code] = opens_list[0]
                    close_prices.at[date_s, code] = closes_list[-1]
                    high_prices.at[date_s, code] = max(highs_list)
                    low_prices.at[date_s, code] = min(lows_list)
                    volumes.at[date_s, code] = sum(vol_list)

    prev_close = close_prices.shift(1)
    return open_prices, close_prices, high_prices, low_prices, volumes, prev_close, all_dates

def load_daily_prices(data_dir, start_date=None, end_date=None):
    """
    主加载函数：优先从 pickle 缓存加载，若缓存为空则自动删除并回退到无缓存模式，
    并在成功后重新生成缓存。
    """
    cache_path = get_cache_path()
    if os.path.exists(cache_path):
        print("检测到价格缓存，正在读取...")
        df = pd.read_pickle(cache_path)
        if df.empty:
            print("缓存文件为空，已删除并重新构建...")
            os.remove(cache_path)
        else:
            # 缓存有效，继续处理
            df['date'] = pd.to_datetime(df['date'])
            if start_date:
                if isinstance(start_date, str):
                    start_date = datetime.strptime(start_date, '%Y-%m-%d')
                df = df[df['date'] >= start_date]
            if end_date:
                if isinstance(end_date, str):
                    end_date = datetime.strptime(end_date, '%Y-%m-%d')
                df = df[df['date'] <= end_date]

            df['date_str'] = df['date'].dt.strftime('%Y-%m-%d')
            stocks = sorted(df['stock_code'].unique())
            trading_dates = sorted(df['date_str'].unique())

            open_prices = df.pivot(index='date_str', columns='stock_code', values='open')
            open_prices = open_prices.reindex(index=trading_dates, columns=stocks)

            close_prices = df.pivot(index='date_str', columns='stock_code', values='close')
            close_prices = close_prices.reindex(index=trading_dates, columns=stocks)

            high_prices = df.pivot(index='date_str', columns='stock_code', values='high')
            high_prices = high_prices.reindex(index=trading_dates, columns=stocks)

            low_prices = df.pivot(index='date_str', columns='stock_code', values='low')
            low_prices = low_prices.reindex(index=trading_dates, columns=stocks)

            volumes = df.pivot(index='date_str', columns='stock_code', values='volume')
            volumes = volumes.reindex(index=trading_dates, columns=stocks)

            prev_close = close_prices.shift(1)
            all_dates = [datetime.strptime(d, '%Y-%m-%d') for d in trading_dates]
            print("价格缓存加载完成")
            return open_prices, close_prices, high_prices, low_prices, volumes, prev_close, all_dates

    # 如果缓存不存在或为空，则走构建/回退流程
    print("构建新的价格缓存...")
    df = build_daily_price_cache(data_dir, cache_path)
    if df.empty:
        print("缓存构建失败（记录为0），将使用无缓存模式并跳过缓存保存。")
        # 直接使用无缓存加载，不再尝试保存
        return load_daily_prices_without_cache(data_dir, start_date, end_date)
    else:
        # 构建成功，保存缓存后，重新调用本函数以走缓存分支
        print("缓存构建成功，重新读取...")
        return load_daily_prices(data_dir, start_date, end_date)

# ==================== 以下函数与原版一致 ====================
def is_limit_up(stock, date, open_prices, prev_close, high_prices, low_prices):
    if prev_close is None or stock not in prev_close.columns:
        return False
    prev = prev_close.loc[date, stock]
    if pd.isna(prev) or prev <= 0:
        return False
    limit_price = prev * 1.1
    open_p = open_prices.loc[date, stock]
    low_p = low_prices.loc[date, stock]
    if pd.isna(open_p):
        return True
    if open_p >= limit_price * 0.995 or (not pd.isna(low_p) and low_p >= limit_price * 0.995):
        return True
    return False

def run_backtest(predictions_df, open_prices, close_prices, high_prices, low_prices, prev_close,
                 start_date, end_date, holding_days=2, top_k=5, commission=0.0003, stamp_tax=0.001):
    available_stocks = set(open_prices.columns) & set(close_prices.columns)
    missing_mask = ~predictions_df['stock_code'].isin(available_stocks)
    if missing_mask.any():
        missing_stocks = predictions_df.loc[missing_mask, 'stock_code'].unique()
        print(f"警告：预测数据中存在 {len(missing_stocks)} 只股票在价格数据中缺失，将被忽略。")
        print(f"   缺失股票示例: {missing_stocks[:10]}")
        predictions_df = predictions_df[~missing_mask].copy()

    predictions_df['date'] = predictions_df['date'].astype(str)
    trading_dates = sorted(predictions_df['date'].unique())
    trading_dates = [d for d in trading_dates if start_date <= d <= end_date]
    if not trading_dates:
        raise ValueError("无有效交易日")

    cash = 1.0
    holdings = {}
    buy_queue = deque()
    equity_curve = []
    daily_positions = []

    for idx, today in enumerate(trading_dates):
        # 卖出
        to_sell = []
        for stock, info in holdings.items():
            buy_idx = trading_dates.index(info['buy_date'])
            if idx - buy_idx >= holding_days:
                to_sell.append(stock)
        for stock in to_sell:
            if stock in open_prices.columns and today in open_prices.index:
                sell_price = open_prices.loc[today, stock]
            else:
                sell_price = None
            if pd.isna(sell_price) or sell_price <= 0:
                prev_day = trading_dates[idx-1] if idx > 0 else today
                if stock in close_prices.columns and prev_day in close_prices.index:
                    sell_price = close_prices.loc[prev_day, stock]
                else:
                    sell_price = 0
            shares = holdings[stock]['shares']
            sell_amount = shares * sell_price
            cost = sell_amount * (commission + stamp_tax)
            cash += sell_amount - cost
            del holdings[stock]

        # 买入
        buy_list = []
        if buy_queue:
            buy_date, stocks_to_buy = buy_queue[0]
            if buy_date == today:
                buy_queue.popleft()
                buy_list = stocks_to_buy
        if buy_list:
            n_buy = len(buy_list)
            if n_buy > 0:
                capital_per_stock = cash / n_buy
                for stock in buy_list:
                    if stock not in open_prices.columns or today not in open_prices.index:
                        continue
                    buy_price = open_prices.loc[today, stock]
                    if pd.isna(buy_price) or buy_price <= 0:
                        continue
                    if is_limit_up(stock, today, open_prices, prev_close, high_prices, low_prices):
                        continue
                    shares = capital_per_stock / buy_price
                    cost_with_fee = shares * buy_price * (1 + commission)
                    if cost_with_fee > cash:
                        shares = cash / (buy_price * (1 + commission))
                        cost_with_fee = shares * buy_price * (1 + commission)
                    cash -= cost_with_fee
                    holdings[stock] = {'buy_price': buy_price, 'shares': shares, 'buy_date': today}

        # 下一个交易日信号
        pred_today = predictions_df[predictions_df['date'] == today]
        cond = pred_today['pred_next_2d_7d_log_return'] > 0.9
        top_stocks = pred_today[cond].nlargest(top_k, 'composite_score')['stock_code'].tolist()
        top_stocks = [s for s in top_stocks if s in open_prices.columns]
        next_day = trading_dates[idx+1] if idx+1 < len(trading_dates) else None
        if next_day and top_stocks:
            buy_queue.append((next_day, top_stocks))

        # 权益
        total_value = cash
        for stock, info in holdings.items():
            if stock in close_prices.columns and today in close_prices.index:
                close_p = close_prices.loc[today, stock]
            else:
                close_p = None
            if pd.isna(close_p):
                close_p = info['buy_price']
            total_value += info['shares'] * close_p
        equity_curve.append((today, total_value))
        daily_positions.append(len(holdings))

    equity_df = pd.DataFrame(equity_curve, columns=['date', 'equity'])
    equity_df['date'] = pd.to_datetime(equity_df['date'])
    equity_df.set_index('date', inplace=True)
    equity_df['returns'] = equity_df['equity'].pct_change().fillna(0)

    total_return = equity_df['equity'].iloc[-1] - 1
    annual_return = (1 + total_return) ** (252 / len(equity_df)) - 1 if len(equity_df) > 0 else 0
    max_drawdown = ((equity_df['equity'].cummax() - equity_df['equity']) / equity_df['equity'].cummax()).max()
    sharpe = np.sqrt(252) * equity_df['returns'].mean() / equity_df['returns'].std() if equity_df['returns'].std() > 0 else 0
    win_rate = (equity_df['returns'] > 0).mean()

    stats = {
        '总收益率': total_return,
        '年化收益率': annual_return,
        '最大回撤': max_drawdown,
        '夏普比率': sharpe,
        '胜率': win_rate,
        '日均持仓数': np.mean(daily_positions)
    }
    return equity_df, stats, daily_positions

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--start_date', required=True)
    parser.add_argument('--end_date', required=True)
    parser.add_argument('--output_dir', default='./backtest_results')
    parser.add_argument('--holding_days', type=int, default=2)
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--commission', type=float, default=0.0003)
    parser.add_argument('--stamp_tax', type=float, default=0.001)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("加载预测数据...")
    pred_df = pd.read_csv(args.predictions)
    print(f"预测数据行数: {len(pred_df)}")

    print("加载每日价格数据...")
    open_prices, close_prices, high_prices, low_prices, volumes, prev_close, _ = load_daily_prices(
        args.data_dir, args.start_date, args.end_date
    )
    print("价格数据加载完成")

    equity, stats, pos_counts = run_backtest(
        pred_df, open_prices, close_prices, high_prices, low_prices, prev_close,
        args.start_date, args.end_date,
        holding_days=args.holding_days,
        top_k=args.top_k,
        commission=args.commission,
        stamp_tax=args.stamp_tax
    )

    print("\n========== 回测绩效 ==========")
    for k, v in stats.items():
        print(f"{k}: {v:.4f}")

    equity.to_csv(os.path.join(args.output_dir, 'equity_curve.csv'))
    plt.figure(figsize=(12,6))
    equity['equity'].plot(title='Portfolio Equity Curve', grid=True)
    plt.savefig(os.path.join(args.output_dir, 'equity_curve.png'))
    plt.close()

    with open(os.path.join(args.output_dir, 'stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"结果已保存至 {args.output_dir}")

if __name__ == '__main__':
    main()