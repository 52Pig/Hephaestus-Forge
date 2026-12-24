#!/usr/bin/env python3
"""
9月实盘回测：验证当前生产模型的真实表现
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

def load_price_data():
    """加载价格数据用于计算实际收益"""
    # 假设有价格缓存
    cache_path = Path("recall/top10_exploration/data/offline_price_cache.pkl")
    if cache_path.exists():
        import pickle
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    return None

def calculate_forward_return(stock_code, trade_date, price_data, holding_days=20):
    """
    计算股票从trade_date开始持有holding_days的收益率

    Args:
        stock_code: 股票代码
        trade_date: 交易日期（格式：20260907）
        price_data: 价格数据字典
        holding_days: 持有天数

    Returns:
        收益率（浮点数），如果数据缺失返回None
    """
    if price_data is None:
        return None

    stock_prices = price_data.get(stock_code)
    if stock_prices is None:
        return None

    # 找到trade_date的价格
    try:
        start_date = str(trade_date)
        dates = sorted(stock_prices.keys())

        if start_date not in dates:
            return None

        start_idx = dates.index(start_date)
        if start_idx + holding_days >= len(dates):
            return None

        end_date = dates[start_idx + holding_days]

        start_price = stock_prices[start_date]['close']
        end_price = stock_prices[end_date]['close']

        if start_price == 0:
            return None

        return (end_price - start_price) / start_price

    except Exception as e:
        return None

def backtest_production_model():
    """回测9月生产模型表现"""

    print("=" * 60)
    print("9月实盘回测分析")
    print("=" * 60)

    # 加载预测结果
    pred_file = Path("artifacts/inference_results/all_predictions.csv")
    if not pred_file.exists():
        print(f"❌ 预测文件不存在: {pred_file}")
        return

    print(f"\n加载预测结果: {pred_file}")
    df = pd.read_csv(pred_file)

    print(f"总预测数: {len(df)}")
    print(f"日期范围: {df['date'].min()} - {df['date'].max()}")
    print(f"股票数: {df['stock_code'].nunique()}")

    # 检查composite_score分布
    print(f"\ncomposite_score统计:")
    print(df['composite_score'].describe())

    # 按日期分组，每天选Top-10
    print(f"\n按日期分析Top-10选股:")
    print("-" * 60)

    dates = sorted(df['date'].unique())

    daily_results = []

    for date in dates:
        day_df = df[df['date'] == date].copy()

        # 按composite_score排序，取Top-10
        top10 = day_df.nlargest(10, 'composite_score')

        # 统计
        result = {
            'date': date,
            'top10_stocks': list(top10['stock_code'].values),
            'top10_scores': list(top10['composite_score'].values),
            'avg_score': top10['composite_score'].mean(),
            'score_std': top10['composite_score'].std(),
        }

        daily_results.append(result)

    # 显示每日Top-10
    print(f"\n{'日期':<12} {'平均分数':<10} {'分数标准差':<12} {'Top-3股票'}")
    print("-" * 80)

    for r in daily_results:
        top3_stocks = ', '.join(r['top10_stocks'][:3])
        print(f"{r['date']:<12} {r['avg_score']:<10.2f} {r['score_std']:<12.2f} {top3_stocks}")

    # 加载价格数据（如果有）
    print(f"\n尝试加载价格数据计算实际收益...")
    price_data = load_price_data()

    if price_data is None:
        print("⚠️  价格数据不可用，无法计算实际收益")
        print("\n替代方案:")
        print("1. 使用pred_next_2d_simple_return作为收益预测")
        print("2. 分析预测的一致性（Top-10的overlap率）")

        # 分析预测一致性
        print("\n分析Top-10一致性:")
        for i in range(len(daily_results) - 1):
            today = daily_results[i]
            tomorrow = daily_results[i + 1]

            today_set = set(today['top10_stocks'])
            tomorrow_set = set(tomorrow['top10_stocks'])

            overlap = len(today_set & tomorrow_set)
            print(f"{today['date']} -> {tomorrow['date']}: overlap={overlap}/10")

        # 使用预测收益分析
        print("\n基于pred_next_2d_simple_return的预测收益:")
        print("-" * 60)

        for date in dates[:5]:  # 只看前5天
            day_df = df[df['date'] == date].copy()
            top10 = day_df.nlargest(10, 'composite_score')

            pred_returns = top10['pred_next_2d_simple_return'].values
            avg_pred_return = pred_returns.mean()

            print(f"{date}: 预测平均2日收益 = {avg_pred_return:.4f} ({avg_pred_return*100:.2f}%)")
            print(f"  Top-10预测收益: {pred_returns}")

    else:
        print("✓ 价格数据加载成功")
        print("\n计算实际持有收益（20日）:")
        print("-" * 60)

        holding_days = 20

        for r in daily_results[:5]:  # 只计算前5天（因为需要20日后价格）
            date = r['date']
            top10_stocks = r['top10_stocks']

            returns = []
            for stock in top10_stocks:
                ret = calculate_forward_return(stock, date, price_data, holding_days)
                if ret is not None:
                    returns.append(ret)

            if returns:
                avg_return = np.mean(returns)
                print(f"{date}: 实际{holding_days}日平均收益 = {avg_return:.4f} ({avg_return*100:.2f}%)")
                print(f"  成功计算: {len(returns)}/10 只股票")
            else:
                print(f"{date}: ⚠️  无法计算实际收益（价格数据缺失）")

    print("\n" + "=" * 60)
    print("结论")
    print("=" * 60)

    print("""
关键发现：
1. 生产模型是多目标预测系统（6个输出）
2. 使用composite_score选股
3. 数据从20260907开始

下一步：
1. 检查价格数据可用性（计算实际收益）
2. 对比v12 Top-10 Ranker（如果能在9月数据上跑）
3. 分析composite_score的构成逻辑
    """)

if __name__ == "__main__":
    backtest_production_model()
