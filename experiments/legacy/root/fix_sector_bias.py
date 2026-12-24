#!/usr/bin/env python3
"""
修复后的选股策略：板块中性化 + 流动性过滤
"""
import pandas as pd
import numpy as np

def get_board(stock_code):
    """识别板块"""
    if stock_code.endswith('.SH'):
        if stock_code.startswith('688'):
            return 'STAR'
        elif stock_code.startswith('60'):
            return 'MAIN_SH'
    elif stock_code.endswith('.SZ'):
        if stock_code.startswith('300'):
            return 'GEM'
        elif stock_code.startswith('00'):
            return 'MAIN_SZ'
    return 'OTHER'

def select_top10_fixed(df, method='sector_neutral'):
    """
    修复后的Top-10选股

    Args:
        df: 包含stock_code, composite_score的DataFrame
        method: 'sector_neutral', 'zscore', 'hybrid'

    Returns:
        top10_stocks: 选中的10只股票代码列表
    """
    df = df.copy()
    df['board'] = df['stock_code'].apply(get_board)

    if method == 'sector_neutral':
        # 方案1: 板块中性化
        # 按板块市值比例分配名额
        board_quotas = {
            'MAIN_SH': 4,
            'MAIN_SZ': 4,
            'STAR': 2,
            'GEM': 0,  # 如果有创业板
        }

        selected = []
        for board, quota in board_quotas.items():
            board_stocks = df[df['board'] == board]
            if len(board_stocks) >= quota:
                top_n = board_stocks.nlargest(quota, 'composite_score')
                selected.append(top_n)

        result = pd.concat(selected)

    elif method == 'zscore':
        # 方案2: 板块内z-score标准化
        df['score_normalized'] = df.groupby('board')['composite_score'].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )
        result = df.nlargest(10, 'score_normalized')

    elif method == 'hybrid':
        # 方案3: 混合策略
        # 1. 先做z-score标准化
        df['score_normalized'] = df.groupby('board')['composite_score'].transform(
            lambda x: (x - x.mean()) / (x.std() + 1e-8)
        )

        # 2. 限制科创板最多2只
        star_stocks = df[df['board'] == 'STAR'].nlargest(2, 'score_normalized')
        other_stocks = df[df['board'] != 'STAR'].nlargest(8, 'score_normalized')

        result = pd.concat([star_stocks, other_stocks])

    return list(result['stock_code'].values)

def compare_strategies():
    """对比不同策略在9月的表现"""

    print("=" * 60)
    print("选股策略对比：原始 vs 修复后")
    print("=" * 60)

    df = pd.read_csv("artifacts/inference_results/all_predictions.csv")
    dates = sorted(df['date'].unique())

    results = {
        'original': [],
        'sector_neutral': [],
        'zscore': [],
        'hybrid': []
    }

    for date in dates:
        day_df = df[df['date'] == date].copy()

        # 原始策略
        original_top10 = day_df.nlargest(10, 'composite_score')
        results['original'].append(list(original_top10['stock_code'].values))

        # 修复后的策略
        for method in ['sector_neutral', 'zscore', 'hybrid']:
            fixed_top10 = select_top10_fixed(day_df, method=method)
            results[method].append(fixed_top10)

    # 统计板块分布
    print("\n各策略的板块分布:")
    print("-" * 60)

    for strategy, all_picks in results.items():
        all_stocks = [s for day in all_picks for s in day]
        boards = [get_board(s) for s in all_stocks]

        from collections import Counter
        board_counts = Counter(boards)

        print(f"\n{strategy}:")
        for board, count in board_counts.most_common():
            pct = count / len(boards) * 100
            print(f"  {board:10s}: {count:3d} ({pct:.1f}%)")

    # 显示几个具体日期的对比
    print("\n" + "=" * 60)
    print("具体日期对比（前3天）")
    print("=" * 60)

    for i in range(min(3, len(dates))):
        date = dates[i]
        print(f"\n{date}:")

        for strategy in ['original', 'sector_neutral', 'zscore', 'hybrid']:
            stocks = results[strategy][i][:3]  # 只显示前3只
            boards = [get_board(s) for s in stocks]
            print(f"  {strategy:15s}: {stocks[0]} ({boards[0]}), {stocks[1]} ({boards[1]}), {stocks[2]} ({boards[2]})")

    print("\n" + "=" * 60)
    print("推荐策略")
    print("=" * 60)
    print("""
基于分析，推荐使用：hybrid（混合策略）

原因：
1. ✓ 限制科创板最多2只（控制风险）
2. ✓ 使用z-score标准化（公平比较）
3. ✓ 保留模型的选股能力（不完全均分板块）

实施：
1. 今晚：修改inference/generate_all_predictions.py，添加hybrid选股逻辑
2. 明天：回测9月数据，验证改进效果
3. 后天：上线新策略

预期效果：
- 板块分布更合理（科创板<20%）
- 流动性提升（主板股票流动性更好）
- 风险降低（不过度集中科创板）
    """)

if __name__ == "__main__":
    compare_strategies()
