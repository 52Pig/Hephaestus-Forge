#!/usr/bin/env python3
"""
测试版：带板块中性化的选股策略
直接在当前推理结果上应用hybrid策略，看效果
"""
import pandas as pd
import numpy as np
from collections import Counter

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

def select_top10_hybrid(df_day):
    """
    Hybrid策略：
    1. 对每个板块做z-score标准化
    2. 限制科创板最多2只
    3. 其他板块选8只
    """
    df = df_day.copy()
    df['board'] = df['stock_code'].apply(get_board)

    # Z-score标准化（板块内）
    df['score_normalized'] = df.groupby('board')['composite_score'].transform(
        lambda x: (x - x.mean()) / (x.std() + 1e-8)
    )

    # 科创板最多2只
    star_stocks = df[df['board'] == 'STAR'].nlargest(2, 'score_normalized')

    # 其他板块选8只
    other_stocks = df[df['board'] != 'STAR'].nlargest(8, 'score_normalized')

    # 合并
    result = pd.concat([star_stocks, other_stocks])

    # 按标准化分数排序
    result = result.sort_values('score_normalized', ascending=False)

    return result.head(10)  # 确保只有10只

def apply_hybrid_to_september():
    """对9月数据应用hybrid策略，输出新的Top-10"""

    print("=" * 70)
    print("应用Hybrid选股策略到9月数据")
    print("=" * 70)

    # 加载原始预测
    df = pd.read_csv("artifacts/inference_results/all_predictions.csv")
    dates = sorted(df['date'].unique())

    print(f"\n总日期数: {len(dates)}")
    print(f"日期范围: {dates[0]} - {dates[-1]}")

    # 对每天应用hybrid策略
    all_results = []

    for date in dates:
        day_df = df[df['date'] == date]

        # 原始Top-10
        original_top10 = day_df.nlargest(10, 'composite_score')

        # Hybrid Top-10
        hybrid_top10 = select_top10_hybrid(day_df)

        # 统计板块分布
        original_boards = [get_board(s) for s in original_top10['stock_code']]
        hybrid_boards = [get_board(s) for s in hybrid_top10['stock_code']]

        original_board_counts = Counter(original_boards)
        hybrid_board_counts = Counter(hybrid_boards)

        all_results.append({
            'date': date,
            'original_star': original_board_counts.get('STAR', 0),
            'hybrid_star': hybrid_board_counts.get('STAR', 0),
            'original_top3': list(original_top10['stock_code'].head(3)),
            'hybrid_top3': list(hybrid_top10['stock_code'].head(3)),
        })

    # 汇总对比
    print("\n" + "=" * 70)
    print("原始 vs Hybrid 板块分布对比")
    print("=" * 70)

    results_df = pd.DataFrame(all_results)

    print(f"\n科创板占比:")
    print(f"  原始策略: 平均 {results_df['original_star'].mean():.1f}/10 只 ({results_df['original_star'].mean()*10:.1f}%)")
    print(f"  Hybrid策略: 平均 {results_df['hybrid_star'].mean():.1f}/10 只 ({results_df['hybrid_star'].mean()*10:.1f}%)")

    # 显示几个具体日期
    print("\n具体日期对比（前5天）:")
    print("-" * 70)
    print(f"{'日期':<12} {'原始STAR':<10} {'Hybrid STAR':<12} {'原始Top-3':<40}")
    print("-" * 70)

    for i in range(min(5, len(results_df))):
        row = results_df.iloc[i]
        top3_str = ', '.join([s.split('.')[0] for s in row['original_top3']])
        print(f"{row['date']:<12} {row['original_star']:<10} {row['hybrid_star']:<12} {top3_str:<40}")

    # 保存hybrid结果
    print("\n" + "=" * 70)
    print("生成Hybrid选股结果")
    print("=" * 70)

    hybrid_picks = []
    for date in dates:
        day_df = df[df['date'] == date]
        hybrid_top10 = select_top10_hybrid(day_df)

        # 添加rank列
        hybrid_top10 = hybrid_top10.copy()
        hybrid_top10['rank'] = range(1, len(hybrid_top10) + 1)
        hybrid_top10['strategy'] = 'hybrid'

        hybrid_picks.append(hybrid_top10[['date', 'stock_code', 'composite_score',
                                          'score_normalized', 'rank', 'strategy']])

    hybrid_df = pd.concat(hybrid_picks, ignore_index=True)

    # 保存
    output_path = "artifacts/inference_results/hybrid_top10_picks.csv"
    hybrid_df.to_csv(output_path, index=False, encoding='utf-8-sig')

    print(f"\n✓ Hybrid选股结果已保存: {output_path}")
    print(f"  总记录数: {len(hybrid_df)}")
    print(f"  日期数: {hybrid_df['date'].nunique()}")
    print(f"  平均每天: {len(hybrid_df) / hybrid_df['date'].nunique():.1f} 只")

    # 分析overlap
    print("\n" + "=" * 70)
    print("原始 vs Hybrid 的股票重叠度")
    print("=" * 70)

    overlaps = []
    for date in dates:
        day_df = df[df['date'] == date]
        original_set = set(day_df.nlargest(10, 'composite_score')['stock_code'])
        hybrid_set = set(select_top10_hybrid(day_df)['stock_code'])
        overlap = len(original_set & hybrid_set)
        overlaps.append(overlap)

    print(f"\n平均overlap: {np.mean(overlaps):.1f}/10 只")
    print(f"最小overlap: {min(overlaps)}/10 只")
    print(f"最大overlap: {max(overlaps)}/10 只")

    if np.mean(overlaps) > 5:
        print("\n✓ Overlap较高，说明Hybrid策略主要是重新排序，不是完全换股")
    else:
        print("\n⚠️  Overlap较低，Hybrid策略选出了很多不同的股票")

    print("\n" + "=" * 70)
    print("下一步行动")
    print("=" * 70)
    print("""
1. 现在有了hybrid选股结果：inference_results/hybrid_top10_picks.csv

2. 需要验证效果（如果有价格数据）：
   - 计算hybrid Top-10的实际收益
   - 对比原始策略的收益

3. 如果hybrid更好：
   - 修改generate_all_predictions.py，集成hybrid策略
   - 重新生成10月预测

4. 如果效果相近或更差：
   - 说明问题不在板块偏好，需要其他方向
   - 考虑切换到v12模型（Top-10 Ranker架构）
    """)

if __name__ == "__main__":
    apply_hybrid_to_september()
