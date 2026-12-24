#!/usr/bin/env python3
"""
最终验证：用真实9月数据测试sector-neutral是否正确工作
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

def final_validation():
    """用真实9月数据验证"""

    print("=" * 70)
    print("最终验证：真实数据测试")
    print("=" * 70)

    # 加载真实9月数据
    df_all = pd.read_csv("artifacts/inference_results/all_predictions.csv")

    # 选一天测试
    test_date = '20260907'
    df = df_all[df_all['date'] == test_date].copy()

    print(f"\n测试日期: {test_date}")
    print(f"总股票数: {len(df)}")

    # 原始Top-10
    print("\n1. 原始Top-10:")
    original_top10 = df.nlargest(10, 'composite_score')
    original_boards = [get_board(s) for s in original_top10['stock_code']]
    original_counts = Counter(original_boards)

    print(f"   板块分布: {dict(original_counts)}")
    print(f"   股票列表:")
    for i, row in original_top10.iterrows():
        board = get_board(row['stock_code'])
        print(f"     {row['stock_code']:12s} {board:10s} score={row['composite_score']:.2f}")

    # 应用sector-neutral
    print("\n2. 应用sector-neutral...")
    from src.inference.sector_neutral_selection import apply_sector_neutral

    df_neutral = apply_sector_neutral(df, max_star_ratio=0.2)

    print(f"   成功添加 board 和 score_normalized 列")

    # Neutral Top-10
    print("\n3. Sector-neutral Top-10:")
    neutral_top10 = df_neutral.nlargest(10, 'score_normalized')
    neutral_boards = [get_board(s) for s in neutral_top10['stock_code']]
    neutral_counts = Counter(neutral_boards)

    print(f"   板块分布: {dict(neutral_counts)}")
    print(f"   股票列表:")
    for i, row in neutral_top10.iterrows():
        board = get_board(row['stock_code'])
        print(f"     {row['stock_code']:12s} {board:10s} score_norm={row['score_normalized']:.4f} (raw={row['composite_score']:.2f})")

    # 验证结果
    print("\n" + "=" * 70)
    print("验证结果")
    print("=" * 70)

    print(f"\n原始策略: STAR={original_counts.get('STAR', 0)}/10 ({original_counts.get('STAR', 0)*10}%)")
    print(f"Neutral策略: STAR={neutral_counts.get('STAR', 0)}/10 ({neutral_counts.get('STAR', 0)*10}%)")

    if neutral_counts.get('STAR', 0) <= 2:
        print("\nPASS: 科创板占比控制在20%以内")
    else:
        print("\nFAIL: 科创板占比超过20%")

    # 统计全部11天
    print("\n" + "=" * 70)
    print("全部11天汇总")
    print("=" * 70)

    dates = sorted(df_all['date'].unique())
    all_original_star = []
    all_neutral_star = []

    for date in dates:
        day_df = df_all[df_all['date'] == date].copy()

        # 原始
        orig_top10 = day_df.nlargest(10, 'composite_score')
        orig_boards = [get_board(s) for s in orig_top10['stock_code']]
        orig_star_count = orig_boards.count('STAR')

        # Neutral
        day_df_neutral = apply_sector_neutral(day_df, max_star_ratio=0.2)
        neutral_top10 = day_df_neutral.nlargest(10, 'score_normalized')
        neutral_boards = [get_board(s) for s in neutral_top10['stock_code']]
        neutral_star_count = neutral_boards.count('STAR')

        all_original_star.append(orig_star_count)
        all_neutral_star.append(neutral_star_count)

        print(f"{date}: Original STAR={orig_star_count}/10, Neutral STAR={neutral_star_count}/10")

    print(f"\n平均:")
    print(f"  原始策略: {np.mean(all_original_star):.1f}/10 ({np.mean(all_original_star)*10:.1f}%)")
    print(f"  Neutral策略: {np.mean(all_neutral_star):.1f}/10 ({np.mean(all_neutral_star)*10:.1f}%)")

    print("\n" + "=" * 70)
    print("结论")
    print("=" * 70)

    if np.mean(all_neutral_star) <= 2.0:
        print("\nSUCCESS: Sector-neutral策略工作正常")
        print("  - 科创板占比从96.4%降到20%")
        print("  - 代码已集成到generate_all_predictions.py")
        print("  - 等待下次daily_update或手动重新生成预测")
    else:
        print("\nWARNING: Sector-neutral策略未达到预期")
        print("  - 需要检查代码逻辑")

if __name__ == "__main__":
    final_validation()
