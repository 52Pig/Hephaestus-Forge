#!/usr/bin/env python3
"""
快速测试：验证hybrid策略在完整推理流程中工作

测试方案：
1. 读取已有的9月某天预测（原始composite_score）
2. 应用sector_neutral转换
3. 对比Top-10变化
4. 确认流程可行
"""
import pandas as pd
import numpy as np
from collections import Counter
from pathlib import Path

# This is a manually invoked legacy integration script, not a pytest test.
__test__ = False

def get_board(stock_code):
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

def run_full_pipeline():
    """测试完整pipeline"""

    print("=" * 70)
    print("完整Pipeline测试")
    print("=" * 70)

    # 加载9月数据（模拟推理结果）
    predictions_path = Path(__file__).resolve().parents[1] / "inference_results" / "all_predictions.csv"
    df_all = pd.read_csv(predictions_path)
    test_date = 20260921  # 最后一天

    print(f"\n测试日期: {test_date}")
    df = df_all[df_all['date'] == test_date].copy()
    print(f"总股票数: {len(df)}")

    # Step 1: 原始Top-10
    print("\n" + "=" * 70)
    print("Step 1: 原始策略Top-10（buggy）")
    print("=" * 70)

    original_top10 = df.nlargest(10, 'composite_score')
    original_boards = [get_board(s) for s in original_top10['stock_code']]
    original_counts = Counter(original_boards)

    print(f"\n板块分布: {dict(original_counts)}")
    print(f"科创板占比: {original_counts.get('STAR', 0)}/10 ({original_counts.get('STAR', 0)*10}%)")

    print("\nTop-10股票:")
    for i, (idx, row) in enumerate(original_top10.iterrows(), 1):
        board = get_board(row['stock_code'])
        print(f"  {i:2d}. {row['stock_code']:12s} {board:10s} score={row['composite_score']:7.2f}")

    # Step 2: 应用sector_neutral
    print("\n" + "=" * 70)
    print("Step 2: 应用Sector-Neutral策略")
    print("=" * 70)

    from src.inference.sector_neutral_selection import apply_sector_neutral

    df_neutral = apply_sector_neutral(df, max_star_ratio=0.2)

    print(f"\n✓ 已添加 'board' 和 'score_normalized' 列")
    print(f"样本统计:")
    print(f"  科创板数量: {(df_neutral['board'] == 'STAR').sum()}")
    print(f"  主板上海数量: {(df_neutral['board'] == 'MAIN_SH').sum()}")
    print(f"  主板深圳数量: {(df_neutral['board'] == 'MAIN_SZ').sum()}")

    # Step 3: Neutral Top-10
    print("\n" + "=" * 70)
    print("Step 3: Sector-Neutral Top-10（修复后）")
    print("=" * 70)

    neutral_top10 = df_neutral.nlargest(10, 'score_normalized')
    neutral_boards = [get_board(s) for s in neutral_top10['stock_code']]
    neutral_counts = Counter(neutral_boards)

    print(f"\n板块分布: {dict(neutral_counts)}")
    print(f"科创板占比: {neutral_counts.get('STAR', 0)}/10 ({neutral_counts.get('STAR', 0)*10}%)")

    print("\nTop-10股票:")
    for i, (idx, row) in enumerate(neutral_top10.iterrows(), 1):
        board = get_board(row['stock_code'])
        print(f"  {i:2d}. {row['stock_code']:12s} {board:10s} score_norm={row['score_normalized']:7.4f} (raw={row['composite_score']:6.2f})")

    # Step 4: 对比分析
    print("\n" + "=" * 70)
    print("Step 4: 对比分析")
    print("=" * 70)

    original_set = set(original_top10['stock_code'])
    neutral_set = set(neutral_top10['stock_code'])

    overlap = original_set & neutral_set
    only_original = original_set - neutral_set
    only_neutral = neutral_set - original_set

    print(f"\nTop-10重叠度: {len(overlap)}/10 只")

    if only_original:
        print(f"\n被移除的股票 ({len(only_original)}只):")
        for stock in only_original:
            board = get_board(stock)
            score = df[df['stock_code'] == stock]['composite_score'].values[0]
            print(f"  - {stock:12s} {board:10s} score={score:7.2f}")

    if only_neutral:
        print(f"\n新增的股票 ({len(only_neutral)}只):")
        for stock in only_neutral:
            board = get_board(stock)
            score = df[df['stock_code'] == stock]['composite_score'].values[0]
            score_norm = df_neutral[df_neutral['stock_code'] == stock]['score_normalized'].values[0]
            print(f"  + {stock:12s} {board:10s} score_norm={score_norm:7.4f} (raw={score:6.2f})")

    # Step 5: 验证结果
    print("\n" + "=" * 70)
    print("Step 5: 验证结果")
    print("=" * 70)

    checks = []

    # Check 1: 科创板占比
    star_ratio = neutral_counts.get('STAR', 0) / 10
    check1 = star_ratio <= 0.2
    checks.append(check1)
    print(f"\n✓ Check 1: 科创板占比 <= 20%" if check1 else f"\n✗ Check 1: 科创板占比 {star_ratio:.1%} > 20%")

    # Check 2: 科创板数量减少
    check2 = neutral_counts.get('STAR', 0) < original_counts.get('STAR', 0)
    checks.append(check2)
    print(f"✓ Check 2: 科创板数量减少 ({original_counts.get('STAR', 0)} → {neutral_counts.get('STAR', 0)})" if check2 else f"✗ Check 2: 科创板数量未减少")

    # Check 3: 主板占比提升
    main_original = original_counts.get('MAIN_SH', 0) + original_counts.get('MAIN_SZ', 0)
    main_neutral = neutral_counts.get('MAIN_SH', 0) + neutral_counts.get('MAIN_SZ', 0)
    check3 = main_neutral > main_original
    checks.append(check3)
    print(f"✓ Check 3: 主板占比提升 ({main_original} → {main_neutral})" if check3 else f"✗ Check 3: 主板占比未提升")

    # Check 4: 总数正确
    check4 = len(neutral_top10) == 10
    checks.append(check4)
    print(f"✓ Check 4: Top-10总数正确 (10只)" if check4 else f"✗ Check 4: Top-10总数错误 ({len(neutral_top10)}只)")

    # 总结
    print("\n" + "=" * 70)
    print("最终结论")
    print("=" * 70)

    if all(checks):
        print("\n✓ SUCCESS: 所有验证通过")
        print("\nHybrid策略工作正常，可以上线")
        print("\n下次自动运行时间: 每天20:11")
        print("或手动执行: daily_update.ps1")
    else:
        print("\n✗ FAIL: 部分验证失败")
        print("\n需要检查代码逻辑")

    return all(checks)

if __name__ == "__main__":
    success = run_full_pipeline()
    exit(0 if success else 1)
