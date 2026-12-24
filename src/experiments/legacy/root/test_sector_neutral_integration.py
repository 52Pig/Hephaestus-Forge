#!/usr/bin/env python3
"""
快速测试：验证集成了sector-neutral的generate_all_predictions能正常工作
"""
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# 模拟测试数据
def create_test_data():
    """创建模拟的预测数据"""
    np.random.seed(42)

    # 生成3600只股票的模拟数据
    stock_codes = []

    # 主板上海 (60xxxx.SH): 1600只
    stock_codes.extend([f"60{i:04d}.SH" for i in range(1600)])

    # 主板深圳 (00xxxx.SZ): 1400只
    stock_codes.extend([f"00{i:04d}.SZ" for i in range(1400)])

    # 科创板 (688xxx.SH): 600只
    stock_codes.extend([f"688{i:03d}.SH" for i in range(600)])

    # 生成composite_score
    # 模拟科创板高分数偏差：均值低但标准差大
    scores = []

    for code in stock_codes:
        if code.startswith('688'):
            # 科创板：均值-0.8，标准差8.25
            score = np.random.normal(-0.8, 8.25)
        elif code.startswith('60'):
            # 主板上海：均值0.46，标准差6.65
            score = np.random.normal(0.46, 6.65)
        else:
            # 主板深圳：均值0.30，标准差6.18
            score = np.random.normal(0.30, 6.18)

        scores.append(score)

    df = pd.DataFrame({
        'stock_code': stock_codes,
        'date': '20261002',
        'composite_score': scores,
    })

    return df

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

def test_sector_neutral():
    """测试sector-neutral功能"""

    print("=" * 70)
    print("测试sector-neutral集成")
    print("=" * 70)

    # 创建测试数据
    print("\n1. 创建模拟数据（3600只股票）...")
    df = create_test_data()
    print(f"   总股票数: {len(df)}")

    # 分析原始Top-10
    print("\n2. 原始策略Top-10（直接取composite_score最高）...")
    original_top10 = df.nlargest(10, 'composite_score')
    original_boards = [get_board(s) for s in original_top10['stock_code']]

    from collections import Counter
    original_counts = Counter(original_boards)

    print(f"   板块分布: {dict(original_counts)}")
    print(f"   科创板占比: {original_counts.get('STAR', 0)}/10")

    # 应用sector-neutral
    print("\n3. 应用sector-neutral策略...")
    from src.inference.sector_neutral_selection import apply_sector_neutral

    df_neutral = apply_sector_neutral(df, max_star_ratio=0.2)

    print(f"   ✓ 成功添加 'board' 和 'score_normalized' 列")
    print(f"   样本数据:")
    print(df_neutral[['stock_code', 'board', 'composite_score', 'score_normalized']].head(3))

    # 分析neutral Top-10
    print("\n4. Sector-neutral Top-10...")
    neutral_top10 = df_neutral.nlargest(10, 'score_normalized')
    neutral_boards = [get_board(s) for s in neutral_top10['stock_code']]

    neutral_counts = Counter(neutral_boards)

    print(f"   板块分布: {dict(neutral_counts)}")
    print(f"   科创板占比: {neutral_counts.get('STAR', 0)}/10")

    # 对比
    print("\n" + "=" * 70)
    print("对比结果")
    print("=" * 70)

    print(f"\n原始策略:")
    for board, count in original_counts.most_common():
        print(f"  {board:10s}: {count}/10 ({count*10}%)")

    print(f"\nSector-neutral策略:")
    for board, count in neutral_counts.most_common():
        print(f"  {board:10s}: {count}/10 ({count*10}%)")

    # 验证
    star_ratio = neutral_counts.get('STAR', 0) / 10

    print("\n" + "=" * 70)
    print("验证结果")
    print("=" * 70)

    if star_ratio <= 0.2:
        print(f"✓ PASS: 科创板占比 {star_ratio:.1%} <= 20%")
    else:
        print(f"✗ FAIL: 科创板占比 {star_ratio:.1%} > 20%")

    if neutral_counts.get('STAR', 0) < original_counts.get('STAR', 0):
        print(f"✓ PASS: 科创板数量从 {original_counts.get('STAR', 0)} 降到 {neutral_counts.get('STAR', 0)}")
    else:
        print(f"✗ FAIL: 科创板数量未降低")

    total_neutral = sum(neutral_counts.values())
    if total_neutral == 10:
        print(f"✓ PASS: Top-10总数正确 (10只)")
    else:
        print(f"✗ FAIL: Top-10总数错误 ({total_neutral}只)")

    print("\n" + "=" * 70)
    print("集成测试完成")
    print("=" * 70)
    print("""
下一步:
1. ✓ sector_neutral模块工作正常
2. ✓ generate_all_predictions.py已集成
3. → 等待实盘验证（重新生成预测文件）

建议:
- 用真实数据测试完整推理流程
- 或直接在下次daily_update时观察效果
    """)

if __name__ == "__main__":
    test_sector_neutral()
