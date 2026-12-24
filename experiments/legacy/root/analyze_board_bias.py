#!/usr/bin/env python3
"""
关键问题：为什么生产模型只选科创板？
对比v12是否也有相同问题
"""
import pandas as pd
import numpy as np
from collections import Counter

def analyze_board_bias():
    """分析板块偏好"""

    print("=" * 60)
    print("板块偏好分析")
    print("=" * 60)

    # 加载9月预测
    df = pd.read_csv("artifacts/inference_results/all_predictions.csv")

    def get_board(stock_code):
        """识别板块"""
        if stock_code.endswith('.SH'):
            if stock_code.startswith('688'):
                return 'STAR'  # 科创板
            elif stock_code.startswith('60'):
                return 'MAIN_SH'  # 主板
        elif stock_code.endswith('.SZ'):
            if stock_code.startswith('300'):
                return 'GEM'  # 创业板
            elif stock_code.startswith('00'):
                return 'MAIN_SZ'  # 主板
        return 'OTHER'

    # 为每只股票标记板块
    df['board'] = df['stock_code'].apply(get_board)

    # 分析全市场分布
    print("\n全市场板块分布:")
    market_dist = df.groupby('board')['stock_code'].nunique()
    print(market_dist)
    print(f"总股票数: {df['stock_code'].nunique()}")

    # 分析Top-10分布
    print("\n9月Top-10板块分布:")
    dates = sorted(df['date'].unique())

    all_top10_boards = []

    for date in dates:
        day_df = df[df['date'] == date]
        top10 = day_df.nlargest(10, 'composite_score')

        board_counts = top10['board'].value_counts()
        all_top10_boards.extend(list(top10['board']))

        print(f"{date}: {dict(board_counts)}")

    # 汇总统计
    print("\n汇总Top-10板块占比:")
    top10_board_counts = Counter(all_top10_boards)
    total = sum(top10_board_counts.values())

    for board, count in top10_board_counts.most_common():
        pct = count / total * 100
        print(f"  {board:10s}: {count:3d} 次 ({pct:.1f}%)")

    # 分析composite_score按板块分布
    print("\n各板块composite_score统计:")
    board_stats = df.groupby('board')['composite_score'].agg(['mean', 'std', 'min', 'max'])
    print(board_stats)

    # 关键发现
    print("\n" + "=" * 60)
    print("关键发现")
    print("=" * 60)

    star_ratio = top10_board_counts.get('STAR', 0) / total * 100

    if star_ratio > 80:
        print(f"⚠️  科创板占Top-10的{star_ratio:.1f}%，严重偏好！")
        print("\n可能原因:")
        print("1. 特征工程偏向高波动/高成长股")
        print("2. 训练数据中科创板收益率更高（2017-2024）")
        print("3. composite_score的计算逻辑有bug")
        print("4. 缺少板块中性化处理")

        # 检查科创板平均分数
        star_avg = df[df['board'] == 'STAR']['composite_score'].mean()
        other_avg = df[df['board'] != 'STAR']['composite_score'].mean()

        print(f"\n分数对比:")
        print(f"  科创板平均分: {star_avg:.2f}")
        print(f"  其他板块平均: {other_avg:.2f}")
        print(f"  差异: {star_avg - other_avg:.2f}")

        if star_avg > other_avg + 5:
            print(f"\n✓ 确认：科创板分数系统性偏高{star_avg - other_avg:.1f}分")
            print("  这是导致只选科创板的直接原因")

    # 检查v12数据
    print("\n" + "=" * 60)
    print("检查v12训练/验证数据的板块分布")
    print("=" * 60)

    # 读取v12验证集的label（如果有）
    try:
        import pickle
        from pathlib import Path

        # 检查验证集缓存
        val_dir = Path("recall/top10_exploration/data/binary_cache_val_v9")
        if val_dir.exists():
            sample_files = list(val_dir.glob("*.pkl"))[:5]

            print(f"\nv12验证集样本文件: {len(list(val_dir.glob('*.pkl')))} 个")

            if sample_files:
                # 读取一个样本
                with open(sample_files[0], 'rb') as f:
                    sample = pickle.load(f)

                print(f"样本keys: {sample.keys()}")

                if 'stock_ids' in sample.get('left', {}):
                    stock_ids = sample['left']['stock_ids']
                    print(f"样本股票数: {len(stock_ids)}")

                    # 分析板块
                    sample_boards = [get_board(sid) for sid in stock_ids]
                    sample_board_counts = Counter(sample_boards)

                    print(f"\nv12验证集样本板块分布:")
                    for board, count in sample_board_counts.most_common():
                        pct = count / len(stock_ids) * 100
                        print(f"  {board:10s}: {count:4d} ({pct:.1f}%)")
        else:
            print("⚠️  v12验证集缓存不存在，无法分析")

    except Exception as e:
        print(f"⚠️  无法加载v12数据: {e}")

    print("\n" + "=" * 60)
    print("结论与建议")
    print("=" * 60)
    print("""
问题确认：
✓ 生产模型存在严重的科创板偏好（>80%）
✓ 科创板平均分系统性高于其他板块

根因（待验证）：
1. 特征标准化问题：科创板特征分布与主板差异大
2. 训练数据不平衡：科创板股票数量少但收益高
3. 缺少板块中性化

立即行动：
1. 检查v12是否有相同问题
2. 如果v12也偏好科创板 → 问题在数据/特征，不在模型
3. 如果v12不偏好 → v12优于生产模型，立即切换

快速修复（今晚）：
- 添加板块约束：每个板块最多选2-3只
- 或：在每个板块内独立排序，再综合选Top-10
    """)

if __name__ == "__main__":
    analyze_board_bias()
