#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
龙头股票分析脚本
分析连续涨停板股票的涨停原因，识别龙头形成的关键因素
"""

import json
import pandas as pd
from pathlib import Path
from collections import defaultdict, Counter
import re

# 数据路径
LADDER_DIR = Path(r"D:\tool\dataset\dabanke\涨停梯队")
REASON_DIR = Path(r"D:\tool\dataset\dabanke\涨停原因")
OUTPUT_DIR = Path(r"D:\tool\dataset\dabanke\分析结果")
OUTPUT_DIR.mkdir(exist_ok=True)

def load_ladder_data():
    """加载涨停梯队数据，构建每只股票的涨停序列"""
    print("Loading ladder data...")
    all_records = []

    for csv_file in sorted(LADDER_DIR.glob("*.csv")):
        df = pd.read_csv(csv_file, encoding='utf-8-sig')
        all_records.append(df)

    df_all = pd.concat(all_records, ignore_index=True)
    df_all['date'] = df_all['date'].astype(str)

    print(f"Total records: {len(df_all)}")
    print(f"Date range: {df_all['date'].min()} to {df_all['date'].max()}")
    print(f"Unique stocks: {df_all['stock_code'].nunique()}")

    return df_all

def identify_leaders(df_ladder, min_consecutive=3):
    """识别龙头股票：连续多个涨停板的股票"""
    print(f"\nIdentifying leaders (min {min_consecutive} consecutive limit-ups)...")

    # 按股票分组，统计连续涨停
    df_ladder = df_ladder.sort_values(['stock_code', 'date'])

    leaders = []

    for stock_code, group in df_ladder.groupby('stock_code'):
        group = group.sort_values('date').reset_index(drop=True)

        # 找连续涨停段
        dates = pd.to_datetime(group['date'], format='%Y%m%d')

        consecutive_seqs = []
        current_seq = [group.iloc[0]]

        for i in range(1, len(group)):
            prev_date = pd.to_datetime(group.iloc[i-1]['date'], format='%Y%m%d')
            curr_date = pd.to_datetime(group.iloc[i]['date'], format='%Y%m%d')

            # 判断是否连续交易日（工作日差距<=3天，考虑周末）
            day_diff = (curr_date - prev_date).days
            if day_diff <= 3:
                current_seq.append(group.iloc[i])
            else:
                if len(current_seq) >= min_consecutive:
                    consecutive_seqs.append(current_seq)
                current_seq = [group.iloc[i]]

        # 最后一段
        if len(current_seq) >= min_consecutive:
            consecutive_seqs.append(current_seq)

        # 记录每段连续涨停
        for seq in consecutive_seqs:
            seq_df = pd.DataFrame(seq)
            leaders.append({
                'stock_code': stock_code,
                'stock_name': seq_df.iloc[0]['stock_name'],
                'consecutive_days': len(seq),
                'start_date': seq_df.iloc[0]['date'],
                'end_date': seq_df.iloc[-1]['date'],
                'max_tier': seq_df['tier'].max(),
                'concepts': seq_df.iloc[0]['concepts']
            })

    df_leaders = pd.DataFrame(leaders)
    df_leaders = df_leaders.sort_values('consecutive_days', ascending=False)

    print(f"Found {len(df_leaders)} leader sequences from {df_leaders['stock_code'].nunique()} stocks")
    print(f"Consecutive days distribution:")
    print(df_leaders['consecutive_days'].value_counts().sort_index(ascending=False).head(10))

    return df_leaders

def load_reasons_for_stock(stock_code, start_date, end_date):
    """加载某只股票在指定日期区间的涨停原因"""
    reasons = []

    start = int(start_date)
    end = int(end_date)

    for json_file in REASON_DIR.glob("*.json"):
        date = int(json_file.stem)
        if start <= date <= end:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                    # data是数组，需要遍历找到对应股票
                    for stock_data in data:
                        if stock_data.get('stock_code') == stock_code:
                            limit_up_reasons = stock_data.get('limit_up_reasons', [])
                            for record in limit_up_reasons:
                                reasons.append({
                                    'date': record.get('date', ''),
                                    'time': record.get('time', ''),
                                    'event_type': record.get('event_type', ''),
                                    'reason_short': record.get('reason_short', ''),
                                    'reason_detail': record.get('reason_detail', '')
                                })
                            break
            except Exception as e:
                continue

    return pd.DataFrame(reasons)

def extract_reason_keywords(reason_text):
    """从涨停原因文本中提取关键词"""
    if not reason_text or pd.isna(reason_text):
        return []

    # 常见的涨停原因关键词模式
    keywords = []
    text = str(reason_text)

    # 提取概念词（通常在+号分隔）
    concepts = re.split(r'[+、]', text)
    for concept in concepts:
        concept = concept.strip()
        if concept and len(concept) > 1:
            keywords.append(concept)

    return keywords

def categorize_reasons(df_reasons):
    """对涨停原因进行分类统计"""
    all_keywords = []

    for _, row in df_reasons.iterrows():
        keywords = extract_reason_keywords(row['reason_short'])
        all_keywords.extend(keywords)

    # 统计关键词频率
    keyword_counter = Counter(all_keywords)

    return keyword_counter

def analyze_leaders(df_leaders):
    """分析龙头股票的涨停原因"""
    print("\nAnalyzing leader stocks' limit-up reasons...")

    leader_analysis = []

    for idx, leader in df_leaders.iterrows():
        stock_code = leader['stock_code']
        stock_name = leader['stock_name']
        consecutive = leader['consecutive_days']
        start_date = leader['start_date']
        end_date = leader['end_date']

        print(f"[{idx+1}/{len(df_leaders)}] {stock_name}({stock_code}): {consecutive}连板 ({start_date}-{end_date})")

        # 加载涨停原因
        df_reasons = load_reasons_for_stock(stock_code, start_date, end_date)

        if len(df_reasons) == 0:
            print(f"  No reason data found")
            continue

        # 分类统计原因
        reason_counter = categorize_reasons(df_reasons)

        # 提取top原因
        top_reasons = reason_counter.most_common(10)
        top_reasons_str = ' | '.join([f"{k}({v})" for k, v in top_reasons])

        leader_analysis.append({
            'stock_code': stock_code,
            'stock_name': stock_name,
            'consecutive_days': consecutive,
            'start_date': start_date,
            'end_date': end_date,
            'max_tier': leader['max_tier'],
            'concepts': leader['concepts'],
            'total_reasons': len(df_reasons),
            'unique_keywords': len(reason_counter),
            'top_reasons': top_reasons_str,
            'reason_detail': dict(top_reasons)
        })

        print(f"  Total reasons: {len(df_reasons)}, Unique keywords: {len(reason_counter)}")
        print(f"  Top reasons: {top_reasons_str}")

    return pd.DataFrame(leader_analysis)

def aggregate_reason_stats(df_leader_analysis):
    """聚合统计所有龙头的涨停原因"""
    print("\nAggregating reason statistics across all leaders...")

    all_reason_keywords = Counter()

    for _, row in df_leader_analysis.iterrows():
        reason_dict = row['reason_detail']
        for keyword, count in reason_dict.items():
            all_reason_keywords[keyword] += count

    # 转为DataFrame
    df_reason_stats = pd.DataFrame([
        {'reason_keyword': k, 'total_count': v, 'stock_count': sum(1 for r in df_leader_analysis['reason_detail'] if k in r)}
        for k, v in all_reason_keywords.most_common(50)
    ])

    return df_reason_stats

def main():
    print("="*80)
    print("龙头股票涨停原因分析")
    print("="*80)

    # 1. 加载涨停梯队数据
    df_ladder = load_ladder_data()

    # 2. 识别龙头股票（3连板及以上）
    df_leaders = identify_leaders(df_ladder, min_consecutive=3)

    # 保存龙头清单
    output_file = OUTPUT_DIR / "leader_stocks.csv"
    df_leaders.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\nLeader stocks saved to: {output_file}")

    # 3. 分析龙头的涨停原因
    df_leader_analysis = analyze_leaders(df_leaders)

    # 保存详细分析结果
    output_file = OUTPUT_DIR / "leader_analysis.csv"
    df_leader_analysis.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\nLeader analysis saved to: {output_file}")

    # 4. 聚合统计所有龙头的涨停原因
    df_reason_stats = aggregate_reason_stats(df_leader_analysis)

    # 保存原因统计
    output_file = OUTPUT_DIR / "reason_statistics.csv"
    df_reason_stats.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\nReason statistics saved to: {output_file}")

    # 5. 输出分析报告
    print("\n" + "="*80)
    print("分析报告")
    print("="*80)

    print(f"\n【龙头股票总体情况】")
    print(f"  - 龙头序列总数: {len(df_leaders)}")
    print(f"  - 涉及股票数: {df_leaders['stock_code'].nunique()}")
    print(f"  - 平均连板天数: {df_leaders['consecutive_days'].mean():.1f}")
    print(f"  - 最高连板天数: {df_leaders['consecutive_days'].max()}")
    print(f"  - 3连板: {len(df_leaders[df_leaders['consecutive_days']==3])}")
    print(f"  - 4连板: {len(df_leaders[df_leaders['consecutive_days']==4])}")
    print(f"  - 5连板: {len(df_leaders[df_leaders['consecutive_days']==5])}")
    print(f"  - 6连板及以上: {len(df_leaders[df_leaders['consecutive_days']>=6])}")

    print(f"\n【涨停原因Top 20】")
    for idx, row in df_reason_stats.head(20).iterrows():
        print(f"  {idx+1:2d}. {row['reason_keyword']:20s} - 出现{row['total_count']:4d}次 (涉及{row['stock_count']:3d}只股票)")

    print(f"\n【连板天数Top 20龙头】")
    for idx, row in df_leaders.head(20).iterrows():
        print(f"  {idx+1:2d}. {row['stock_name']:10s}({row['stock_code']:10s}) - {row['consecutive_days']}连板 ({row['start_date']}-{row['end_date']})")

    print("\n" + "="*80)
    print("分析完成！")
    print("="*80)

if __name__ == "__main__":
    main()
