#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试2025年不同时间段的数据是否存在"""

import requests
from datetime import datetime, timedelta
from bs4 import BeautifulSoup

def check_date(date_str):
    """测试某个日期是否有数据"""
    url = f"https://www.dabanke.com/index-{date_str}.html"
    try:
        response = requests.get(url, timeout=10)
        response.encoding = 'utf-8'

        size = len(response.content)

        # 解析HTML查找涨停梯队数据
        soup = BeautifulSoup(response.text, 'html.parser')
        ladder_table = soup.find('div', class_='ladder-table')

        has_data = False
        stock_count = 0

        if ladder_table:
            stock_lines = ladder_table.find_all('div', class_='stock-line')
            stock_count = len(stock_lines)
            has_data = stock_count > 0

        return {
            'date': date_str,
            'url': url,
            'status': response.status_code,
            'size': size,
            'has_data': has_data,
            'stock_count': stock_count
        }
    except Exception as e:
        return {
            'date': date_str,
            'url': url,
            'error': str(e)
        }

def main():
    """测试2025年各个时间点"""

    # 测试2025年每个月的第1、15日
    test_dates = []
    for month in range(1, 13):
        for day in [1, 15]:
            try:
                date = datetime(2025, month, day)
                test_dates.append(date.strftime('%Y%m%d'))
            except:
                pass

    # 额外测试一些特殊日期
    test_dates.extend([
        '20250102',  # 新年后第一个交易日
        '20250228',  # 2月底
        '20250630',  # 半年度
        '20250930',  # 三季度末
        '20251231',  # 年末
    ])

    print("测试2025年数据可用性")
    print("=" * 80)
    print(f"测试日期数量: {len(test_dates)}")
    print()

    results = []
    for i, date_str in enumerate(test_dates, 1):
        result = check_date(date_str)
        results.append(result)

        if 'error' in result:
            print(f"[{i}/{len(test_dates)}] {date_str} - 错误: {result['error']}")
        else:
            status = "有数据" if result['has_data'] else "无数据"
            print(f"[{i}/{len(test_dates)}] {date_str} - {status} | "
                  f"大小: {result['size']:,}B | 股票数: {result['stock_count']}")

    # 统计
    print("\n" + "=" * 80)
    print("统计结果:")
    has_data_count = sum(1 for r in results if r.get('has_data', False))
    no_data_count = sum(1 for r in results if not r.get('has_data', False) and 'error' not in r)
    error_count = sum(1 for r in results if 'error' in r)

    print(f"有数据: {has_data_count}/{len(results)}")
    print(f"无数据: {no_data_count}/{len(results)}")
    print(f"错误: {error_count}/{len(results)}")

    if has_data_count > 0:
        print("\n有数据的日期:")
        for r in results:
            if r.get('has_data', False):
                print(f"  {r['date']}: {r['stock_count']}只股票")

    # 检查页面大小分布
    sizes = [r['size'] for r in results if 'size' in r]
    if sizes:
        print(f"\n页面大小范围: {min(sizes):,}B - {max(sizes):,}B")

        # 小页面（可能无数据）
        small_pages = [r for r in results if r.get('size', 0) < 50000]
        if small_pages:
            print(f"小页面(<50KB): {len(small_pages)}/{len(results)} - 可能表示无数据")

if __name__ == '__main__':
    main()
