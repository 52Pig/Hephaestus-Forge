"""
完整的打板客历史数据爬取脚本
从2025年1月1日开始到最新日期
"""
import requests
from bs4 import BeautifulSoup
import pandas as pd
import json
import os
from datetime import datetime, timedelta
import time
import re


def parse_ladder_data(soup, date_str):
    """解析涨停梯队数据"""
    ladder_table = soup.find('table', class_='ladder-table')
    if not ladder_table:
        return None

    data = []
    tbody = ladder_table.find('tbody')
    if not tbody:
        return None

    for row in tbody.find_all('tr', recursive=False):
        tier_elem = row.find('th', class_='tier-progress')
        if not tier_elem:
            continue
        tier = tier_elem.get_text(strip=True)

        prob_elem = row.find('td', class_='tier-probability')
        probability = prob_elem.get_text(strip=True) if prob_elem else ''

        success_count = None
        total_count = None
        rate_pct = None
        if probability:
            match = re.match(r'(\d+)/(\d+)=(\d+(?:\.\d+)?)%', probability)
            if match:
                success_count = int(match.group(1))
                total_count = int(match.group(2))
                rate_pct = float(match.group(3))

        stock_cell = row.find('td', class_='stock-cell')
        if not stock_cell:
            continue

        stocks = []
        stock_list = stock_cell.find('div', class_='stock-list')
        if stock_list:
            for stock_line in stock_list.find_all('div', class_='stock-line'):
                stock_code = stock_line.get('title', '')

                stock_name = ''
                name_elem = stock_line.find('strong', class_='stock-name')
                if name_elem:
                    link = name_elem.find('a')
                    if link:
                        stock_name = link.get_text(strip=True)

                change_pct = None
                change_elem = stock_line.find('span', class_='stock-change-number')
                if change_elem:
                    try:
                        change_pct = float(change_elem.get_text(strip=True))
                    except:
                        pass

                status = 'unknown'
                classes = stock_line.get('class', [])
                if 'status-success' in classes:
                    status = 'success'
                elif 'status-failed' in classes:
                    status = 'failed'

                concepts = ''
                reason_elem = stock_line.find('span', class_='stock-reason')
                if reason_elem:
                    concepts = reason_elem.get_text(strip=True)

                if stock_code and stock_name:
                    stocks.append({
                        'date': date_str,
                        'tier': tier,
                        'probability': probability,
                        'success_count': success_count,
                        'total_count': total_count,
                        'rate_pct': rate_pct,
                        'stock_code': stock_code,
                        'stock_name': stock_name,
                        'concepts': concepts,
                        'change_pct': change_pct,
                        'status': status
                    })

        data.extend(stocks)

    return data


def scrape_date(date, headers, output_dir):
    """爬取指定日期的数据"""
    date_str = date.strftime("%Y%m%d")
    date_display = date.strftime("%Y-%m-%d")

    # 检查是否已存在
    csv_file = f"{output_dir}/data_{date_str}.csv"
    if os.path.exists(csv_file):
        return 'skip', 0

    url = f"https://www.dabanke.com/?date={date_str}"

    try:
        response = requests.get(url, headers=headers, timeout=30)
        if response.status_code != 200:
            return 'fail', 0

        soup = BeautifulSoup(response.text, 'html.parser')
        data = parse_ladder_data(soup, date_str)

        if not data or len(data) == 0:
            return 'no_data', 0

        # 保存为CSV
        df = pd.DataFrame(data)
        df.to_csv(csv_file, index=False, encoding='utf-8-sig')

        return 'success', len(data)

    except Exception as e:
        print(f"    错误: {str(e)[:50]}")
        return 'error', 0


def main():
    output_dir = "data/dabanke/history"
    os.makedirs(output_dir, exist_ok=True)

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }

    # 生成日期列表（排除周末）
    start_date = datetime(2025, 1, 1)
    end_date = datetime.now()

    dates = []
    current = start_date
    while current <= end_date:
        if current.weekday() < 5:  # 周一到周五
            dates.append(current)
        current += timedelta(days=1)

    print(f"开始爬取打板客历史数据")
    print(f"日期范围: {start_date.strftime('%Y-%m-%d')} 到 {end_date.strftime('%Y-%m-%d')}")
    print(f"预计交易日: {len(dates)} 天")
    print("=" * 60)

    stats = {'success': 0, 'fail': 0, 'skip': 0, 'no_data': 0, 'error': 0}
    total_stocks = 0

    for i, date in enumerate(dates, 1):
        date_display = date.strftime("%Y-%m-%d")

        status, stock_count = scrape_date(date, headers, output_dir)
        stats[status] += 1
        total_stocks += stock_count

        if status == 'success':
            print(f"{i}/{len(dates)} {date_display} ✓ {stock_count}只股票")
        elif status == 'skip':
            if i % 50 == 0:
                print(f"{i}/{len(dates)} 进度更新...")

        # 每10条显示进度
        if i % 10 == 0:
            print(f"  进度: {i}/{len(dates)} | 成功:{stats['success']} 无数据:{stats['no_data']} 跳过:{stats['skip']}")

        # 避免请求过快
        if status in ['success', 'fail']:
            time.sleep(1)

    print("\n" + "=" * 60)
    print("爬取完成!")
    print(f"总计: {len(dates)} 天")
    print(f"成功: {stats['success']} 天 (共 {total_stocks} 只股票)")
    print(f"无数据: {stats['no_data']} 天")
    print(f"跳过: {stats['skip']} 天")
    print(f"失败: {stats['fail']} 天")
    print(f"错误: {stats['error']} 天")
    print(f"数据保存位置: {output_dir}/")

    # 合并所有CSV文件
    print("\n合并所有数据...")
    all_files = sorted([f for f in os.listdir(output_dir) if f.startswith('data_') and f.endswith('.csv')])

    if all_files:
        dfs = []
        for f in all_files:
            df = pd.read_csv(f"{output_dir}/{f}", encoding='utf-8-sig')
            dfs.append(df)

        df_all = pd.concat(dfs, ignore_index=True)
        output_file = f"{output_dir}/all_data.csv"
        df_all.to_csv(output_file, index=False, encoding='utf-8-sig')

        print(f"✓ 已合并所有数据: {output_file}")
        print(f"  总记录数: {len(df_all)}")
        print(f"  日期范围: {df_all['date'].min()} - {df_all['date'].max()}")
        print(f"  唯一股票数: {df_all['stock_code'].nunique()}")


if __name__ == "__main__":
    main()
