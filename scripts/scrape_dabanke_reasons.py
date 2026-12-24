"""
打板客 - 爬取股票涨停原因详情
读取已有的涨停梯队数据，为每只股票爬取详细的涨停原因
"""
import requests
from bs4 import BeautifulSoup
import pandas as pd
import os
import time
import json
from typing import List, Dict


def scrape_stock_limit_reasons(stock_code: str, headers: dict) -> List[Dict]:
    """
    爬取单只股票的涨停原因历史
    """
    # 提取代码部分（去掉交易所后缀）
    code = stock_code.split('.')[0]
    url = f"https://www.dabanke.com/gupiao-{code}.html"

    try:
        response = requests.get(url, headers=headers, timeout=30)
        if response.status_code != 200:
            return []

        soup = BeautifulSoup(response.text, 'html.parser')

        # 查找涨停原因表格
        reasons_section = soup.find('section', {'aria-labelledby': 'stock-up-title'})
        if not reasons_section:
            return []

        reasons_table = reasons_section.find('table')
        if not reasons_table:
            return []

        reasons = []
        tbody = reasons_table.find('tbody')
        if tbody:
            for row in tbody.find_all('tr'):
                tds = row.find_all('td')
                if len(tds) >= 4:
                    reason_date = tds[0].get_text(strip=True)
                    reason_time = tds[1].get_text(strip=True)
                    event_type = tds[2].get_text(strip=True)

                    # 提取原因
                    reason_td = tds[3]
                    strong = reason_td.find('strong')
                    span = reason_td.find('span')

                    reason_short = strong.get_text(strip=True) if strong else ''
                    reason_detail = span.get_text(strip=True) if span else ''

                    reasons.append({
                        'date': reason_date,
                        'time': reason_time,
                        'event_type': event_type,
                        'reason_short': reason_short,
                        'reason_detail': reason_detail
                    })

        return reasons

    except Exception as e:
        return []


def main():
    base_dir = r"D:\tool\dataset\dabanke"
    ladder_dir = f"{base_dir}/涨停梯队"
    reasons_dir = f"{base_dir}/涨停原因"

    os.makedirs(reasons_dir, exist_ok=True)

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }

    # 获取所有涨停梯队数据文件
    csv_files = sorted([f for f in os.listdir(ladder_dir) if f.endswith('.csv')])

    print(f"打板客股票涨停原因详情爬取")
    print(f"=" * 70)
    print(f"共 {len(csv_files)} 个交易日")
    print(f"数据保存: {reasons_dir}/")
    print(f"=" * 70)

    total_stocks = 0
    success_stocks = 0
    failed_stocks = 0

    for i, csv_file in enumerate(csv_files, 1):
        date_str = csv_file.replace('.csv', '')

        # 检查是否已经爬取过
        reasons_file = f"{reasons_dir}/{date_str}.json"
        if os.path.exists(reasons_file):
            with open(reasons_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                print(f"[{i}/{len(csv_files)}] {date_str} (已存在, {len(data)} 只股票)")
                continue

        # 读取涨停梯队数据
        df = pd.read_csv(f"{ladder_dir}/{csv_file}", encoding='utf-8-sig')

        if len(df) == 0:
            print(f"[{i}/{len(csv_files)}] {date_str} (无股票)")
            continue

        print(f"[{i}/{len(csv_files)}] {date_str} 爬取 {len(df)} 只股票的涨停原因...")

        # 为每只股票爬取涨停原因
        stocks_with_reasons = []

        for idx, row in df.iterrows():
            stock_code = row['stock_code']
            stock_name = row['stock_name']

            # 爬取涨停原因
            reasons = scrape_stock_limit_reasons(stock_code, headers)

            stock_data = {
                'date': date_str,
                'stock_code': stock_code,
                'stock_name': stock_name,
                'tier': row['tier'],
                'concepts': row['concepts'],
                'change_pct': row['change_pct'] if pd.notna(row['change_pct']) else None,
                'status': row['status'],
                'limit_up_reasons': reasons,
                'reasons_count': len(reasons)
            }

            stocks_with_reasons.append(stock_data)
            total_stocks += 1

            if len(reasons) > 0:
                success_stocks += 1
            else:
                failed_stocks += 1

            # 每10只股票显示进度
            if (idx + 1) % 10 == 0:
                print(f"      进度: {idx + 1}/{len(df)}")

            time.sleep(0.3)  # 避免请求过快

        # 保存结果
        with open(reasons_file, 'w', encoding='utf-8') as f:
            json.dump(stocks_with_reasons, f, ensure_ascii=False, indent=2)

        print(f"      完成: 成功 {success_stocks}/{total_stocks}, 失败 {failed_stocks}")

    print("\n" + "=" * 70)
    print("涨停原因爬取完成!")
    print(f"总股票数: {total_stocks}")
    print(f"成功获取原因: {success_stocks}")
    print(f"未获取到原因: {failed_stocks}")
    print(f"=" * 70)


if __name__ == "__main__":
    main()
