"""
打板客 - 其他数据类型爬取
包括：龙虎榜、区间涨幅、题材轮动、人气榜、涨停时间等
"""
import requests
from bs4 import BeautifulSoup
import pandas as pd
import os
from datetime import datetime, timedelta
import time
import json


class DabankeOtherDataScraper:
    def __init__(self, base_dir=r"D:\tool\dataset\dabanke"):
        self.base_url = "https://www.dabanke.com"
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        self.base_dir = base_dir

        # 数据类型定义
        self.data_types = {
            'lhb': {
                'name': '龙虎榜',
                'url_template': 'lhb-{date}.html',
                'dir': f"{base_dir}/龙虎榜"
            },
            'qjzf': {
                'name': '区间涨幅',
                'url_template': 'qjzf-{date}.html',
                'dir': f"{base_dir}/区间涨幅"
            },
            'gngj': {
                'name': '题材轮动',
                'url_template': 'gngj-{date}.html',
                'dir': f"{base_dir}/题材轮动"
            },
            'popularity': {
                'name': '人气榜',
                'url_template': 'gupiaorenqipaihangbang-{date}.html',
                'dir': f"{base_dir}/人气榜"
            },
            'limit_times': {
                'name': '涨停时间',
                'url_template': 'limit-up-times-{date}.html',
                'dir': f"{base_dir}/涨停时间"
            },
        }

        # 创建目录
        for data_type in self.data_types.values():
            os.makedirs(data_type['dir'], exist_ok=True)

    def scrape_data_type(self, data_type_key: str, date: datetime):
        """爬取指定类型的数据"""
        data_type = self.data_types[data_type_key]
        date_str = date.strftime("%Y%m%d")

        # 检查是否已存在
        html_file = f"{data_type['dir']}/{date_str}.html"
        if os.path.exists(html_file):
            return 'skip', os.path.getsize(html_file)

        # 构造URL
        url = f"{self.base_url}/{data_type['url_template'].format(date=date_str)}"

        try:
            response = requests.get(url, headers=self.headers, timeout=30)

            if response.status_code == 404:
                return 'no_data', 0

            if response.status_code != 200:
                return 'error', 0

            # 保存HTML
            with open(html_file, 'w', encoding='utf-8') as f:
                f.write(response.text)

            # 尝试解析表格数据
            soup = BeautifulSoup(response.text, 'html.parser')
            tables = soup.find_all('table')

            if tables:
                # 保存为CSV（如果有表格）
                csv_file = f"{data_type['dir']}/{date_str}.csv"
                self.parse_and_save_tables(tables[0], csv_file)

            return 'success', len(response.text)

        except Exception as e:
            return 'error', 0

    def parse_and_save_tables(self, table, csv_file):
        """将HTML表格解析并保存为CSV"""
        try:
            rows = []
            headers = []

            # 提取表头
            thead = table.find('thead')
            if thead:
                th_elements = thead.find_all('th')
                headers = [th.get_text(strip=True) for th in th_elements]

            # 提取数据行
            tbody = table.find('tbody')
            if tbody:
                for tr in tbody.find_all('tr'):
                    tds = tr.find_all('td')
                    row = [td.get_text(strip=True) for td in tds]
                    if row:
                        rows.append(row)

            # 保存为CSV
            if rows:
                df = pd.DataFrame(rows, columns=headers if headers else None)
                df.to_csv(csv_file, index=False, encoding='utf-8-sig')

        except Exception as e:
            pass

    def run_scrape(self, data_type_keys: list, start_date: datetime, end_date: datetime):
        """运行爬取"""
        dates = []
        current = start_date
        while current <= end_date:
            if current.weekday() < 5:
                dates.append(current)
            current += timedelta(days=1)

        for data_type_key in data_type_keys:
            data_type = self.data_types[data_type_key]

            print(f"\n{data_type['name']}数据爬取")
            print(f"=" * 70)
            print(f"日期范围: {start_date.strftime('%Y-%m-%d')} 到 {end_date.strftime('%Y-%m-%d')}")
            print(f"预计交易日: {len(dates)} 天")
            print(f"数据保存: {data_type['dir']}/")
            print(f"=" * 70)

            stats = {'success': 0, 'skip': 0, 'no_data': 0, 'error': 0}

            for i, date in enumerate(dates, 1):
                date_display = date.strftime("%Y-%m-%d")

                status, size = self.scrape_data_type(data_type_key, date)
                stats[status] += 1

                if status == 'success':
                    print(f"[{i}/{len(dates)}] {date_display} OK ({size} bytes)")
                elif status == 'skip':
                    print(f"[{i}/{len(dates)}] {date_display} (已存在)")
                elif status == 'no_data' and i <= 10:
                    print(f"[{i}/{len(dates)}] {date_display} (无数据)")

                if i % 20 == 0:
                    print(f"    进度: {i}/{len(dates)} | 成功:{stats['success']} 跳过:{stats['skip']}")

                if status == 'success':
                    time.sleep(0.5)

            print(f"\n{data_type['name']}爬取完成!")
            print(f"成功: {stats['success']} 天")
            print(f"跳过: {stats['skip']} 天")
            print(f"无数据: {stats['no_data']} 天")


def main():
    scraper = DabankeOtherDataScraper()

    # 选择要爬取的数据类型
    data_types_to_scrape = [
        'lhb',          # 龙虎榜
        'qjzf',         # 区间涨幅
        'gngj',         # 题材轮动
        'popularity',   # 人气榜
        'limit_times',  # 涨停时间
    ]

    start_date = datetime(2026, 1, 1)
    end_date = datetime.now()

    print("打板客多类型数据爬取系统")
    print("=" * 70)
    print("将爬取以下数据类型:")
    for dt in data_types_to_scrape:
        print(f"  - {scraper.data_types[dt]['name']}")
    print("=" * 70)

    scraper.run_scrape(data_types_to_scrape, start_date, end_date)

    print("\n" + "=" * 70)
    print("全部数据类型爬取完成!")
    print("=" * 70)


if __name__ == "__main__":
    main()
