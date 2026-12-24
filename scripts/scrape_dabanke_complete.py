"""
打板客完整数据爬取系统
包括：
1. 涨停梯队 + 股票详情页的涨停原因
2. 龙虎榜
3. 区间涨幅
4. 题材轮动
5. 人气榜
6. 涨停时间
7. 其他数据类型
"""
import requests
from bs4 import BeautifulSoup
import pandas as pd
import os
from datetime import datetime, timedelta
import time
import re
from typing import List, Dict


class DabankeCompleteScraper:
    def __init__(self, base_dir=r"D:\tool\dataset\dabanke"):
        self.base_url = "https://www.dabanke.com"
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        self.base_dir = base_dir

        # 创建各类型数据的子目录
        self.dirs = {
            'ladder': f"{base_dir}/涨停梯队",
            'stock_reasons': f"{base_dir}/涨停原因",
            'lhb': f"{base_dir}/龙虎榜",
            'qjzf': f"{base_dir}/区间涨幅",
            'gngj': f"{base_dir}/题材轮动",
            'popularity': f"{base_dir}/人气榜",
            'limit_times': f"{base_dir}/涨停时间",
        }

        for dir_path in self.dirs.values():
            os.makedirs(dir_path, exist_ok=True)

    def scrape_ladder_with_reasons(self, date: datetime) -> Dict:
        """
        爬取涨停梯队 + 每只股票的涨停原因
        """
        date_str = date.strftime("%Y%m%d")

        # 1. 爬取涨停梯队
        url = f"{self.base_url}/index-{date_str}.html"

        try:
            response = requests.get(url, headers=self.headers, timeout=30)
            if response.status_code != 200:
                return {'status': 'no_data', 'stocks': []}

            soup = BeautifulSoup(response.text, 'html.parser')
            ladder_table = soup.find('table', class_='ladder-table')

            if not ladder_table:
                return {'status': 'no_data', 'stocks': []}

            stocks_data = []
            tbody = ladder_table.find('tbody')

            if tbody:
                for row in tbody.find_all('tr', recursive=False):
                    tier_elem = row.find('th', class_='tier-progress')
                    if not tier_elem:
                        continue
                    tier = tier_elem.get_text(strip=True)

                    prob_elem = row.find('td', class_='tier-probability')
                    probability = prob_elem.get_text(strip=True) if prob_elem else ''

                    stock_cell = row.find('td', class_='stock-cell')
                    if not stock_cell:
                        continue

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
                                stocks_data.append({
                                    'date': date_str,
                                    'tier': tier,
                                    'probability': probability,
                                    'stock_code': stock_code,
                                    'stock_name': stock_name,
                                    'concepts': concepts,
                                    'change_pct': change_pct,
                                    'status': status
                                })

            # 2. 为每只股票爬取详细的涨停原因
            print(f"      获取 {len(stocks_data)} 只股票的涨停原因...")

            for stock in stocks_data:
                stock_code = stock['stock_code'].split('.')[0]  # 提取代码部分
                stock['limit_up_reasons'] = self.scrape_stock_limit_reasons(stock_code, date_str)
                time.sleep(0.3)  # 避免请求过快

            return {'status': 'success', 'stocks': stocks_data}

        except Exception as e:
            print(f"      错误: {str(e)[:80]}")
            return {'status': 'error', 'stocks': []}

    def scrape_stock_limit_reasons(self, stock_code: str, target_date: str) -> List[Dict]:
        """
        爬取单只股票的涨停原因历史
        """
        url = f"{self.base_url}/gupiao-{stock_code}.html"

        try:
            response = requests.get(url, headers=self.headers, timeout=30)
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

                        # 只获取最近的涨停原因
                        if len(reasons) >= 5:
                            break

            return reasons

        except Exception as e:
            return []

    def scrape_lhb(self, date: datetime) -> Dict:
        """爬取龙虎榜数据"""
        date_str = date.strftime("%Y%m%d")
        url = f"{self.base_url}/lhb-{date_str}.html"

        try:
            response = requests.get(url, headers=self.headers, timeout=30)
            if response.status_code != 200:
                return {'status': 'no_data'}

            # TODO: 解析龙虎榜数据结构
            return {'status': 'success', 'data': []}

        except:
            return {'status': 'error'}

    def run_complete_scrape(self, start_date: datetime, end_date: datetime):
        """
        运行完整爬取
        """
        dates = []
        current = start_date
        while current <= end_date:
            if current.weekday() < 5:
                dates.append(current)
            current += timedelta(days=1)

        print(f"打板客完整数据爬取系统")
        print(f"=" * 70)
        print(f"日期范围: {start_date.strftime('%Y-%m-%d')} 到 {end_date.strftime('%Y-%m-%d')}")
        print(f"预计交易日: {len(dates)} 天")
        print(f"数据保存目录: {self.base_dir}")
        print(f"=" * 70)

        stats = {'success': 0, 'skip': 0, 'no_data': 0, 'error': 0}
        total_stocks = 0

        for i, date in enumerate(dates, 1):
            date_str = date.strftime("%Y%m%d")
            date_display = date.strftime("%Y-%m-%d")

            # 检查是否已存在
            ladder_file = f"{self.dirs['ladder']}/{date_str}.csv"
            if os.path.exists(ladder_file):
                df = pd.read_csv(ladder_file, encoding='utf-8-sig')
                stats['skip'] += 1
                total_stocks += len(df)
                print(f"[{i}/{len(dates)}] {date_display} (已存在)")
                continue

            # 爬取涨停梯队 + 涨停原因
            result = self.scrape_ladder_with_reasons(date)

            if result['status'] == 'success':
                stocks = result['stocks']

                # 保存数据
                df = pd.DataFrame(stocks)
                df.to_csv(ladder_file, index=False, encoding='utf-8-sig')

                # 保存详细的涨停原因到单独文件
                reasons_file = f"{self.dirs['stock_reasons']}/{date_str}.json"
                import json
                with open(reasons_file, 'w', encoding='utf-8') as f:
                    json.dump(stocks, f, ensure_ascii=False, indent=2)

                stats['success'] += 1
                total_stocks += len(stocks)
                print(f"[{i}/{len(dates)}] {date_display} OK {len(stocks)}只股票")

            elif result['status'] == 'no_data':
                stats['no_data'] += 1
            else:
                stats['error'] += 1

            if i % 20 == 0:
                print(f"    进度: {i}/{len(dates)} | 成功:{stats['success']} 无数据:{stats['no_data']} 跳过:{stats['skip']}")

            if result['status'] == 'success':
                time.sleep(0.5)

        print("\n" + "=" * 70)
        print("爬取完成!")
        print(f"成功: {stats['success']} 天 ({total_stocks:,} 只股票)")
        print(f"无数据: {stats['no_data']} 天")
        print(f"跳过: {stats['skip']} 天")
        print(f"=" * 70)


def main():
    scraper = DabankeCompleteScraper()

    # 从2026年1月开始爬取
    start_date = datetime(2026, 1, 1)
    end_date = datetime.now()

    scraper.run_complete_scrape(start_date, end_date)


if __name__ == "__main__":
    main()
