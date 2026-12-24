"""
批量爬取打板客历史数据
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


class DabankeHistoryScraper:
    def __init__(self):
        self.base_url = "https://www.dabanke.com"
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1'
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        self.output_dir = "data/dabanke/history"
        os.makedirs(self.output_dir, exist_ok=True)

    def get_trading_dates(self, start_date, end_date):
        """生成交易日期列表（排除周末）"""
        dates = []
        current = start_date
        while current <= end_date:
            # 排除周六(5)和周日(6)
            if current.weekday() < 5:
                dates.append(current)
            current += timedelta(days=1)
        return dates

    def fetch_date_page(self, date_str):
        """获取指定日期的页面
        日期格式: YYYYMMDD (如: 20250101)
        """
        url = f"{self.base_url}/?date={date_str}"

        try:
            print(f"  请求URL: {url}")
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            response.encoding = response.apparent_encoding
            return response
        except requests.exceptions.RequestException as e:
            print(f"  请求失败: {e}")
            return None

    def parse_ladder_table(self, soup):
        """解析涨停梯队表格"""
        ladder_table = soup.find('table', class_='ladder-table')
        if not ladder_table:
            return None

        data = []
        tbody = ladder_table.find('tbody')
        if not tbody:
            return None

        for row in tbody.find_all('tr', recursive=False):
            tier_progress = row.find('th', class_='tier-progress')
            if not tier_progress:
                continue
            tier = tier_progress.get_text(strip=True)

            tier_probability = row.find('td', class_='tier-probability')
            probability = tier_probability.get_text(strip=True) if tier_probability else ''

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
                    stock_name_elem = stock_line.find('strong', class_='stock-name')
                    if stock_name_elem:
                        stock_link = stock_name_elem.find('a', class_='stock-detail-link')
                        if stock_link:
                            stock_name = stock_link.get_text(strip=True)

                    change_pct = None
                    change_elem = stock_line.find('span', class_='stock-change-number')
                    if change_elem:
                        try:
                            change_pct = float(change_elem.get_text(strip=True))
                        except:
                            pass

                    status = 'unknown'
                    if 'status-success' in stock_line.get('class', []):
                        status = 'success'
                    elif 'status-failed' in stock_line.get('class', []):
                        status = 'failed'

                    concepts = ''
                    reason_elem = stock_line.find('span', class_='stock-reason')
                    if reason_elem:
                        concepts = reason_elem.get_text(strip=True)

                    if stock_code and stock_name:
                        stocks.append({
                            'code': stock_code,
                            'name': stock_name,
                            'concepts': concepts,
                            'change_pct': change_pct,
                            'status': status
                        })

            data.append({
                'tier': tier,
                'probability': probability,
                'success_count': success_count,
                'total_count': total_count,
                'rate_pct': rate_pct,
                'stocks': stocks
            })

        return data

    def parse_concept_table(self, soup):
        """解析题材概念表格"""
        concept_table = soup.find('table', class_='concept-table')
        if not concept_table:
            return None

        data = []
        tbody = concept_table.find('tbody')
        if not tbody:
            return None

        for row in tbody.find_all('tr', recursive=False):
            concept_name_cell = row.find('th', class_='concept-name')
            if not concept_name_cell:
                continue

            concept_link = concept_name_cell.find('a', class_='concept-detail-link')
            concept_name = concept_link.get_text(strip=True) if concept_link else ''
            concept_url = concept_link.get('href', '') if concept_link else ''

            stock_count_text = concept_name_cell.get_text()
            stock_count = None
            count_match = re.search(r'(\d+)只', stock_count_text)
            if count_match:
                stock_count = int(count_match.group(1))

            stock_cell = row.find('td', class_='concept-stocks')
            stocks = []
            if stock_cell:
                for stock_link in stock_cell.find_all('a', class_='stock-link'):
                    stock_code = stock_link.get('data-code', '')
                    stock_name = stock_link.get_text(strip=True)
                    stocks.append({
                        'code': stock_code,
                        'name': stock_name
                    })

            data.append({
                'concept': concept_name,
                'concept_url': concept_url,
                'stock_count': stock_count,
                'active_stocks': stocks
            })

        return data

    def scrape_date(self, date):
        """爬取指定日期的数据"""
        date_str = date.strftime("%Y%m%d")
        date_display = date.strftime("%Y-%m-%d")

        print(f"\n爬取日期: {date_display}")

        # 检查是否已存在
        json_file = f"{self.output_dir}/ladder_{date_str}.json"
        if os.path.exists(json_file):
            print(f"  数据已存在，跳过")
            return True

        response = self.fetch_date_page(date_str)
        if not response:
            return False

        if response.status_code != 200:
            print(f"  状态码: {response.status_code}")
            return False

        soup = BeautifulSoup(response.text, 'html.parser')

        # 检查页面标题，确认是否有数据
        title = soup.find('title')
        if title:
            title_text = title.get_text()
            if '未找到' in title_text or 'not found' in title_text.lower():
                print(f"  该日期无数据")
                return False

        # 解析数据
        ladder_data = self.parse_ladder_table(soup)
        concept_data = self.parse_concept_table(soup)

        if not ladder_data or len(ladder_data) == 0:
            print(f"  无涨停数据（可能是节假日或停牌日）")
            return False

        # 保存数据
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump({
                'date': date_str,
                'date_display': date_display,
                'ladder_data': ladder_data,
                'concept_data': concept_data
            }, f, ensure_ascii=False, indent=2)

        # 统计
        total_stocks = sum(len(tier['stocks']) for tier in ladder_data)
        print(f"  ✓ 成功: {len(ladder_data)}个层级, {total_stocks}只股票, {len(concept_data) if concept_data else 0}个题材")

        return True

    def scrape_range(self, start_date, end_date):
        """爬取日期范围内的所有数据"""
        dates = self.get_trading_dates(start_date, end_date)

        print(f"开始批量爬取历史数据")
        print(f"起始日期: {start_date.strftime('%Y-%m-%d')}")
        print(f"结束日期: {end_date.strftime('%Y-%m-%d')}")
        print(f"预计交易日: {len(dates)}天")
        print("=" * 60)

        success_count = 0
        fail_count = 0
        skip_count = 0

        for i, date in enumerate(dates, 1):
            # 检查是否已存在
            date_str = date.strftime("%Y%m%d")
            json_file = f"{self.output_dir}/ladder_{date_str}.json"
            if os.path.exists(json_file):
                skip_count += 1
                if i % 10 == 0:
                    print(f"进度: {i}/{len(dates)} (成功:{success_count}, 失败:{fail_count}, 跳过:{skip_count})")
                continue

            result = self.scrape_date(date)

            if result:
                success_count += 1
            else:
                fail_count += 1

            # 显示进度
            if i % 10 == 0:
                print(f"\n进度: {i}/{len(dates)} (成功:{success_count}, 失败:{fail_count}, 跳过:{skip_count})")

            # 避免请求过快
            time.sleep(1)

        print("\n" + "=" * 60)
        print(f"爬取完成!")
        print(f"总计: {len(dates)}天")
        print(f"成功: {success_count}天")
        print(f"失败: {fail_count}天")
        print(f"跳过: {skip_count}天")
        print(f"数据保存位置: {self.output_dir}")


def main():
    scraper = DabankeHistoryScraper()

    # 设置日期范围
    start_date = datetime(2025, 1, 1)
    end_date = datetime.now()

    scraper.scrape_range(start_date, end_date)


if __name__ == "__main__":
    main()
