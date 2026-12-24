"""
打板客网站数据爬虫
抓取股票晋级率和相关题材信息
"""
import requests
from bs4 import BeautifulSoup
import pandas as pd
import json
from datetime import datetime
import time
import os

class DabankeScraper:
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

    def fetch_page(self, url=None):
        """获取页面内容"""
        if url is None:
            url = self.base_url

        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            response.encoding = response.apparent_encoding
            return response
        except requests.exceptions.RequestException as e:
            print(f"请求失败: {e}")
            return None

    def parse_stock_data(self, html_content):
        """解析股票数据"""
        soup = BeautifulSoup(html_content, 'html.parser')
        stock_data = []

        # 查找所有可能的表格或列表元素
        # 尝试多种可能的选择器
        selectors = [
            'table.stock-table',
            'table',
            'div.stock-list',
            'div.data-list',
            'ul.stock-items'
        ]

        for selector in selectors:
            elements = soup.select(selector)
            if elements:
                print(f"找到元素: {selector}")
                for element in elements:
                    print(element.prettify()[:500])  # 打印部分内容用于调试
                break

        return stock_data

    def parse_json_data(self, response):
        """尝试解析JSON数据（如果是API接口）"""
        try:
            data = response.json()
            return data
        except:
            return None

    def scrape(self):
        """主爬取函数"""
        print(f"开始爬取打板客网站: {self.base_url}")
        print("=" * 60)

        # 首先获取首页
        response = self.fetch_page()
        if not response:
            print("无法访问网站")
            return None

        print(f"状态码: {response.status_code}")
        print(f"内容类型: {response.headers.get('Content-Type')}")
        print(f"页面大小: {len(response.content)} bytes")
        print("=" * 60)

        # 尝试解析JSON（可能是API）
        json_data = self.parse_json_data(response)
        if json_data:
            print("检测到JSON数据")
            print(json.dumps(json_data, indent=2, ensure_ascii=False)[:1000])
            return json_data

        # 解析HTML
        print("解析HTML内容...")
        soup = BeautifulSoup(response.text, 'html.parser')

        # 保存原始HTML用于分析
        output_dir = "data/dabanke"
        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        html_file = f"{output_dir}/page_{timestamp}.html"

        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(response.text)
        print(f"原始HTML已保存: {html_file}")

        # 打印页面标题
        title = soup.find('title')
        if title:
            print(f"页面标题: {title.get_text()}")

        # 查找所有表格
        tables = soup.find_all('table')
        print(f"\n找到 {len(tables)} 个表格")

        # 查找所有链接
        links = soup.find_all('a', href=True)
        print(f"找到 {len(links)} 个链接")

        # 打印一些关键链接
        print("\n关键链接:")
        for link in links[:20]:
            href = link.get('href')
            text = link.get_text(strip=True)
            if text and ('晋级' in text or '股票' in text or '题材' in text or '龙虎' in text):
                print(f"  {text}: {href}")

        # 查找可能包含数据的div
        data_divs = soup.find_all('div', class_=lambda x: x and ('data' in x.lower() or 'stock' in x.lower() or 'table' in x.lower()))
        print(f"\n找到 {len(data_divs)} 个可能的数据容器")

        # 解析股票数据
        stock_data = self.parse_stock_data(response.text)

        return {
            'html_file': html_file,
            'tables_count': len(tables),
            'links_count': len(links),
            'timestamp': timestamp
        }

def main():
    scraper = DabankeScraper()
    result = scraper.scrape()

    if result:
        print("\n" + "=" * 60)
        print("爬取完成!")
        print(f"结果: {json.dumps(result, indent=2, ensure_ascii=False)}")
    else:
        print("\n爬取失败")

if __name__ == "__main__":
    main()
