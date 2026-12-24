"""
批量爬取打板客历史数据（分批执行版本）
从2025年1月1日开始到最新日期
"""
import sys
sys.path.append('.')

from scripts.scrape_dabanke_history import DabankeHistoryScraper
from datetime import datetime

def main():
    scraper = DabankeHistoryScraper()

    # 设置日期范围
    start_date = datetime(2025, 1, 1)
    end_date = datetime.now()

    print(f"开始爬取打板客历史数据")
    print(f"日期范围: {start_date.strftime('%Y-%m-%d')} 到 {end_date.strftime('%Y-%m-%d')}")
    print("=" * 60)

    scraper.scrape_range(start_date, end_date)

if __name__ == "__main__":
    main()
