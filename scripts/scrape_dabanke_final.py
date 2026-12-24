"""
打板客历史数据爬取 - 最终版本
使用Selenium爬取从2025-01-01开始的所有涨停数据
保存到 D:\tool\dataset\dabanke\ 目录
"""
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from bs4 import BeautifulSoup
import pandas as pd
import os
from datetime import datetime, timedelta
import time
import re


def setup_driver():
    """设置Chrome驱动"""
    chrome_options = Options()
    # 不使用无头模式，这样可以看到浏览器运行
    # chrome_options.add_argument('--headless')
    chrome_options.add_argument('--disable-gpu')
    chrome_options.add_argument('--no-sandbox')
    chrome_options.add_argument('--disable-dev-shm-usage')
    chrome_options.add_argument('--window-size=1920,1080')
    chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
    chrome_options.add_argument('--disable-blink-features=AutomationControlled')
    chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
    chrome_options.add_experimental_option('useAutomationExtension', False)

    driver = webdriver.Chrome(options=chrome_options)
    driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
    return driver


def parse_ladder_data(html_content, date_str):
    """解析涨停梯队数据"""
    soup = BeautifulSoup(html_content, 'html.parser')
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
                    data.append({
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

    return data


def scrape_date_selenium(driver, date, output_dir):
    """使用Selenium爬取指定日期的数据"""
    date_str = date.strftime("%Y%m%d")

    csv_file = f"{output_dir}/{date_str}.csv"
    if os.path.exists(csv_file):
        df = pd.read_csv(csv_file, encoding='utf-8-sig')
        return 'skip', len(df)

    url = f"https://www.dabanke.com/index-{date_str}.html"

    try:
        driver.get(url)

        # 等待页面完全加载
        time.sleep(5)  # 固定等待5秒让JavaScript完全执行

        # 尝试等待ladder-table出现
        try:
            WebDriverWait(driver, 10).until(
                EC.presence_of_element_located((By.CLASS_NAME, "ladder-table"))
            )
        except:
            pass

        # 再等待2秒确保内容完全加载
        time.sleep(2)

        html_content = driver.page_source

        # 检查页面大小
        if len(html_content) < 50000:
            return 'no_data', 0

        data = parse_ladder_data(html_content, date_str)

        if not data or len(data) == 0:
            return 'no_data', 0

        df = pd.DataFrame(data)
        df.to_csv(csv_file, index=False, encoding='utf-8-sig')

        return 'success', len(data)

    except Exception as e:
        print(f"      错误: {str(e)[:80]}")
        return 'error', 0


def main():
    # 使用指定的公共数据目录
    output_dir = r"D:\tool\dataset\dabanke"
    os.makedirs(output_dir, exist_ok=True)

    start_date = datetime(2025, 1, 1)
    end_date = datetime.now()

    # 生成工作日列表
    dates = []
    current = start_date
    while current <= end_date:
        if current.weekday() < 5:  # 周一到周五
            dates.append(current)
        current += timedelta(days=1)

    print(f"打板客历史数据爬取")
    print(f"=" * 70)
    print(f"日期范围: {start_date.strftime('%Y-%m-%d')} 到 {end_date.strftime('%Y-%m-%d')}")
    print(f"预计交易日: {len(dates)} 天")
    print(f"数据保存目录: {output_dir}")
    print(f"正在初始化Chrome浏览器...")
    print(f"=" * 70)

    driver = setup_driver()

    try:
        stats = {'success': 0, 'skip': 0, 'no_data': 0, 'error': 0}
        total_stocks = 0

        for i, date in enumerate(dates, 1):
            date_display = date.strftime("%Y-%m-%d")

            status, stock_count = scrape_date_selenium(driver, date, output_dir)
            stats[status] += 1
            total_stocks += stock_count

            if status == 'success':
                print(f"[{i}/{len(dates)}] {date_display} ✓ {stock_count}只股票")
            elif status == 'skip':
                print(f"[{i}/{len(dates)}] {date_display} (已存在)")

            if i % 10 == 0:
                print(f"    进度: {i}/{len(dates)} | 成功:{stats['success']} 无数据:{stats['no_data']} 跳过:{stats['skip']}")

    finally:
        driver.quit()

    print("\n" + "=" * 70)
    print("爬取完成!")
    print(f"成功: {stats['success']} 天 ({total_stocks} 只股票)")
    print(f"无数据: {stats['no_data']} 天 (节假日)")
    print(f"跳过: {stats['skip']} 天 (已存在)")
    print(f"错误: {stats['error']} 天")
    print(f"=" * 70)

    # 合并所有数据
    all_files = sorted([f for f in os.listdir(output_dir) if f.endswith('.csv') and f[0].isdigit()])

    if all_files:
        print("\n合并所有数据...")
        dfs = []
        for f in all_files:
            df = pd.read_csv(f"{output_dir}/{f}", encoding='utf-8-sig')
            dfs.append(df)

        df_all = pd.concat(dfs, ignore_index=True)
        output_file = f"{output_dir}/all_data.csv"
        df_all.to_csv(output_file, index=False, encoding='utf-8-sig')

        print(f"✓ 合并完成: {output_file}")
        print(f"  总记录数: {len(df_all):,}")
        print(f"  日期范围: {df_all['date'].min()} - {df_all['date'].max()}")
        print(f"  唯一股票数: {df_all['stock_code'].nunique():,}")
        print(f"  题材字段: concepts列包含所有题材信息")


if __name__ == "__main__":
    main()
