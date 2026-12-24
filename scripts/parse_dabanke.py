"""
解析打板客HTML数据
提取股票晋级率、题材等信息
"""
import pandas as pd
from bs4 import BeautifulSoup
import json
import os
from datetime import datetime
import re


def parse_ladder_table(soup):
    """解析涨停梯队表格（晋级率数据）"""
    ladder_table = soup.find('table', class_='ladder-table')
    if not ladder_table:
        print("未找到涨停梯队表格")
        return None

    data = []
    tbody = ladder_table.find('tbody')
    if not tbody:
        return None

    for row in tbody.find_all('tr', recursive=False):
        # 获取晋级进度（如：6连7）
        tier_progress = row.find('th', class_='tier-progress')
        if not tier_progress:
            continue
        tier = tier_progress.get_text(strip=True)

        # 获取晋级率（如：1/1=100%）
        tier_probability = row.find('td', class_='tier-probability')
        probability = tier_probability.get_text(strip=True) if tier_probability else ''

        # 解析晋级率数据
        success_count = None
        total_count = None
        rate_pct = None
        if probability:
            match = re.match(r'(\d+)/(\d+)=(\d+(?:\.\d+)?)%', probability)
            if match:
                success_count = int(match.group(1))
                total_count = int(match.group(2))
                rate_pct = float(match.group(3))

        # 获取股票列表
        stock_cell = row.find('td', class_='stock-cell')
        if not stock_cell:
            continue

        stocks = []
        stock_list = stock_cell.find('div', class_='stock-list')
        if stock_list:
            for stock_line in stock_list.find_all('div', class_='stock-line'):
                # 获取股票代码（从title属性）
                stock_code = stock_line.get('title', '')

                # 获取股票名称
                stock_name = ''
                stock_name_elem = stock_line.find('strong', class_='stock-name')
                if stock_name_elem:
                    stock_link = stock_name_elem.find('a', class_='stock-detail-link')
                    if stock_link:
                        stock_name = stock_link.get_text(strip=True)

                # 获取涨跌幅
                change_pct = None
                change_elem = stock_line.find('span', class_='stock-change-number')
                if change_elem:
                    try:
                        change_pct = float(change_elem.get_text(strip=True))
                    except:
                        pass

                # 获取状态（成功/失败）
                status = 'unknown'
                if 'status-success' in stock_line.get('class', []):
                    status = 'success'
                elif 'status-failed' in stock_line.get('class', []):
                    status = 'failed'

                # 获取题材/理由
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


def parse_concept_table(soup):
    """解析题材概念表格"""
    concept_table = soup.find('table', class_='concept-table')
    if not concept_table:
        print("未找到题材概念表格")
        return None

    data = []
    tbody = concept_table.find('tbody')
    if not tbody:
        return None

    for row in tbody.find_all('tr', recursive=False):
        # 获取题材名称
        concept_name_cell = row.find('th', class_='concept-name')
        if not concept_name_cell:
            continue

        concept_link = concept_name_cell.find('a', class_='concept-detail-link')
        concept_name = concept_link.get_text(strip=True) if concept_link else ''
        concept_url = concept_link.get('href', '') if concept_link else ''

        # 获取股票数量
        stock_count_text = concept_name_cell.get_text()
        stock_count = None
        count_match = re.search(r'(\d+)只', stock_count_text)
        if count_match:
            stock_count = int(count_match.group(1))

        # 获取活跃股票列表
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


def parse_overview_table(soup):
    """解析市场概览表格"""
    overview_table = soup.find('table', class_='overview-table')
    if not overview_table:
        print("未找到市场概览表格")
        return None

    data = []
    tbody = overview_table.find('tbody')
    if not tbody:
        return None

    for row in tbody.find_all('tr', recursive=False):
        # 获取类型（如：一字板、首板等）
        overview_type = row.find('th', class_='overview-type')
        if not overview_type:
            continue

        type_span = overview_type.find('span')
        type_name = type_span.get_text(strip=True) if type_span else ''

        # 获取数量
        stock_count = None
        small_tag = overview_type.find('small')
        if small_tag:
            count_text = small_tag.get_text(strip=True)
            count_match = re.search(r'(\d+)只', count_text)
            if count_match:
                stock_count = int(count_match.group(1))

        # 获取股票列表
        overview_stocks = row.find('div', class_='overview-stocks')
        stocks = []
        if overview_stocks:
            for stock_div in overview_stocks.find_all('div', class_='overview-stock'):
                stock_code = stock_div.get('title', '')
                stock_name = ''
                name_span = stock_div.find('span', class_='overview-name')
                if name_span:
                    stock_name = name_span.get_text(strip=True)

                if stock_code:
                    stocks.append({
                        'code': stock_code,
                        'name': stock_name
                    })

        data.append({
            'type': type_name,
            'stock_count': stock_count,
            'stocks': stocks
        })

    return data


def flatten_ladder_data(ladder_data):
    """将晋级率数据展平为DataFrame格式"""
    rows = []
    for tier_info in ladder_data:
        tier = tier_info['tier']
        probability = tier_info['probability']
        success_count = tier_info['success_count']
        total_count = tier_info['total_count']
        rate_pct = tier_info['rate_pct']

        for stock in tier_info['stocks']:
            rows.append({
                'tier': tier,
                'probability': probability,
                'success_count': success_count,
                'total_count': total_count,
                'rate_pct': rate_pct,
                'stock_code': stock['code'],
                'stock_name': stock['name'],
                'concepts': '|'.join(stock['concepts']) if stock['concepts'] else ''
            })

    return pd.DataFrame(rows)


def main():
    # 读取HTML文件
    html_files = sorted([f for f in os.listdir('data/dabanke') if f.endswith('.html')])
    if not html_files:
        print("未找到HTML文件")
        return

    latest_html = html_files[-1]
    html_path = f"data/dabanke/{latest_html}"

    print(f"解析文件: {html_path}")
    print("=" * 60)

    with open(html_path, 'r', encoding='utf-8') as f:
        html_content = f.read()

    soup = BeautifulSoup(html_content, 'html.parser')

    # 解析各个表格
    ladder_data = parse_ladder_table(soup)
    concept_data = parse_concept_table(soup)
    overview_data = parse_overview_table(soup)

    # 保存结果
    output_dir = "data/dabanke"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if ladder_data:
        print(f"\n涨停梯队数据: {len(ladder_data)} 个层级")
        # 保存JSON
        with open(f"{output_dir}/ladder_data_{timestamp}.json", 'w', encoding='utf-8') as f:
            json.dump(ladder_data, f, ensure_ascii=False, indent=2)

        # 展平并保存CSV
        df_ladder = flatten_ladder_data(ladder_data)
        csv_path = f"{output_dir}/ladder_data_{timestamp}.csv"
        df_ladder.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"  保存到: {csv_path}")
        print(f"  总股票数: {len(df_ladder)}")

        # 显示示例
        print("\n晋级率数据示例:")
        print(df_ladder.head(10).to_string())

    if concept_data:
        print(f"\n\n题材概念数据: {len(concept_data)} 个题材")
        with open(f"{output_dir}/concept_data_{timestamp}.json", 'w', encoding='utf-8') as f:
            json.dump(concept_data, f, ensure_ascii=False, indent=2)

        # 转换为DataFrame
        df_concept = pd.DataFrame([{
            'concept': c['concept'],
            'stock_count': c['stock_count'],
            'concept_url': c['concept_url']
        } for c in concept_data])

        csv_path = f"{output_dir}/concept_data_{timestamp}.csv"
        df_concept.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"  保存到: {csv_path}")

        print("\n题材概念示例:")
        print(df_concept.head(10).to_string())

    if overview_data:
        print(f"\n\n市场概览数据: {len(overview_data)} 个类型")
        with open(f"{output_dir}/overview_data_{timestamp}.json", 'w', encoding='utf-8') as f:
            json.dump(overview_data, f, ensure_ascii=False, indent=2)

        print("\n市场概览:")
        for item in overview_data[:5]:
            print(f"  {item['type']}: {item['stock_count']}只")

    print("\n" + "=" * 60)
    print("解析完成!")


if __name__ == "__main__":
    main()
