#coding=utf8

import requests
import json
import time
import random
from datetime import datetime

# -------------------- 反爬配置 --------------------
USER_AGENTS = [
    'Dalvik/2.1.0 (Linux; U; Android 7.1.2; SM-G9810 Build/QP1A.190711.020)',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
]

REQUEST_TIMEOUT = 15
RETRY_TIMES = 3
BASE_DELAY = 0.5
MAX_DELAY = 2.0

# -------------------- 工具函数 --------------------
def random_delay():
    time.sleep(random.uniform(BASE_DELAY, MAX_DELAY))

def get_headers():
    return {'User-Agent': random.choice(USER_AGENTS)}

def safe_request(session, url, data, retries=RETRY_TIMES):
    for attempt in range(retries):
        try:
            response = session.post(url, headers=get_headers(), data=data, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            return response
        except Exception as e:
            print(f"请求失败 (尝试 {attempt+1}/{retries}): {e}")
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise
    return None

# -------------------- 分页获取全部板块强度 --------------------
def get_all_sector_strength(date):
    """
    分页获取指定日期的所有板块强度数据
    返回合并后的列表
    """
    session = requests.Session()
    url = "https://apphis.longhuvip.com/w1/api/index.php"
    all_data = []
    index = 0
    page_size = 30  # 接口限制每页最多30条

    while True:
        data = {
            'Order': 1,
            'a': 'RealRankingInfo',
            'c': 'ZhiShuRanking',
            'st': page_size,
            'Date': date,
            'Index': index,
            'PhoneOSNew': 1,
            'apiv': 'w40',
            'Type': 1,
            'ZSType': 7,
        }
        random_delay()
        resp = safe_request(session, url, data)
        print(json.dumps(json.loads(resp.text)))
        if not resp:
            break
        # print(resp.text)
        # page_list = json.loads(resp.text)
        # print(f"page_list={page_list}")
        # print()
        #
        # try:
        #     page_list = json.loads(resp.text).get('list', [])
        # except json.JSONDecodeError:
        #     print(f"解析失败，终止分页 (Index={index})")
        #     break
        page_list = []
        if not page_list:
            break  # 无数据，结束分页

        all_data.extend(page_list)
        print(f"已获取 {len(all_data)} 个板块 (当前页 {len(page_list)} 条)")

        if len(page_list) < page_size:
            break  # 最后一页不足 page_size，说明已取完
        index += page_size
    # print(all_data)
    return all_data

# -------------------- 分页获取某板块全部股票 --------------------
def get_all_stocks_in_plate(session, date, plate_id):
    """
    分页获取指定板块下的所有股票代码
    """
    url = "https://apphis.longhuvip.com/w1/api/index.php"
    all_codes = []
    index = 0
    page_size = 30

    while True:
        data = {
            'TSZB_Type': 0,
            'TSZB': 0,
            'Order': 1,
            'UserID': 'XXXXXX',
            'IsZZ': 0,
            'IsKZZType': 0,
            'filterType': 0,
            'PlateID': plate_id,
            'a': 'ZhiShuStockList_W8',
            'c': 'ZhiShuRanking',
            'st': page_size,
            'Date': date,
            'Index': index,
            'PhoneOSNew': 1,
            'apiv': 'w40',
            'Type': 6,
        }
        random_delay()
        try:
            resp = safe_request(session, url, data)
            if not resp:
                break
            page_list = json.loads(resp.text).get('list', [])
        except Exception as e:
            print(f"  板块 {plate_id} 分页异常: {e}")
            break

        if not page_list:
            break

        codes = [item[0] for item in page_list if item]
        all_codes.extend(codes)

        if len(page_list) < page_size:
            break
        index += page_size

    return all_codes

# -------------------- 主流程 --------------------
def fetch_all_data(date=None):
    if date is None:
        date = datetime.now().strftime("%Y-%m-%d")
    print(f"开始获取 {date} 的全量板块及股票数据...\n")

    # 1. 获取所有板块代码
    sector_list = get_all_sector_strength(date)
    sector_codes = [item[0] for item in sector_list if item]
    print(f"\n共获取到 {len(sector_codes)} 个题材板块\n")

    # 2. 为每个板块获取全部股票
    session = requests.Session()
    stock_pool = {}
    total_plates = len(sector_codes)

    for idx, plate_id in enumerate(sector_codes, 1):
        print(f"处理板块 [{idx}/{total_plates}] {plate_id} ...")
        stocks = get_all_stocks_in_plate(session, date, plate_id)
        stock_pool[plate_id] = stocks
        print(f"  -> 获得 {len(stocks)} 只股票")

    # 3. 保存结果
    filename = f"sector_stocks_full_{date}.json"
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(stock_pool, f, ensure_ascii=False, indent=2)
    print(f"\n数据已保存至 {filename}")

    # 4. 简要统计
    total_stocks = sum(len(v) for v in stock_pool.values())
    print(f"完成！共 {len(stock_pool)} 个板块，{total_stocks} 只股票（含跨板块重复）")

if __name__ == "__main__":
    fetch_all_data('2026-04-10')