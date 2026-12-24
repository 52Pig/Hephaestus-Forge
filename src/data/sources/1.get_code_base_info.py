#coding=utf8
## 最新复权因子解析成json格式
import os
import time
import json
import configparser
import requests
from xtquant import xtdata
config = configparser.ConfigParser()
config.read('../conf/config.ini', encoding="utf8")

filename = config.get("get_stock_base_info", "input_file")
out_path = config.get("get_stock_base_info", "out_path")
out_file = config.get("get_stock_base_info", "out_file")
print("input_file:"+filename)
print("out_path:"+out_path)
print("out_file:"+out_file)


def build_stock_to_bk_mapping():
    """构建股票到板块的映射"""
    stock_to_bk = {}
    sector_list = xtdata.get_sector_list()

    for sector_name in sector_list:
        stock_list = xtdata.get_stock_list_in_sector(sector_name)
        for stock_code in stock_list:
            if stock_code not in stock_to_bk:
                stock_to_bk[stock_code] = []
            stock_to_bk[stock_code].append(sector_name)

    return stock_to_bk


# 在主程序开始前构建映射
stock_to_bk_map = build_stock_to_bk_mapping()



def get_stock_info(stock_code: str) -> dict:
    """
    最终验证版本：修正行业ID和时间戳问题
    """
    # 验证后的字段映射表（2024年7月最新）
    FIELD_MAPPING = {
        "f57": "code",  # 股票代码
        "f58": "name",  # 股票名称
        "f116": "total_mv",  # 总市值（元）
        "f117": "circ_mv",  # 流通市值（元）
        "f198": "industry_id",  # 行业代码（已验证有效字段）
        "f127": "industry",  # 行业名称
        "f162": "pe_ttm",  # 动态市盈率（TTM）
        "f167": "pb",  # 市净率
        "f297": "update_time"  # 时间戳字段（需处理空值）
    }

    result = {
        "code": stock_code,
        "error": None
    }
    print("#1")
    try:
        # === 请求配置 ===
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Referer": "http://quote.eastmoney.com/"
        }

        # === 市场代码检测 ===
        def get_market(code):
            if code.startswith(('6', '9', '5')): return '1'  # 沪市
            if code.startswith(('0', '3', '2')): return '0'  # 深市
            raise ValueError("不支持的股票代码")

        print("#2")
        market = get_market(stock_code)
        secid = f"{market}.{stock_code}"

        # === 发送请求 ===
        url = "http://push2.eastmoney.com/api/qt/stock/get"
        params = {
            "ut": "fa5fd1943c7b386f172d6893dbfba10b",
            "fltt": "2",
            "invt": "2",
            "fields": ",".join(FIELD_MAPPING.keys()),
            "secid": secid,
            "cb": f"jsonp_{int(time.time() * 1000)}"
        }
        print("#3")
        response = requests.get(url, headers=headers, params=params, timeout=(100, 100))
        response.raise_for_status()
        print("#4")
        # === 数据解析 ===
        json_str = response.text.split('(', 1)[1].rsplit(')', 1)[0]
        raw_data = json.loads(json_str).get("data", {})

        # === 调试输出 ===
        # print("[调试] 接口原始数据:", json.dumps(raw_data, ensure_ascii=False, indent=2))  # 查看实际字段值

        # === 字段处理 ===
        for field, key in FIELD_MAPPING.items():
            value = raw_data.get(field)

            # 处理行业ID（兼容浮点格式）
            if key == "industry_id":
                result[key] = str(value).split(".")[0] if value else "N/A"

            # 处理时间戳（解决空值问题）
            elif key == "update_time":
                result[key] = value
                # try:
                #     # ts = int(value) // 1000 if value else 0
                #     ts = int(value)
                #     result[key] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)) if ts > 0 else "N/A"
                # except:
                #     result[key] = "N/A"

            # 处理市值（单位转换）
            elif key in ["total_mv", "circ_mv"]:
                result[key] = round(float(value or 0) / 1e8, 2)  # 转为亿元

            # 处理数值字段
            elif key in ["pe_ttm", "pb"]:
                result[key] = round(float(value or 0), 4)

            # 常规字段处理
            else:
                result[key] = str(value).strip() if value else ""

        # === 行业名称清洗 ===
        result["industry"] = result["industry"].split(";;")[0].replace("--", "-")

    except requests.RequestException as e:
        result["error"] = f"请求失败: {str(e)}"
    except json.JSONDecodeError:
        result["error"] = "接口响应数据格式异常"
    except Exception as e:
        result["error"] = f"处理错误: {str(e)}"

    return result


def get_circulating_shares(stock_code):
    # 获取流通股本（单位：股）
    instrument_info = xtdata.get_instrument_detail(stock_code)
    float_shares = 0
    total_shares = 0
    stock_name = ""
    if instrument_info is not None:
        float_shares = instrument_info.get("FloatVolume", 0)
        total_shares = instrument_info.get("TotalVolume", 0)
        stock_name = instrument_info.get("InstrumentName", "")
    return float_shares, total_shares, stock_name

def get_xt_bk(stock_code):
    return stock_to_bk_map.get(stock_code, [])



#**********************************************************************
cdict = dict()
ds = ""
cache_code_list = list()
for i, line in enumerate(open(filename)):
    if i % 10 == 0:
        print(f"proceed i={i}")
    # if i>1:
    #     break
    line = line.rstrip('\r\n')
    lines = line.split(",")
    if len(lines) < 4:
        continue
    code = lines[1].strip()
    if len(code) == 0 or code == "code":
        continue
    if ds == "":
        ds = lines[2].strip()

    cache_code_list.append(code)


quan = xtdata.get_stock_list_in_sector("沪深京A股")
all_list = quan + cache_code_list

for i, code in enumerate(all_list):
    if i % 10 == 0:
        print(f"proceed i={i}")

    if len(code) == 0 or code == "code":
        continue
    # adj_factor = float(lines[3].strip())
    cdict[code] = dict()
    # market_dict = get_stock_info("000001.SZ")
    # cdict[code]["total_mv"] = market_dict.get("total_mv", -1)
    # cdict[code]["circ_mv"] = market_dict.get("circ_mv", -1)
    # cdict[code]["industry"] = market_dict.get("industry", "")
    # cdict[code]["industry_id"] = market_dict.get("industry_id", "")
    # cdict[code]["pe_ttm"] = market_dict.get("pe_ttm", -1)
    # cdict[code]["pb"] = market_dict.get("pb", -1)
    float_shares, total_shares, name = get_circulating_shares(code)
    cdict[code]["name"] = name
    cdict[code]["total_mv"] = total_shares
    cdict[code]["circ_mv"] = float_shares

    cdict[code]["xt_bk"] = get_xt_bk(code)






print(cdict)
if len(cdict) > 10:
    stc_json = open(os.path.join(out_path, out_file+".json"), 'w', encoding='utf-8')
    stc_str = json.dumps(cdict, ensure_ascii=False, indent=4)
    stc_json.write(stc_str+'\n')

    meta = open(os.path.join(out_path, out_file+'.meta'), 'w', encoding="utf8")
    row_lines = '\t'.join(('pools_size', str(len(cdict))))
    meta.write(row_lines + '\n')






