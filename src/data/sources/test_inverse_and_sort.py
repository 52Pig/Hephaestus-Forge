# coding=utf8
import os
import sys
import json
import glob
import re
import csv
from collections import defaultdict


def get_latest_file(directory, prefix):
    """
    获取指定目录下最新（日期最大）的指定前缀文件（仅保留 .json）
    """
    files = [
        f for f in glob.glob(os.path.join(directory, f"{prefix}*"))
        if f.endswith('.json')
    ]
    if not files:
        return None

    def extract_date(file_path):
        base_name = os.path.basename(file_path)
        # 提取文件名中的8位数字作为日期
        match = re.search(r'(\d{8})', base_name)
        if match:
            return int(match.group(1))
        return 0

    files_sorted = sorted(files, key=extract_date, reverse=True)
    return files_sorted[0]


def get_all_files_by_date(directory, prefix):
    """
    获取指定目录下所有指定前缀的 .json 文件，并按日期返回字典 {date_str: file_path}
    """
    files = [
        f for f in glob.glob(os.path.join(directory, f"{prefix}*"))
        if f.endswith('.json')
    ]
    date_to_file = {}
    for f in files:
        base = os.path.basename(f)
        # 提取文件名中的8位数字作为日期
        match = re.search(r'(\d{8})', base)
        if match:
            date_str = match.group(1)
            date_to_file[date_str] = f
    return date_to_file


def get_stock_set_from_pool_file(pool_file):
    """
    从池子文件中提取满足条件的股票代码集合
    尝试多种编码解码JSON文件
    """
    if not pool_file or not os.path.exists(pool_file):
        return set()

    # 尝试常见的编码
    for encoding in ['utf-8', 'gbk', 'gb2312', 'gb18030']:
        try:
            with open(pool_file, 'r', encoding=encoding) as f:
                data = json.load(f)
            break
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    else:
        print(f"无法解码文件: {pool_file}")
        return set()

    stock_set = set()
    for kk, vv in data.items():
        code = vv.get("code", "")
        if code.startswith("688"):
            continue
        if vv.get("is_target") == "1":
            stock_set.add(code)
    return stock_set


def main():
    # 排序分数文件目录
    sorted_path = "D:/tool/pycharm_workspace/Hephaestus-Forge/output"
    # 两个策略池子的目录和前缀
    pool1_dir = "D:/tool/dataset/strategy_data"
    pool1_prefix = "inv_ma_bt_52_"
    pool2_dir = "D:/tool/dataset/strategy_data"
    pool2_prefix = "opt_rtrma_"

    # 1. 获取所有排序分数文件，按日期索引
    score_files = {}
    for f in os.listdir(sorted_path):
        if f.startswith("model_backtest_") and f.endswith("_online.csv"):
            # 提取文件名中的8位数字作为日期
            match = re.search(r'(\d{8})', f)
            if match:
                date_str = match.group(1)
                score_files[date_str] = os.path.join(sorted_path, f)
    # print(score_files)

    # 2. 获取所有池子文件，按日期索引
    pool1_files = get_all_files_by_date(pool1_dir, pool1_prefix)
    pool2_files = get_all_files_by_date(pool2_dir, pool2_prefix)

    # 3. 获取所有出现过的日期（取并集）
    all_dates = set(pool1_files.keys()) | set(pool2_files.keys())
    all_dates = sorted(all_dates)  # 按日期排序

    # 4. 对每一天进行处理
    for date_str in all_dates:
        # 检查当天是否有排序分数文件
        if date_str not in score_files:
            print(f"{date_str}: 无排序分数文件，跳过")
            continue

        # 获取当天两个池子的股票集合
        pool_set = set()
        if date_str in pool1_files:
            pool_set.update(get_stock_set_from_pool_file(pool1_files[date_str]))
        if date_str in pool2_files:
            pool_set.update(get_stock_set_from_pool_file(pool2_files[date_str]))

        if not pool_set:
            print(f"{date_str}: 无池子股票，跳过")
            continue

        # 读取当天的排序分数文件（CSV格式）
        score_data = {}
        # 尝试多种编码

        with open(score_files[date_str], 'r', encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            # print(f)
            for row in reader:
                # print(row)
                code = row.get('stock_code')
                if not code:
                    continue
                # 使用 composite_score 列作为排序分数
                score = float(row.get('composite_score', 0))
                score_data[code] = score
                # print(code, score)

        if not score_data:
            print(f"{date_str}: 排序分数文件无有效数据，跳过")
            continue

        # 提取池子股票在分数映射中的分数
        stock_score = {}
        for code in pool_set:
            if code in score_data:
                stock_score[code] = score_data[code]

        if not stock_score:
            print(f"{date_str}: 池子股票均无排序分数，跳过")
            continue

        # 按分数降序排序，取前3
        top3 = sorted(stock_score.items(), key=lambda x: x[1], reverse=True)[:3]

        # 输出结果
        print(f"\n日期 {date_str} 的前3名股票:")
        for idx, (code, score) in enumerate(top3, 1):
            print(f"  {idx}. {code}  分数: {score}")

        # 可选：保存到文件或进一步处理


if __name__ == "__main__":
    main()