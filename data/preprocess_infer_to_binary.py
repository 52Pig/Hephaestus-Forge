#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推理时 JSONL → 二进制转换脚本
使用方式:
python preprocess_infer_to_binary.py \
    --infer_jsonl ../data/infer/train_targets_20260213.jsonl \
    --history_jsonl_dir ../data/train_jsonl \
    --meta_file ../data/binary/meta.pkl \
    --output_dir ../data/infer_binary \
    --seq_len 20
"""
import os
import sys
import json
import glob
import pickle
import argparse
import numpy as np
from collections import defaultdict
from typing import Dict, List, Set


def _extract_numerical_features(features_dict: Dict, feature_names: List[str],
                                log_transform_set: Set[str]) -> np.ndarray:
    """从特征字典中提取数值特征，并进行可选的 log 变换"""
    arr = np.zeros(len(feature_names), dtype=np.float32)
    for i, name in enumerate(feature_names):
        if name in features_dict:
            val = features_dict[name]
            if isinstance(val, (list, np.ndarray)):
                val = float(val[0]) if len(val) > 0 else 0.0
            else:
                val = float(val)
            if name in log_transform_set:
                val = np.log1p(max(val, 0.0))
            arr[i] = val
    return arr


def _extract_targets(targets_dict: Dict, target_names: List[str]) -> np.ndarray:
    """提取目标值（推理时可能为占位符）"""
    arr = np.zeros(len(target_names), dtype=np.float32)
    for i, name in enumerate(target_names):
        if name in targets_dict:
            val = targets_dict[name]
            if isinstance(val, (list, np.ndarray)):
                arr[i] = float(val[0]) if len(val) > 0 else 0.0
            else:
                arr[i] = float(val)
    return arr


def _encode_sectors(sectors: List[str], sector_to_idx: Dict) -> List[int]:
    return [sector_to_idx.get(s, 0) for s in sectors]


def _identify_log_transform_features(feature_names: List[str]) -> Set[str]:
    """识别需要 log1p 变换的特征（与训练保持一致）"""
    include_keywords = ['volume', 'amount', 'price', 'trade', 'vwap', 'ma', 'ema', 'bb', 'atr']
    exclude_keywords = [
        'ratio', 'zscore', 'std', 'skew', 'kurtosis', 'autocorr', 'corr', 'cv', 'iqr',
        'percentile', 'position', 'efficiency', 'trend', 'strength', 'consistency',
        'acceleration', 'reversal', 'elasticity', 'spread', 'impact', 'depth',
        'concentration', 'stability', 'mean', 'return', 'volatility', 'range',
        'amplitude', 'distance', 'momentum'
    ]
    log_set = set()
    for feat in feature_names:
        low = feat.lower()
        if any(ex in low for ex in exclude_keywords):
            continue
        if any(inc in low for inc in include_keywords):
            log_set.add(feat)
    return log_set


def _compute_global_stats_from_daily(date_stats: Dict) -> Dict:
    """
    从训练时保存的每日统计量（date_stats）中计算全局均值和标准差。
    为每个特征计算所有日期均值的平均作为全局均值，日期标准差的平均作为全局标准差。
    这是一种近似，能保证推理日期也被标准化。
    """
    n_dates = len(date_stats)
    if n_dates == 0:
        return None

    # 特征维度
    sample_mean = next(iter(date_stats.values()))['mean']
    feat_dim = len(sample_mean)
    global_mean = np.zeros(feat_dim, dtype=np.float64)
    global_std = np.zeros(feat_dim, dtype=np.float64)

    for stats in date_stats.values():
        global_mean += stats['mean']
        global_std += stats['std']

    global_mean /= n_dates
    global_std /= n_dates
    global_std = np.maximum(global_std, 1e-8)
    return {'mean': global_mean, 'std': global_std}


def load_history_data(history_jsonl_dir: str, date_strs: List[str]) -> Dict[str, Dict]:
    """
    从多个历史日期的 JSONL 文件中加载所有股票的特征和目标。
    返回: 字典 {stock_code: {date_str: {data_item}}}
    """
    stock_date_data = defaultdict(dict)
    for date_str in date_strs:
        file_path = os.path.join(history_jsonl_dir, f"train_targets_{date_str}.jsonl")
        if not os.path.exists(file_path):
            print(f"⚠️ 历史文件不存在，跳过: {file_path}")
            continue
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    item = json.loads(line)
                    stock = item['stock_code']
                    stock_date_data[stock][date_str] = item
                except:
                    continue
    return stock_date_data


def infer_to_binary(infer_jsonl: str, history_jsonl_dir: str, meta_file: str, output_dir: str, seq_len: int):
    os.makedirs(output_dir, exist_ok=True)

    # 1. 加载训练时的 meta 信息
    with open(meta_file, 'rb') as f:
        meta = pickle.load(f)

    numerical_features = meta['numerical_features']
    global_feature_names = meta['global_features']
    target_columns = meta['target_columns']
    sector_to_idx = meta['sector_to_idx']
    max_sectors_per_stock = meta['max_sectors_per_stock']
    date_stats = meta.get('date_stats', {})

    # 2. 识别 log 变换特征
    log_transform_set = _identify_log_transform_features(numerical_features)

    # 3. 从 date_stats 计算全局标准化参数（推理日期不在训练集，用全局统计量）
    global_stats = _compute_global_stats_from_daily(date_stats)
    use_cross_norm = False
    if global_stats is not None:
        use_cross_norm = True
        print(f"使用全局标准化，特征维度: {len(global_stats['mean'])}")
    else:
        print("未找到有效的 date_stats，推理特征将不进行标准化")

    # 4. 确定要处理的历史日期
    # 从推理 JSONL 中获取日期
    infer_date = None
    with open(infer_jsonl, 'r', encoding='utf-8') as f:
        first_line = f.readline()
        if first_line:
            infer_date = json.loads(first_line)['date']
    if not infer_date:
        raise ValueError("推理 JSONL 中未找到日期信息")

    # 扫描 history_jsonl_dir 中所有可用的历史日期，并排序
    all_hist_dates = []
    for fpath in glob.glob(os.path.join(history_jsonl_dir, "train_targets_*.jsonl")):
        d = os.path.basename(fpath).split('_')[-1].split('.')[0]
        if d < infer_date:   # 只取历史
            all_hist_dates.append(d)
    all_hist_dates.sort(reverse=True)
    needed_hist = all_hist_dates[:seq_len - 1]   # 取最近 seq_len-1 天

    print(f"推理日期: {infer_date}")
    print(f"需要的最近 {seq_len - 1} 个历史日期: {needed_hist}")

    # 5. 加载历史数据
    stock_history = load_history_data(history_jsonl_dir, needed_hist)

    # 6. 读取推理当日数据
    infer_data = defaultdict(list)   # stock -> list of items (这里只一个)
    with open(infer_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line)
                stock = item['stock_code']
                infer_data[stock].append(item)
            except:
                continue

    # 7. 按股票组合完整序列
    all_stocks = set(list(stock_history.keys()) + list(infer_data.keys()))
    sample_index = []

    for stock in all_stocks:
        # 收集该股票在所需日期的所有数据，按日期排序
        seq_items = []
        hist_dates = sorted(needed_hist)
        for d in hist_dates:
            item = stock_history.get(stock, {}).get(d)
            if item:
                seq_items.append(item)
        # 加入推理日
        infer_items = infer_data.get(stock, [])
        if infer_items:
            seq_items.append(infer_items[0])   # 一个股票一天只有一个样本

        if len(seq_items) < seq_len:
            # 历史不够，可以填充或跳过。这里选择填充0特征（需谨慎，建议跳过）
            print(f"股票 {stock} 历史不足 {seq_len} 天 (实际 {len(seq_items)})，将用零填充前部")
            # 用零填充到 seq_len
            pad_len = seq_len - len(seq_items)
            # 创建空特征向量
            zero_feat = np.zeros(len(numerical_features), dtype=np.float32)
            zero_target = np.zeros(len(target_columns), dtype=np.float32)
            zero_sector = []
            zero_weight = 0.5
            zero_limit = False
            # 填充到前面
            for _ in range(pad_len):
                seq_items.insert(0, {
                    'features': dict(zip(numerical_features, zero_feat)),
                    'targets': dict(zip(target_columns, zero_target)),
                    'sectors': zero_sector,
                    'weight': zero_weight,
                    'is_limit': zero_limit
                })
        else:
            # 截取最后 seq_len 个
            seq_items = seq_items[-seq_len:]

        # 提取序列特征
        feat_list = []
        target_list = []
        sector_list = []
        weight_list = []
        limit_list = []

        for item in seq_items:
            # 处理真实数据或填充字典
            if 'features' in item:
                feats = _extract_numerical_features(item['features'], numerical_features, log_transform_set)
                targets = _extract_targets(item.get('targets', {}), target_columns)
                sectors = _encode_sectors(item['features'].get('sectors', []), sector_to_idx)
                weight = item.get('label_weights', {}).get('tradable_weight_avg', 1.0)
                is_near_limit = item['features'].get('near_limit_up', 0) > 0
            else:
                # 填充数据
                feats = np.zeros(len(numerical_features), dtype=np.float32)
                targets = np.zeros(len(target_columns), dtype=np.float32)
                sectors = []
                weight = 0.5
                is_near_limit = False
            feat_list.append(feats)
            target_list.append(targets)
            sector_list.append(sectors)
            weight_list.append(weight)
            limit_list.append(is_near_limit)

        features = np.array(feat_list, dtype=np.float32)      # seq_len x feat_dim
        targets = np.array(target_list, dtype=np.float32)     # seq_len x target_dim

        # 板块填充
        sectors_padded = np.zeros((seq_len, max_sectors_per_stock), dtype=np.int32)
        for t, secs in enumerate(sector_list):
            if secs:
                sectors_padded[t, :len(secs)] = secs[:max_sectors_per_stock]

        weights = np.array(weight_list, dtype=np.float32)
        is_limit = np.array(limit_list, dtype=np.bool_)

        # 标准化：使用全局统计量
        if use_cross_norm:
            features = (features - global_stats['mean']) / global_stats['std']

        # 保存二进制文件
        np.save(os.path.join(output_dir, f"{stock}_features.npy"), features)
        np.save(os.path.join(output_dir, f"{stock}_targets.npy"), targets)
        np.save(os.path.join(output_dir, f"{stock}_sectors.npy"), sectors_padded)
        np.save(os.path.join(output_dir, f"{stock}_weights.npy"), weights)
        np.save(os.path.join(output_dir, f"{stock}_limit.npy"), is_limit)

        # 索引（可以只保存最后一个时间步的样本信息，或保留全部，这里模仿训练用最后一天）
        t = seq_len - 1
        sample_index.append({
            'stock': stock,
            'date_idx': t,
            'start_idx': 0,
            'date': infer_date,
            'weight': weights[t],
            'is_limit': is_limit[t]
        })

    # 保存索引
    with open(os.path.join(output_dir, 'index.pkl'), 'wb') as f:
        pickle.dump(sample_index, f)

    # 保存全局特征（直接从推理日所有股票中提取，按日期唯一）
    daily_global = {}
    with open(infer_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line)
                date = item['date']
                if date not in daily_global:
                    gf = [float(item['features'].get(gf, 0.0)) for gf in global_feature_names]
                    daily_global[date] = np.array(gf, dtype=np.float32)
            except:
                continue
    with open(os.path.join(output_dir, 'global_features.pkl'), 'wb') as f:
        pickle.dump(daily_global, f)

    print(f"二进制文件已生成至: {output_dir}")
    print(f"样本数量: {len(sample_index)}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='推理 JSONL 转二进制')
    parser.add_argument('--infer_jsonl', type=str, required=True, help='推理的 JSONL 文件')
    parser.add_argument('--history_jsonl_dir', type=str, required=True, help='历史 JSONL 所在目录')
    parser.add_argument('--meta_file', type=str, required=True, help='训练生成的 meta.pkl 文件路径')
    parser.add_argument('--output_dir', type=str, required=True, help='输出二进制目录')
    parser.add_argument('--seq_len', type=int, default=20, help='序列长度')
    args = parser.parse_args()

    infer_to_binary(args.infer_jsonl, args.history_jsonl_dir, args.meta_file,
                    args.output_dir, args.seq_len)