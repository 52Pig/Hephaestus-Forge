# coding=utf8
"""
预处理脚本：将 JSONL 转换为二进制格式 (全量内存优化版)
D:\tool\pycharm_workspace\Hephaestus-Forge\data\preprocess_to_binary.py
"""
import os, sys, json, glob
import numpy as np
import pickle
import argparse
from tqdm import tqdm
from collections import defaultdict
from typing import Dict, List, Set

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from config.config import DataConfig


def _extract_numerical_features(features_dict: Dict, feature_names: List[str],
                                log_transform_set: Set[str]) -> np.ndarray:
    arr = np.zeros(len(feature_names), dtype=np.float32)
    for i, name in enumerate(feature_names):
        if name in features_dict:
            val = features_dict[name]
            if isinstance(val, (list, np.ndarray)):
                val = float(val[0]) if len(val) > 0 else 0.0
            else:
                val = float(val)
            if name in log_transform_set: val = np.log1p(max(val, 0.0))
            arr[i] = val
    return arr


def _extract_targets(targets_dict: Dict, target_names: List[str]) -> np.ndarray:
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
    include_keywords = ['volume', 'amount', 'price', 'trade', 'vwap', 'ma', 'ema', 'bb', 'atr']
    exclude_keywords = ['ratio', 'zscore', 'std', 'skew', 'kurtosis', 'autocorr', 'corr', 'cv', 'iqr', 'percentile',
                        'position', 'efficiency', 'trend', 'strength', 'consistency', 'acceleration', 'reversal',
                        'elasticity', 'spread', 'impact', 'depth', 'concentration', 'stability', 'mean', 'return',
                        'volatility', 'range', 'amplitude', 'distance', 'momentum']
    log_set = set()
    for feat in feature_names:
        low = feat.lower()
        if any(ex in low for ex in exclude_keywords): continue
        if any(inc in low for inc in include_keywords): log_set.add(feat)
    return log_set


def collect_daily_stats(file_list: List[str], config: DataConfig, log_transform_set: Set[str]) -> Dict:
    print("第一遍扫描：收集每日统计量...")
    date_sums = defaultdict(lambda: np.zeros(len(config.numerical_features), dtype=np.float64))
    date_sqsums = defaultdict(lambda: np.zeros(len(config.numerical_features), dtype=np.float64))
    date_counts = defaultdict(int)
    for filepath in tqdm(file_list):
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    date = data['date']
                    feats = _extract_numerical_features(data['features'], config.numerical_features, log_transform_set)
                    date_sums[date] += feats
                    date_sqsums[date] += feats ** 2
                    date_counts[date] += 1
                except:
                    continue
    date_stats = {}
    for date in date_sums:
        count = date_counts[date]
        if count > 0:
            mean = date_sums[date] / count
            # 用 np.maximum 确保方差非负，消除浮点精度导致的负值
            variance = date_sqsums[date] / count - mean ** 2
            std = np.sqrt(np.maximum(variance, 0.0))
            # 加上 nan_to_num 双重保险，防止任何意外 nan 泄漏
            std = np.nan_to_num(std, nan=1.0, posinf=1.0, neginf=1.0)
            std = np.where(std < 1e-8, 1.0, std)
            date_stats[date] = {'mean': mean, 'std': std}
    return date_stats


def preprocess_jsonl_to_binary(data_dir: str, output_dir: str, config: DataConfig,  drop_shared_features: bool = False):
    # ====== 1. 可选剔除共享特征 ======
    if drop_shared_features:
        exclude_names = set()
        # 从配置中收集 part6 和 part7 的特征名（如果存在）
        for part_attr in ['numerical_features_part6', 'numerical_features_part7']:
            if hasattr(config, part_attr):
                exclude_names.update(getattr(config, part_attr))
        if exclude_names:
            print(f"将剔除 {len(exclude_names)} 个共享特征 (part6+part7)")
            print(f"  示例: {list(exclude_names)[:10]}...")
            trimmed = [name for name in config.numerical_features if name not in exclude_names]
            print(f"  特征维度: {len(config.numerical_features)} -> {len(trimmed)}")
            config.numerical_features = trimmed   # 直接替换，后续代码全部使用新列表
        else:
            print("未找到 part6/part7 定义，保留所有特征")

    os.makedirs(output_dir, exist_ok=True)
    all_files = sorted(glob.glob(os.path.join(data_dir, "train_targets_*.jsonl")))
    if not all_files: raise FileNotFoundError(f"在 {data_dir} 中未找到文件")
    n_files = len(all_files)
    splits = {'train': all_files[:int(n_files * 0.8)], 'val': all_files[int(n_files * 0.8):int(n_files * 0.9)],
              'test': all_files[int(n_files * 0.9):]}
    # 注意：log_transform_set 基于裁剪后的特征列表重新计算
    log_transform_set = _identify_log_transform_features(config.numerical_features)
    date_stats = collect_daily_stats(splits['train'], config, log_transform_set)

    print("第二遍扫描：建立行业映射...")
    global_sector_to_idx = {}
    next_sector_idx = 0
    max_sectors_per_stock = 0
    for filepath in tqdm(all_files):
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    sectors = data['features'].get('sectors', [])
                    max_sectors_per_stock = max(max_sectors_per_stock, len(sectors))
                    for sec in sectors:
                        if sec not in global_sector_to_idx:
                            global_sector_to_idx[sec] = next_sector_idx
                            next_sector_idx += 1
                except:
                    continue
    max_sectors_per_stock = max(max_sectors_per_stock, 1)

    for mode in ['train', 'val', 'test']:
        mode_dir = os.path.join(output_dir, mode)
        os.makedirs(mode_dir, exist_ok=True)
        stock_buffers = defaultdict(
            lambda: {'features': [], 'targets': [], 'sectors': [], 'dates': [], 'weights': [], 'is_near_limit_up': []})
        daily_global_features = {}  # 【新增】用于去重存储全局特征

        print(f"处理 {mode} 数据...")
        for filepath in tqdm(splits[mode]):
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        stock, date = data['stock_code'], data['date']

                        # 【新增】提取每日全局特征（同一天只存一份）
                        if date not in daily_global_features:
                            gf = [float(data['features'].get(gf_name, 0.0)) for gf_name in config.global_features]
                            daily_global_features[date] = np.array(gf, dtype=np.float32)

                        feats = _extract_numerical_features(data['features'], config.numerical_features,
                                                            log_transform_set)
                        if config.use_cross_sectional_norm and date in date_stats:
                            feats = (feats - date_stats[date]['mean']) / date_stats[date]['std']

                        targets = _extract_targets(data['targets'], config.target_columns)
                        sectors = _encode_sectors(data['features'].get('sectors', []), global_sector_to_idx)
                        weight = data.get('label_weights', {}).get(config.tradable_weight_field, 1.0)
                        near_limit = data['features'].get('near_limit_up', 0) > 0

                        stock_buffers[stock]['features'].append(feats)
                        stock_buffers[stock]['targets'].append(targets)
                        stock_buffers[stock]['sectors'].append(sectors)
                        stock_buffers[stock]['dates'].append(date)
                        stock_buffers[stock]['weights'].append(weight)
                        stock_buffers[stock]['is_near_limit_up'].append(near_limit)
                    except:
                        continue

        index = []
        for stock, buf in tqdm(stock_buffers.items(), desc=f"写入 {mode} 二进制"):
            T = len(buf['dates'])
            if T <= config.seq_len: continue
            features = np.array(buf['features'], dtype=np.float32)
            targets = np.array(buf['targets'], dtype=np.float32)
            sectors_padded = np.zeros((T, max_sectors_per_stock), dtype=np.int32)
            for t, sec_list in enumerate(buf['sectors']):
                if sec_list: sectors_padded[t, :len(sec_list)] = sec_list[:max_sectors_per_stock]
            weights = np.array(buf['weights'], dtype=np.float32)
            is_limit = np.array(buf['is_near_limit_up'], dtype=np.bool_)

            np.save(os.path.join(mode_dir, f"{stock}_features.npy"), features)
            np.save(os.path.join(mode_dir, f"{stock}_targets.npy"), targets)
            np.save(os.path.join(mode_dir, f"{stock}_sectors.npy"), sectors_padded)
            np.save(os.path.join(mode_dir, f"{stock}_weights.npy"), weights)
            np.save(os.path.join(mode_dir, f"{stock}_limit.npy"), is_limit)

            for t in range(config.seq_len, T):
                index.append({'stock': stock, 'date_idx': t, 'start_idx': t - config.seq_len, 'date': buf['dates'][t],
                              'weight': weights[t], 'is_limit': is_limit[t]})

        with open(os.path.join(mode_dir, 'index.pkl'), 'wb') as f:
            pickle.dump(index, f)
        # 【新增】保存全局特征字典
        with open(os.path.join(mode_dir, 'global_features.pkl'), 'wb') as f:
            pickle.dump(daily_global_features, f)
        print(f"{mode} 样本数: {len(index)}")

    meta = {
        'feature_dim': len(config.numerical_features), 'target_dim': len(config.target_columns),
        'max_sectors_per_stock': max_sectors_per_stock, 'sector_to_idx': global_sector_to_idx,
        'date_stats': date_stats, 'seq_len': config.seq_len,
        'numerical_features': config.numerical_features, 'global_features': config.global_features,
        'target_columns': config.target_columns
    }
    # 加载文本嵌入元数据（如果存在）
    text_meta_path = os.path.join(output_dir, '..', 'train_data', 'text_meta.json')
    if os.path.exists(text_meta_path):
        import json as _json
        with open(text_meta_path, 'r', encoding='utf-8') as f:
            text_meta = _json.load(f)
        meta['text_vocab_sizes'] = text_meta.get('text_vocab_sizes', {})
        meta['text_bert_weights'] = text_meta.get('text_bert_weights', {})
        print(f"Text meta loaded: vocab_sizes={list(meta['text_vocab_sizes'].keys())}")
    with open(os.path.join(output_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
    print("预处理完成！")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--drop_shared_features', action='store_true', default=False,
                        help='剔除 numerical_features_part6 和 part7 中的特征')
    args = parser.parse_args()
    from config.config import Config

    data_config = Config.load(args.config).data
    if not hasattr(data_config, 'use_cross_sectional_norm'): data_config.use_cross_sectional_norm = True
    if not hasattr(data_config, 'tradable_weight_field'): data_config.tradable_weight_field = 'tradable_weight_avg'
    if not hasattr(data_config, 'seq_len'): data_config.seq_len = 20
    preprocess_jsonl_to_binary(args.data_dir, args.output_dir, data_config, drop_shared_features=args.drop_shared_features)
