# coding=utf8
"""
全内存高速数据集类 - 彻底解决单卡训练 IO 瓶颈
D:\tool\pycharm_workspace\Hephaestus-Forge\data\mmap_dataset.py
"""
import os
import pickle
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict
from tqdm import tqdm


class MMapStockDataset(Dataset):
    def __init__(self, cache_dir: str, mode: str = 'train'):
        self.cache_dir = cache_dir
        self.mode = mode
        mode_dir = os.path.join(cache_dir, mode)

        with open(os.path.join(mode_dir, 'index.pkl'), 'rb') as f:
            self.index = pickle.load(f)
        with open(os.path.join(cache_dir, 'meta.pkl'), 'rb') as f:
            self.meta = pickle.load(f)

        self.seq_len = self.meta['seq_len']
        self.feature_dim = self.meta['feature_dim']
        self.target_dim = self.meta['target_dim']
        self.max_sectors = self.meta['max_sectors_per_stock']

        # =========================================================
        # 【核心优化】全量预加载到 RAM，告别 SSD 碎片读取死锁
        # =========================================================
        print(f"[{mode}] 正在将数据全量加载到内存 (预计占用 3~5 GB)...")
        self.memory_cache = {}
        stock_set = set(item['stock'] for item in self.index)

        for stock in tqdm(stock_set, desc="加载股票数据至 RAM"):
            self.memory_cache[stock] = {
                'features': np.load(os.path.join(mode_dir, f"{stock}_features.npy")),
                'targets': np.load(os.path.join(mode_dir, f"{stock}_targets.npy")),
                'sectors': np.load(os.path.join(mode_dir, f"{stock}_sectors.npy")),
            }

        # 【修复 Bug】加载全局特征字典到内存
        gf_path = os.path.join(mode_dir, 'global_features.pkl')
        if os.path.exists(gf_path):
            with open(gf_path, 'rb') as f:
                self.daily_global_features = pickle.load(f)
        else:
            self.daily_global_features = {}

        print(f"[{mode}] 内存加载完成！共 {len(self.index)} 个样本，特征维度 {self.feature_dim}")

        self.build_date_to_indices()

    def build_date_to_indices(self):
        """构建日期到样本索引的映射"""
        from collections import defaultdict
        self.date_to_indices = defaultdict(list)
        for idx, item in enumerate(self.index):
            self.date_to_indices[item['date']].append(idx)
        self.unique_dates = sorted(self.date_to_indices.keys())

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.index[idx]
        stock = item['stock']
        t = item['date_idx']
        start = item['start_idx']
        date = item['date']

        # 纯内存切片，零延迟，无 Page Fault
        cache = self.memory_cache[stock]
        hist_features = cache['features'][start:t].copy()  # 触发连续内存读取，极快
        curr_features = cache['features'][t].copy()
        curr_targets = cache['targets'][t].copy()
        curr_sectors = cache['sectors'][t].copy()

        # O(1) 查表获取全局市场特征
        global_feats = self.daily_global_features.get(date,
                                                      np.zeros(len(self.meta['global_features']), dtype=np.float32))

        return {
            'features': torch.from_numpy(curr_features),
            'targets': torch.from_numpy(curr_targets),
            'sectors': torch.from_numpy(curr_sectors),
            'historical_features': torch.from_numpy(hist_features),
            'global_features': torch.from_numpy(global_feats.copy()),  # 补全模型所需输入
            'weights': torch.tensor(item['weight'], dtype=torch.float32),
            'is_near_limit_up': torch.tensor(item['is_limit'], dtype=torch.bool),
            'stock_code': stock,
            'date': date
        }
