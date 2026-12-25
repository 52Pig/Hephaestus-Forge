# coding=utf8

"""
  统一数据加载器 - 确保训练集和验证集使用相同的标准化
    D:\\tool\\pycharm_workspace\\Hephaestus-Forge\\data\\unified_data_loader.py
"""

import os
import json
import numpy as np
from typing import Dict, Optional, Tuple
from pathlib import Path
from data.common.data_loader import MemoryEfficientStockDataset
from config import DataConfig
from torch.utils.data import DataLoader


class UnifiedDataLoader:
    """统一数据加载器，确保标准化一致"""

    def __init__(self, data_dir: str, config: DataConfig):
        self.data_dir = data_dir
        self.config = config
        self.feature_scalers = None
        self.sector_to_idx = None
        self.max_sectors_per_stock = 0
        self.date_stats = None

    def create_datasets(self, max_samples: Optional[int] = None) -> Tuple[MemoryEfficientStockDataset,
    MemoryEfficientStockDataset,
    MemoryEfficientStockDataset]:
        """
        创建统一的数据集

        Returns:
            训练集, 验证集, 测试集
        """
        print("=== 创建统一的数据集（确保标准化一致）===")
        # 先调试配置
        print("\n调试配置中的特征设置...")
        from data.common.data_loader import debug_feature_config
        debug_feature_config(self.config)

        
        # 首先创建训练集
        print("\n1. 创建训练集...")
        train_dataset = MemoryEfficientStockDataset(
            data_dir=self.data_dir,
            config=self.config,
            mode='train',
            max_samples=max_samples,
            use_disk_cache=False
        )

        # 保存训练集的标准化器和行业映射
        self.feature_scalers = train_dataset.feature_scalers
        self.sector_to_idx = train_dataset.sector_to_idx
        # 保存横截面标准化的日期统计量
        self.date_stats = train_dataset.date_stats
        self.max_sectors_per_stock = train_dataset.sectors.shape[1] if hasattr(train_dataset, 'sectors') else 12
        #
        # self.date_stats = getattr(train_dataset, 'date_stats', None)
        print(f"训练集统计量已保存，日期数: {len(self.date_stats) if self.date_stats else 0}")

        print(f"训练集标准化器已保存")
        if self.feature_scalers:
            print(f"特征标准化器: {len(self.feature_scalers)} 个")

        # 创建验证集，使用训练集的标准化器和行业映射
        print("\n2. 创建验证集（使用训练集的标准化器）...")
        val_dataset = MemoryEfficientStockDataset(
            data_dir=self.data_dir,
            config=self.config,
            mode='val',
            max_samples=max_samples // 5 if max_samples else None,
            use_disk_cache=False,
            feature_scalers=self.feature_scalers,
            sector_to_idx=self.sector_to_idx,
            date_stats=self.date_stats  # 传入训练集计算的统计量
        )

        # 创建测试集，使用训练集的标准化器和行业映射
        print("\n3. 创建测试集（使用训练集的标准化器）...")
        test_dataset = MemoryEfficientStockDataset(
            data_dir=self.data_dir,
            config=self.config,
            mode='test',
            max_samples=max_samples // 5 if max_samples else None,
            use_disk_cache=False,
            feature_scalers=self.feature_scalers,
            sector_to_idx=self.sector_to_idx,
            date_stats=self.date_stats  # 传入训练集计算的统计量
        )

        # 数据分布检查（由于流式数据无法直接获取全部targets，此处略过或可采样检查）
        # self._check_data_distribution(train_dataset, val_dataset, test_dataset)

        return train_dataset, val_dataset, test_dataset

    def _check_data_distribution(self, train_dataset, val_dataset, test_dataset):
        """流式数据集无法直接获取全量目标值，跳过检查"""
        print("\n=== 数据分布检查 ===")


        target_names = ['next_1d_buy_timing', 'next_2d_7d_log_return', 'next_2d_rank_score', 'next_2d_sector_strength', 'next_2d_log_return_over_sectors',
        'next_2d_market_positive_log_return', 'next_2d_7d_max_drawdown', 'has_limit_in_next_3d']

        for i, name in enumerate(target_names):
            if i < train_dataset.targets.shape[1]:
                train_targets = train_dataset.targets[:, i]
                val_targets = val_dataset.targets[:, i] if i < val_dataset.targets.shape[1] else None

                print(f"\n{name}:")
                print(
                    f"  训练集: min={train_targets.min():.6f}, max={train_targets.max():.6f}, mean={train_targets.mean():.6f}, std={train_targets.std():.6f}")

                if val_targets is not None:
                    print(
                        f"  验证集: min={val_targets.min():.6f}, max={val_targets.max():.6f}, mean={val_targets.mean():.6f}, std={val_targets.std():.6f}")

                    # 检查差异
                    mean_diff = abs(train_targets.mean() - val_targets.mean())
                    std_ratio = val_targets.std() / (train_targets.std() + 1e-8)

                    if mean_diff > 0.5:
                        print(f"  ⚠️ 警告: 均值差异较大 ({mean_diff:.4f})")
                    if std_ratio > 3 or std_ratio < 0.33:
                        print(
                            f"  ⚠️ 警告: 标准差差异较大 (训练集std={train_targets.std():.4f}, 验证集std={val_targets.std():.4f})")

    def create_dataloaders(self, batch_size: int = 32, max_samples: Optional[int] = None) -> Tuple[
        DataLoader, DataLoader, DataLoader]:
        """创建数据加载器"""
        train_dataset, val_dataset, test_dataset = self.create_datasets(max_samples)

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,  # 避免多进程问题
            drop_last=True
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        return train_loader, val_loader, test_loader


def analyze_target_distribution(data_dir: str, config: DataConfig):
    """分析目标值分布"""
    print("=== 分析目标值原始分布 ===")

    import glob
    import pandas as pd

    file_list = glob.glob(os.path.join(data_dir, "train_targets_*.jsonl"))
    file_list = sorted(file_list)

    target_stats = {}
    target_names = ['next_1d_buy_timing', 'next_2d_7d_log_return', 'next_2d_rank_score', 'next_2d_sector_strength', 'next_2d_log_return_over_sectors',
        'next_2d_market_positive_log_return', 'next_2d_7d_max_drawdown']

    # 初始化统计字典
    for name in target_names:
        target_stats[name] = {
            'values': [],
            'min': float('inf'),
            'max': float('-inf'),
            'sum': 0,
            'count': 0
        }

    # 分析前几个文件
    sample_files = file_list[:5]  # 只分析前5个文件
    print(f"分析 {len(sample_files)} 个文件...")

    for filepath in sample_files:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    targets = data.get('targets', {})

                    for name in target_names:
                        if name in targets:
                            value = targets[name]
                            if isinstance(value, (list, np.ndarray)):
                                if len(value) > 0:
                                    val = float(value[0])
                                else:
                                    val = 0.0
                            else:
                                val = float(value)

                            target_stats[name]['values'].append(val)
                            target_stats[name]['min'] = min(target_stats[name]['min'], val)
                            target_stats[name]['max'] = max(target_stats[name]['max'], val)
                            target_stats[name]['sum'] += val
                            target_stats[name]['count'] += 1
                except:
                    continue

        # 每处理一个文件打印一次进度
        print(f"已处理文件: {os.path.basename(filepath)}")

    # 打印统计结果
    print("\n=== 目标值原始统计 ===")
    for name in target_names:
        stats = target_stats[name]
        if stats['count'] > 0:
            mean = stats['sum'] / stats['count']
            values = np.array(stats['values'])
            std = np.std(values) if len(values) > 0 else 0

            print(f"\n{name}:")
            print(f"  样本数: {stats['count']}")
            print(f"  最小值: {stats['min']:.6f}")
            print(f"  最大值: {stats['max']:.6f}")
            print(f"  均值: {mean:.6f}")
            print(f"  标准差: {std:.6f}")

            # 检查是否有极端值
            if abs(mean) > 10 or abs(stats['min']) > 100 or abs(stats['max']) > 100:
                print(f"  ⚠️ 警告: 发现极端值!")

            # 检查0-1范围的目标
            if name in ['intraday_buy_timing', 'max_drawdown', 'sector_strength', 'market_positive_log_return_ratio_2d']:
                if stats['min'] < 0 or stats['max'] > 1:
                    print(f"  ⚠️ 警告: {name} 应该在0-1之间，但实际范围是 [{stats['min']:.2f}, {stats['max']:.2f}]")
