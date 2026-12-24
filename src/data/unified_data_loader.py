# coding=utf8
"""
统一数据加载器 - 针对全内存模式极速调优
"""
#D:\tool\pycharm_workspace\Hephaestus-Forge\data\unified_data_loader.py
import os
from typing import Optional, Tuple
from torch.utils.data import DataLoader
from src.data.mmap_dataset import MMapStockDataset
from config.config import DataConfig
from src.data.date_grouped_sampler import DateGroupedBatchSampler

class UnifiedDataLoader:
    def __init__(self, cache_dir: str, config: DataConfig):
        self.cache_dir = cache_dir
        self.config = config

    def create_datasets(self, max_samples: Optional[int] = None) -> Tuple[
        MMapStockDataset, MMapStockDataset, MMapStockDataset]:
        print("=== 从二进制缓存创建数据集 ===")
        train_dataset = MMapStockDataset(self.cache_dir, mode='train')
        val_dataset = MMapStockDataset(self.cache_dir, mode='val')
        test_dataset = MMapStockDataset(self.cache_dir, mode='test')

        if max_samples:
            train_dataset.index = train_dataset.index[:max_samples]
            val_dataset.index = val_dataset.index[:max_samples // 5] if max_samples else val_dataset.index
            test_dataset.index = test_dataset.index[:max_samples // 5] if max_samples else test_dataset.index
        return train_dataset, val_dataset, test_dataset

    def create_dataloaders(self, batch_size: int = 32, max_samples: Optional[int] = None) -> Tuple[
        DataLoader, DataLoader, DataLoader]:
        train_dataset, val_dataset, test_dataset = self.create_datasets(max_samples)
        train_sampler = DateGroupedBatchSampler(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,    #丢弃最后一个不足分组的样本
            min_samples_per_group=2  # 至少2个样本才能计算listwise损失
        )
        # 【核心调优】数据已在内存，num_workers=0 避免多进程 IPC 拖慢速度，pin_memory=True 直通 GPU
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,  # 注意：不能同时指定 batch_size 和 batch_sampler
            num_workers=0,
            pin_memory=True
        )

        val_sampler = DateGroupedBatchSampler(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            drop_last=True,
            min_samples_per_group=2
        )
        val_loader = DataLoader(val_dataset, batch_sampler=val_sampler, num_workers=0)
        # val_loader = DataLoader(
        #     val_dataset, batch_size=batch_size * 2, shuffle=False,
        #     num_workers=0, pin_memory=True
        # )
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size * 2, shuffle=False,
            num_workers=0, pin_memory=True
        )
        return train_loader, val_loader, test_loader
