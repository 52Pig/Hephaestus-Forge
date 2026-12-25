# data/date_grouped_sampler.py
import random
from torch.utils.data import Sampler
from typing import List, Iterator


class DateGroupedBatchSampler(Sampler):
    """
    按日期分组采样，每个 batch 内的样本来自同一天。
    确保 listwise 损失能在 batch 内计算。
    """

    def __init__(
        self,
        dataset,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        min_samples_per_group: int = 2
    ):
        """
        Args:
            dataset: MMapStockDataset 实例，必须包含 date_to_indices 和 unique_dates 属性
            batch_size: 每个 batch 的样本数
            shuffle: 是否打乱日期顺序和 batch 顺序
            drop_last: 是否丢弃最后不足 batch_size 的样本
            min_samples_per_group: 每天最少样本数，低于此值的日期将被跳过
        """
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.min_samples_per_group = min_samples_per_group

        # 获取日期到样本索引的映射
        self.date_to_indices = dataset.date_to_indices
        self.dates = dataset.unique_dates

    def __iter__(self) -> Iterator[List[int]]:
        # 1. 打乱日期顺序（可选）
        dates = self.dates.copy()
        if self.shuffle:
            random.shuffle(dates)

        batches = []
        for date in dates:
            indices = self.date_to_indices[date]
            if len(indices) < self.min_samples_per_group:
                continue  # 跳过样本数过少的日期

            if self.shuffle:
                random.shuffle(indices)

            # 2. 将当天样本切分成多个 batch
            for i in range(0, len(indices), self.batch_size):
                batch = indices[i:i + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)

        # 3. 打乱 batch 的顺序（可选）
        if self.shuffle:
            random.shuffle(batches)

        for batch in batches:
            yield batch

    def __len__(self) -> int:
        total = 0
        for date in self.dates:
            n = len(self.date_to_indices[date])
            if n >= self.min_samples_per_group:
                total += (n // self.batch_size) if self.drop_last else ((n + self.batch_size - 1) // self.batch_size)
        return total