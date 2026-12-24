#coding=utf8
"""
数据加载器 - 负责加载和预处理原始数据----流式读取磁盘IO太慢了，根本无法使用
D:\\tool\\pycharm_workspace\\Hephaestus-Forge\\data\\data_loader.py
"""
import os
import json
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import pickle
from tqdm import tqdm
import torch
from torch.utils.data import Dataset, DataLoader
import glob
from collections import defaultdict
import linecache  # 可用于缓存文件行，但为避免内存膨胀，我们只用作索引，读取时直接用seek
from config.config import DataConfig


@dataclass
class StockData:
    """股票数据容器"""
    date: str
    stock_code: str
    targets: Dict[str, float]
    features: Dict[str, Any]

    @classmethod
    def from_json(cls, json_str: str) -> 'StockData':
        """从JSON字符串创建"""
        data = json.loads(json_str)
        return cls(
            date=data['date'],
            stock_code=data['stock_code'],
            targets=data['targets'],
            features=data['features']
        )



class StockDataset(Dataset):
    """PyTorch数据集类"""

    def __init__(self, data: List[StockData], config: DataConfig,
                 feature_scalers: Optional[Dict] = None,
                 mode: str = 'train'):
        """
        初始化数据集

        Args:
            data: 股票数据列表
            config: 数据配置
            feature_scalers: 特征缩放器
            mode: 模式 ('train', 'val', 'test')
        """
        self.data = data
        self.config = config
        self.mode = mode
        self.feature_scalers = feature_scalers or {}

        # 首先收集所有行业信息以确定最大行业数
        self._collect_sector_info()

        # 提取特征和标签
        self.features, self.targets, self.sectors = self._preprocess_data()

        # 如果是训练模式且需要标准化，则计算scaler
        if mode == 'train' and config.normalize_features:
            self._fit_scalers()

        # 应用标准化
        if config.normalize_features:
            self._apply_scalers()

    def _collect_sector_info(self):
        """收集所有样本的行业信息，建立统一的行业映射"""
        self.sector_to_idx = {}
        self.next_sector_idx = 0
        self.max_sectors_per_stock = 0

        # 第一次遍历：收集所有行业并计算最大行业数
        for stock_data in self.data:
            sectors = stock_data.features.get('sectors', [])

            # 更新最大行业数
            if len(sectors) > self.max_sectors_per_stock:
                self.max_sectors_per_stock = len(sectors)

            # 建立行业映射
            for sector in sectors:
                if sector not in self.sector_to_idx:
                    self.sector_to_idx[sector] = self.next_sector_idx
                    self.next_sector_idx += 1

        print(f"数据集行业信息: {self.next_sector_idx} 个唯一行业, 每支股票最多 {self.max_sectors_per_stock} 个行业")

    def _preprocess_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """预处理数据，提取特征和目标"""
        features_list = []
        targets_list = []
        sectors_list = []

        for stock_data in self.data:
            # 提取数值特征
            numerical_features = []
            for feature_name in self.config.numerical_features:
                if feature_name in stock_data.features:
                    # 确保特征值是标量，不是列表
                    feature_value = stock_data.features[feature_name]
                    if isinstance(feature_value, (list, np.ndarray)):
                        # 如果是列表，取第一个元素或平均值
                        if len(feature_value) > 0:
                            numerical_features.append(float(feature_value[0]))
                        else:
                            numerical_features.append(0.0)
                    else:
                        numerical_features.append(float(feature_value))
                else:
                    # 对于股票名称等分类特征，跳过或编码
                    if feature_name == 'stock_name':
                        # 可以使用简单的编码，这里跳过
                        continue
                    else:
                        numerical_features.append(0.0)  # 填充缺失值

            # 提取目标
            targets = []
            for target_name in self.config.target_columns:
                if target_name in stock_data.targets:
                    target_value = stock_data.targets[target_name]
                    if isinstance(target_value, (list, np.ndarray)):
                        # 如果是列表，取第一个元素或平均值
                        if len(target_value) > 0:
                            targets.append(float(target_value[0]))
                        else:
                            targets.append(0.0)
                    else:
                        targets.append(float(target_value))
                else:
                    targets.append(0.0)

            # 处理行业信息
            sectors = stock_data.features.get('sectors', [])
            # 将行业转换为索引
            sector_indices = self._encode_sectors(sectors)

            features_list.append(numerical_features)
            targets_list.append(targets)
            sectors_list.append(sector_indices)

        # 验证形状一致性
        print(f"特征形状: {len(features_list)} x {len(features_list[0]) if features_list else 0}")
        print(f"目标形状: {len(targets_list)} x {len(targets_list[0]) if targets_list else 0}")
        print(f"行业形状: {len(sectors_list)} x {len(sectors_list[0]) if sectors_list else 0}")

        return (np.array(features_list, dtype=np.float32),
                np.array(targets_list, dtype=np.float32),
                np.array(sectors_list, dtype=np.int32))


    def _encode_sectors(self, sectors: List[str]) -> List[int]:
        """将行业字符串编码为索引"""
        indices = []
        for sector in sectors:
            if sector in self.sector_to_idx:
                indices.append(self.sector_to_idx[sector])
            else:
                # 如果出现未见过的行业，添加到最后
                if sector not in self.sector_to_idx:
                    self.sector_to_idx[sector] = self.next_sector_idx
                    self.next_sector_idx += 1
                indices.append(self.sector_to_idx[sector])

        # 填充到固定长度（使用最大行业数）
        if len(indices) < self.max_sectors_per_stock:
            indices.extend([0] * (self.max_sectors_per_stock - len(indices)))
        else:
            # 如果超过最大长度，截断
            indices = indices[:self.max_sectors_per_stock]

        return indices

    def _fit_scalers(self):
        """训练特征缩放器"""
        from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

        if self.config.feature_scaler_type == 'standard':
            scaler = StandardScaler()
        elif self.config.feature_scaler_type == 'minmax':
            scaler = MinMaxScaler()
        elif self.config.feature_scaler_type == 'robust':
            scaler = RobustScaler()
        else:
            scaler = StandardScaler()

        scaler.fit(self.features)
        self.feature_scalers['features'] = scaler

        # 同样处理目标变量（除了分类目标）
        # target_scaler = StandardScaler()
        # 只标准化连续目标
        # continuous_targets = self.targets[:, [1, 2, 5]]  # next_day, mid_long, excess
        # target_scaler.fit(continuous_targets)
        # self.feature_scalers['targets'] = target_scaler

    def _apply_scalers(self):
        """应用特征缩放"""
        if 'features' in self.feature_scalers:
            self.features = self.feature_scalers['features'].transform(self.features)

        # if 'targets' in self.feature_scalers:
        #     # 只标准化连续目标
        #     continuous_targets = self.targets[:, [1, 2, 5]]
        #     scaled_continuous = self.feature_scalers['targets'].transform(continuous_targets)
        #     self.targets[:, [1, 2, 5]] = scaled_continuous

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """获取单个样本"""
        return {
            'features': torch.FloatTensor(self.features[idx]),
            'targets': torch.FloatTensor(self.targets[idx]),
            'sectors': torch.LongTensor(self.sectors[idx]),
            'stock_code': self.data[idx].stock_code,
            'date': self.data[idx].date,
        }

    def save_scalers(self, path: str):
        """保存缩放器和行业映射"""
        scaler_data = {
            'feature_scalers': self.feature_scalers,
            'sector_to_idx': getattr(self, 'sector_to_idx', {}),
            'max_sectors_per_stock': getattr(self, 'max_sectors_per_stock', 0),
            'numerical_features': self.config.numerical_features,
            'target_columns': self.config.target_columns
        }
        with open(path, 'wb') as f:
            pickle.dump(scaler_data, f)
        print(f"保存归一化器到: {path}")

    @classmethod
    def load_scalers(cls, path: str) -> Dict[str, Any]:
        """加载缩放器"""
        with open(path, 'rb') as f:
            scaler_data = pickle.load(f)
        return scaler_data


class StockDataLoader:
    """数据加载器主类"""

    def __init__(self, config: DataConfig):
        self.config = config
        self.data = []
        self.datasets = {}
        self.feature_scalers = {}

    def load_from_jsonl_files(self, data_dir: str, file_pattern: str = "train_targets_*.jsonl") -> List[StockData]:
        """
        从多个JSONL文件加载数据

        Args:
            data_dir: 数据目录路径
            file_pattern: 文件匹配模式

        Returns:
            股票数据列表
        """
        data = []

        # 查找所有匹配的文件
        file_list = glob.glob(os.path.join(data_dir, file_pattern))
        if not file_list:
            raise FileNotFoundError(f"No files found matching pattern: {file_pattern}")

        print(f"找到 {len(file_list)} 个数据文件")
        file_list = sorted(file_list)  # 按文件名排序

        for filepath in tqdm(file_list, desc="Loading data files"):
            file_data = self._load_single_jsonl(filepath)
            data.extend(file_data)

        self.data = data
        return data

    def _load_single_jsonl(self, filepath: str) -> List[StockData]:
        """加载单个JSONL文件"""
        data = []
        filename = os.path.basename(filepath)

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            for line_num, line in enumerate(tqdm(lines, desc=f"Loading {filename}", leave=False)):
                if line.strip():
                    try:
                        stock_data = StockData.from_json(line.strip())
                        data.append(stock_data)
                    except json.JSONDecodeError as e:
                        print(f"Error parsing line {line_num} in {filename}: {e}")
                    except Exception as e:
                        print(f"Error processing line {line_num} in {filename}: {e}")

        except Exception as e:
            print(f"Error loading file {filepath}: {e}")

        print(f"从 {filename} 加载了 {len(data)} 条记录")
        return data

    def load_from_jsonl(self, filepath: str) -> List[StockData]:
        """
        从JSONL文件加载数据

        Args:
            filepath: JSONL文件路径

        Returns:
            股票数据列表
        """
        data = []
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="Loading data"):
                if line.strip():
                    try:
                        stock_data = StockData.from_json(line.strip())
                        data.append(stock_data)
                    except json.JSONDecodeError as e:
                        print(f"Error parsing line: {e}")

        self.data = data
        return data

    def create_datasets(self, split_date: Optional[str] = None) -> Dict[str, StockDataset]:
        """
        创建训练、验证、测试数据集

        Args:
            split_date: 分割日期（YYYYMMDD格式）

        Returns:
            数据集字典
        """
        if not self.data:
            raise ValueError("No data loaded. Call load_from_jsonl_files first.")

        # 提取所有日期
        dates = sorted(list(set(d.date for d in self.data)))
        print(f"数据日期范围: {dates[0]} 到 {dates[-1]}")
        print(f"总数据量: {len(self.data)} 条记录")

        # 按股票代码统计
        stock_codes = list(set(d.stock_code for d in self.data))
        print(f"股票数量: {len(stock_codes)}")

        if split_date:
            # 按日期分割
            train_data = [d for d in self.data if d.date < split_date]
            val_test_data = [d for d in self.data if d.date >= split_date]

            # 进一步分割验证集和测试集
            val_size = int(len(val_test_data) * self.config.val_ratio /
                           (self.config.val_ratio + self.config.test_ratio))
            val_data = val_test_data[:val_size]
            test_data = val_test_data[val_size:]
        else:
            # 按时间顺序分割（更适合时间序列）
            dates = sorted(list(set(d.date for d in self.data)))
            n_dates = len(dates)

            train_dates = dates[:int(n_dates * self.config.train_ratio)]
            val_dates = dates[int(n_dates * self.config.train_ratio):
                              int(n_dates * (self.config.train_ratio + self.config.val_ratio))]
            test_dates = dates[int(n_dates * (self.config.train_ratio + self.config.val_ratio)):]

            train_data = [d for d in self.data if d.date in train_dates]
            val_data = [d for d in self.data if d.date in val_dates]
            test_data = [d for d in self.data if d.date in test_dates]

            print(f"训练集日期: {train_dates[0]} 到 {train_dates[-1]}")
            print(f"验证集日期: {val_dates[0]} 到 {val_dates[-1]}")
            print(f"测试集日期: {test_dates[0]} 到 {test_dates[-1]}")

        print(f"\n数据集分割:")
        print(f"  训练集: {len(train_data)} 条记录")
        print(f"  验证集: {len(val_data)} 条记录")
        print(f"  测试集: {len(test_data)} 条记录")

        # 创建数据集
        self.datasets['train'] = StockDataset(
            train_data, self.config, self.feature_scalers, mode='train'
        )

        # 保存训练集的scaler
        self.feature_scalers = self.datasets['train'].feature_scalers

        self.datasets['val'] = StockDataset(
            val_data, self.config, self.feature_scalers, mode='val'
        )

        self.datasets['test'] = StockDataset(
            test_data, self.config, self.feature_scalers, mode='test'
        )

        return self.datasets

    def get_dataloaders(self, batch_size: int = None) -> Dict[str, DataLoader]:
        """
        创建数据加载器

        Args:
            batch_size: 批大小

        Returns:
            数据加载器字典
        """
        if not self.datasets:
            self.create_datasets()

        batch_size = batch_size or self.config.batch_size

        loaders = {}
        for mode, dataset in self.datasets.items():
            shuffle = (mode == 'train')
            loaders[mode] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                num_workers=4,
                pin_memory=True,
                drop_last=(mode == 'train')
            )

        return loaders

    def save_processed_data(self, save_dir: str):
        """保存处理后的数据"""
        os.makedirs(save_dir, exist_ok=True)

        # 保存数据
        for mode, dataset in self.datasets.items():
            save_path = os.path.join(save_dir, f'{mode}_data.pkl')
            with open(save_path, 'wb') as f:
                pickle.dump(dataset, f)

        # 保存scaler
        scaler_path = os.path.join(save_dir, 'feature_scalers.pkl')
        self.save_scalers(scaler_path)

    def load_processed_data(self, load_dir: str):
        """加载处理后的数据"""
        for mode in ['train', 'val', 'test']:
            load_path = os.path.join(load_dir, f'{mode}_data.pkl')
            if os.path.exists(load_path):
                with open(load_path, 'rb') as f:
                    self.datasets[mode] = pickle.load(f)

        # 加载scaler
        scaler_path = os.path.join(load_dir, 'feature_scalers.pkl')
        if os.path.exists(scaler_path):
            self.load_scalers(scaler_path)

    def save_scalers(self, path: str):
        """保存特征缩放器"""
        if self.feature_scalers:
            with open(path, 'wb') as f:
                pickle.dump(self.feature_scalers, f)

    def load_scalers(self, path: str):
        """加载特征缩放器"""
        if os.path.exists(path):
            with open(path, 'rb') as f:
                self.feature_scalers = pickle.load(f)

    def get_dataset_stats(self) -> Dict[str, Any]:
        """获取数据集统计信息"""
        stats = {}

        for mode, dataset in self.datasets.items():
            features = dataset.features
            targets = dataset.targets

            stats[mode] = {
                'size': len(dataset),
                'features_mean': features.mean(axis=0).tolist(),
                'features_std': features.std(axis=0).tolist(),
                'targets_mean': targets.mean(axis=0).tolist(),
                'targets_std': targets.std(axis=0).tolist(),
                'num_stocks': len(set(d.stock_code for d in dataset.data))
            }

        return stats


def check_data_structure(data_dir: str):
    """检查数据结构"""
    import glob
    import json

    files = glob.glob(os.path.join(data_dir, "train_targets_*.jsonl"))
    if not files:
        print("没有找到数据文件")
        return

    # 检查第一个文件
    first_file = files[0]
    print(f"检查文件: {os.path.basename(first_file)}")

    with open(first_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    if lines:
        try:
            data = json.loads(lines[0].strip())
            print(f"日期: {data.get('date')}")
            print(f"股票代码: {data.get('stock_code')}")

            # 检查特征
            features = data.get('features', {})
            print(f"特征数量: {len(features)}")

            # 检查数值特征
            numerical_features = ['last_price', 'price_mean', 'volume_total']
            for feat in numerical_features:
                if feat in features:
                    value = features[feat]
                    print(f"  {feat}: {value} (类型: {type(value)})")

            # 检查行业信息
            sectors = features.get('sectors', [])
            print(f"行业信息: {sectors} (类型: {type(sectors)}, 长度: {len(sectors)})")

            # 检查目标
            targets = data.get('targets', {})
            print(f"目标数量: {len(targets)}")
            for target_name, target_value in targets.items():
                print(f"  {target_name}: {target_value} (类型: {type(target_value)})")

        except Exception as e:
            print(f"解析错误: {e}")


@dataclass
class StockDataBatch:
    """股票数据批次容器"""
    features: np.ndarray
    targets: np.ndarray
    sectors: np.ndarray
    stock_codes: List[str]
    dates: List[str]


# ================== 流式数据集 MemoryEfficientStockDataset ==================
class MemoryEfficientStockDataset(Dataset):
    """内存高效的数据集类 - 按需加载数据，流式构建样本"""

    def __init__(self, data_dir: str, config: DataConfig,
                 file_pattern: str = "train_targets_*.jsonl",
                 mode: str = 'train',
                 max_samples: Optional[int] = None,
                 use_disk_cache: bool = True,
                 feature_scalers: Optional[Dict] = None,
                 sector_to_idx: Optional[Dict] = None,
                 date_stats: Optional[Dict] = None):
        """
        初始化数据集

        Args:
            data_dir: 数据目录
            config: 配置
            file_pattern: 文件模式
            mode: 模式 ('train', 'val', 'test')
            max_samples: 最大样本数（用于调试）
            use_disk_cache: 是否使用磁盘缓存
            feature_scalers: 特征缩放器（从训练集传入）
            sector_to_idx: 行业映射（从训练集传入）
        """

        self.data_dir = data_dir
        self.config = config
        self.mode = mode
        self.max_samples = max_samples
        self.use_disk_cache = use_disk_cache
        self.seq_len = getattr(config, 'seq_len', 20)   # 读取历史窗口长度，lstm

        # 使用传入的标准化器，如果没有则创建新的
        self.feature_scalers = feature_scalers or {}

        # 使用传入的行业映射，如果没有则创建新的
        self.sector_to_idx = sector_to_idx or {}
        self.next_sector_idx = len(self.sector_to_idx)

        # 横截面标准化相关
        self.use_cross_sectional = getattr(config, 'use_cross_sectional_norm', True)
        self.date_stats = date_stats  # 如果是训练模式且 use_cross_sectional=True，则会在预处理时计算并保存


        # 确定要使用的特征列表
        self.numerical_features = config.numerical_features
        self.global_features_list = config.global_features
        self.target_columns = config.target_columns
        self.tradable_weight_field = config.tradable_weight_field
        # 找出需要 log 变换的特征名
        self._log_transform_names = self._identify_log_transform_features()

        # 目标中收益率的索引（用于涨停样本处理）
        self.return_target_idx = None
        for i, name in enumerate(self.config.target_columns):
            if name == 'next_2d_7d_log_return':
                self.return_target_idx = i
                break


        # # 缓存路径
        # cache_dir = os.path.join(data_dir, f'cache_{mode}')
        # os.makedirs(cache_dir, exist_ok=True)
        # self.cache_path = os.path.join(cache_dir, 'preprocessed_data.npz')

        # 调试：打印配置中的特征数量
        print(f"\n=== 调试信息: {mode}数据集 ===")
        print(f"配置中数值特征数量: {len(config.numerical_features)}")
        print(f"前10个特征: {config.numerical_features[:10]}")
        print(f"配置文件中的特征列表:")
        # 检查配置中的特征是否在数据中存在
        # self._check_feature_availability()

        # 检查配置中是否有numerical_features属性
        if hasattr(config, 'numerical_features'):
            features_from_config = getattr(config, 'numerical_features', [])
            print(f"  直接从config.numerical_features获取特征: {len(features_from_config)} 个")
            print(f"  前10个特征: {features_from_config[:10]}")
        else:
            print(f"  警告: config没有numerical_features属性!")

        # 打印所有以'feature'开头的属性
        feature_attrs = [attr for attr in dir(config) if 'feature' in attr.lower()]
        print(f"  配置中与特征相关的属性: {feature_attrs}")

        # 全局特征在数值特征中的索引
        self.global_feature_indices = []
        for gf in self.global_features_list:
            if gf in self.numerical_features:
                self.global_feature_indices.append(self.numerical_features.index(gf))


        # 扫描文件，建立文件列表并按模式分割
        all_files = sorted(glob.glob(os.path.join(data_dir, file_pattern)))
        n_files = len(all_files)
        if mode == 'train':
            self.file_list = all_files[:int(n_files * 0.8)]
        elif mode == 'val':
            self.file_list = all_files[int(n_files * 0.8):int(n_files * 0.9)]
        else:  # test
            self.file_list = all_files[int(n_files * 0.9):]

        print(f"[{mode}] 使用文件数: {len(self.file_list)}")



        # 建立股票索引：stock_code -> list of RecordEntry
        # RecordEntry 包含：file_path, line_offset, date, 以及预先提取的一些轻量信息（如是否涨停）
        self.stock_records = defaultdict(list)

        # 同时收集每日特征统计量（如果训练集且启用横截面标准化且未传入 date_stats）
        self._collect_daily_stats = (mode == 'train' and self.use_cross_sectional and date_stats is None)
        self._daily_feature_sums = defaultdict(lambda: np.zeros(len(self.numerical_features), dtype=np.float64))
        self._daily_feature_counts = defaultdict(int)

        print(f"扫描文件建立索引...")
        self._scan_files_and_build_index()

        # 如果训练集且需要计算横截面统计量，则计算并保存
        if self._collect_daily_stats:
            self.date_stats = {}
            for date, sum_arr in self._daily_feature_sums.items():
                count = self._daily_feature_counts[date]
                if count > 0:
                    mean = sum_arr / count
                    # 方差需要二次遍历，但我们为简化，可以用近似或略过？不行，我们需要 std。
                    # 为了计算 std，我们需要再次扫描数据，但为避免复杂度，我们可以在第一次扫描时也累加平方和。
                    # 因此修改 _scan_files_and_build_index 同时累加 sum 和 sum_sq。
                    # 已在内部实现。
                    self.date_stats[date] = {
                        'mean': mean,
                        'std': np.sqrt(self._daily_feature_sqsums[date] / count - mean ** 2)
                    }
            del self._daily_feature_sums
            del self._daily_feature_sqsums
            del self._daily_feature_counts
        else:
            # 验证/测试模式，确保 date_stats 不为空
            if self.use_cross_sectional and self.date_stats is None:
                raise ValueError(f"{mode} 模式需要传入 date_stats")

        # 如果未传入行业映射，则使用扫描时建立的
        if not sector_to_idx:
            self.sector_to_idx = dict(self._temp_sector_to_idx)
        else:
            self.sector_to_idx = sector_to_idx
        self.next_sector_idx = len(self.sector_to_idx)

        # 按股票对记录排序，并生成样本索引
        self._build_sample_index()

        # 如果指定了最大样本数，截断
        if self.max_samples and len(self.sample_stock_idx) > self.max_samples:
            self.sample_stock_idx = self.sample_stock_idx[:self.max_samples]
            self.sample_date_idx = self.sample_date_idx[:self.max_samples]
            self.sample_start_idx = self.sample_start_idx[:self.max_samples]
        # 确保 max_sectors_per_stock 属性存在，流式模式下尚未计算，取默认值12（或从配置获取）
        if not hasattr(self, 'max_sectors_per_stock'):
            self.max_sectors_per_stock = getattr(config, 'max_sectors_per_stock', 12)
        print(f"[{mode}] 样本总数: {len(self.sample_stock_idx)}")
        # print(f"[{mode}] 样本总数: {len(self)}")

    def _identify_log_transform_features(self) -> set:
        """返回需要 log1p 变换的特征名集合"""
        include_keywords = ['volume', 'amount', 'price', 'trade', 'vwap', 'ma', 'ema', 'bb', 'atr']
        exclude_keywords = [
            'ratio', 'zscore', 'std', 'skew', 'kurtosis', 'autocorr', 'corr', 'cv', 'iqr',
            'percentile', 'position', 'efficiency', 'trend', 'strength', 'consistency',
            'acceleration', 'reversal', 'elasticity', 'spread', 'impact', 'depth',
            'concentration', 'stability', 'mean', 'return', 'volatility', 'range',
            'amplitude', 'distance', 'momentum'
        ]
        log_set = set()
        for feat in self.numerical_features:
            name_low = feat.lower()
            exclude = any(ex in name_low for ex in exclude_keywords)
            if exclude:
                continue
            include = any(inc in name_low for inc in include_keywords)
            if include:
                log_set.add(feat)
        return log_set

    def _scan_files_and_build_index(self):
        """扫描所有文件，建立股票记录索引，同时收集行业映射和日期统计量"""
        # 临时行业映射
        self._temp_sector_to_idx = {}
        next_sector_idx = 0

        # 用于计算横截面统计量（如果需要）
        if self._collect_daily_stats:
            self._daily_feature_sqsums = defaultdict(lambda: np.zeros(len(self.numerical_features), dtype=np.float64))

        for file_path in tqdm(self.file_list, desc=f"索引 {self.mode} 文件"):
            with open(file_path, 'rb') as f:
                offset = 0
                for line in f:
                    line_str = line.decode('utf-8').strip()
                    if not line_str:
                        offset += len(line)
                        continue
                    try:
                        data = json.loads(line_str)
                    except:
                        offset += len(line)
                        continue

                    stock_code = data['stock_code']
                    date = data['date']
                    # 提取轻量信息：涨停标记
                    near_limit_up = data['features'].get('near_limit_up', 0) > 0
                    # 行业信息
                    sectors = data['features'].get('sectors', [])
                    # 更新行业映射
                    for sec in sectors:
                        if sec not in self._temp_sector_to_idx:
                            self._temp_sector_to_idx[sec] = next_sector_idx
                            next_sector_idx += 1

                    # 如果需要计算横截面统计量，提取数值特征
                    if self._collect_daily_stats:
                        feats = self._extract_numerical_features_raw(data['features'])
                        self._daily_feature_sums[date] += feats
                        self._daily_feature_sqsums[date] += feats ** 2
                        self._daily_feature_counts[date] += 1

                    # 存储记录
                    self.stock_records[stock_code].append({
                        'file': file_path,
                        'offset': offset,
                        'date': date,
                        'near_limit_up': near_limit_up,
                        # 不存储完整的特征和目标，只存储必要元数据
                    })
                    offset += len(line)

        # 按日期排序每个股票的记录
        for stock in self.stock_records:
            self.stock_records[stock].sort(key=lambda x: x['date'])

    def _extract_numerical_features_raw(self, features_dict: Dict) -> np.ndarray:
        """从原始特征字典中提取数值特征数组（未标准化，未 log 变换）"""
        arr = np.zeros(len(self.numerical_features), dtype=np.float32)
        for i, feat_name in enumerate(self.numerical_features):
            if feat_name in features_dict:
                val = features_dict[feat_name]
                if isinstance(val, (list, np.ndarray)):
                    val = float(val[0]) if len(val) > 0 else 0.0
                else:
                    val = float(val)
                arr[i] = val
            else:
                arr[i] = 0.0
        return arr

    def _build_sample_index(self):
        """根据股票记录生成样本索引数组"""
        sample_stock_idx = []
        sample_date_idx = []
        sample_start_idx = []

        # 为每只股票分配一个整数索引
        self.stock_list = list(self.stock_records.keys())
        self.stock_to_idx = {code: i for i, code in enumerate(self.stock_list)}

        for stock_idx, stock_code in enumerate(self.stock_list):
            records = self.stock_records[stock_code]
            T = len(records)
            if T <= self.seq_len:
                continue
            for t in range(self.seq_len, T):
                sample_stock_idx.append(stock_idx)
                sample_date_idx.append(t)
                sample_start_idx.append(t - self.seq_len)

        self.sample_stock_idx = np.array(sample_stock_idx, dtype=np.int32)
        self.sample_date_idx = np.array(sample_date_idx, dtype=np.int32)
        self.sample_start_idx = np.array(sample_start_idx, dtype=np.int32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # 判断当前处于哪种模式
        if hasattr(self, 'samples') and hasattr(self, 'stock_data'):
            # 缓存模式：从内存中读取
            sample = self.samples[idx]
            stock_idx = sample['stock_idx']
            date_idx = sample['date_idx']
            start_idx = sample['start_idx']

            stock = self.stock_data[stock_idx]
            curr_features = stock['features'][date_idx]
            curr_targets = stock['targets'][date_idx]
            curr_sectors = stock['sectors'][date_idx]
            curr_weight = stock['weights'][date_idx]
            hist_features = stock['features'][start_idx:date_idx]

            # 涨停样本权重调整
            boost_factor = 1.0
            if self.mode == 'train' and self.return_target_idx is not None:
                if curr_targets[self.return_target_idx] > 0.9:
                    boost_factor = 1.0
            adjusted_weight = curr_weight * boost_factor

            # 全局特征
            if self.global_feature_indices:
                global_features = curr_features[self.global_feature_indices]
            else:
                global_features = np.array([], dtype=np.float32)

            return {
                'features': torch.FloatTensor(curr_features),
                'targets': torch.FloatTensor(curr_targets),
                'sectors': torch.LongTensor(curr_sectors),
                'weights': torch.FloatTensor([adjusted_weight]),
                'global_features': torch.FloatTensor(global_features),
                'historical_features': torch.FloatTensor(hist_features),
                'stock_code': stock['stock_code'],
                'date': stock['dates'][date_idx],
                'is_near_limit_up': torch.tensor(stock.get('is_near_limit_up', False), dtype=torch.bool)
            }
        else:
            # 流式索引模式：从文件实时读取
            stock_idx = int(self.sample_stock_idx[idx])
            date_idx = int(self.sample_date_idx[idx])
            start_idx = int(self.sample_start_idx[idx])

            stock_code = self.stock_list[stock_idx]
            records = self.stock_records[stock_code]

            window_records = records[start_idx:date_idx + 1]

            hist_features = []
            curr_features = None
            curr_targets = None
            curr_sectors = None
            curr_weight = 1.0
            curr_date = None
            curr_is_near_limit_up = False

            for i, rec in enumerate(window_records):
                with open(rec['file'], 'rb') as f:
                    f.seek(rec['offset'])
                    line = f.readline().decode('utf-8').strip()
                data = json.loads(line)

                feats = self._extract_numerical_features_raw(data['features'])
                for j, name in enumerate(self.numerical_features):
                    if name in self._log_transform_names:
                        feats[j] = np.log1p(max(feats[j], 0.0))
                if self.use_cross_sectional and self.date_stats:
                    date = rec['date']
                    if date in self.date_stats:
                        mean = self.date_stats[date]['mean']
                        std = self.date_stats[date]['std']
                        std = np.where(std < 1e-8, 1.0, std)
                        feats = (feats - mean) / std

                if i == len(window_records) - 1:
                    curr_features = feats
                    curr_date = rec['date']
                    curr_is_near_limit_up = rec['near_limit_up']
                    targets = np.zeros(len(self.target_columns), dtype=np.float32)
                    for t_idx, t_name in enumerate(self.target_columns):
                        if t_name in data['targets']:
                            val = data['targets'][t_name]
                            if isinstance(val, (list, np.ndarray)):
                                targets[t_idx] = float(val[0]) if len(val) > 0 else 0.0
                            else:
                                targets[t_idx] = float(val)
                    curr_targets = targets
                    curr_weight = data.get('label_weights', {}).get(self.tradable_weight_field, 1.0)
                    sectors = data['features'].get('sectors', [])
                    sector_indices = [self.sector_to_idx.get(s, 0) for s in sectors]
                    curr_sectors = sector_indices
                else:
                    hist_features.append(feats)

            hist_features = np.stack(hist_features, axis=0)

            max_sectors = getattr(self, 'max_sectors_per_stock', 12)
            sector_arr = np.zeros(max_sectors, dtype=np.int32)
            if curr_sectors:
                sector_arr[:min(len(curr_sectors), max_sectors)] = curr_sectors[:max_sectors]

            boost_factor = 1.0
            if self.mode == 'train' and self.return_target_idx is not None:
                if curr_targets[self.return_target_idx] > 0.9:
                    boost_factor = 1.0
            adjusted_weight = curr_weight * boost_factor

            if self.global_feature_indices:
                global_feats = curr_features[self.global_feature_indices]
            else:
                global_feats = np.array([], dtype=np.float32)

            return {
                'features': torch.FloatTensor(curr_features),
                'targets': torch.FloatTensor(curr_targets),
                'sectors': torch.LongTensor(sector_arr),
                'weights': torch.FloatTensor([adjusted_weight]),
                'global_features': torch.FloatTensor(global_feats),
                'historical_features': torch.FloatTensor(hist_features),
                'stock_code': stock_code,
                'date': curr_date,
                'is_near_limit_up': torch.tensor(curr_is_near_limit_up, dtype=torch.bool)
            }

    @classmethod
    def load_scalers(cls, path: str) -> Dict[str, Any]:
        with open(path, 'rb') as f:
            return pickle.load(f)

    def _check_feature_availability(self):
        """检查配置中的特征是否在数据中存在"""
        import glob
        import json

        print("\n检查特征可用性...")

        # 取第一个文件进行特征检查
        file_list = glob.glob(os.path.join(self.data_dir, "train_targets_*.jsonl"))
        if not file_list:
            print("没有找到数据文件")
            return

        sample_file = file_list[0]
        print(f"检查文件: {os.path.basename(sample_file)}")

        with open(sample_file, 'r', encoding='utf-8') as f:
            first_line = f.readline()
            if not first_line:
                print("文件为空")
                return

            try:
                data = json.loads(first_line.strip())
                features = data.get('features', {})

                # 检查配置中的特征
                missing_features = []
                available_features = []

                # 只检查前20个特征以节省时间
                for i, feat in enumerate(self.config.numerical_features[:20]):
                    if feat in features:
                        available_features.append(feat)
                    else:
                        missing_features.append(feat)

                print(f"前20个特征检查:")
                print(f"  存在于数据中: {len(available_features)} 个")
                if available_features:
                    print(f"  示例: {available_features[:5]}")
                print(f"  不存在于数据中: {len(missing_features)} 个")
                if missing_features:
                    print(f"  示例: {missing_features[:5]}")

                # 打印数据中实际存在的特征数量
                print(f"数据中总特征数量: {len(features)}")

            except Exception as e:
                print(f"解析JSON时出错: {e}")

    def _build_sector_mapping(self):
        """建立行业映射"""
        file_list = glob.glob(os.path.join(self.data_dir, "train_targets_*.jsonl"))
        file_list = sorted(file_list)

        # 限制文件数量以加快扫描
        if self.max_samples:
            file_list = file_list[:min(10, len(file_list))]

        for filepath in tqdm(file_list, desc="扫描行业信息"):
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        sectors = data.get('features', {}).get('sectors', [])
                        for sector in sectors:
                            if sector not in self.sector_to_idx:
                                self.sector_to_idx[sector] = self.next_sector_idx
                                self.next_sector_idx += 1
                    except:
                        continue

        print(f"找到 {len(self.sector_to_idx)} 个唯一行业")

    def _should_log_transform(self, feature_name: str) -> bool:
        """
        判断特征是否需要对数变换（log1p）
        规则：特征名包含某些关键词且不包含排除词
        """
        name_lower = feature_name.lower()
        # 包含这些词的特征通常需要取对数（原始量）
        include_keywords = ['volume', 'amount', 'price', 'trade', 'vwap', 'ma', 'ema', 'bb', 'atr']
        # 包含这些词的特征通常是比率或统计量，不应取对数
        exclude_keywords = [
            'ratio', 'zscore', 'std', 'skew', 'kurtosis', 'autocorr', 'corr', 'cv', 'iqr',
            'percentile', 'position', 'efficiency', 'trend', 'strength', 'consistency',
            'acceleration', 'reversal', 'elasticity', 'spread', 'impact', 'depth',
            'concentration', 'stability', 'mean', 'return', 'volatility', 'range',
            'amplitude', 'distance', 'momentum'
        ]
        # 优先检查排除词
        for exc in exclude_keywords:
            if exc in name_lower:
                return False
        # 再检查包含词
        for inc in include_keywords:
            if inc in name_lower:
                return True
        return False

    def _preprocess_and_cache(self):
        """预处理数据并缓存（高效版本：按股票存储特征，动态构建历史）"""
        import glob
        import json
        from collections import defaultdict

        print(f"\n=== 在_preprocess_and_cache中调试 ===")
        print(f"配置中的数值特征数量: {len(self.config.numerical_features)}")

        # 确定要使用的特征列表
        if hasattr(self.config, 'numerical_features'):
            features_to_use = getattr(self.config, 'numerical_features', [])
            print(f"使用config.numerical_features: {len(features_to_use)} 个特征")
            print(f"前10个特征: {features_to_use[:10]}")
        else:
            # 从配置的各个part获取特征
            features_to_use = []
            for i in range(1, 8):
                part_attr = f'numerical_features_part{i}'
                if hasattr(self.config, part_attr):
                    part_features = getattr(self.config, part_attr, [])
                    if part_features:
                        features_to_use.extend(part_features)
            print(f"从part合并特征: {len(features_to_use)} 个特征")

        # 获取所有文件并按模式分割
        file_list = glob.glob(os.path.join(self.data_dir, "train_targets_*.jsonl"))
        file_list = sorted(file_list)

        n_files = len(file_list)
        if self.mode == 'train':
            file_list = file_list[:int(n_files * 0.8)]  # 80%训练
        elif self.mode == 'val':
            file_list = file_list[int(n_files * 0.8):int(n_files * 0.9)]  # 10%验证
        else:  # test
            file_list = file_list[int(n_files * 0.9):]  # 10%测试

        print(f"处理 {len(file_list)} 个文件")

        # 第一步：收集所有样本的原始数据，按股票分组
        stock_records = defaultdict(list)  # stock_code -> list of (date, features, targets, sectors, weight)
        for filepath in tqdm(file_list, desc=f"扫描 {self.mode} 数据"):
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        stock_code = data['stock_code']
                        date_str = data['date']  # 格式如 '20230101'

                        # 提取数值特征
                        numerical_features = []
                        for feat_name in self.config.numerical_features:
                            if feat_name in data['features']:
                                val = data['features'][feat_name]
                                if isinstance(val, (list, np.ndarray)):
                                    val = float(val[0]) if len(val) > 0 else 0.0
                                else:
                                    val = float(val)
                                if self._should_log_transform(feat_name):
                                    val = np.log1p(max(val, 0.0))
                                numerical_features.append(val)
                            else:
                                numerical_features.append(0.0)

                        # 提取目标
                        targets = []
                        for target_name in self.config.target_columns:
                            if target_name in data['targets']:
                                val = data['targets'][target_name]
                                if isinstance(val, (list, np.ndarray)):
                                    targets.append(float(val[0]) if len(val) > 0 else 0.0)
                                else:
                                    targets.append(float(val))
                            else:
                                targets.append(0.0)

                        # 样本权重
                        weight = data.get('label_weights', {}).get(self.config.tradable_weight_field, 1.0)

                        # 行业
                        sectors = data['features'].get('sectors', [])
                        sector_indices = [self.sector_to_idx.get(s, 0) for s in sectors]


                        # 当天是否达到7%以上
                        near_limit_up = data['features'].get('near_limit_up', 0)
                        is_near_limit_up = (near_limit_up > 0)
                        stock_records[stock_code].append({
                            'date': date_str,
                            'features': numerical_features,
                            'targets': targets,
                            'sectors': sector_indices,
                            'weight': weight,
                            'stock_code': stock_code,
                            'date_str': date_str,
                            'is_near_limit_up': is_near_limit_up
                        })
                    except Exception as e:
                        continue

        # 第二步：先收集每只股票的原始数据，但不填充行业矩阵
        self.stock_data = {}  # stock_code -> {features, targets, weights, dates, sectors_list}
        self.samples = []     # 每个样本对应 (stock_idx, start_idx, end_idx)  end_idx 即当前日期索引

        stock_idx = 0
        feature_dim = len(self.config.numerical_features)
        target_dim = len(self.config.target_columns)

        # 用于记录每只股票的行业索引列表（每个时间步一个列表）
        all_stock_sectors_lists = {}  # stock_idx -> list of lists

        for stock_code, records in stock_records.items():
            # 按日期排序
            records.sort(key=lambda x: x['date'])
            T = len(records)
            if T <= self.seq_len:
                # 股票历史太短，无法形成有效样本
                continue

            # 提取该股票的所有特征、目标等（不包括行业矩阵）
            stock_features = np.zeros((T, feature_dim), dtype=np.float32)
            stock_targets = np.zeros((T, target_dim), dtype=np.float32)
            stock_weights = np.zeros((T,), dtype=np.float32)
            stock_dates = []
            stock_sectors_list = []  # 每个时间步的行业索引列表（可变长度）

            for t, rec in enumerate(records):
                stock_features[t] = np.array(rec['features'], dtype=np.float32)
                stock_targets[t] = np.array(rec['targets'], dtype=np.float32)
                stock_weights[t] = rec['weight']
                stock_dates.append(rec['date'])
                # 保存原始的行业索引列表
                stock_sectors_list.append(rec['sectors'])

            # 暂时存储（不包含行业矩阵）
            self.stock_data[stock_idx] = {
                'stock_code': stock_code,
                'features': stock_features,
                'targets': stock_targets,
                'weights': stock_weights,
                'dates': stock_dates,
                'sectors_list': stock_sectors_list  # 临时存储
            }
            all_stock_sectors_lists[stock_idx] = stock_sectors_list
            stock_idx += 1

            if self.max_samples and len(self.samples) >= self.max_samples:
                break

        # 第三步：填充行业矩阵，所有股票处理完后，计算全局最大行业数
        global_max_sectors = 0
        for stock_idx, sectors_list in all_stock_sectors_lists.items():
            for sec in sectors_list:
                if len(sec) > global_max_sectors:
                    global_max_sectors = len(sec)

        # 为每只股票填充行业矩阵，并添加到 stock_data 中
        for stock_idx, sectors_list in all_stock_sectors_lists.items():
            T = len(self.stock_data[stock_idx]['features'])  # 获取时间步数
            stock_sectors = np.zeros((T, global_max_sectors), dtype=np.int32)
            for t, sec in enumerate(sectors_list):
                if sec:
                    stock_sectors[t, :len(sec)] = sec
            # 将行业矩阵添加到 stock_data 中，并移除临时字段
            self.stock_data[stock_idx]['sectors'] = stock_sectors
            del self.stock_data[stock_idx]['sectors_list']  # 可选：删除临时字段

        # 每天横截面标准化，消除市值/成交量/成交额的影响，大市值天然比小市值成交量/成交额更高
        if self.use_cross_sectional:
            if self.mode == 'train':
                # 训练模式：计算日期统计量并标准化
                self.stock_data, self.date_stats = self._apply_cross_sectional_normalization(
                    self.stock_data, stats=None
                )
            else:
                # 验证/测试模式：使用传入的统计量（必须不为None）
                if self.date_stats is None:
                    raise ValueError(f"{self.mode}模式必须提供 date_stats 参数进行横截面标准化")
                self.stock_data = self._apply_cross_sectional_normalization(
                    self.stock_data, stats=self.date_stats
                )

        # 第四步：为该股票生成样本（从 seq_len 开始）
        # 注意：需要重新遍历 self.stock_data 来生成 samples，因为之前的循环中可能已经生成了一部分，但当时可能还没有最终行业矩阵。
        # 为了清晰，我们在填充行业矩阵后统一生成 samples。
        self.samples = []  # 清空之前可能添加的样本（如果有）
        for stock_idx, data in self.stock_data.items():
            T = len(data['features'])
            for t in range(self.seq_len, T):
                self.samples.append({
                    'stock_idx': stock_idx,
                    'date_idx': t,
                    'start_idx': t - self.seq_len
                })

        # 限制样本数量
        if self.max_samples and len(self.samples) > self.max_samples:
            self.samples = self.samples[:self.max_samples]

        # 保存元数据以便缓存
        self.num_stocks = len(self.stock_data)
        self.feature_dim = feature_dim
        self.target_dim = target_dim
        self.max_sectors_per_stock = global_max_sectors

        print(f"\n数据预处理完成:")
        print(f"  股票数量: {self.num_stocks}")
        print(f"  样本数量: {len(self.samples)}")
        print(f"  特征维度: {self.feature_dim}")
        print(f"  目标维度: {self.target_dim}")
        print(f"  最大行业数: {self.max_sectors_per_stock}")

        # 保存到缓存（需要将股票数据序列化）
        if self.use_disk_cache:
            # 先删除旧缓存
            if os.path.exists(self.cache_path):
                print(f"删除旧缓存文件: {self.cache_path}")
                os.remove(self.cache_path)

            print(f"保存到缓存: {self.cache_path}")
            # 将股票数据转换为可保存的格式（移除临时字段）
            stock_data_serializable = {}
            for idx, data in self.stock_data.items():
                print(f"股票 {idx} 行业矩阵形状: {data['sectors'].shape}")
                stock_data_serializable[idx] = {
                    'stock_code': data['stock_code'],
                    'features': data['features'],
                    'targets': data['targets'],
                    'sectors': data['sectors'],
                    'weights': data['weights'],
                    'dates': data['dates']
                }

            np.savez_compressed(
                self.cache_path,
                stock_data=stock_data_serializable,
                samples=self.samples,
                sector_to_idx=self.sector_to_idx,
                global_feature_indices=self.global_feature_indices,
                num_stocks=self.num_stocks,
                feature_dim=self.feature_dim,
                target_dim=self.target_dim,
                max_sectors_per_stock=self.max_sectors_per_stock,
                seq_len=self.seq_len,
                config_numerical_features=self.config.numerical_features,
                config_target_columns=self.config.target_columns,
                date_stats=self.date_stats if self.use_cross_sectional else None
            )
            print(f"缓存保存完成")

        # 为了兼容原有接口，我们还需要设置 self.features, self.targets, self.sectors 等属性，以便在外部使用（如scaler拟合）
        # 注意：这些只是为了scaler拟合，我们只取所有股票的特征拼起来
        all_features = []
        all_targets = []
        all_sectors = []
        all_weights = []
        for stock_idx, data in self.stock_data.items():
            all_features.append(data['features'])
            all_targets.append(data['targets'])
            all_sectors.append(data['sectors'])
            all_weights.append(data['weights'])
        self.features = np.concatenate(all_features, axis=0)
        self.targets = np.concatenate(all_targets, axis=0)
        self.sectors = np.concatenate(all_sectors, axis=0)
        self.weights = np.concatenate(all_weights, axis=0)

        # 检查NaN和Inf
        nan_count = np.isnan(self.features).sum()
        inf_count = np.isinf(self.features).sum()
        print(f"  特征矩阵NaN数量: {nan_count}")
        print(f"  特征矩阵Inf数量: {inf_count}")

    def _apply_cross_sectional_normalization(self, stock_data, stats=None):
        """
        对 stock_data 中的特征进行横截面标准化（按日期）

        Args:
            stock_data: dict, {stock_idx: {'features': ndarray, 'dates': list, ...}}
            stats: 如果为 None，则计算并返回 date_stats；否则使用提供的 stats 进行标准化。

        Returns:
            标准化后的 stock_data, date_stats（如果 stats 为 None 则返回计算的统计量）
        """
        if stats is None:
            # 训练模式：计算日期统计量并标准化
            date_to_features = {}
            stock_date_map = []  # (stock_idx, t, date)
            for stock_idx, data in stock_data.items():
                dates = data['dates']
                features = data['features']
                for t, date in enumerate(dates):
                    if date not in date_to_features:
                        date_to_features[date] = []
                    date_to_features[date].append(features[t])
                    stock_date_map.append((stock_idx, t, date))

            date_stats = {}
            for date, feats_list in date_to_features.items():
                stacked = np.stack(feats_list, axis=0)  # [N, F]
                mean = np.mean(stacked, axis=0)
                std = np.std(stacked, axis=0)
                # 避免除零：如果标准差为0，则设置为1（保持原值不变）
                std = np.where(std < 1e-8, 1.0, std)
                normalized = (stacked - mean) / std
                date_stats[date] = {'mean': mean, 'std': std}
                # 写回特征
                for i, (stock_idx, t, _) in enumerate([x for x in stock_date_map if x[2] == date]):
                    stock_data[stock_idx]['features'][t] = normalized[i]

            return stock_data, date_stats
        else:
            # 验证/测试模式：使用提供的统计量进行标准化
            for stock_idx, data in stock_data.items():
                dates = data['dates']
                features = data['features']
                for t, date in enumerate(dates):
                    if date in stats:
                        mean = stats[date]['mean']
                        std = stats[date]['std']
                        std = np.where(std < 1e-8, 1.0, std)
                        features[t] = (features[t] - mean) / std
                    # 如果日期不在统计量中（理论上不会发生），保持原值
            return stock_data


    def _load_from_cache(self):
        """从缓存加载（高效版本）"""
        data = np.load(self.cache_path, allow_pickle=True)

        # 重建股票数据
        stock_data_serializable = data['stock_data'].item()
        self.stock_data = {}
        for idx, d in stock_data_serializable.items():
            self.stock_data[int(idx)] = {
                'stock_code': d['stock_code'],
                'features': d['features'],
                'targets': d['targets'],
                'sectors': d['sectors'],
                'weights': d['weights'],
                'dates': d['dates']
            }

        self.samples = data['samples'].tolist()
        self.sector_to_idx = data['sector_to_idx'].item()
        self.next_sector_idx = len(self.sector_to_idx)
        self.global_feature_indices = data['global_feature_indices'].tolist()
        self.num_stocks = int(data['num_stocks'])
        self.feature_dim = int(data['feature_dim'])
        self.target_dim = int(data['target_dim'])
        self.max_sectors_per_stock = int(data['max_sectors_per_stock'])
        self.seq_len = int(data['seq_len'])
        # 加载横截面标准化统计量（如果存在）
        if 'date_stats' in data:
            self.date_stats = data['date_stats'].item() if data['date_stats'] is not None else None
        else:
            self.date_stats = None

        # 重新构建 features, targets, sectors 用于scaler拟合（可选，但为了兼容性）
        all_features = []
        all_targets = []
        all_sectors = []
        all_weights = []
        for stock_idx, d in self.stock_data.items():
            all_features.append(d['features'])
            all_targets.append(d['targets'])
            all_sectors.append(d['sectors'])
            all_weights.append(d['weights'])
        self.features = np.concatenate(all_features, axis=0)
        self.targets = np.concatenate(all_targets, axis=0)
        self.weights = np.concatenate(all_weights, axis=0)

        # 板块特征在拼接之前检查并统一列数
        max_sectors = max(arr.shape[1] for arr in all_sectors)
        for i, arr in enumerate(all_sectors):
            if arr.shape[1] < max_sectors:
                # 填充零到最大列数
                pad_width = ((0, 0), (0, max_sectors - arr.shape[1]))
                all_sectors[i] = np.pad(arr, pad_width, mode='constant', constant_values=0)
            elif arr.shape[1] > max_sectors:
                # 截断
                all_sectors[i] = arr[:, :max_sectors]

        self.sectors = np.concatenate(all_sectors, axis=0)

    def _fit_scalers(self):
        from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

        scaler_type = getattr(self.config, 'feature_scaler_type', 'standard')
        if scaler_type == 'minmax':
            scaler = MinMaxScaler()
        elif scaler_type == 'robust':
            scaler = RobustScaler()
        else:
            scaler = StandardScaler()  # 默认

        scaler.fit(self.features)
        self.feature_scalers['features'] = scaler

    def _apply_scalers(self):
        """应用特征缩放（对每个股票的特征进行变换）"""
        if 'features' in self.feature_scalers:
            scaler = self.feature_scalers['features']
            # 对每只股票的特征进行变换
            for stock_idx, data in self.stock_data.items():
                data['features'] = scaler.transform(data['features'])
            # 同时也更新 self.features（用于外部访问）
            all_features = []
            for stock_idx, data in self.stock_data.items():
                all_features.append(data['features'])
            self.features = np.concatenate(all_features, axis=0)

    def __len__(self) -> int:
        # return len(self.samples)
        if hasattr(self, 'samples'):
            return len(self.samples)
        elif hasattr(self, 'sample_stock_idx'):
            return len(self.sample_stock_idx)
        else:
            return 0

    def save_scalers(self, path: str):
        """保存缩放器和行业映射"""
        scaler_data = {
            'feature_scalers': self.feature_scalers,
            'sector_to_idx': self.sector_to_idx,
            'max_sectors_per_stock': self.max_sectors_per_stock,
            'numerical_features': self.config.numerical_features,
            'target_columns': self.config.target_columns,
            'config': self.config
        }
        with open(path, 'wb') as f:
            pickle.dump(scaler_data, f)
        print(f"保存归一化器到: {path}")


# 以下为辅助函数，保持不变

def analyze_data_structure(data_dir: str, config: DataConfig):
    """分析数据结构"""
    import glob
    import json
    from collections import Counter

    files = glob.glob(os.path.join(data_dir, "train_targets_*.jsonl"))
    if not files:
        print("没有找到数据文件")
        return

    # 检查第一个文件
    first_file = files[0]
    print(f"检查文件: {os.path.basename(first_file)}")

    with open(first_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    if lines:
        try:
            data = json.loads(lines[0].strip())
            print(f"\n样本数据结构:")
            print(f"日期: {data.get('date')}")
            print(f"股票代码: {data.get('stock_code')}")

            # 检查目标
            targets = data.get('targets', {})
            print(f"\n目标变量 ({len(targets)} 个):")
            for target_name, target_value in targets.items():
                print(f"  {target_name}: {target_value}")

            # 检查特征
            features = data.get('features', {})
            print(f"\n特征数量: {len(features)}")

            # 检查特征类型分布
            feature_types = Counter()
            for key, value in features.items():
                if isinstance(value, (int, float)):
                    feature_types['numeric'] += 1
                elif isinstance(value, str):
                    feature_types['string'] += 1
                elif isinstance(value, list):
                    feature_types['list'] += 1
                elif isinstance(value, dict):
                    feature_types['dict'] += 1
                else:
                    feature_types['other'] += 1

            print(f"\n特征类型分布:")
            for feat_type, count in feature_types.items():
                print(f"  {feat_type}: {count}")

            # 检查配置中的数值特征是否存在
            print(f"\n检查配置中的数值特征:")
            missing_features = []
            for feat in config.numerical_features:
                if feat not in features:
                    missing_features.append(feat)

            if missing_features:
                print(
                    f"  缺少 {len(missing_features)} 个特征: {missing_features[:10]}{'...' if len(missing_features) > 10 else ''}")
            else:
                print("  所有配置的特征都存在")

        except Exception as e:
            print(f"解析错误: {e}")


class StreamingDataLoader:
    """流式数据加载器 - 用于非常大的数据集"""

    def __init__(self, data_dir: str, config: DataConfig, batch_size: int = 64):
        self.data_dir = data_dir
        self.config = config
        self.batch_size = batch_size

        # 获取所有文件
        self.file_list = sorted(glob.glob(os.path.join(data_dir, "train_targets_*.jsonl")))
        print(f"找到 {len(self.file_list)} 个数据文件")

        # 按日期分割文件
        n_files = len(self.file_list)
        self.train_files = self.file_list[:int(n_files * 0.7)]
        self.val_files = self.file_list[int(n_files * 0.7):int(n_files * 0.85)]
        self.test_files = self.file_list[int(n_files * 0.85):]

        print(f"训练文件: {len(self.train_files)} 个")
        print(f"验证文件: {len(self.val_files)} 个")
        print(f"测试文件: {len(self.test_files)} 个")

        # 特征缩放器
        self.feature_scalers = {}

    def _read_batch_from_file(self, filepath: str, sector_to_idx: Dict, max_samples: Optional[int] = None):
        """从单个文件读取一个批次的数据"""
        features_batch = []
        targets_batch = []
        sectors_batch = []
        stock_codes_batch = []
        dates_batch = []

        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())

                    # 提取特征
                    numerical_features = []
                    for feature_name in self.config.numerical_features:
                        if feature_name in data['features']:
                            val = data['features'][feature_name]
                            if isinstance(val, (list, np.ndarray)):
                                numerical_features.append(float(val[0]) if len(val) > 0 else 0.0)
                            else:
                                numerical_features.append(float(val))
                        else:
                            numerical_features.append(0.0)

                    # 提取目标
                    targets = []
                    for target_name in self.config.target_columns:
                        if target_name in data['targets']:
                            val = data['targets'][target_name]
                            if isinstance(val, (list, np.ndarray)):
                                targets.append(float(val[0]) if len(val) > 0 else 0.0)
                            else:
                                targets.append(float(val))
                        else:
                            targets.append(0.0)

                    # 处理行业
                    sectors = data.get('features', {}).get('sectors', [])
                    sector_indices = []
                    for sector in sectors:
                        if sector in sector_to_idx:
                            sector_indices.append(sector_to_idx[sector])

                    # 填充行业向量（固定长度10）
                    if len(sector_indices) < 10:
                        sector_indices.extend([0] * (10 - len(sector_indices)))
                    else:
                        sector_indices = sector_indices[:10]

                    features_batch.append(numerical_features)
                    targets_batch.append(targets)
                    sectors_batch.append(sector_indices)
                    stock_codes_batch.append(data['stock_code'])
                    dates_batch.append(data['date'])

                    if max_samples and len(features_batch) >= max_samples:
                        break

                except Exception as e:
                    continue

        return StockDataBatch(
            features=np.array(features_batch, dtype=np.float32),
            targets=np.array(targets_batch, dtype=np.float32),
            sectors=np.array(sectors_batch, dtype=np.int32),
            stock_codes=stock_codes_batch,
            dates=dates_batch
        )

    def get_train_generator(self):
        """获取训练数据生成器"""
        # 先扫描行业信息
        sector_to_idx = {}
        next_sector_idx = 0

        print("扫描行业信息...")
        for filepath in tqdm(self.train_files[:5]):  # 只扫描前5个文件以加快速度
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        sectors = data.get('features', {}).get('sectors', [])
                        for sector in sectors:
                            if sector not in sector_to_idx:
                                sector_to_idx[sector] = next_sector_idx
                                next_sector_idx += 1
                    except:
                        continue

        print(f"找到 {len(sector_to_idx)} 个唯一行业")

        # 创建生成器
        def train_generator():
            for filepath in self.train_files:
                batch = self._read_batch_from_file(filepath, sector_to_idx)
                if len(batch.features) > 0:
                    yield batch

        return train_generator()


def debug_feature_config(config: DataConfig):
    """调试特征配置"""
    print("\n=== 调试特征配置 ===")

    # 检查config对象的所有属性
    print(f"配置对象类型: {type(config)}")
    print(f"配置对象属性列表:")

    # 获取所有属性
    attrs = dir(config)

    # 过滤出与特征相关的属性
    feature_attrs = [attr for attr in attrs if 'feature' in attr.lower()]
    print(f"特征相关属性: {feature_attrs}")

    # 检查每个属性
    for attr in feature_attrs:
        try:
            value = getattr(config, attr)
            if isinstance(value, list):
                print(f"  {attr}: 列表, 长度={len(value)}, 前5个={value[:5] if value else '空'}")
            elif isinstance(value, dict):
                print(f"  ${attr}: 字典, 长度={len(value)}")
            else:
                print(f"  {attr}: {type(value).__name__} = {value}")
        except Exception as e:
            print(f"  {attr}: 访问错误 - {e}")