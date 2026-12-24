#coding=utf8
"""
数据加载器 - 负责加载和预处理原始数据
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
            'date': self.data[idx].date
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


class MemoryEfficientStockDataset(Dataset):
    """内存高效的数据集类 - 按需加载数据"""

    def __init__(self, data_dir: str, config: DataConfig,
                 file_pattern: str = "train_targets_*.jsonl",
                 mode: str = 'train',
                 max_samples: Optional[int] = None,
                 use_disk_cache: bool = True,
                 feature_scalers: Optional[Dict] = None,
                 sector_to_idx: Optional[Dict] = None):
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
        self.seq_len = getattr(config, 'seq_len', 60)   # 读取历史窗口长度，lstm
        # 使用传入的标准化器，如果没有则创建新的
        self.feature_scalers = feature_scalers or {}

        # 使用传入的行业映射，如果没有则创建新的
        self.sector_to_idx = sector_to_idx or {}
        self.next_sector_idx = len(self.sector_to_idx)

        # 缓存路径
        cache_dir = os.path.join(data_dir, f'cache_{mode}')
        os.makedirs(cache_dir, exist_ok=True)
        self.cache_path = os.path.join(cache_dir, 'preprocessed_data.npz')

        # 调试：打印配置中的特征数量
        print(f"\n=== 调试信息: {mode}数据集 ===")
        print(f"配置中数值特征数量: {len(config.numerical_features)}")
        print(f"前10个特征: {config.numerical_features[:10]}")
        print(f"配置文件中的特征列表:")
        # 检查配置中的特征是否在数据中存在
        self._check_feature_availability()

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

        # 全局特征索引
        self.global_features_list = config.global_features
        self.global_feature_indices = []
        for gf in self.global_features_list:
            if gf in config.numerical_features:
                self.global_feature_indices.append(config.numerical_features.index(gf))
            else:
                print(f"警告: 全局特征 {gf} 不在 numerical_features 中，将被忽略")

        # 先扫描数据，建立行业映射（如果未传入）
        if not self.sector_to_idx:
            print(f"扫描数据建立行业映射...")
            self._build_sector_mapping()

        # 预处理数据或从缓存加载
        if use_disk_cache and os.path.exists(self.cache_path):
            print(f"从缓存加载预处理数据: {self.cache_path}")
            self._load_from_cache()
        else:
            print("预处理数据...")
            self._preprocess_and_cache()

        # 预处理数据或从缓存加载
        if use_disk_cache and os.path.exists(self.cache_path):
            print(f"从缓存加载预处理数据: {self.cache_path}")
            self._load_from_cache()
        else:
            print("预处理数据...")
            self._preprocess_and_cache()

        # 只有训练集才拟合标准化器
        if mode == 'train' and config.normalize_features and not self.feature_scalers:
            self._fit_scalers()

        # 应用标准化
        # if config.normalize_features:
        #     self._apply_scalers()
        # 应用标准化（如果标准化器存在）
        if config.normalize_features and self.feature_scalers:
            self._apply_scalers()
        elif config.normalize_features and not self.feature_scalers:
            print(f"警告: {mode}数据集未找到标准化器，跳过标准化")

        print(f"{mode}数据集: {len(self)} 个样本")
        print(f"特征形状: {self.features.shape}")
        print(f"目标形状: {self.targets.shape}")
        print(f"行业形状: {self.sectors.shape}")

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
        """预处理数据并缓存"""
        import glob
        import json
        # 调试：打印配置中的特征
        print(f"\n=== 在_preprocess_and_cache中调试 ===")
        print(f"配置中的数值特征数量: {len(self.config.numerical_features)}")

        # 检查config是否有numerical_features属性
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

        file_list = glob.glob(os.path.join(self.data_dir, "train_targets_*.jsonl"))
        file_list = sorted(file_list)

        # 按模式分割数据
        n_files = len(file_list)
        if self.mode == 'train':
            file_list = file_list[:int(n_files * 0.8)]  # 80%训练
        elif self.mode == 'val':
            file_list = file_list[int(n_files * 0.8):int(n_files * 0.9)]  # 10%验证
        else:  # test
            file_list = file_list[int(n_files * 0.9):]  # 10%测试

        print(f"处理 {len(file_list)} 个文件")

        # 收集所有数据
        all_features = []
        all_targets = []
        weight_field = getattr(self.config, 'tradable_weight_field', 'tradable_weight_avg')
        default_weight = 1.0
        all_weights = []

        all_sectors = []
        all_stock_codes = []
        all_dates = []

        total_samples = 0
        max_sectors_per_stock = 0

        # 添加调试：跟踪特征提取
        feature_extraction_stats = {
            'total': 0,
            'found': 0,
            'missing': 0
        }

        # 记录第一个样本的特征提取详情
        first_sample_features = None

        for file_idx, filepath in enumerate(tqdm(file_list, desc=f"处理 {self.mode} 数据")):
            with open(filepath, 'r', encoding='utf-8') as f:
                for line_idx, line in enumerate(f):
                    try:
                        data = json.loads(line.strip())

                        # 提取数值特征
                        numerical_features = []
                        # for feature_idx, feature_name in enumerate(self.config.numerical_features):
                        for feature_idx, feature_name in enumerate(features_to_use):
                            if feature_name in data['features']:
                                val = data['features'][feature_name]
                                if isinstance(val, (list, np.ndarray)):
                                    val = float(val[0]) if len(val) > 0 else 0.0
                                else:
                                    val = float(val)

                                # 对数变换
                                if self._should_log_transform(feature_name):
                                    # 确保值非负，log1p(0)=0 安全
                                    val = np.log1p(max(val, 0.0))
                                numerical_features.append(val)
                                feature_extraction_stats['found'] += 1

                                # 记录第一个样本的特征值
                                if total_samples == 0 and first_sample_features is None:
                                    if first_sample_features is None:
                                        first_sample_features = {}
                                    first_sample_features[feature_name] = val
                            else:
                                numerical_features.append(0.0)
                                feature_extraction_stats['missing'] += 1

                            feature_extraction_stats['total'] += 1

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
                        # 提取样本权重
                        weight = default_weight
                        if 'label_weights' in data and isinstance(data['label_weights'], dict):
                            weight = data['label_weights'].get(weight_field, default_weight)
                        all_weights.append(weight)

                        # 处理行业
                        sectors = data.get('features', {}).get('sectors', [])
                        sector_indices = []
                        for sector in sectors:
                            if sector in self.sector_to_idx:
                                sector_indices.append(self.sector_to_idx[sector])
                            else:
                                # 如果是新行业，添加到映射中
                                self.sector_to_idx[sector] = self.next_sector_idx
                                sector_indices.append(self.next_sector_idx)
                                self.next_sector_idx += 1

                        # 更新最大行业数
                        max_sectors_per_stock = max(max_sectors_per_stock, len(sector_indices))

                        all_features.append(numerical_features)
                        all_targets.append(targets)
                        all_sectors.append(sector_indices)
                        all_stock_codes.append(data['stock_code'])
                        all_dates.append(data['date'])

                        total_samples += 1

                        # 打印第一个样本的特征信息
                        if total_samples == 1:
                            print(f"\n第一个样本的特征信息:")
                            print(f"  特征数量: {len(numerical_features)}")
                            print(
                                f"  特征维度检查: 期望={len(self.config.numerical_features)}, 实际={len(numerical_features)}")

                            # 打印前10个特征的值
                            print(f"  前10个特征的值:")
                            for i in range(min(10, len(self.config.numerical_features))):
                                feat_name = self.config.numerical_features[i]
                                feat_value = numerical_features[i]
                                print(f"    {i + 1}. {feat_name}: {feat_value}")

                        # 限制样本数量（用于调试）
                        if self.max_samples and total_samples >= self.max_samples:
                            break

                    except Exception as e:
                        print(f"处理数据时出错 (文件{file_idx}, 行{line_idx}): {e}")
                        continue

            if self.max_samples and total_samples >= self.max_samples:
                break

        # 打印特征提取统计
        print(f"\n特征提取统计:")
        print(f"  总特征检查次数: {feature_extraction_stats['total']}")
        print(f"  找到的特征: {feature_extraction_stats['found']}")
        print(f"  缺失的特征: {feature_extraction_stats['missing']}")
        print(f"  找到率: {feature_extraction_stats['found'] / feature_extraction_stats['total'] * 100:.2f}%")

        # 标准化行业向量长度
        print(f"\n标准化行业向量长度...")
        print(f"  最大行业数: {max_sectors_per_stock}")

        for i in range(len(all_sectors)):
            sector_vec = all_sectors[i]
            if len(sector_vec) < max_sectors_per_stock:
                sector_vec.extend([0] * (max_sectors_per_stock - len(sector_vec)))
            elif len(sector_vec) > max_sectors_per_stock:
                all_sectors[i] = sector_vec[:max_sectors_per_stock]

        # 转换为numpy数组
        self.features = np.array(all_features, dtype=np.float32)
        self.targets = np.array(all_targets, dtype=np.float32)
        self.weights = np.array(all_weights, dtype=np.float32)
        self.sectors = np.array(all_sectors, dtype=np.int32)
        self.stock_codes = all_stock_codes
        self.dates = all_dates

        print(f"\n数据预处理完成:")
        print(f"  样本数量: {len(self.features)}")
        print(f"  特征矩阵形状: {self.features.shape}")
        print(f"  目标矩阵形状: {self.targets.shape}")
        print(f"  行业矩阵形状: {self.sectors.shape}")

        # 检查特征矩阵是否包含NaN或Inf
        nan_count = np.isnan(self.features).sum()
        inf_count = np.isinf(self.features).sum()
        print(f"  特征矩阵NaN数量: {nan_count}")
        print(f"  特征矩阵Inf数量: {inf_count}")

        # 保存到缓存
        if self.use_disk_cache:
            # 先删除旧缓存
            if os.path.exists(self.cache_path):
                print(f"删除旧缓存文件: {self.cache_path}")
                os.remove(self.cache_path)

            print(f"保存到缓存: {self.cache_path}")
            np.savez_compressed(
                self.cache_path,
                features=self.features,
                targets=self.targets,
                sectors=self.sectors,
                weights=self.weights,
                stock_codes=self.stock_codes,
                dates=self.dates,
                sector_mapping=self.sector_to_idx,
                numerical_features=self.config.numerical_features
            )
            print(f"缓存保存完成")

    def _load_from_cache(self):
        """从缓存加载"""
        data = np.load(self.cache_path, allow_pickle=True)
        self.features = data['features']
        self.targets = data['targets']
        self.sectors = data['sectors']
        self.weights = data['weights']
        self.stock_codes = data['stock_codes'].tolist()
        self.dates = data['dates'].tolist()
        self.sector_to_idx = data['sector_mapping'].item()
        self.next_sector_idx = len(self.sector_to_idx)

    def _fit_scalers(self):
        """训练特征缩放器"""
        from sklearn.preprocessing import StandardScaler

        # 特征缩放器
        feature_scaler = StandardScaler()
        feature_scaler.fit(self.features)
        self.feature_scalers['features'] = feature_scaler

        # # 目标缩放器（仅连续目标）
        # if self.targets.shape[1] >= 6:
        #     continuous_targets = self.targets[:, [1, 2, 5]]  # next_day, mid_long, excess
        #     target_scaler = StandardScaler()
        #     target_scaler.fit(continuous_targets)
        #     self.feature_scalers['targets'] = target_scaler

    def _apply_scalers(self):
        """应用特征缩放"""
        if 'features' in self.feature_scalers:
            self.features = self.feature_scalers['features'].transform(self.features)

        # if 'targets' in self.feature_scalers:
        #     if self.targets.shape[1] >= 6:
        #         continuous_targets = self.targets[:, [1, 2, 5]]
        #         scaled_continuous = self.feature_scalers['targets'].transform(continuous_targets)
        #         self.targets[:, [1, 2, 5]] = scaled_continuous

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """获取单个样本"""
        # 提取全局特征
        if self.global_feature_indices:
            global_features = self.features[idx][self.global_feature_indices]
        else:
            global_features = np.array([], dtype=np.float32)

        return {
            'features': torch.FloatTensor(self.features[idx]),
            'targets': torch.FloatTensor(self.targets[idx]),
            'sectors': torch.LongTensor(self.sectors[idx]),
            'weights': torch.FloatTensor([self.weights[idx]]),  # 返回权重标量
            'global_features': torch.FloatTensor(global_features),
            'stock_code': self.stock_codes[idx],
            'date': self.dates[idx]
        }

    def save_scalers(self, path: str):
        """保存缩放器和行业映射"""
        scaler_data = {
            'feature_scalers': self.feature_scalers,
            'sector_to_idx': self.sector_to_idx,
            'max_sectors_per_stock': self.sectors.shape[1],
            'numerical_features': self.config.numerical_features,
            'target_columns': self.config.target_columns,
            'config': self.config
        }
        with open(path, 'wb') as f:
            pickle.dump(scaler_data, f)
        print(f"保存归一化器到: {path}")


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
                print(f"  {attr}: 字典, 长度={len(value)}")
            else:
                print(f"  {attr}: {type(value).__name__} = {value}")
        except Exception as e:
            print(f"  {attr}: 访问错误 - {e}")