import re
import glob
import torch
import numpy as np
import pandas as pd
from collections import defaultdict, deque
import os
import pickle

# 确定可用设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

import random
import math
from datetime import datetime
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from torch import nn
import torch.optim as optim
# from read_dataset import DatasetGenerator, StockIterableDataset, collate_fn  # 确保导入相关类
from incubate.train_mlp_mult_label.read_dataset import DatasetGenerator, StockIterableDataset, collate_fn

class RollingNormalizer:
    """滚动归一化参数计算器"""

    def __init__(self, window_size=30*240, min_periods=5*240, epsilon=1e-5, cache_dir="norm_cache"):
        """
        window_size: 滚动窗口大小（交易日）
        min_periods: 最小有效数据点数
        epsilon: 避免除零的小值
        cache_dir: 缓存目录
        """
        self.window_size = window_size
        self.min_periods = min_periods
        self.epsilon = epsilon
        self.cache_dir = cache_dir
        self.stock_params = {}  # {stock_code: {'means': {}, 'stds': {}}}
        self.global_params = {'means': {}, 'stds': {}}

        # 确保缓存目录存在
        os.makedirs(cache_dir, exist_ok=True)

    def compute_from_dataset(self, data_generator):
        """从数据集生成器计算滚动参数"""
        # 初始化存储结构
        stock_data = defaultdict(lambda: defaultdict(lambda: deque(maxlen=self.window_size)))

        # 获取所有文件
        data_files = data_generator.find_all_files()

        # 遍历所有文件
        for file_path in data_files:
            print(f"处理文件: {file_path}")
            dataset = StockIterableDataset(
                file_list=[file_path],
                select_header=data_generator.select_header,
                is_train_set=True,
                epoch=1,
                split_delimiter=data_generator.split_delimiter,
                with_headers=data_generator.with_headers,
                shuffle=False
            )

            # 创建数据加载器
            dataloader = torch.utils.data.DataLoader(
                dataset,
                batch_size=1024,
                num_workers=0,  # 单进程以避免问题
                collate_fn=collate_fn,
                pin_memory=True
            )

            # 处理批次
            for batch_idx, (features, _, _) in enumerate(dataloader):
                # 只处理我们关心的数值特征
                keys_to_process = ['open', 'high', 'low', 'close', 'volume', 'code']

                # 提取股票代码
                codes = features.get('code', [])
                if isinstance(codes, torch.Tensor):
                    codes = codes.cpu().numpy()
                elif isinstance(codes, list):
                    codes = np.array(codes)
                else:
                    # 如果无法处理，创建默认代码数组
                    batch_size = len(next(iter(features.values())))
                    codes = np.zeros(batch_size, dtype=int)

                # 处理每个数值特征
                for key in keys_to_process:
                    if key in features and key != 'code':  # 跳过代码特征
                        values = features[key]

                        # 检查是否是张量
                        if isinstance(values, torch.Tensor):
                            values = values.cpu().numpy()
                        elif isinstance(values, list):
                            # 尝试转换为浮点数，忽略无法转换的值
                            try:
                                values = np.array([float(v) for v in values])
                            except (ValueError, TypeError):
                                print(f"警告: 特征 {key} 包含非数值数据，跳过")
                                continue
                        else:
                            # 如果既不是张量也不是列表，跳过
                            print(f"警告: 特征 {key} 的类型 {type(values)} 无法处理，跳过")
                            continue

                        # 确保values是numpy数组
                        if not isinstance(values, np.ndarray):
                            try:
                                values = np.array(values)
                            except:
                                print(f"警告: 无法将特征 {key} 转换为数组，跳过")
                                continue

                        # 添加到每个股票的数据中
                        for i, code in enumerate(codes):
                            # 确保值是数值类型
                            if i < len(values) and isinstance(values[i], (int, float)):
                                stock_data[code][key].append(values[i])

        # 计算每只股票的统计量
        for stock_code, features_dict in stock_data.items():
            self.stock_params[stock_code] = {'means': {}, 'stds': {}}
            for feature_name, values in features_dict.items():
                if len(values) >= self.min_periods:
                    self.stock_params[stock_code]['means'][feature_name] = np.mean(values)
                    self.stock_params[stock_code]['stds'][feature_name] = max(np.std(values), self.epsilon)

        # 计算全局统计量（使用所有数据）
        all_values = defaultdict(list)
        for stock_data_dict in stock_data.values():
            for feature_name, values in stock_data_dict.items():
                all_values[feature_name].extend(values)

        for feature_name, values in all_values.items():
            if values:
                self.global_params['means'][feature_name] = np.mean(values)
                self.global_params['stds'][feature_name] = max(np.std(values), self.epsilon)

    def save(self, file_path):
        """保存归一化器状态"""
        with open(file_path, 'wb') as f:
            pickle.dump({
                'stock_params': self.stock_params,
                'global_params': self.global_params,
                'window_size': self.window_size,
                'min_periods': self.min_periods,
                'epsilon': self.epsilon
            }, f)

    @classmethod
    def load(cls, file_path):
        """加载归一化器状态"""
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        normalizer = cls(
            window_size=data['window_size'],
            min_periods=data['min_periods'],
            epsilon=data['epsilon']
        )
        normalizer.stock_params = data['stock_params']
        normalizer.global_params = data['global_params']
        return normalizer

    def get_params(self, stock_code):
        """获取指定股票的归一化参数"""
        if stock_code in self.stock_params:
            return self.stock_params[stock_code]
        return self.global_params


class FeatureNormalizer(nn.Module):
    """使用滚动归一化的特征归一化层"""

    def __init__(self, rolling_normalizer, epsilon=1e-7):
        super().__init__()
        self.epsilon = epsilon
        self.rolling_normalizer = rolling_normalizer

        # 预缓存全局参数到设备
        global_means = rolling_normalizer.global_params['means']
        global_stds = rolling_normalizer.global_params['stds']

        self.register_buffer('global_means', torch.tensor([
            global_means.get('open', 0),
            global_means.get('high', 0),
            global_means.get('low', 0),
            global_means.get('close', 0),
            global_means.get('volume', 0)
        ], dtype=torch.float32))

        self.register_buffer('global_stds', torch.tensor([
            max(global_stds.get('open', 1), epsilon),
            max(global_stds.get('high', 1), epsilon),
            max(global_stds.get('low', 1), epsilon),
            max(global_stds.get('close', 1), epsilon),
            max(global_stds.get('volume', 1), epsilon)
        ], dtype=torch.float32))

        # 股票参数缓存
        self.stock_param_cache = {}

    def forward(self, features):
        normalized_features = {}
        codes = features['code'].cpu().numpy()

        # 对每个特征进行归一化
        feature_keys = ['open', 'high', 'low', 'close', 'volume']
        for key in feature_keys:
            if key in features:
                # 初始化归一化后的张量
                normalized = torch.zeros_like(features[key])

                for i, code in enumerate(codes):
                    # 获取股票参数
                    if code not in self.stock_param_cache:
                        params = self.rolling_normalizer.get_params(code)
                        self.stock_param_cache[code] = {
                            'means': torch.tensor([
                                params['means'].get('open', self.global_means[0].item()),
                                params['means'].get('high', self.global_means[1].item()),
                                params['means'].get('low', self.global_means[2].item()),
                                params['means'].get('close', self.global_means[3].item()),
                                params['means'].get('volume', self.global_means[4].item())
                            ], device=device),
                            'stds': torch.tensor([
                                max(params['stds'].get('open', self.global_stds[0].item()), self.epsilon),
                                max(params['stds'].get('high', self.global_stds[1].item()), self.epsilon),
                                max(params['stds'].get('low', self.global_stds[2].item()), self.epsilon),
                                max(params['stds'].get('close', self.global_stds[3].item()), self.epsilon),
                                max(params['stds'].get('volume', self.global_stds[4].item()), self.epsilon)
                            ], device=device)
                        }

                    # 应用归一化
                    mean_val = self.stock_param_cache[code]['means'][feature_keys.index(key)]
                    std_val = self.stock_param_cache[code]['stds'][feature_keys.index(key)]

                    normalized[i] = (features[key][i] - mean_val) / (std_val + self.epsilon)

                normalized_features[key] = normalized
            else:
                normalized_features[key] = features[key]

        # 处理其他特征
        for key in features:
            if key not in feature_keys:
                normalized_features[key] = features[key]

        return normalized_features


class TimeFeatureProcessor(nn.Module):
    """处理时间特征的模块（添加了层归一化）"""

    def __init__(self, embedding_dims):
        super().__init__()
        self.embedding_dims = embedding_dims

        # 时间组件嵌入层
        self.year_embed = nn.Embedding(2100 - 2000 + 1, embedding_dims['year'])
        self.month_embed = nn.Embedding(13, embedding_dims['month'])
        self.day_embed = nn.Embedding(32, embedding_dims['day'])
        self.hour_embed = nn.Embedding(24, embedding_dims['hour'])
        self.minute_embed = nn.Embedding(60, embedding_dims['minute'])
        self.dow_embed = nn.Embedding(7, embedding_dims['dow'])

        # 周期特征处理
        self.cyclic_fc = nn.Sequential(
            nn.Linear(8, 16),
            nn.LayerNorm(16),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(16, embedding_dims['cyclic'])
        )

    def forward(self, features):
        # 嵌入时间组件
        embeddings = []
        if 'year' in features:
            embeddings.append(self.year_embed(features['year'] - 2000))
        if 'month' in features:
            embeddings.append(self.month_embed(features['month']))
        if 'day' in features:
            embeddings.append(self.day_embed(features['day']))
        if 'hour' in features:
            embeddings.append(self.hour_embed(features['hour']))
        if 'minute' in features:
            embeddings.append(self.minute_embed(features['minute']))
        if 'day_of_week' in features:
            embeddings.append(self.dow_embed(features['day_of_week']))

        # 处理周期特征
        cyclic_features = []
        cyclic_keys = ['minute_sin', 'minute_cos', 'hour_sin', 'hour_cos',
                       'day_sin', 'day_cos', 'month_sin', 'month_cos']
        for key in cyclic_keys:
            if key in features:
                cyclic_features.append(features[key])

        if cyclic_features:
            cyclic_tensor = torch.stack(cyclic_features, dim=1)
            cyclic_embed = self.cyclic_fc(cyclic_tensor)
            embeddings.append(cyclic_embed)

        # 组合所有时间特征
        return torch.cat(embeddings, dim=1) if embeddings else None


class MultiClassStockModel(nn.Module):
    """多分类股票模型，集成滚动归一化"""

    def __init__(self, num_classes=20, rolling_normalizer=None):
        super().__init__()
        self.num_classes = num_classes

        # 特征归一化层 - 使用滚动归一化
        self.normalizer = FeatureNormalizer(rolling_normalizer)

        # 时间特征处理器
        self.time_processor = TimeFeatureProcessor(
            embedding_dims={
                'year': 4,
                'month': 4,
                'day': 4,
                'hour': 4,
                'minute': 4,
                'dow': 4,
                'cyclic': 8
            }
        )

        # 数值特征处理 (open, high, low, volume)
        self.numeric_fc = nn.Sequential(
            nn.Linear(4, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16)
        )

        # 股票代码嵌入层
        self.stock_embedding = nn.Embedding(1000000, 8)

        # 组合特征处理
        self.combined_fc = nn.Sequential(
            nn.Linear(16 + 8 + 32, 128),  # 数值16 + 股票8 + 时间32
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, num_classes)
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """权重初始化"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)

    def forward(self, features):
        # 特征归一化 - 使用滚动归一化
        features = self.normalizer(features)

        # 处理数值特征
        numeric = torch.stack([
            features['open'],
            features['high'],
            features['low'],
            features['volume']
        ], dim=1)
        numeric_out = self.numeric_fc(numeric)

        # 处理股票代码
        stock_emb = self.stock_embedding(features['code'])

        # 处理时间特征
        time_emb = self.time_processor(features)

        # 组合所有特征
        combined = torch.cat([numeric_out, stock_emb, time_emb], dim=1)

        # 分类预测
        return self.combined_fc(combined)


def move_to_device(data, target_device):
    """将数据转移到指定设备"""
    if isinstance(data, dict):
        return {k: move_to_device(v, target_device) for k, v in data.items()}
    elif isinstance(data, (list, tuple)):
        return type(data)(move_to_device(x, target_device) for x in data)
    elif isinstance(data, torch.Tensor):
        return data.to(target_device)
    return data


if __name__ == '__main__':
    data_generator = DatasetGenerator()

    # 归一化参数缓存路径
    norm_cache_path = "rolling_normalizer.pkl"

    # 尝试加载缓存的归一化器
    if os.path.exists(norm_cache_path):
        print("加载缓存的归一化器...")
        rolling_normalizer = RollingNormalizer.load(norm_cache_path)
    else:
        print("计算滚动归一化参数...")
        rolling_normalizer = RollingNormalizer(window_size=30*240)
        rolling_normalizer.compute_from_dataset(data_generator)
        rolling_normalizer.save(norm_cache_path)
        print("滚动归一化参数计算完成并已缓存")

    # 配置训练参数
    num_epochs = 30
    steps_per_epoch = 10000
    total_steps = num_epochs * steps_per_epoch

    # 使用滚动归一化器初始化模型
    model = MultiClassStockModel(num_classes=22, rolling_normalizer=rolling_normalizer).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(reduction='none')

    # 定义模型需要的特征键
    required_keys = ['open', 'close', 'high', 'low', 'volume', 'code',
                     'year', 'month', 'day', 'hour', 'minute', 'day_of_week',
                     'minute_sin', 'minute_cos', 'hour_sin', 'hour_cos',
                     'day_sin', 'day_cos', 'month_sin', 'month_cos']

    # 获取训练数据加载器
    train_loader = data_generator.input_fn(is_train_set=True)

    for epoch in range(num_epochs):
        for batch_idx, (features, labels, weights) in enumerate(train_loader):
            if batch_idx >= steps_per_epoch:
                break

            current_step = epoch * steps_per_epoch + batch_idx
            progress = current_step / total_steps * 100

            # 精简的设备转移：仅将训练需要的特征和标签转移到GPU
            device_features = {k: features[k].to(device) for k in required_keys}
            device_labels = labels.to(device)
            device_weights = weights.to(device)

            optimizer.zero_grad()

            # 前向传播
            logits = model(device_features)

            # 计算加权损失
            loss_per_sample = criterion(logits, device_labels.long())
            weighted_loss = (loss_per_sample * device_weights).mean()

            # 反向传播
            weighted_loss.backward()
            optimizer.step()

            # 评估指标计算（在CPU上进行）
            with torch.no_grad():
                # 将预测结果移回CPU
                cpu_logits = logits.detach().cpu()
                cpu_labels = labels.cpu().numpy()

                # 获取预测结果
                preds = torch.argmax(cpu_logits, dim=1).numpy()
                probs = torch.softmax(cpu_logits, dim=1).numpy()

                # 计算性能指标
                acc = (preds == cpu_labels).mean()
                try:
                    auc = roc_auc_score(cpu_labels, probs, multi_class='ovr')
                except:
                    auc = float('nan')

                precision = precision_score(cpu_labels, preds, average='macro', zero_division=0)
                recall = recall_score(cpu_labels, preds, average='macro', zero_division=0)
                f1 = 2 * (precision * recall) / (precision + recall + 1e-7)

            # 定期输出日志
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch}/{num_epochs - 1}, "
                      f"Batch {batch_idx}/{steps_per_epoch - 1}, "
                      f"Step {current_step}/{total_steps - 1} ({progress:.1f}%), "
                      f"Loss: {weighted_loss.item():.4f}, "
                      f"Acc: {acc:.4f}, "
                      f"AUC: {auc:.4f}, "
                      f"Precision: {precision:.4f}, "
                      f"Recall: {recall:.4f}, "
                      f"F1: {f1:.4f}")

    # 在训练循环结束后保存模型
    model_path = "stock_model.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'rolling_normalizer_path': norm_cache_path,  # 保存归一化器路径
        'config': {
            'num_classes': 22,
            'embedding_dims': {
                'year': 4,
                'month': 4,
                'day': 4,
                'hour': 4,
                'minute': 4,
                'dow': 4,
                'cyclic': 8
            }
        }
    }, model_path)
    print(f"模型已保存至 {model_path}")