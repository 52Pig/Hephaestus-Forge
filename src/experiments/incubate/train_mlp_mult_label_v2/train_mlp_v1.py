import re
import glob
import time
import torch
import numpy as np
from collections import defaultdict, deque
import os
import pickle

from sklearn.utils.multiclass import class_distribution

# 确定可用设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"使用设备: {device}")

import random
import math
from datetime import datetime
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from torch import nn
import torch.optim as optim
from torch.functional import F
from incubate.train_mlp_mult_label_v2.read_dataset import DatasetGenerator, StockIterableDataset, collate_fn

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
                batch_size=4096,
                num_workers=8,  # 单进程以避免问题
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
        # 使用转换后的特征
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

    def __init__(self, num_classes=21, rolling_normalizer=None):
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
            nn.Linear(16 + 8 + 32, 256),  # 数值16 + 股票8 + 时间32
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, num_classes)
        )
        #
        # # 初始化权重
        # self._init_weights()
        # 添加权重初始化
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """改进的权重初始化"""
        if isinstance(module, nn.Linear):
            # 输出层使用更小的初始化范围
            # if module is self.fusion_classifier[-1]:
            #     nn.init.normal_(module.weight, mean=0, std=0.01)
            #     if module.bias is not None:
            #         nn.init.constant_(module.bias, 0)
            # else:
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LSTM):
            for name, param in module.named_parameters():
                if 'weight_ih' in name:
                    nn.init.xavier_uniform_(param)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param)
                elif 'bias' in name:
                    nn.init.constant_(param, 0)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    # def _init_weights(self):
    #     """权重初始化"""
    #     for module in self.modules():
    #         if isinstance(module, nn.Linear):
    #             nn.init.xavier_normal_(module.weight)
    #             if module.bias is not None:
    #                 nn.init.constant_(module.bias, 0)
    #         elif isinstance(module, nn.Embedding):
    #             nn.init.normal_(module.weight, mean=0, std=0.02)
    #         elif isinstance(module, nn.LayerNorm):
    #             nn.init.constant_(module.bias, 0)
    #             nn.init.constant_(module.weight, 1.0)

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


def safe_auc(y_true, y_prob, n_classes):
    """健壮的多类别AUC计算，处理类别不平衡问题"""
    # 收集所有可计算的类别AUC
    auc_scores = []

    for cls in range(n_classes):
        # 创建二分类标签
        binary_labels = (y_true == cls).astype(int)
        positive_count = binary_labels.sum()
        negative_count = len(binary_labels) - positive_count

        # 跳过无效类别
        if cls == 0:  # 假设0是无效类别
            continue

        # 检查是否可计算AUC
        if positive_count > 0 and negative_count > 0:
            try:
                auc_cls = roc_auc_score(binary_labels, y_prob[:, cls])
                auc_scores.append(auc_cls)
            except:
                pass

    # 计算宏平均AUC
    if auc_scores:
        return np.mean(auc_scores)

    # 备选方案：当所有类别都不可计算时
    if len(y_true) > 0:
        # 尝试计算整个预测的AUC（忽略类别）
        try:
            return roc_auc_score(y_true, y_prob, multi_class='ovo')
        except:
            pass

    return float('nan')

# 自定义损失函数 - 结合权重和Focal Loss
class CustomWeightedFocalLoss(nn.Module):
    def __init__(self, class_weights, invalid_class=0, gamma=2.0):
        super().__init__()
        # 将类别权重转换为张量
        # self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        self.register_buffer("class_weights", class_weights.detach().clone())
        self.invalid_class = invalid_class
        self.gamma = gamma  # 聚焦参数

    def forward(self, logits, labels, sample_weights=None):
        # 创建掩码：排除无效类别0
        valid_mask = (labels != self.invalid_class)

        # 如果没有有效样本，返回0损失
        if not valid_mask.any():
            return torch.tensor(0.0, device=logits.device, requires_grad=True)

        # 只处理有效样本
        valid_logits = logits[valid_mask]
        valid_labels = labels[valid_mask]

        # 计算交叉熵损失（不带权重）
        ce_loss = F.cross_entropy(
            valid_logits, valid_labels,
            reduction='none'
        )

        # 获取预测概率
        probs = F.softmax(valid_logits, dim=1)
        pt = probs.gather(1, valid_labels.view(-1, 1)).squeeze()

        # 计算Focal Loss调制因子
        focal_factor = (1 - pt) ** self.gamma

        # 应用类别权重
        # weights = self.class_weights[valid_labels].to(logits.device)
        weights = self.class_weights[valid_labels]  # 已经在同一个设备上
        weighted_loss = ce_loss * focal_factor * weights

        # 应用样本权重（如果提供）
        if sample_weights is not None:
            valid_sample_weights = sample_weights[valid_mask]
            weighted_loss = weighted_loss * valid_sample_weights

        # 返回平均损失
        return weighted_loss.mean()



if __name__ == '__main__':
    data_generator = DatasetGenerator(shuffle_buffer_size=50000)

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
    num_epochs = 300
    steps_per_epoch = 50
    total_steps = num_epochs * steps_per_epoch
    save_interval = 1000
    learning_rate = 0.001

    # 使用滚动归一化器初始化模型
    model = MultiClassStockModel(num_classes=21, rolling_normalizer=rolling_normalizer).to(device)
    # 计算类别权重
    print("计算类别权重...")
    label_counts = np.zeros(21)
    temp_loader = data_generator.input_fn(is_train_set=True)

    # 只遍历部分数据以加快计算
    # for i, (_, labels, _) in enumerate(temp_loader):
    #     if i > 50:  # 只取前50个批次
    #         break
    #     labels = labels.cpu().numpy()
    #     for i in range(21):
    #         label_counts[i] += (labels == i).sum()
    class_distribution_file = 'class_distribution_report.txt'

    for i, line in enumerate(open(class_distribution_file)):
        if i <= 3:
            continue
        line = line.rstrip('\n')
        lines = line.split('|')
        if len(lines) < 2:
            continue
        num = int(lines[1].strip())
        ind = int(lines[0].split(' ')[1])
        # if ind == 0:
        #     num = 100000000

        label_counts[ind] = num
    # print(label_counts)

    # 避免除以零
    label_counts = np.maximum(label_counts , 1)
    class_weights = 1.0 / np.sqrt(label_counts )  # 使用平方根减轻不平衡影响
    class_weights[0] = 0.00001

    class_weights = class_weights / class_weights.sum()
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)
    # print("\n类别权重分布:")
    # for class_idx, weight in enumerate(class_weights.cpu().numpy()):
    #     print(f"  类别 {class_idx:2d}: 权重 = {weight:.6f} (样本数 = {int(label_counts [class_idx])})")

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    # criterion = nn.CrossEntropyLoss(reduction='none', weight=class_weights)
    # 创建自定义损失函数
    criterion = CustomWeightedFocalLoss(
        class_weights=class_weights,
        invalid_class=0,
        gamma=1.5  # 中等聚焦强度
    ).to(device)

    # 定义模型需要的特征键
    required_keys = ['open', 'close', 'high', 'low', 'volume', 'code',
                     'year', 'month', 'day', 'hour', 'minute', 'day_of_week',
                     'minute_sin', 'minute_cos', 'hour_sin', 'hour_cos',
                     'day_sin', 'day_cos', 'month_sin', 'month_cos']

    # 获取训练数据加载器
    # train_loader = data_generator.input_fn(is_train_set=True)
    start_time = time.time()
    for epoch in range(num_epochs):
        train_loader = data_generator.input_fn(is_train_set=True)
        train_iter = iter(train_loader)
        for batch_idx in range(steps_per_epoch):
            try:
                # 获取下一个批次
                features, labels, weights = next(train_iter)
            except StopIteration:
                # 数据集耗尽时重新初始化
                train_loader = data_generator.input_fn(is_train_set=True)
                train_iter = iter(train_loader)
                features, labels, weights = next(train_iter)

            current_step = epoch * steps_per_epoch + batch_idx
            progress = current_step / total_steps * 100
            batch_start = time.time()
            #
            device_features = {k: features[k].to(device) for k in required_keys}
            device_labels = labels.to(device).long()
            device_weights = weights.to(device)

            optimizer.zero_grad()
        # for batch_idx, (features, labels, weights) in enumerate(train_loader):
        #     if batch_idx >= steps_per_epoch:
        #         break
        #
        #     current_step = epoch * steps_per_epoch + batch_idx
        #     progress = current_step / total_steps * 100



            # 前向传播
            logits = model(device_features)

            # 计算加权损失
            loss_per_sample = criterion(logits, device_labels)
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
                auc = safe_auc(cpu_labels, probs, n_classes=21)
                # 只计算存在的类别
                unique_labels = np.unique(cpu_labels)
                precision = precision_score(
                    cpu_labels, preds,
                    average='macro',
                    labels=unique_labels,
                    zero_division=0
                )
                recall = recall_score(
                    cpu_labels, preds,
                    average='macro',
                    labels=unique_labels,
                    zero_division=0
                )
                f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
            # 计算批次耗时
            batch_time = time.time() - batch_start
            samples_per_sec = features['code'].size(0) / batch_time
            # 定期输出日志
            if batch_idx % 10 == 0:
                current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"[{current_time}] Epoch {epoch}/{num_epochs - 1}, "
                      f"Batch {batch_idx}/{steps_per_epoch - 1}, "
                      f"Step {current_step}/{total_steps - 1} ({progress:.1f}%), "
                      f"Loss: {weighted_loss.item():.4f}, "
                      f"Acc: {acc:.4f}, "
                      f"AUC: {auc:.4f}, "
                      f"Precision: {precision:.4f}, "
                      f"Recall: {recall:.4f}, "
                      f"F1: {f1:.4f}, "
                      f"Speed: {samples_per_sec:.1f} samples/sec")

                # if batch_idx % 500000 == 0:
                #     label_counts = np.bincount(cpu_labels.astype(int), minlength=21)
                #     pred_counts = np.bincount(preds.astype(int), minlength=21)
                #     print(f"标签分布: {label_counts}")
                #     print(f"预测分布: {pred_counts}")
                #     print(f"概率范围: min={probs.min():.4f}, max={probs.max():.4f}")


            # 定期保存模型
            if current_step % save_interval == 0:
                model_path = f"saved_models/stock_model_step_{current_step}.pth"
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'epoch': epoch,
                    'step': current_step,
                    'loss': weighted_loss.item(),
                    'rolling_normalizer_path': norm_cache_path,
                    'config': {
                        'num_classes': 21,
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
                # print(f"模型已保存至 {model_path}")

    # 在训练循环结束后保存模型
    final_model_path = "saved_models/stock_model_finalv2.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': num_epochs,
        'step': total_steps,
        'rolling_normalizer_path': norm_cache_path,
        'config': {
            'num_classes': 21,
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
    }, final_model_path)
    print(f"最终模型已保存至 {final_model_path}")