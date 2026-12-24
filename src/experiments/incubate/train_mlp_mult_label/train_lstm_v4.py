import re
import glob
import torch

# 确定可用设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

import random
import math
from datetime import datetime
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from torch import nn
import torch.optim as optim
from read_csv import DatasetGenerator


class FeatureNormalizer(nn.Module):
    """数值特征归一化层"""

    def __init__(self, means, stds, epsilon=1e-7):
        super().__init__()
        self.epsilon = epsilon
        self.means = means
        self.stds = stds

    def forward(self, features):
        normalized_features = {}
        for key in features:
            if key in self.means and key in self.stds:
                # 获取当前特征的均值和标准差
                mean = self.means[key]
                std = self.stds[key] + self.epsilon

                # 将均值和标准差转换为与输入相同设备和类型的张量
                if isinstance(features[key], torch.Tensor):
                    mean_tensor = torch.tensor(mean,
                                               dtype=features[key].dtype,
                                               device=features[key].device)
                    std_tensor = torch.tensor(std,
                                              dtype=features[key].dtype,
                                              device=features[key].device)
                    normalized_features[key] = (features[key] - mean_tensor) / std_tensor
                else:
                    # 如果不是张量，直接进行数值计算
                    normalized_features[key] = (features[key] - mean) / std
            else:
                # 不需要归一化的特征直接保留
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
    """多分类股票模型，集成时间特征处理"""

    def __init__(self, num_classes=20, norm_stats=None):
        super().__init__()
        self.num_classes = num_classes

        # 特征归一化层
        self.normalizer = FeatureNormalizer(
            means=norm_stats['means'] if norm_stats else {
                'open': 100.0, 'high': 100.0, 'low': 100.0, 'volume': 1e6
            },
            stds=norm_stats['stds'] if norm_stats else {
                'open': 50.0, 'high': 50.0, 'low': 50.0, 'volume': 5e5
            }
        )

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
        # 特征归一化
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
    train_loader = data_generator.input_fn(is_train_set=True)

    # 计算归一化统计数据
    norm_stats = {
        'means': {'open': 100.0, 'high': 101.0, 'low': 99.0, 'volume': 1.2e6},
        'stds': {'open': 20.0, 'high': 21.0, 'low': 19.0, 'volume': 8e5}
    }


    # 配置训练参数
    num_epochs = 3
    steps_per_epoch = 1000
    total_steps = num_epochs * steps_per_epoch

    model = MultiClassStockModel(num_classes=22, norm_stats=norm_stats).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss(reduction='none')

    # 定义模型需要的特征键
    required_keys = ['open', 'high', 'low', 'volume', 'code',
                     'year', 'month', 'day', 'hour', 'minute', 'day_of_week',
                     'minute_sin', 'minute_cos', 'hour_sin', 'hour_cos',
                     'day_sin', 'day_cos', 'month_sin', 'month_cos']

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
    # 保存模型时包含归一化统计数据
    model_path = "stock_model.pth"
    torch.save({
        'model_state_dict': model.state_dict(),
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
            },
            'norm_stats': norm_stats  # 保存归一化参数
        }
    }, model_path)
    print(f"模型已保存至 {model_path}")


