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




class TimeFeatureProcessor(nn.Module):
    """处理时间特征的模块"""

    def __init__(self, embedding_dims):
        super().__init__()
        self.embedding_dims = embedding_dims

        # 时间组件嵌入层
        self.year_embed = nn.Embedding(2100 - 2000 + 1, embedding_dims['year'])  # 2000-2100
        self.month_embed = nn.Embedding(13, embedding_dims['month'])  # 1-12
        self.day_embed = nn.Embedding(32, embedding_dims['day'])  # 1-31
        self.hour_embed = nn.Embedding(24, embedding_dims['hour'])
        self.minute_embed = nn.Embedding(60, embedding_dims['minute'])
        self.dow_embed = nn.Embedding(7, embedding_dims['dow'])  # day of week

        # 周期特征处理
        self.cyclic_fc = nn.Sequential(
            nn.Linear(8, 16),  # 8个周期特征
            nn.ReLU(),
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

    def __init__(self, num_classes=20):
        super().__init__()
        self.num_classes = num_classes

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
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # 股票代码嵌入层
        self.stock_embedding = nn.Embedding(1000000, 8)

        # 组合特征处理
        self.combined_fc = nn.Sequential(
            nn.Linear(16 + 8 + 32, 64),  # 数值16 + 股票8 + 时间32
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, features):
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


if __name__ == '__main__':
    data_generator = DatasetGenerator()
    train_loader = data_generator.input_fn(is_train_set=True)

    # 配置训练参数
    num_epochs = 3
    steps_per_epoch = 1000  # 假设每个epoch有1000个batch
    total_steps = num_epochs * steps_per_epoch

    # 多分类模型,0到20总共21个label
    model = MultiClassStockModel(num_classes=22).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 带权重的交叉熵损失
    criterion = nn.CrossEntropyLoss(reduction='none')

    # 定义模型需要的特征键
    required_keys = ['open', 'high', 'low', 'volume',
                     'code',
                     'year', 'month', 'day', 'hour', 'minute', 'day_of_week',
                     'minute_sin', 'minute_cos', 'hour_sin', 'hour_cos',
                     'day_sin', 'day_cos', 'month_sin', 'month_cos']

    for epoch in range(num_epochs):
        for batch_idx, (features, labels, weights) in enumerate(train_loader):
            if batch_idx >= steps_per_epoch:
                break
            current_step = epoch * steps_per_epoch + batch_idx
            progress = current_step / total_steps * 100

            # 将特征字典中的每个张量移动到设备上
            device_features = {}
            for key in required_keys:
                if key in features:
                    value = features[key]

                    # 如果值是张量，直接移动到设备
                    if isinstance(value, torch.Tensor):
                        device_features[key] = value.to(device)

                    # 如果值是列表，转换为张量后移动到设备
                    elif isinstance(value, list):
                        # 根据特征类型确定dtype
                        if key in ['open', 'high', 'low', 'volume',
                                   'minute_sin', 'minute_cos', 'hour_sin', 'hour_cos',
                                   'day_sin', 'day_cos', 'month_sin', 'month_cos']:
                            tensor = torch.tensor(value, dtype=torch.float32).to(device)
                        elif key in ['code', 'year', 'month', 'day', 'hour', 'minute', 'day_of_week']:
                            tensor = torch.tensor(value, dtype=torch.int32).to(device)
                        else:
                            # 对于其他特征，尝试转换为浮点数
                            try:
                                tensor = torch.tensor(value, dtype=torch.float32).to(device)
                            except:
                                # 如果转换失败，跳过该特征
                                continue
                        device_features[key] = tensor

            # 将标签和权重移动到设备上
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

            # 计算性能指标
            with torch.no_grad():
                # 获取预测结果
                preds = torch.argmax(logits, dim=1)
                probs = torch.softmax(logits, dim=1)

                # 计算准确率
                acc = (preds == device_labels.long()).float().mean()

                # 转换到CPU用于sklearn计算
                labels_cpu = device_labels.cpu().numpy()
                preds_cpu = preds.cpu().numpy()
                probs_cpu = probs.cpu().numpy()

                # 计算AUC (使用One-vs-Rest策略)
                try:
                    auc = roc_auc_score(labels_cpu, probs_cpu, multi_class='ovr')
                except ValueError:
                    auc = float('nan')  # 处理AUC计算错误

                # 计算精确率和召回率 (宏平均)
                precision = precision_score(labels_cpu, preds_cpu, average='macro', zero_division=0)
                recall = recall_score(labels_cpu, preds_cpu, average='macro', zero_division=0)

                # 计算F1分数
                f1 = 2 * (precision * recall) / (precision + recall + 1e-7)

                # 定期输出日志
            if batch_idx % 100 == 0:
                print(f"Epoch {epoch}/{num_epochs - 1}, "
                      f"Batch {batch_idx}/{steps_per_epoch - 1}, "
                      f"Step {current_step}/{total_steps - 1} ({progress:.1f}%), "
                      f"Loss: {weighted_loss.item():.4f}, "
                      f"Acc: {acc.item():.4f}, "
                      f"AUC: {auc:.4f}, "
                      f"Precision: {precision:.4f}, "
                      f"Recall: {recall:.4f}, "
                      f"F1: {f1:.4f}")