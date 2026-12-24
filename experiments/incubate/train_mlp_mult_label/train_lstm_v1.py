import re
import glob
import torch
import random

import torch.optim as optim


from datetime import datetime
from torch.utils.data import IterableDataset, DataLoader
from torch import nn
from read_csv import DatasetGenerator




class MultiClassStockModel(nn.Module):
    """多分类股票模型，支持时序特征和注意力机制"""

    def __init__(self, num_classes=20, seq_length=10):
        super().__init__()
        self.num_classes = num_classes
        self.seq_length = seq_length

        # 数值特征处理 (open, high, low, volume)
        self.numeric_fc = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        # 股票代码嵌入层
        self.stock_embedding = nn.Embedding(1000000, 8)

        # 时间特征嵌入层
        self.time_embedding = nn.Embedding(24 * 60, 6)  # 分钟级时间嵌入

        # LSTM时序处理层
        self.lstm = nn.LSTM(
            input_size=16 + 8 + 6,  # 数值特征 + 股票嵌入 + 时间嵌入
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.3
        )

        # 注意力机制
        self.attention = nn.Sequential(
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, 1))

        # 分类输出层
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes))

    def forward(self, features):
        # 处理数值特征 [batch_size, seq_len, 4]
        numeric = torch.stack([
            features['open'],
            features['high'],
            features['low'],
            features['volume']
        ], dim=-1)
        numeric_out = self.numeric_fc(numeric)

        # 股票代码嵌入 [batch_size, seq_len, 8]
        stock_emb = self.stock_embedding(features['code'])

        # 时间特征处理 (假设有time_feature字段)
        time_emb = self.time_embedding(features['time_feature'])

        # 拼接所有特征 [batch_size, seq_len, 16+8+6]
        combined = torch.cat([numeric_out, stock_emb, time_emb], dim=-1)

        # LSTM处理 [batch_size, seq_len, hidden_size]
        lstm_out, _ = self.lstm(combined)

        # 注意力机制 [batch_size, seq_len, 1]
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)

        # 分类预测
        return self.classifier(context)


# 修改训练循环
if __name__ == '__main__':
    data_generator = DatasetGenerator()
    train_loader = data_generator.input_fn(is_train_set=True)

    # 多分类模型
    model = MultiClassStockModel(num_classes=20, seq_length=10)
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 带权重的交叉熵损失
    criterion = nn.CrossEntropyLoss(reduction='none')

    for epoch in range(3):
        for batch_idx, (features, labels, weights) in enumerate(train_loader):
            optimizer.zero_grad()

            # 前向传播
            logits = model(features)

            # 计算加权损失
            loss_per_sample = criterion(logits, labels.long())
            weighted_loss = (loss_per_sample * weights).mean()

            # 反向传播
            weighted_loss.backward()
            optimizer.step()

            # 计算准确率
            with torch.no_grad():
                preds = torch.argmax(logits, dim=1)
                acc = (preds == labels).float().mean()

            if batch_idx % 100 == 0:
                print(f"Epoch {epoch}, Batch {batch_idx}, "
                      f"Loss: {weighted_loss.item():.4f}, "
                      f"Acc: {acc.item():.4f}")