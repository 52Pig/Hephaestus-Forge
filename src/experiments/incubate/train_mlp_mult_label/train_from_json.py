import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
import matplotlib.pyplot as plt
from tqdm import tqdm
import time


"""
该脚本会有内存占用过高的情况，慎用！
"""


# 设置随机种子以确保可重复性
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed()

# 设备配置 (使用GPU如果可用)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class StockDataset(Dataset):
    """金融时间序列数据集加载器"""

    def __init__(self, data_dir, sequence_length=60, num_classes=20):
        """
        :param data_dir: 包含处理后的JSON文件的目录
        :param sequence_length: 输入序列长度（分钟）
        :param num_classes: 分类类别数
        """
        self.sequence_length = sequence_length
        self.num_classes = num_classes
        self.data = []
        self.labels = []

        # 收集所有JSON文件
        files = [f for f in os.listdir(data_dir) if f.endswith('.json')]

        # 加载和处理数据
        for file in tqdm(files, desc="Loading data files"):
            with open(os.path.join(data_dir, file), 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        stock_key = list(data.keys())[0]
                        stock_data = data[stock_key]

                        # 提取分钟数据
                        minutes = stock_data['d']
                        if len(minutes) < sequence_length + 1:  # 确保有足够的数据点
                            continue

                        # 转换为NumPy数组
                        minute_array = np.array(minutes, dtype=np.float32)

                        # 提取特征和标签
                        # 特征: [1:11] 共10个特征 (开盘价, 收盘价, 最高价, 最低价, 成交量, 成交额, 振幅, 涨跌幅, 涨跌额, 换手率)
                        features = minute_array[:, 1:11]

                        # 标签: [11] (分类标签)
                        labels = minute_array[:, 11].astype(int)

                        # 将标签转换为0-19的整数 (原始标签为-9到10)
                        labels += 9  # 映射到0-19

                        # 创建序列
                        for i in range(len(features) - sequence_length):
                            seq_features = features[i:i + sequence_length]
                            seq_label = labels[i + sequence_length]  # 使用序列结束时的标签

                            self.data.append(seq_features)
                            self.labels.append(seq_label)

                    except Exception as e:
                        print(f"Error processing line in {file}: {e}")

        print(f"Loaded {len(self.data)} sequences")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        features = self.data[idx]
        label = self.labels[idx]

        # 转换为PyTorch张量
        features = torch.tensor(features, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.long)

        return features, label


class LSTMModel(nn.Module):
    """LSTM时间序列分类模型"""

    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.3):
        """
        :param input_size: 输入特征维度 (10)
        :param hidden_size: LSTM隐藏层大小
        :param num_layers: LSTM层数
        :param num_classes: 分类类别数 (20)
        :param dropout: Dropout概率
        """
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM层
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)

        # 注意力层
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1))

        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes))

    def forward(self, x):
        # 初始化隐藏状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)

        # LSTM前向传播
        out, _ = self.lstm(x, (h0, c0))  # out: (batch_size, seq_length, hidden_size)

        # 注意力机制
        attention_weights = torch.softmax(self.attention(out), dim=1)
        context_vector = torch.sum(attention_weights * out, dim=1)

        # 分类
        out = self.fc(context_vector)
        return out


class TransformerModel(nn.Module):
    """Transformer时间序列分类模型"""

    def __init__(self, input_size, num_classes, d_model=128, nhead=4, num_layers=3, dropout=0.3):
        """
        :param input_size: 输入特征维度 (10)
        :param num_classes: 分类类别数 (20)
        :param d_model: Transformer模型维度
        :param nhead: 多头注意力头数
        :param num_layers: Transformer编码器层数
        :param dropout: Dropout概率
        """
        super(TransformerModel, self).__init__()
        self.d_model = d_model

        # 输入嵌入层
        self.input_embedding = nn.Linear(input_size, d_model)

        # 位置编码
        self.positional_encoding = PositionalEncoding(d_model, dropout)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes))

    def forward(self, x):
        # 输入嵌入
        x = self.input_embedding(x)  # (batch_size, seq_len, d_model)

        # 位置编码
        x = self.positional_encoding(x)

        # Transformer要求序列维度在前 (seq_len, batch_size, d_model)
        x = x.permute(1, 0, 2)

        # Transformer编码
        x = self.transformer_encoder(x)

        # 取序列最后一个时间步
        x = x[-1, :, :]

        # 分类
        x = self.classifier(x)
        return x


class PositionalEncoding(nn.Module):
    """位置编码层"""

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(1), :]
        return self.dropout(x)


def train_model(model, dataloaders, criterion, optimizer, num_epochs=50, patience=5):
    """训练模型"""
    since = time.time()
    best_model_wts = model.state_dict()
    best_acc = 0.0
    best_epoch = 0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    # 提前停止计数器
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch + 1}/{num_epochs}')
        print('-' * 10)

        # 每个epoch都有训练和验证阶段
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # 训练模式
            else:
                model.eval()  # 验证模式

            running_loss = 0.0
            running_corrects = 0
            all_labels = []
            all_preds = []
            all_probs = []

            # 遍历数据
            for inputs, labels in tqdm(dataloaders[phase], desc=f'{phase.capitalize()} Epoch {epoch + 1}'):
                inputs = inputs.to(device)
                labels = labels.to(device)

                # 梯度清零
                optimizer.zero_grad()

                # 前向传播
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # 反向传播 + 优化 (仅在训练阶段)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # 统计
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

                # 收集预测结果用于计算指标
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(torch.softmax(outputs, dim=1).cpu().detach().numpy())

            # 计算epoch指标
            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

            # 计算额外指标
            epoch_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
            epoch_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
            epoch_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

            # 计算AUC (多分类)
            try:
                epoch_auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
            except Exception as e:
                print(f"Error calculating AUC: {e}")
                epoch_auc = 0.0

            # 保存历史记录
            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.cpu().numpy())
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.cpu().numpy())

            print(f'{phase.capitalize()} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} '
                  f'Precision: {epoch_precision:.4f} Recall: {epoch_recall:.4f} '
                  f'F1: {epoch_f1:.4f} AUC: {epoch_auc:.4f}')

            # 深拷贝模型 (如果验证精度提高)
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_epoch = epoch
                best_model_wts = model.state_dict().copy()
                epochs_no_improve = 0
            elif phase == 'val':
                epochs_no_improve += 1

        # 提前停止检查
        if epochs_no_improve >= patience:
            print(f'Early stopping triggered after {epoch + 1} epochs')
            break

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:.4f} at epoch {best_epoch + 1}')

    # 加载最佳模型权重
    model.load_state_dict(best_model_wts)
    return model, history


def evaluate_model(model, dataloader):
    """评估模型性能"""
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc='Evaluating'):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(torch.softmax(outputs, dim=1).cpu().numpy())

    # 计算指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    try:
        auc = roc_auc_score(all_labels, all_probs, multi_class='ovr', average='macro')
    except Exception as e:
        print(f"Error calculating AUC: {e}")
        auc = 0.0

    # 分类报告
    class_report = classification_report(all_labels, all_preds, target_names=[str(i) for i in range(20)])

    # 混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)

    print(f'Accuracy: {accuracy:.4f}')
    print(f'Precision (macro): {precision:.4f}')
    print(f'Recall (macro): {recall:.4f}')
    print(f'F1 Score (macro): {f1:.4f}')
    print(f'AUC (macro): {auc:.4f}')
    print('\nClassification Report:')
    print(class_report)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'confusion_matrix': cm,
        'classification_report': class_report
    }


def plot_history(history):
    """绘制训练历史"""
    plt.figure(figsize=(15, 5))

    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # 准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()


def main():
    # 配置参数
    config = {
        'data_dir': 'D:/tool/dataset/train_data_test',  # 处理后的数据目录
        'sequence_length': 60,  # 输入序列长度 (分钟)
        'num_classes': 20,  # 分类类别数 (-9到10 -> 20类)
        'batch_size': 128,  # 批大小
        'num_epochs': 50,  # 训练轮数
        'patience': 7,  # 提前停止耐心值
        'learning_rate': 0.001,  # 学习率
        'hidden_size': 128,  # LSTM隐藏层大小
        'num_layers': 2,  # LSTM层数
        'dropout': 0.3,  # Dropout概率
        'model_type': 'lstm'  # 模型类型: 'lstm' 或 'transformer'
    }

    # 创建数据集
    print("Creating dataset...")
    dataset = StockDataset(
        config['data_dir'],
        sequence_length=config['sequence_length'],
        num_classes=config['num_classes']
    )

    # 划分数据集: 80% 训练, 10% 验证, 10% 测试
    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )

    print(f"Dataset sizes: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4)

    dataloaders = {
        'train': train_loader,
        'val': val_loader
    }

    # 创建模型
    input_size = 10  # 特征数量 (开盘价, 收盘价, 最高价, 最低价, 成交量, 成交额, 振幅, 涨跌幅, 涨跌额, 换手率)

    if config['model_type'] == 'lstm':
        model = LSTMModel(
            input_size=input_size,
            hidden_size=config['hidden_size'],
            num_layers=config['num_layers'],
            num_classes=config['num_classes'],
            dropout=config['dropout']
        )
    elif config['model_type'] == 'transformer':
        model = TransformerModel(
            input_size=input_size,
            num_classes=config['num_classes'],
            dropout=config['dropout']
        )
    else:
        raise ValueError(f"Unknown model type: {config['model_type']}")

    model = model.to(device)
    print(f"Model created: {config['model_type']}")
    print(f"Model structure:\n{model}")

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])

    # 训练模型
    print("Starting training...")
    model, history = train_model(
        model,
        dataloaders,
        criterion,
        optimizer,
        num_epochs=config['num_epochs'],
        patience=config['patience']
    )

    # 绘制训练历史
    plot_history(history)

    # 评估测试集
    print("\nEvaluating on test set...")
    test_results = evaluate_model(model, test_loader)

    # 保存模型
    torch.save(model.state_dict(), 'stock_classification_model.pth')
    print("Model saved to stock_classification_model.pth")

    # 保存评估结果
    with open('evaluation_results.txt', 'w') as f:
        f.write(f"Accuracy: {test_results['accuracy']:.4f}\n")
        f.write(f"Precision (macro): {test_results['precision']:.4f}\n")
        f.write(f"Recall (macro): {test_results['recall']:.4f}\n")
        f.write(f"F1 Score (macro): {test_results['f1']:.4f}\n")
        f.write(f"AUC (macro): {test_results['auc']:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(test_results['classification_report'])

    print("Evaluation results saved to evaluation_results.txt")


if __name__ == "__main__":
    main()