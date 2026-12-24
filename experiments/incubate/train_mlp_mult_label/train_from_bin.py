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
import gc
from collections import defaultdict
import struct
import io
import pickle


"""
该脚本先将原始训练文件转成pytorch可用的二进制索引文件，加快磁盘读写，但内存占用也很高，慎用！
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


def preprocess_to_binary(source_dir, dest_file, sequence_length=60):
    """预处理数据为二进制格式"""
    print(f"Preprocessing data to binary format: {dest_file}")
    total_sequences = 0
    invalid_samples = 0

    with open(dest_file, 'wb') as out_f:
        # 收集所有JSON文件
        files = [f for f in os.listdir(source_dir) if f.endswith('.json')]

        for file in tqdm(files, desc="Processing files"):
            file_path = os.path.join(source_dir, file)
            with open(file_path, 'r', encoding='utf-8') as in_f:
                for line in in_f:
                    try:
                        data = json.loads(line.strip())
                        stock_key = list(data.keys())[0]
                        stock_data = data[stock_key]
                        minutes = stock_data['d']
                        num_minutes = len(minutes)

                        # 检查是否有足够的分钟数据
                        if num_minutes < sequence_length + 1:
                            continue

                        # 转换为NumPy数组
                        minute_array = np.array(minutes, dtype=np.float32)

                        # 提取序列
                        for i in range(num_minutes - sequence_length):
                            # 提取特征和标签
                            features = minute_array[i:i + sequence_length, 1:11]
                            label = minute_array[i + sequence_length, 11].astype(int)

                            # 检查标签是否在有效范围内
                            if not (-9 <= label <= 10):
                                invalid_samples += 1
                                continue

                            # 映射标签到0-19
                            label += 9

                            # 序列化样本
                            sample = (features, label)
                            serialized = pickle.dumps(sample)

                            # 写入大小和数据
                            out_f.write(struct.pack('Q', len(serialized)))
                            out_f.write(serialized)
                            total_sequences += 1

                    except Exception as e:
                        print(f"Error processing line in {file}: {e}")

    print(f"Preprocessing complete. Total sequences: {total_sequences}, Invalid samples: {invalid_samples}")
    return total_sequences


class BinaryStockDataset(Dataset):
    """高效加载预处理后的二进制数据集"""

    def __init__(self, binary_file):
        """
        :param binary_file: 预处理后的二进制文件路径
        """
        self.binary_file = binary_file
        self.index = self._build_index()

    def _build_index(self):
        """构建文件索引"""
        index = []
        with open(self.binary_file, 'rb') as f:
            while True:
                pos = f.tell()
                try:
                    # 读取样本大小
                    size_bytes = f.read(8)
                    if not size_bytes:
                        break
                    size = struct.unpack('Q', size_bytes)[0]

                    # 跳过样本数据
                    f.seek(size, os.SEEK_CUR)
                    index.append(pos)
                except Exception as e:
                    print(f"Error building index: {e}")
                    break
        print(f"Built index with {len(index)} samples")
        return index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        pos = self.index[idx]
        with open(self.binary_file, 'rb') as f:
            f.seek(pos)

            # 读取样本大小
            size = struct.unpack('Q', f.read(8))[0]

            # 读取样本数据
            data = f.read(size)

            # 反序列化
            features, label = pickle.loads(data)

            # 转换为PyTorch张量
            features = torch.tensor(features, dtype=torch.float32)
            label = torch.tensor(label, dtype=torch.long)

            return features, label


class MemoryEfficientLSTMModel(nn.Module):
    """内存优化的LSTM模型"""

    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.3):
        super(MemoryEfficientLSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM层
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0)

        # 更轻量级的注意力层
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1))

        # 更紧凑的全连接层
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes))

    def forward(self, x):
        # 初始化隐藏状态
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(device)

        # LSTM前向传播
        out, _ = self.lstm(x, (h0, c0))

        # 注意力机制
        attention_weights = torch.softmax(self.attention(out), dim=1)
        context_vector = torch.sum(attention_weights * out, dim=1)

        # 分类
        return self.fc(context_vector)


def train_model(model, dataloaders, criterion, optimizer, num_epochs=50, patience=5, log_interval=100):
    """内存优化的训练函数，增加每N步日志输出"""
    since = time.time()
    best_model_wts = model.state_dict()
    best_acc = 0.0
    best_epoch = 0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    epochs_no_improve = 0
    start_time = time.time()
    step_count = 0  # 全局步数计数器

    for epoch in range(num_epochs):
        print(f'Epoch {epoch + 1}/{num_epochs}')
        print('-' * 10)

        # 每个epoch重置步数计数器和时间
        epoch_start_time = time.time()
        epoch_step_count = 0

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0
            total_samples = 0
            all_labels = []  # 收集标签用于AUC计算
            all_probs = []  # 收集预测概率用于AUC计算

            # 添加内存监控
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 使用enumerate获取批次索引
            for batch_idx, (inputs, labels) in enumerate(tqdm(dataloaders[phase],
                                                              desc=f'{phase.capitalize()} Epoch {epoch + 1}')):
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                        # 每N个训练步输出日志
                        step_count += 1
                        epoch_step_count += 1

                        if step_count % log_interval == 0:
                            # 计算准确率
                            batch_acc = accuracy_score(labels.cpu().numpy(), preds.cpu().numpy())

                            # 计算AUC (多分类)
                            try:
                                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                                batch_auc = roc_auc_score(labels.cpu().numpy(), probs,
                                                          multi_class='ovr', average='macro')
                            except:
                                batch_auc = 0.0  # 如果计算失败

                            # 计算耗时
                            elapsed_time = time.time() - start_time

                            print(f"[Step {step_count}] Epoch {epoch + 1}/{num_epochs}, "
                                  f"Batch {batch_idx + 1}/{len(dataloaders[phase])}, "
                                  f"Time: {elapsed_time:.2f}s, "
                                  f"Acc: {batch_acc:.4f}, AUC: {batch_auc:.4f}")

                # 累计统计量
                batch_size = inputs.size(0)
                running_loss += loss.item() * batch_size
                running_corrects += torch.sum(preds == labels.data)
                total_samples += batch_size

                # 收集标签和概率用于整个epoch的AUC计算
                if phase == 'train':
                    all_labels.extend(labels.cpu().numpy())
                    all_probs.extend(torch.softmax(outputs, dim=1).cpu().numpy())

            # 计算epoch指标
            epoch_loss = running_loss / total_samples
            epoch_acc = running_corrects.double() / total_samples

            # 计算整个epoch的AUC
            if phase == 'train' and len(all_labels) > 0:
                try:
                    epoch_auc = roc_auc_score(all_labels, all_probs,
                                              multi_class='ovr', average='macro')
                except:
                    epoch_auc = 0.0
            else:
                epoch_auc = 0.0

            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.cpu().numpy())
                # 添加AUC到历史记录
                history['train_auc'] = history.get('train_auc', []) + [epoch_auc]
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.cpu().numpy())
                # 添加验证集AUC
                try:
                    val_auc = roc_auc_score(all_labels, all_probs,
                                            multi_class='ovr', average='macro')
                except:
                    val_auc = 0.0
                history['val_auc'] = history.get('val_auc', []) + [val_auc]

            # 输出epoch总结
            epoch_time = time.time() - epoch_start_time
            print(f'{phase.capitalize()} Summary: Loss: {epoch_loss:.4f}, '
                  f'Acc: {epoch_acc:.4f}, AUC: {epoch_auc if phase == "train" else val_auc:.4f}, '
                  f'Time: {epoch_time:.2f}s')

            # 检查验证集性能提升
            if phase == 'val':
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_epoch = epoch
                    best_model_wts = model.state_dict().copy()
                    epochs_no_improve = 0
                    # 保存检查点
                    torch.save({
                        'epoch': epoch + 1,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'loss': epoch_loss,
                        'acc': epoch_acc,
                        'auc': val_auc
                    }, 'best_model_checkpoint.pth')
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= patience:
                        print(f'Early stopping triggered after {epoch + 1} epochs')
                        break

        # 手动清理内存
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:.4f} at epoch {best_epoch + 1}')

    # 加载最佳模型权重
    model.load_state_dict(best_model_wts)
    return model, history

def evaluate_model(model, dataloader):
    """内存优化的评估函数"""
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc='Evaluating'):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

            # 及时释放内存
            del inputs, outputs, preds
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 计算指标
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    # 分类报告
    class_report = classification_report(all_labels, all_preds, target_names=[str(i) for i in range(20)])

    print(f'Accuracy: {accuracy:.4f}')
    print(f'Precision (macro): {precision:.4f}')
    print(f'Recall (macro): {recall:.4f}')
    print(f'F1 Score (macro): {f1:.4f}')
    print('\nClassification Report:')
    print(class_report)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'classification_report': class_report
    }


def plot_history(history):
    """绘制训练历史，增加AUC曲线"""
    plt.figure(figsize=(18, 6))

    # 损失曲线
    plt.subplot(1, 3, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # 准确率曲线
    plt.subplot(1, 3, 2)
    plt.plot(history['train_acc'], label='Train Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # AUC曲线
    plt.subplot(1, 3, 3)
    plt.plot(history.get('train_auc', []), label='Train AUC')
    plt.plot(history.get('val_auc', []), label='Validation AUC')
    plt.title('Training and Validation AUC')
    plt.xlabel('Epochs')
    plt.ylabel('AUC')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()

def main():
    # 配置参数
    config = {
        'data_dir': 'D:/tool/dataset/train_data_test',  # 原始数据目录
        'binary_file': 'preprocessed_data.bin',  # 预处理后的二进制文件
        'sequence_length': 60,  # 输入序列长度 (分钟)
        'num_classes': 20,  # 分类类别数 (-9到10 -> 20类)
        'batch_size': 256,  # 可以增加批大小
        'num_epochs': 1,  # 训练轮数
        'patience': 5,  # 提前停止耐心值
        'learning_rate': 0.001,  # 学习率
        'hidden_size': 128,  # 增加隐藏层大小
        'num_layers': 2,  # 增加LSTM层数
        'dropout': 0.3,  # Dropout概率
        'num_workers': 8,  # 增加工作进程数
        'force_preprocess': False,  # 是否强制重新预处理
        'log_interval': 100  # 新增：每100步输出一次日志
    }

    # 预处理数据（如果尚未处理）
    if config['force_preprocess'] or not os.path.exists(config['binary_file']):
        total_samples = preprocess_to_binary(
            config['data_dir'],
            config['binary_file'],
            sequence_length=config['sequence_length']
        )
    else:
        # 获取样本数量
        with open(config['binary_file'], 'rb') as f:
            index = []
            while True:
                pos = f.tell()
                size_bytes = f.read(8)
                if not size_bytes:
                    break
                size = struct.unpack('Q', size_bytes)[0]
                f.seek(size, os.SEEK_CUR)
                index.append(pos)
            total_samples = len(index)

    # 创建数据集
    print("Creating dataset from binary file...")
    dataset = BinaryStockDataset(config['binary_file'])
    print(f"Total samples in dataset: {len(dataset)}")

    # 划分数据集: 80% 训练, 10% 验证, 10% 测试
    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size

    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )

    print(f"Dataset sizes: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")

    # 创建高效数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True,
        persistent_workers=True  # 保持工作进程活动
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True,
        persistent_workers=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    dataloaders = {
        'train': train_loader,
        'val': val_loader
    }

    # 创建模型
    input_size = 10  # 特征数量

    print("Creating model...")
    model = MemoryEfficientLSTMModel(
        input_size=input_size,
        hidden_size=config['hidden_size'],
        num_layers=config['num_layers'],
        num_classes=config['num_classes'],
        dropout=config['dropout']
    )

    model = model.to(device)
    print(f"Model structure:\n{model}")

    # 打印模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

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
        patience=config['patience'],
        log_interval=config['log_interval']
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
        f.write(f"F1 Score (macro): {test_results['f1']:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(test_results['classification_report'])

    print("Evaluation results saved to evaluation_results.txt")


if __name__ == "__main__":
    main()