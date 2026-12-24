"""
v17: Top-K分类 + 焦点损失

核心思路:
1. 把问题从"排序"转为"分类": 每只股票是Top-10还是非Top-10
2. 使用Focal Loss处理类别不平衡 (Top-10只占0.3%)
3. 训练后用分类概率排序,Top-10概率最高的就是我们的选择

预期:
- 不追求全局Spearman,只追求Top-10准确率
- v12的Capture 13.11%意味着Top-10中约1.3只是真Top-10
- 目标: Top-10准确率达到30%+ (3只正确)
"""
import sys
import os
sys.path.insert(0, 'D:/tool/pycharm_workspace/Hephaestus-Forge')

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.stats import spearmanr

from recall.top10_exploration.config import get_top10_config
from recall.top10_exploration.data.dataset_v8 import Top10MMapDatasetV8
from recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from recall.top10_exploration.training.eval_top10_ranker_v8_fast import _load_day_batch

NUM_EPOCHS = 20
CHECKPOINT_DIR = "artifacts/checkpoints/v17_topk_classifier"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

class FocalLoss(nn.Module):
    """Focal Loss - 处理类别不平衡"""
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss
        return F_loss.mean()

class TopKClassifier(nn.Module):
    """Top-K分类器"""
    def __init__(self, cfg):
        super().__init__()
        self.base_model = TwoTowerRankerV7(cfg)
        # 保持base_model的所有层,只替换最后的输出
        # base_model.forward已经返回标量分数,我们直接用它

    def forward(self, batch):
        # 使用base_model的完整前向传播
        logits = self.base_model(batch)  # [B]
        return logits

def train_step(model, batch, optimizer, criterion, device, top_k=10):
    """训练一天"""
    log_return = batch["log_return"]
    valid_mask = log_return.isfinite()
    n_valid = int(valid_mask.sum().item())

    if n_valid < 50:  # 需要足够样本
        return None, None

    try:
        # 生成Top-K标签
        valid_indices = torch.where(valid_mask)[0]
        valid_returns = log_return[valid_indices]

        # 找出Top-K
        _, top_indices = torch.topk(valid_returns, min(top_k, len(valid_returns)))

        # 创建二分类标签
        labels = torch.zeros(len(batch["log_return"]), device=device)
        labels[valid_indices[top_indices]] = 1.0

        # 前向传播
        logits = model(batch)

        # 只对有效样本计算loss
        valid_logits = logits[valid_mask]
        valid_labels = labels[valid_mask]

        loss = criterion(valid_logits, valid_labels)

        if not torch.isfinite(loss):
            return None, None

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # 计算准确率指标
        probs = torch.sigmoid(valid_logits)
        pred_topk = torch.topk(probs, min(top_k, len(probs)))[1]
        true_topk = torch.where(valid_labels == 1)[0]

        # Top-K准确率: 预测的Top-K中有多少是真Top-K
        correct = len(set(pred_topk.cpu().numpy()) & set(true_topk.cpu().numpy()))
        topk_acc = correct / top_k

        return loss.item(), topk_acc

    except Exception as e:
        print(f"  训练错误: {e}")
        return None, None

def evaluate(model, dataset, device, max_days=100, top_k=10):
    """评估Top-K准确率和Spearman"""
    model.eval()
    all_scores = []
    all_labels = []
    topk_accs = []

    eval_dates = dataset.unique_dates[:max_days]

    with torch.no_grad():
        for date in eval_dates:
            try:
                batch = _load_day_batch(dataset, date)
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()}

                log_return = batch["log_return"]
                valid_mask = log_return.isfinite()

                if valid_mask.sum() < 50:
                    continue

                logits = model(batch)
                probs = torch.sigmoid(logits)

                # 有效样本
                valid_probs = probs[valid_mask].cpu().numpy()
                valid_returns = log_return[valid_mask].cpu().numpy()

                # Top-K准确率
                pred_topk_idx = np.argsort(valid_probs)[-top_k:]
                true_topk_idx = np.argsort(valid_returns)[-top_k:]
                correct = len(set(pred_topk_idx) & set(true_topk_idx))
                topk_accs.append(correct / top_k)

                # Spearman
                all_scores.extend(valid_probs.tolist())
                all_labels.extend(valid_returns.tolist())

            except Exception as e:
                continue

    if len(all_scores) < 100:
        return 0.0, 0.0

    avg_topk_acc = np.mean(topk_accs) if len(topk_accs) > 0 else 0.0
    corr, _ = spearmanr(all_scores, all_labels)
    corr = corr if np.isfinite(corr) else 0.0

    return avg_topk_acc, corr

def main():
    print("=" * 70)
    print("v17: Top-K Classification with Focal Loss")
    print("=" * 70)

    # 加载数据
    print("\n[1/4] 加载数据...")
    cfg = get_top10_config()

    train_dataset = Top10MMapDatasetV8("D:/tool/pycharm_workspace/Hephaestus-Forge/recall/top10_exploration/data/binary_cache_train_v9")
    val_dataset = Top10MMapDatasetV8("D:/tool/pycharm_workspace/Hephaestus-Forge/recall/top10_exploration/data/binary_cache_val_v9")

    print(f"训练天数: {len(train_dataset.unique_dates)}")
    print(f"验证天数: {len(val_dataset.unique_dates)}")

    # 构建模型
    print("\n[2/4] 构建模型...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TopKClassifier(cfg).to(device)
    criterion = FocalLoss(alpha=0.25, gamma=2.0)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"参数量: {n_params:,}")
    print(f"设备: {device}")
    print(f"损失函数: Focal Loss (alpha=0.25, gamma=2.0)")
    print(f"目标: Top-10分类准确率")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

    # 训练
    print(f"\n[3/4] 训练 {NUM_EPOCHS} epochs...")
    best_topk_acc = 0.0

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_losses = []
        epoch_accs = []

        train_dates = train_dataset.unique_dates.copy()
        np.random.shuffle(train_dates)

        for i, date in enumerate(train_dates):
            batch = _load_day_batch(train_dataset, date)
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            loss, acc = train_step(model, batch, optimizer, criterion, device, top_k=10)

            if loss is not None:
                epoch_losses.append(loss)
                epoch_accs.append(acc)

            if (i + 1) % 200 == 0 and len(epoch_losses) > 0:
                avg_loss = np.mean(epoch_losses[-100:])
                avg_acc = np.mean(epoch_accs[-100:])
                print(f"  Epoch {epoch+1}/{NUM_EPOCHS}, 天数 {i+1}/{len(train_dates)}, Loss: {avg_loss:.4f}, Top-K准确率: {avg_acc:.3f}")

        if len(epoch_losses) > 0:
            avg_loss = np.mean(epoch_losses)
            avg_acc = np.mean(epoch_accs)
            print(f"\nEpoch {epoch+1} 平均Loss: {avg_loss:.4f}, 平均Top-K准确率: {avg_acc:.3f}")

        # 验证
        print("验证中...")
        val_topk_acc, val_spearman = evaluate(model, val_dataset, device, max_days=100, top_k=10)
        print(f"验证集 Top-10准确率: {val_topk_acc:.3f}")
        print(f"验证集 Spearman: {val_spearman:.4f}")

        if val_topk_acc > best_topk_acc:
            best_topk_acc = val_topk_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'topk_acc': val_topk_acc,
                'spearman': val_spearman,
            }, f"{CHECKPOINT_DIR}/best_model.pt")
            print(f"[保存] 最佳模型 Top-10准确率: {val_topk_acc:.3f}")

        print()

    # 最终结果
    print("\n[4/4] 训练完成!")
    print("=" * 70)
    print(f"最佳Top-10准确率: {best_topk_acc:.3f}")
    print(f"v12 baseline: ~0.13 (1.3/10只正确)")
    if best_topk_acc > 0.30:
        print(f"[成功] 达到30%目标! (3/10只正确)")
    elif best_topk_acc > 0.13:
        print(f"[进步] 超过v12: +{(best_topk_acc - 0.13):.3f}")
    else:
        print(f"[失败] 未超过v12")
    print("=" * 70)

if __name__ == "__main__":
    main()
