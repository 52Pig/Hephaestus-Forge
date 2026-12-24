#!/usr/bin/env python3
"""
v14: 简化的Margin Ranking Loss训练
直接使用v12的训练循环，只改loss函数
"""
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from scipy.stats import spearmanr
from pathlib import Path

# 添加路径
sys.path.insert(0, str(Path(__file__).parent / "recall/top10_exploration"))

from recall.top10_exploration.config import get_top10_config
from recall.top10_exploration.data.dataset_v8 import Top10MMapDatasetV8
from recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from recall.top10_exploration.training.eval_top10_ranker_v8_fast import _load_day_batch

print("="*70)
print("v14: Margin Ranking Loss (Simplified)")
print("="*70)

# 配置
cfg = get_top10_config()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CHECKPOINT_DIR = "artifacts/checkpoints/v14_margin_simple"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# 加载数据
print("\n[1/3] Loading data...")
train_path = os.path.join(cfg.paths.root_dir, "data", "binary_cache_train_v9")
val_path = os.path.join(cfg.paths.root_dir, "data", "binary_cache_val_v9")

train_ds = Top10MMapDatasetV8(train_path)
val_ds = Top10MMapDatasetV8(val_path)

print(f"Train days: {len(train_ds.unique_dates)}")
print(f"Val days: {len(val_ds.unique_dates)}")

# 构建模型
print("\n[2/3] Building model...")
model = TwoTowerRankerV7(cfg).to(device)
params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {params:,}")
print(f"Device: {device}")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

# Margin ranking loss
def margin_loss(scores, labels, margin=0.05):
    """
    简化版：对每个batch内的所有pairs计算margin loss
    """
    valid_mask = torch.isfinite(labels)
    if valid_mask.sum() < 2:
        return torch.tensor(0.0, device=scores.device)

    valid_scores = scores[valid_mask]
    valid_labels = labels[valid_mask]

    n = valid_scores.size(0)
    if n < 2:
        return torch.tensor(0.0, device=scores.device)

    # 只采样少量pairs，累积计算避免存储大量tensor
    num_pairs = min(100, n * 3)  # 减少pairs数量
    loss_sum = 0.0
    count = 0

    for _ in range(num_pairs):
        i = torch.randint(0, n, (1,), device=scores.device).item()
        j = torch.randint(0, n, (1,), device=scores.device).item()

        if i == j:
            continue

        if valid_labels[i] > valid_labels[j]:
            loss = F.relu(margin - (valid_scores[i] - valid_scores[j]))
            loss_sum += loss.item()  # 立即转成scalar
            count += 1
        elif valid_labels[j] > valid_labels[i]:
            loss = F.relu(margin - (valid_scores[j] - valid_scores[i]))
            loss_sum += loss.item()  # 立即转成scalar
            count += 1

    if count == 0:
        return torch.tensor(0.0, device=scores.device)

    return torch.tensor(loss_sum / count, device=scores.device, requires_grad=True)

# 训练一个epoch
def train_epoch(model, dataset, optimizer, device, epoch):
    model.train()
    epoch_losses = []

    dates = sorted(dataset.unique_dates)
    np.random.shuffle(dates)

    for i, date in enumerate(dates):
        if i >= 300:  # 减少每个epoch的天数以降低内存压力
            break

        try:
            batch = _load_day_batch(dataset, date)
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()}

            # Forward
            scores = model(batch).squeeze()
            labels = batch["log_return"]

            # Compute margin loss
            loss = margin_loss(scores, labels, margin=0.05)

            if not torch.isfinite(loss) or loss.item() == 0:
                continue

            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(loss.item())

            # 清理GPU缓存
            del batch, scores, labels, loss
            if device.type == 'cuda' and i % 10 == 0:
                torch.cuda.empty_cache()

            if (i + 1) % 50 == 0:
                avg_loss = np.mean(epoch_losses[-50:])
                print(f"  Epoch {epoch} | Step {i+1}/{len(dates)} | Loss: {avg_loss:.4f}")

        except Exception as e:
            print(f"  Skip date {date}: {e}")
            continue

    return np.mean(epoch_losses) if epoch_losses else 0.0

# 评估
def evaluate(model, dataset, device, max_days=50):  # 减少评估天数
    model.eval()
    all_scores = []
    all_labels = []

    dates = sorted(dataset.unique_dates)[:max_days]

    with torch.no_grad():
        for date in dates:
            try:
                batch = _load_day_batch(dataset, date)
                batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                        for k, v in batch.items()}

                scores = model(batch).squeeze().cpu().numpy()
                labels = batch["log_return"].cpu().numpy()

                mask = np.isfinite(labels)
                all_scores.extend(scores[mask])
                all_labels.extend(labels[mask])

                # 清理内存
                del batch, scores, labels, mask

            except:
                continue

    # 评估后清理GPU缓存
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    if len(all_scores) > 100:
        corr, _ = spearmanr(all_scores, all_labels)
        return corr
    return 0.0

# 主训练循环
print("\n[3/3] Training...")
print()

best_spearman = -1.0

for epoch in range(1, 11):
    print(f"Epoch {epoch}/10")

    # Train
    train_loss = train_epoch(model, train_ds, optimizer, device, epoch)
    print(f"  Train Loss: {train_loss:.4f}")

    # Evaluate every 2 epochs
    if epoch % 2 == 0:
        val_spearman = evaluate(model, val_ds, device, max_days=50)
        print(f"  Val Spearman: {val_spearman:.4f}")

        if val_spearman > best_spearman:
            best_spearman = val_spearman
            save_path = os.path.join(CHECKPOINT_DIR, f"best_model.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'spearman': val_spearman,
            }, save_path)
            print(f"  Saved best model (Spearman: {val_spearman:.4f})")

    print()

print("="*70)
print(f"Training completed!")
print(f"Best Validation Spearman: {best_spearman:.4f}")
print("="*70)
