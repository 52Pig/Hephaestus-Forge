#!/usr/bin/env python3
"""
v14b: 分类改造 - 回归改为4分类

预期：分类概率排序比MSE回归更适合Top-K任务
"""
import sys
import os
sys.path.insert(0, 'D:/tool/pycharm_workspace/Hephaestus-Forge')

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from recall.top10_exploration.config import get_top10_config
from recall.top10_exploration.data.dataset_v8 import Top10MMapDatasetV8
from recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from recall.top10_exploration.training.eval_top10_ranker_v8_fast import _load_day_batch
from recall.top10_exploration.training.train_top10_ranker_v8 import _index_batch

CHECKPOINT_DIR = "artifacts/checkpoints/v14b_classification"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# 确定分类阈值
THRESHOLDS = [-0.02, 0.0, 0.02, 1.0]  # Class 0-3边界

def label_to_class(label):
    """将连续label转为分类"""
    if label < THRESHOLDS[0]:
        return 0  # 负收益
    elif label < THRESHOLDS[1]:
        return 1  # 小负
    elif label < THRESHOLDS[2]:
        return 2  # 小正
    else:
        return 3  # 大正

class ClassificationRanker(nn.Module):
    """分类排序模型"""
    def __init__(self, cfg, num_classes=4):
        super().__init__()
        self.base_model = TwoTowerRankerV7(cfg)
        # 替换最后一层为分类head
        hidden_dim = cfg.model.fusion_hidden_dim
        self.base_model.ranking_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, batch):
        return self.base_model(batch)

def train_step(model, batch, optimizer, device):
    log_return = batch["log_return"]
    valid_mask = log_return.isfinite()

    if valid_mask.sum() < 10:
        return []

    valid_indices = valid_mask.nonzero(as_tuple=True)[0]
    losses = []

    for start in range(0, len(valid_indices), 512):
        idx = valid_indices[start:start+512]
        sub_batch = _index_batch(batch, idx)

        logits = model(sub_batch).float()
        labels_float = sub_batch["log_return"].float().cpu().numpy()

        # 转为分类标签
        labels = torch.tensor([label_to_class(l) for l in labels_float],
                             dtype=torch.long, device=device)

        # 加权交叉熵（重视高收益类）
        weights = torch.tensor([1.0, 1.0, 2.0, 4.0], device=device)
        loss = F.cross_entropy(logits, labels, weight=weights)

        if not torch.isfinite(loss):
            continue

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(loss.item())

    return losses

def evaluate_ranking(model, dataset, device):
    """评估排序质量：用分类概率作为排序分数"""
    from scipy.stats import spearmanr

    model.eval()
    all_scores, all_labels = [], []

    with torch.no_grad():
        for date in sorted(dataset.unique_dates)[:50]:
            batch = _load_day_batch(dataset, date)
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()}

            logits = model(batch).float()
            probs = F.softmax(logits, dim=1)

            # 排序分数：类别加权概率和（高类别权重大）
            weights = torch.tensor([0.0, 1.0, 2.0, 4.0], device=device)
            scores = (probs * weights).sum(dim=1)

            labels = batch["log_return"].cpu().numpy()
            scores = scores.cpu().numpy()

            mask = np.isfinite(labels)
            all_scores.extend(scores[mask])
            all_labels.extend(labels[mask])

    if len(all_scores) > 100:
        corr, _ = spearmanr(all_scores, all_labels)
        return corr
    return 0.0

if __name__ == "__main__":
    print("=" * 70)
    print("v14b: Classification Ranking")
    print("=" * 70)

    cfg = get_top10_config()

    train_path = os.path.join(cfg.paths.root_dir, "data", "binary_cache_train_v9")
    val_path = os.path.join(cfg.paths.root_dir, "data", "binary_cache_val_v9")

    print("\n[1/3] Loading data...")
    train_ds = Top10MMapDatasetV8(train_path)
    val_ds = Top10MMapDatasetV8(val_path)

    print(f"Train: {len(train_ds.unique_dates)} days")
    print(f"Val: {len(val_ds.unique_dates)} days")

    print("\n[2/3] Building model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ClassificationRanker(cfg, num_classes=4).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    print("\n[3/3] Training...")
    best_spearman = -1

    for epoch in range(10):
        model.train()
        epoch_losses = []

        for i, date in enumerate(sorted(train_ds.unique_dates)):
            batch = _load_day_batch(train_ds, date)
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()}

            losses = train_step(model, batch, optimizer, device)
            epoch_losses.extend(losses)

            if i % 200 == 0:
                print(f"Epoch {epoch+1} [{i}/{len(train_ds.unique_dates)}] "
                      f"Loss: {np.mean(losses) if losses else 0:.4f}")

        val_spearman = evaluate_ranking(model, val_ds, device)

        print(f"\nEpoch {epoch+1}:")
        print(f"  Loss: {np.mean(epoch_losses) if epoch_losses else 0:.4f}")
        print(f"  Spearman: {val_spearman:.4f}")

        if val_spearman > best_spearman:
            best_spearman = val_spearman
            torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/best.pt")
            print("  ✓ Saved")

    print("\n" + "=" * 70)
    print(f"Best: {best_spearman:.4f}, v12: 0.0583")
    print("=" * 70)
