#!/usr/bin/env python3
"""
v14: Margin Ranking Loss - 直接优化相对排序

基于v12可运行的代码，只改loss：
MSE Loss → Margin Ranking Loss

预期：Spearman显著提升（0.08+）
"""
import sys
sys.path.insert(0, 'D:/tool/pycharm_workspace/Hephaestus-Forge')

import logging
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from src.recall.top10_exploration.config import get_top10_config
from src.recall.top10_exploration.data.dataset_v8 import Top10MMapDatasetV8
from src.recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from src.recall.top10_exploration.training.eval_top10_ranker_v8_fast import _load_day_batch
from src.recall.top10_exploration.training.train_top10_ranker_v8 import _index_batch, STOCK_ID_WD

TRAIN_CHUNK = 512
NUM_EPOCHS = 10
CHECKPOINT_DIR = "artifacts/checkpoints/v14_margin_ranking"

def margin_ranking_loss(scores, labels, margin=0.1, num_pairs=1000):
    """
    Pairwise margin ranking loss
    For pairs (i,j) where label_i > label_j, enforce: score_i > score_j + margin
    """
    n = scores.size(0)
    if n < 2:
        return torch.tensor(0.0, device=scores.device)
    
    # 采样num_pairs个配对
    num_pairs = min(num_pairs, n * (n-1) // 2)
    
    # 随机采样配对
    indices = torch.randperm(n, device=scores.device)[:min(2000, n)]
    
    loss_sum = 0.0
    count = 0
    
    for i in range(len(indices)):
        for j in range(i+1, min(i+20, len(indices))):  # 每个样本只和后面20个配对
            idx_i, idx_j = indices[i], indices[j]
            
            if labels[idx_i] > labels[idx_j]:
                # i应该排在j前面
                loss_sum += F.relu(margin - (scores[idx_i] - scores[idx_j]))
                count += 1
            elif labels[idx_j] > labels[idx_i]:
                # j应该排在i前面
                loss_sum += F.relu(margin - (scores[idx_j] - scores[idx_i]))
                count += 1
    
    if count == 0:
        return torch.tensor(0.0, device=scores.device)
    
    return loss_sum / count

def train_step(model, batch, optimizer, device):
    """训练一步"""
    log_return = batch["log_return"]
    valid_mask = log_return.isfinite()
    n_valid = int(valid_mask.sum().item())
    
    if n_valid < 10:
        return []
    
    valid_indices = valid_mask.nonzero(as_tuple=True)[0]
    losses = []
    
    perm = valid_indices[torch.randperm(valid_indices.numel(), device=valid_indices.device)]
    
    for start in range(0, perm.numel(), TRAIN_CHUNK):
        idx = perm[start:start + TRAIN_CHUNK]
        sub_batch = _index_batch(batch, idx)
        
        scores = model(sub_batch).float().squeeze()
        labels = sub_batch["log_return"].float()
        
        # Margin Ranking Loss
        loss = margin_ranking_loss(scores, labels, margin=0.05)
        
        if not torch.isfinite(loss) or loss.item() == 0:
            continue
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        losses.append(loss.item())
    
    return losses

def evaluate(model, dataset, device):
    """评估Spearman相关系数"""
    model.eval()
    all_scores, all_labels = [], []
    
    with torch.no_grad():
        for date in sorted(dataset.unique_dates):
            batch = _load_day_batch(dataset, date)
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            
            scores = model(batch).float().squeeze().cpu().numpy()
            labels = batch["log_return"].cpu().numpy()
            
            mask = np.isfinite(labels)
            all_scores.extend(scores[mask])
            all_labels.extend(labels[mask])
    
    if len(all_scores) > 0:
        corr, _ = spearmanr(all_scores, all_labels)
        return corr
    return 0.0

if __name__ == "__main__":
    import numpy as np
    import os
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    print("=" * 70)
    print("v14: Margin Ranking Loss")
    print("=" * 70)
    
    # 加载配置和数据
    print("\n[1/3] Loading data...")
    cfg = get_top10_config()
    
    train_ds = Top10MMapDatasetV8(
        mmap_dir=cfg.paths.binary_cache_train_dir,
        stock_id_weight_decay=STOCK_ID_WD
    )
    
    val_ds = Top10MMapDatasetV8(
        mmap_dir=cfg.paths.binary_cache_val_dir,
        stock_id_weight_decay=0.0
    )
    
    print(f"Train days: {len(train_ds.unique_dates)}")
    print(f"Val days: {len(val_ds.unique_dates)}")
    
    # 创建模型
    print("\n[2/3] Building model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TwoTowerRankerV7(cfg).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    
    # 训练
    print("\n[3/3] Training...")
    best_spearman = -1
    
    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_losses = []
        
        # 遍历训练集
        for i, date in enumerate(sorted(train_ds.unique_dates)):
            batch = _load_day_batch(train_ds, date)
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            
            losses = train_step(model, batch, optimizer, device)
            epoch_losses.extend(losses)
            
            if i % 100 == 0:
                print(f"Epoch {epoch+1} [{i}/{len(train_ds.unique_dates)}] Avg Loss: {np.mean(losses) if losses else 0:.4f}")
        
        # 验证
        val_spearman = evaluate(model, val_ds, device)
        
        print(f"\nEpoch {epoch+1}:")
        print(f"  Train Loss: {np.mean(epoch_losses):.4f}")
        print(f"  Val Spearman: {val_spearman:.4f}")
        
        if val_spearman > best_spearman:
            best_spearman = val_spearman
            torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/best_model.pt")
            print(f"  ✓ Best model saved")
    
    print("\n" + "=" * 70)
    print(f"Best Spearman: {best_spearman:.4f}")
    print(f"v12 MSE: 0.0583")
    print(f"Improvement: {(best_spearman - 0.0583) / 0.0583 * 100:+.1f}%")
    print("=" * 70)
