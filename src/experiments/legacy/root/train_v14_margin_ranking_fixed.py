#!/usr/bin/env python3
"""
v14: Margin Ranking Loss - 固定数据路径版本
使用binary_cache_train_v9和binary_cache_val_v9
"""
import sys
import os
sys.path.insert(0, 'D:/tool/pycharm_workspace/Hephaestus-Forge')

import logging
import torch
import torch.nn.functional as F
import numpy as np
from scipy.stats import spearmanr

from src.recall.top10_exploration.config import get_top10_config
from src.recall.top10_exploration.data.dataset_v8 import Top10MMapDatasetV8
from src.recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from src.recall.top10_exploration.training.eval_top10_ranker_v8_fast import _load_day_batch
from src.recall.top10_exploration.training.train_top10_ranker_v8 import _index_batch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TRAIN_CHUNK = 512
NUM_EPOCHS = 10
CHECKPOINT_DIR = "artifacts/checkpoints/v14_margin_ranking"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def margin_ranking_loss(scores, labels, margin=0.05):
    """Pairwise margin ranking loss"""
    n = scores.size(0)
    if n < 2:
        return torch.tensor(0.0, device=scores.device)

    # 采样pairs
    num_pairs = min(500, n * 10)
    losses = []

    for _ in range(num_pairs):
        i, j = torch.randint(0, n, (2,), device=scores.device)
        if i == j:
            continue

        if labels[i] > labels[j]:
            loss = F.relu(margin - (scores[i] - scores[j]))
            losses.append(loss)
        elif labels[j] > labels[i]:
            loss = F.relu(margin - (scores[j] - scores[i]))
            losses.append(loss)

    if len(losses) == 0:
        return torch.tensor(0.0, device=scores.device)

    return torch.stack(losses).mean()

def train_step(model, batch, optimizer, device):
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
    model.eval()
    all_scores, all_labels = [], []

    with torch.no_grad():
        for date in sorted(dataset.unique_dates)[:50]:
            batch = _load_day_batch(dataset, date)
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

            scores = model(batch).float().squeeze().cpu().numpy()
            labels = batch["log_return"].cpu().numpy()

            mask = np.isfinite(labels)
            all_scores.extend(scores[mask])
            all_labels.extend(labels[mask])

    if len(all_scores) > 100:
        corr, _ = spearmanr(all_scores, all_labels)
        return corr
    return 0.0

if __name__ == "__main__":
    print("=" * 70)
    print("v14: Margin Ranking Loss")
    print("=" * 70)

    cfg = get_top10_config()

    train_path = os.path.join(cfg.paths.root_dir, "data", "binary_cache_train_v9")
    val_path = os.path.join(cfg.paths.root_dir, "data", "binary_cache_val_v9")

    print(f"\n[1/3] Loading data...")
    print(f"Train: {train_path}")
    print(f"Val: {val_path}")

    train_ds = Top10MMapDatasetV8(train_path)
    val_ds = Top10MMapDatasetV8(val_path)

    print(f"Train days: {len(train_ds.unique_dates)}")
    print(f"Val days: {len(val_ds.unique_dates)}")

    print(f"\n[2/3] Building model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TwoTowerRankerV7(cfg).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Device: {device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    print(f"\n[3/3] Training...")
    best_spearman = -1

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_losses = []

        train_dates = sorted(train_ds.unique_dates)

        for i, date in enumerate(train_dates):
            batch = _load_day_batch(train_ds, date)
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

            losses = train_step(model, batch, optimizer, device)
            epoch_losses.extend(losses)

            if i % 200 == 0:
                avg_loss = np.mean(losses) if losses else 0
                print(f"Epoch {epoch+1} [{i}/{len(train_dates)}] Loss: {avg_loss:.4f}")

        val_spearman = evaluate(model, val_ds, device)

        print(f"\nEpoch {epoch+1}:")
        print(f"  Train Loss: {np.mean(epoch_losses) if epoch_losses else 0:.4f}")
        print(f"  Val Spearman: {val_spearman:.4f}")

        if val_spearman > best_spearman:
            best_spearman = val_spearman
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'spearman': val_spearman,
            }, f"{CHECKPOINT_DIR}/best_model.pt")
            print(f"  ✓ Best saved")

        if epoch == 2 and val_spearman < 0.05:
            print(f"\nWarning: Spearman {val_spearman:.4f} < 0.05")

    print("\n" + "=" * 70)
    print(f"Best: {best_spearman:.4f}, v12: 0.0583")
    print("=" * 70)
