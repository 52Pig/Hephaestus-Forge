#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""v14: Margin Ranking Loss (带完整输出和健壮的保存机制)"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

# 强制刷新输出
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

from src.recall.top10_exploration.config import get_top10_config
from src.recall.top10_exploration.data.dataset_v8 import Top10MMapDatasetV8
from src.recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from src.recall.top10_exploration.training.eval_top10_ranker_v8_fast import _load_day_batch

print("=" * 70)
print("v14: Margin Ranking Loss - Fixed Version")
print("=" * 70)
sys.stdout.flush()

# Config
CHECKPOINT_DIR = "artifacts/checkpoints/v14_margin_simple"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Margin Ranking Loss
class MarginRankingLoss(nn.Module):
    def __init__(self, margin=0.05, num_pairs=200):
        super().__init__()
        self.margin = margin
        self.num_pairs = num_pairs

    def forward(self, scores, labels):
        valid = torch.isfinite(labels)
        if valid.sum() < 10:
            return torch.tensor(0.0, device=scores.device)

        scores_v = scores[valid]
        labels_v = labels[valid]
        n = len(scores_v)

        # Sample pairs
        num_pairs = min(self.num_pairs, n * (n - 1) // 2)
        i = torch.randint(0, n, (num_pairs,), device=scores.device)
        j = torch.randint(0, n, (num_pairs,), device=scores.device)

        # Ensure i != j
        mask = i != j
        i = i[mask][:num_pairs]
        j = j[mask][:num_pairs]

        if len(i) == 0:
            return torch.tensor(0.0, device=scores.device)

        # Compute margin loss
        label_diff = labels_v[i] - labels_v[j]
        score_diff = scores_v[i] - scores_v[j]

        # Only penalize if ranking is wrong
        loss = torch.nn.functional.relu(self.margin - label_diff.sign() * score_diff)
        return loss.mean()

print("\n[1/3] Loading data...")
sys.stdout.flush()

cfg = get_top10_config()
train_ds = Top10MMapDatasetV8(cfg.paths.binary_cache_train_dir)
val_ds = Top10MMapDatasetV8(cfg.paths.binary_cache_val_dir)

print(f"Train days: {len(train_ds.unique_dates)}")
print(f"Val days: {len(val_ds.unique_dates)}")
sys.stdout.flush()

print("\n[2/3] Building model...")
sys.stdout.flush()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TwoTowerRankerV7(cfg).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
margin_loss = MarginRankingLoss(margin=0.05, num_pairs=200)

num_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {num_params:,}")
print(f"Device: {device}")
sys.stdout.flush()

# Training function
def train_epoch(model, dataset, optimizer, device, epoch):
    model.train()
    epoch_losses = []
    dates = sorted(dataset.unique_dates)

    for i, date in enumerate(dates):
        if i >= 500:  # Limit days per epoch
            break

        try:
            batch = _load_day_batch(dataset, date)
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()}

            # Forward
            scores = model(batch).squeeze()
            labels = batch["log_return"]

            # Compute margin loss
            loss = margin_loss(scores, labels)

            if not torch.isfinite(loss) or loss.item() == 0:
                continue

            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(loss.item())

            if (i + 1) % 50 == 0:
                avg_loss = np.mean(epoch_losses[-50:])
                print(f"  Epoch {epoch} | Step {i+1}/500 | Loss: {avg_loss:.4f}")
                sys.stdout.flush()

        except Exception as e:
            print(f"  Skip date {date}: {e}")
            sys.stdout.flush()
            continue

    return np.mean(epoch_losses) if epoch_losses else 0.0

# Evaluation function
def evaluate(model, dataset, device, max_days=100):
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

                mask = np.isfinite(labels) & np.isfinite(scores)
                all_scores.extend(scores[mask])
                all_labels.extend(labels[mask])

            except:
                continue

    if len(all_scores) > 100:
        corr, _ = spearmanr(all_scores, all_labels)
        return corr if np.isfinite(corr) else 0.0
    return 0.0

# Main training loop
print("\n[3/3] Training...")
print()
sys.stdout.flush()

best_spearman = -1.0

for epoch in range(1, 11):
    print(f"Epoch {epoch}/10")
    sys.stdout.flush()

    # Train
    train_loss = train_epoch(model, train_ds, optimizer, device, epoch)
    print(f"  Train Loss: {train_loss:.4f}")
    sys.stdout.flush()

    # Evaluate every 2 epochs
    if epoch % 2 == 0:
        val_spearman = evaluate(model, val_ds, device, max_days=100)
        print(f"  Val Spearman: {val_spearman:.4f}")
        sys.stdout.flush()

        if val_spearman > best_spearman:
            best_spearman = val_spearman
            save_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")

            # 安全保存：先保存到临时文件，再重命名
            temp_path = save_path + ".tmp"
            try:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_spearman': val_spearman,
                    'train_loss': train_loss,
                }, temp_path)

                # 验证保存成功
                _ = torch.load(temp_path, map_location='cpu')

                # 重命名
                if os.path.exists(save_path):
                    os.remove(save_path)
                os.rename(temp_path, save_path)

                print(f"  ✓ Saved best model (Spearman: {val_spearman:.4f})")
                sys.stdout.flush()
            except Exception as e:
                print(f"  ✗ Save failed: {e}")
                sys.stdout.flush()
                if os.path.exists(temp_path):
                    os.remove(temp_path)

    print()
    sys.stdout.flush()

print("=" * 70)
print(f"Training completed!")
print(f"Best Validation Spearman: {best_spearman:.4f}")
print()
print("Comparison with v12:")
print(f"  v12 MSE Baseline:     Spearman = 0.0661")
print(f"  v14 Margin Ranking:   Spearman = {best_spearman:.4f}")

if best_spearman > 0.08:
    print("\n✓ SUCCESS: Target (Spearman > 0.08) achieved!")
elif best_spearman > 0.0661:
    improvement = (best_spearman - 0.0661) / 0.0661 * 100
    print(f"\n✓ IMPROVEMENT: {improvement:.1f}% better than v12!")
else:
    print("\n✗ Need further optimization")

print("=" * 70)
sys.stdout.flush()
