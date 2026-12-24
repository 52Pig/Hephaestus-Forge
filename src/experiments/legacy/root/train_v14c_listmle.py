#!/usr/bin/env python3
"""
v14c: ListMLE Loss for ranking

ListMLE (List Maximum Likelihood Estimation):
- 比ListNet数值更稳定
- 直接优化排列概率
- 适合top-k排序任务
"""
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import numpy as np
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "recall/top10_exploration"))

print("=" * 70)
print("v14c: ListMLE Ranking Loss")
print("=" * 70)

# Load config
config_path = PROJECT_ROOT / "recall/top10_exploration" / "config_v9.yaml"
with open(config_path) as f:
    cfg_dict = yaml.safe_load(f)

from src.recall.top10_exploration.config import Top10Config
cfg = Top10Config.from_dict(cfg_dict)

# Load data
from src.recall.top10_exploration.data_loader import create_dataloaders
from src.recall.top10_exploration.model import TwoTowerRankerV7

print("\n[1/4] Loading data...")
train_loader, val_loader = create_dataloaders(cfg)
print(f"Train batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")

# ListMLE Loss
class ListMLELoss(nn.Module):
    """
    ListMLE: Maximum Likelihood Estimation for ranking
    More numerically stable than ListNet
    """
    def __init__(self):
        super().__init__()

    def forward(self, scores, labels):
        """
        Args:
            scores: (batch_size,) predicted scores
            labels: (batch_size,) true labels (higher = better)
        """
        # Sort by true labels (descending)
        sorted_indices = torch.argsort(labels, descending=True)
        sorted_scores = scores[sorted_indices]

        # ListMLE loss
        # P(π) = Π_i exp(s_πi) / Σ_{j≥i} exp(s_πj)
        # -log P(π) = Σ_i log(Σ_{j≥i} exp(s_πj)) - s_πi

        loss = 0.0
        for i in range(len(sorted_scores)):
            # Log-sum-exp trick for numerical stability
            remaining_scores = sorted_scores[i:]
            max_score = remaining_scores.max()
            log_sum_exp = max_score + torch.log(torch.sum(torch.exp(remaining_scores - max_score)))
            loss += log_sum_exp - sorted_scores[i]

        return loss / len(sorted_scores)

print("\n[2/4] Building model with ListMLE...")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = TwoTowerRankerV7(cfg).to(device)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

criterion = ListMLELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

# Training
print("\n[3/4] Training with ListMLE loss...")

best_spearman = -1
best_epoch = 0

for epoch in range(10):
    # Train
    model.train()
    train_losses = []

    for i, batch in enumerate(train_loader):
        features = batch['features'].to(device)
        sectors = batch['sectors'].to(device)
        historical = batch['historical_features'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        predictions = model(features, sectors, historical)

        # ListMLE需要按batch计算（每个batch是一组排序）
        loss = criterion(predictions.squeeze(), labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        train_losses.append(loss.item())

        if i % 100 == 0:
            print(f"Epoch {epoch+1} [{i}/{len(train_loader)}] Loss: {loss.item():.4f}")

    # Validation
    model.eval()
    val_losses = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            sectors = batch['sectors'].to(device)
            historical = batch['historical_features'].to(device)
            labels = batch['label'].to(device)

            predictions = model(features, sectors, historical)
            loss = criterion(predictions.squeeze(), labels)

            val_losses.append(loss.item())
            all_preds.extend(predictions.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy())

    # Calculate Spearman
    spearman_corr, _ = spearmanr(all_preds, all_labels)

    print(f"\nEpoch {epoch+1}:")
    print(f"  Train Loss: {np.mean(train_losses):.4f}")
    print(f"  Val Loss: {np.mean(val_losses):.4f}")
    print(f"  Val Spearman: {spearman_corr:.4f}")

    if spearman_corr > best_spearman:
        best_spearman = spearman_corr
        best_epoch = epoch + 1

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'spearman': spearman_corr,
        }, 'artifacts/checkpoints/v14c_listmle_best.pt')
        print(f"  ✓ Best model saved (Spearman: {spearman_corr:.4f})")

    scheduler.step()

print(f"\n[4/4] Best Spearman: {best_spearman:.4f} at epoch {best_epoch}")

# Compare with v12
print("\n" + "=" * 70)
print("COMPARISON")
print("=" * 70)
print(f"\nv12 MSE:        Spearman 0.0583")
print(f"v14c ListMLE:   Spearman {best_spearman:.4f}")

improvement = (best_spearman - 0.0583) / 0.0583 * 100
print(f"\nImprovement: {improvement:+.1f}%")

if best_spearman > 0.08:
    print("\n✓ SUCCESS: Achieved target Spearman > 0.08")
elif best_spearman > 0.0583:
    print("\n✓ Better than v12 MSE")
else:
    print("\n✗ Did not beat v12")

print("=" * 70)
