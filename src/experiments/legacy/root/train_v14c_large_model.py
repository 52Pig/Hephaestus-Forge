#!/usr/bin/env python3
"""
v14c: 增大模型容量
549K → 2-3M参数，看是否提升排序能力
"""
import sys
import os
sys.path.insert(0, 'D:/tool/pycharm_workspace/Hephaestus-Forge')

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.stats import spearmanr

from src.recall.top10_exploration.config import get_top10_config
from src.recall.top10_exploration.data.dataset_v8 import Top10MMapDatasetV8
from src.recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from src.recall.top10_exploration.training.eval_top10_ranker_v8_fast import _load_day_batch
from src.recall.top10_exploration.training.train_top10_ranker_v8 import _index_batch

CHECKPOINT_DIR = "artifacts/checkpoints/v14c_large_model"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

class LargeTwoTowerRanker(nn.Module):
    """更大的模型：hidden_dim 256→512, 增加层数"""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        # 特征维度
        feature_dim = cfg.model.feature_dim
        hidden_dim = 512  # 原来256

        # Feature tower - 更深
        self.feature_tower = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # Sector embedding
        if cfg.model.use_sector_embedding:
            self.sector_embedding = nn.Embedding(
                cfg.model.num_sectors,
                hidden_dim // 4
            )

        # History encoder - 更强
        if cfg.model.use_history:
            self.history_encoder = nn.LSTM(
                input_size=cfg.model.history_feature_dim,
                hidden_size=hidden_dim // 2,
                num_layers=2,  # 原来1层
                batch_first=True,
                dropout=0.2
            )

        # Final predictor
        final_dim = hidden_dim
        if cfg.model.use_sector_embedding:
            final_dim += hidden_dim // 4
        if cfg.model.use_history:
            final_dim += hidden_dim // 2

        self.predictor = nn.Sequential(
            nn.Linear(final_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, batch):
        x = self.feature_tower(batch['features'])

        if self.cfg.model.use_sector_embedding and 'sectors' in batch:
            sector_emb = self.sector_embedding(batch['sectors'])
            sector_emb = sector_emb.mean(dim=1)
            x = torch.cat([x, sector_emb], dim=-1)

        if self.cfg.model.use_history and 'historical_features' in batch:
            hist, _ = self.history_encoder(batch['historical_features'])
            hist = hist[:, -1, :]
            x = torch.cat([x, hist], dim=-1)

        return self.predictor(x)

def train_step(model, batch, optimizer, device):
    log_return = batch["log_return"]
    valid_mask = log_return.isfinite()

    if valid_mask.sum() < 10:
        return []

    valid_indices = valid_mask.nonzero(as_tuple=True)[0]
    losses = []

    perm = valid_indices[torch.randperm(valid_indices.numel(), device=valid_indices.device)]

    for start in range(0, perm.numel(), 512):
        idx = perm[start:start+512]
        sub_batch = _index_batch(batch, idx)

        predictions = model(sub_batch).squeeze()
        labels = sub_batch["log_return"]

        loss = F.mse_loss(predictions, labels)

        if not torch.isfinite(loss):
            continue

        optimizer.zero_grad()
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
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()}

            scores = model(batch).squeeze().cpu().numpy()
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
    print("v14c: Large Model (2-3M params)")
    print("=" * 70)

    cfg = get_top10_config()

    train_path = os.path.join(cfg.paths.root_dir, "data", "binary_cache_train_v9")
    val_path = os.path.join(cfg.paths.root_dir, "data", "binary_cache_val_v9")

    print("\n[1/3] Loading data...")
    train_ds = Top10MMapDatasetV8(train_path)
    val_ds = Top10MMapDatasetV8(val_path)

    print(f"Train: {len(train_ds.unique_dates)} days")
    print(f"Val: {len(val_ds.unique_dates)} days")

    print("\n[2/3] Building large model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = LargeTwoTowerRanker(cfg).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {num_params:,} ({num_params/1e6:.1f}M)")
    print(f"v12 had: 549,796 ({num_params/549796:.1f}x larger)")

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

        val_spearman = evaluate(model, val_ds, device)

        print(f"\nEpoch {epoch+1}:")
        print(f"  Loss: {np.mean(epoch_losses) if epoch_losses else 0:.4f}")
        print(f"  Spearman: {val_spearman:.4f}")

        if val_spearman > best_spearman:
            best_spearman = val_spearman
            torch.save(model.state_dict(), f"{CHECKPOINT_DIR}/best.pt")
            print("  ✓ Saved")

    print("\n" + "=" * 70)
    print(f"Best: {best_spearman:.4f}, v12: 0.0583")
    print(f"Improvement: {(best_spearman-0.0583)/0.0583*100:+.1f}%")
    print("=" * 70)
