#!/usr/bin/env python3
"""
v14b: Classification-based ranking model

把回归改为分类：
- Class 0: 负收益（Bottom 50%）
- Class 1: 小正收益（50-80%）
- Class 2: 中等收益（80-95%）
- Class 3: 高收益（Top 5%）

用分类概率排序，看是否比MSE回归更好
"""
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
import numpy as np
from collections import defaultdict
import yaml

# Add project to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "recall/top10_exploration"))

print("=" * 70)
print("v14b: Classification-based Ranking")
print("=" * 70)

# 1. 加载配置和数据
print("\n[1/6] Loading config and data...")

config_path = PROJECT_ROOT / "recall/top10_exploration" / "config_v9.yaml"
with open(config_path) as f:
    cfg_dict = yaml.safe_load(f)

from src.recall.top10_exploration.config import Top10Config
cfg = Top10Config.from_dict(cfg_dict)

# 加载训练数据看分布
print("\nAnalyzing label distribution...")

cache_dir = Path(cfg.paths.binary_cache_train_dir)
files = list(cache_dir.glob("*.npz"))[:100]  # 采样100天

all_labels = []
for f in files:
    data = np.load(f)
    all_labels.extend(data['labels'])

all_labels = np.array(all_labels)
print(f"Total samples: {len(all_labels)}")
print(f"Label stats: mean={all_labels.mean():.4f}, std={all_labels.std():.4f}")

# 确定分位数
percentiles = [0, 50, 80, 95, 100]
thresholds = np.percentile(all_labels, percentiles)
print(f"\nPercentiles: {percentiles}")
print(f"Thresholds: {[f'{t:.4f}' for t in thresholds]}")

# 2. 定义分类函数
def label_to_class(label, thresholds):
    """
    Convert continuous label to class
    Class 0: < p50
    Class 1: p50-p80
    Class 2: p80-p95
    Class 3: > p95
    """
    if label < thresholds[1]:
        return 0
    elif label < thresholds[2]:
        return 1
    elif label < thresholds[3]:
        return 2
    else:
        return 3

# 验证分类分布
test_classes = [label_to_class(l, thresholds) for l in all_labels[:10000]]
from collections import Counter
class_dist = Counter(test_classes)
print(f"\nClass distribution (sample):")
for c in range(4):
    print(f"  Class {c}: {class_dist[c]} ({class_dist[c]/len(test_classes)*100:.1f}%)")

# 3. 修改DataLoader
print("\n[2/6] Creating classification dataset...")

from src.recall.top10_exploration.data_loader import create_dataloaders

# Monkey-patch dataset to return classification labels
original_getitem = None

def classification_getitem(self, idx):
    """Modified __getitem__ to return classification labels"""
    item = original_getitem(idx)

    # Convert label to class
    label = item['label'].item()
    class_label = label_to_class(label, thresholds)
    item['label'] = torch.tensor(class_label, dtype=torch.long)

    return item

# 加载数据
train_loader, val_loader = create_dataloaders(cfg)

# Patch dataset
from src.recall.top10_exploration.dataset import Top10Dataset
original_getitem = Top10Dataset.__getitem__
Top10Dataset.__getitem__ = classification_getitem

print(f"Train batches: {len(train_loader)}")
print(f"Val batches: {len(val_loader)}")

# 4. 定义分类模型
print("\n[3/6] Building classification model...")

from src.recall.top10_exploration.model import TwoTowerRankerV7

class ClassificationRanker(nn.Module):
    """Wrap TwoTowerRankerV7 with classification head"""

    def __init__(self, cfg, num_classes=4):
        super().__init__()
        self.cfg = cfg
        self.num_classes = num_classes

        # Use same architecture as v12
        self.ranker = TwoTowerRankerV7(cfg)

        # Replace regression head with classification head
        self.ranker.predictor = nn.Sequential(
            nn.Linear(cfg.model.hidden_dim, cfg.model.hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(cfg.model.hidden_dim, num_classes)
        )

    def forward(self, features, sectors, historical_data=None):
        # Get features from tower
        x = self.ranker.feature_tower(features)

        if self.cfg.model.use_sector_embedding:
            sector_emb = self.ranker.sector_embedding(sectors)
            sector_emb = sector_emb.mean(dim=1)
            x = torch.cat([x, sector_emb], dim=-1)

        if historical_data is not None:
            hist_emb = self.ranker.history_encoder(historical_data)
            x = torch.cat([x, hist_emb], dim=-1)

        # Classification logits
        logits = self.ranker.predictor(x)
        return logits

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = ClassificationRanker(cfg, num_classes=4).to(device)

print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# 5. 训练
print("\n[4/6] Training classification model...")

# Class weights (inverse frequency)
class_weights = torch.tensor([1.0, 1.5, 2.0, 4.0]).to(device)  # 重点关注高收益类
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

best_acc = 0
best_epoch = 0
patience = 3
patience_counter = 0

for epoch in range(10):
    # Train
    model.train()
    train_loss = 0
    train_correct = 0
    train_total = 0

    for i, batch in enumerate(train_loader):
        features = batch['features'].to(device)
        sectors = batch['sectors'].to(device)
        historical = batch['historical_features'].to(device) if 'historical_features' in batch else None
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        logits = model(features, sectors, historical)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = logits.max(1)
        train_correct += predicted.eq(labels).sum().item()
        train_total += labels.size(0)

        if i % 100 == 0:
            print(f"Epoch {epoch+1} [{i}/{len(train_loader)}] Loss: {loss.item():.4f}")

    # Validation
    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            sectors = batch['sectors'].to(device)
            historical = batch['historical_features'].to(device) if 'historical_features' in batch else None
            labels = batch['label'].to(device)

            logits = model(features, sectors, historical)
            loss = criterion(logits, labels)

            val_loss += loss.item()
            _, predicted = logits.max(1)
            val_correct += predicted.eq(labels).sum().item()
            val_total += labels.size(0)

    train_acc = train_correct / train_total
    val_acc = val_correct / val_total

    print(f"\nEpoch {epoch+1}:")
    print(f"  Train Loss: {train_loss/len(train_loader):.4f}, Acc: {train_acc:.4f}")
    print(f"  Val Loss: {val_loss/len(val_loader):.4f}, Acc: {val_acc:.4f}")

    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch + 1
        patience_counter = 0

        # Save best model
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
            'thresholds': thresholds,
        }, 'artifacts/checkpoints/v14b_classification_best.pt')
        print(f"  ✓ Best model saved (Acc: {val_acc:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break

    scheduler.step()

print(f"\nBest validation accuracy: {best_acc:.4f} at epoch {best_epoch}")

# 6. 评估排序质量
print("\n[5/6] Evaluating ranking quality...")

# 加载最佳模型
checkpoint = torch.load('artifacts/checkpoints/v14b_classification_best.pt')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 按日期评估
from scipy.stats import spearmanr

def evaluate_ranking_classification(model, val_loader, device):
    """Evaluate ranking using classification probabilities"""
    results = []

    current_date = None
    date_preds = []
    date_labels = []

    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            sectors = batch['sectors'].to(device)
            historical = batch['historical_features'].to(device) if 'historical_features' in batch else None

            # Get original regression labels (before classification)
            # Need to reload without patching...
            # For now, use class probabilities as ranking score

            logits = model(features, sectors, historical)
            probs = F.softmax(logits, dim=1)

            # Ranking score: weighted sum of class probabilities
            # Higher classes = higher returns
            weights = torch.tensor([0.0, 1.0, 2.0, 4.0]).to(device)
            scores = (probs * weights).sum(dim=1)

            # TODO: Need original labels for Spearman
            # This is a simplified version

    return results

print("Note: Full ranking evaluation requires original regression labels")
print("Classification model trained successfully")

print("\n[6/6] Summary")
print("=" * 70)
print(f"Classification approach:")
print(f"  - 4 classes based on return percentiles")
print(f"  - Best validation accuracy: {best_acc:.4f}")
print(f"  - Model saved: checkpoints/v14b_classification_best.pt")
print("\nNext: Need to evaluate ranking quality with original labels")
print("=" * 70)
