#!/usr/bin/env python3
"""
v14简化版训练 - 避免复杂的子批次处理
直接使用完整批次,降低batch_size避免OOM
"""
import sys
import os
sys.path.insert(0, 'D:/tool/pycharm_workspace/Hephaestus-Forge')

import torch
import torch.nn.functional as F
import numpy as np
from scipy.stats import spearmanr

from recall.top10_exploration.config import get_top10_config
from recall.top10_exploration.data.dataset_v8 import Top10MMapDatasetV8
from recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from recall.top10_exploration.training.eval_top10_ranker_v8_fast import _load_day_batch

NUM_EPOCHS = 15
CHECKPOINT_DIR = "artifacts/checkpoints/v14_simple_fixed"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def margin_ranking_loss(scores, labels, margin=0.05):
    """Pairwise margin ranking loss - 优化版"""
    n = scores.size(0)
    if n < 2:
        return torch.tensor(0.0, device=scores.device)

    # 采样配对
    num_pairs = min(200, n * 5)
    losses = []

    for _ in range(num_pairs):
        i, j = torch.randint(0, n, (2,), device=scores.device)
        if i == j:
            continue

        label_diff = labels[i] - labels[j]
        if abs(label_diff.item()) < 0.001:  # 标签相同,跳过
            continue

        # 标签更大的应该有更高的分数
        if label_diff > 0:
            loss = F.relu(margin - (scores[i] - scores[j]))
        else:
            loss = F.relu(margin - (scores[j] - scores[i]))
        losses.append(loss)

    if len(losses) == 0:
        return torch.tensor(0.0, device=scores.device)

    return torch.stack(losses).mean()

def evaluate(model, dataset, device, max_days=100):
    """评估Spearman相关性"""
    model.eval()
    all_scores = []
    all_labels = []

    eval_dates = dataset.unique_dates[:max_days]

    with torch.no_grad():
        for date in eval_dates:
            batch = _load_day_batch(dataset, date)
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            log_return = batch["log_return"]
            valid_mask = log_return.isfinite()

            if valid_mask.sum() < 5:
                continue

            try:
                scores = model(batch).cpu().numpy().flatten()
                labels = log_return.cpu().numpy()

                # 只保留有效的
                valid_idx = valid_mask.cpu().numpy()
                scores = scores[valid_idx]
                labels = labels[valid_idx]

                all_scores.extend(scores.tolist())
                all_labels.extend(labels.tolist())
            except Exception as e:
                print(f"  警告: {date} 评估失败: {e}")
                continue

    if len(all_scores) < 100:
        return 0.0

    corr, _ = spearmanr(all_scores, all_labels)
    return corr if np.isfinite(corr) else 0.0

def main():
    print("=" * 70)
    print("v14: 简化版 Margin Ranking Loss")
    print("=" * 70)

    # 加载配置和数据
    print("\n[1/4] 加载数据...")
    cfg = get_top10_config()

    train_dataset = Top10MMapDatasetV8("D:/tool/pycharm_workspace/Hephaestus-Forge/recall/top10_exploration/data/binary_cache_train_v9")
    val_dataset = Top10MMapDatasetV8("D:/tool/pycharm_workspace/Hephaestus-Forge/recall/top10_exploration/data/binary_cache_val_v9")

    print(f"训练天数: {len(train_dataset)}")
    print(f"验证天数: {len(val_dataset)}")

    # 构建模型
    print("\n[2/4] 构建模型...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TwoTowerRankerV7(cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"参数量: {n_params:,}")
    print(f"设备: {device}")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

    # 训练
    print(f"\n[3/4] 训练 {NUM_EPOCHS} epochs...")
    best_corr = -1.0

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_losses = []

        # 随机打乱训练日期
        train_dates = train_dataset.unique_dates.copy()
        np.random.shuffle(train_dates)

        for i, date in enumerate(train_dates):
            batch = _load_day_batch(train_dataset, date)
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            log_return = batch["log_return"]
            valid_mask = log_return.isfinite()
            n_valid = int(valid_mask.sum().item())

            if n_valid < 10:
                continue

            try:
                # 前向传播 - 使用完整批次
                scores = model(batch).float().squeeze()
                labels = log_return.float()

                # 只对有效样本计算loss
                valid_scores = scores[valid_mask]
                valid_labels = labels[valid_mask]

                loss = margin_ranking_loss(valid_scores, valid_labels, margin=0.05)

                if not torch.isfinite(loss) or loss.item() == 0:
                    continue

                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                epoch_losses.append(loss.item())

                if (i + 1) % 200 == 0:
                    avg_loss = np.mean(epoch_losses[-100:])
                    print(f"  Epoch {epoch+1}/{NUM_EPOCHS}, 天数 {i+1}/{len(train_dates)}, Loss: {avg_loss:.4f}")

            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"  警告: OOM at batch {i}, 跳过")
                    torch.cuda.empty_cache()
                    continue
                else:
                    raise

        # Epoch结束评估
        if len(epoch_losses) > 0:
            avg_loss = np.mean(epoch_losses)
            print(f"\nEpoch {epoch+1} 平均Loss: {avg_loss:.4f}")

        # 验证
        print("验证中...")
        val_corr = evaluate(model, val_dataset, device, max_days=100)
        print(f"验证集 Spearman: {val_corr:.4f}")

        # 保存最佳模型
        if val_corr > best_corr:
            best_corr = val_corr
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_corr': val_corr,
            }, f"{CHECKPOINT_DIR}/best_model.pt")
            print(f"✓ 保存最佳模型 (Spearman: {val_corr:.4f})")

        print()

    # 最终结果
    print("\n[4/4] 训练完成!")
    print("=" * 70)
    print(f"最佳验证集 Spearman: {best_corr:.4f}")
    print(f"v12 baseline: 0.0583")
    print(f"提升: {(best_corr - 0.0583):.4f}")
    print("=" * 70)

if __name__ == "__main__":
    main()
