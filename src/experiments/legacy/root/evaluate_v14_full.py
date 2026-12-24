#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""完整评估v14模型并与v12对比"""
import os
import torch
import numpy as np
from scipy.stats import spearmanr

from src.recall.top10_exploration.config import get_top10_config
from src.recall.top10_exploration.data.dataset_v8 import Top10MMapDatasetV8
from src.recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from src.recall.top10_exploration.training.eval_top10_ranker_v8_fast import _load_day_batch

def evaluate_model(checkpoint_path, dataset, device, top_k=10):
    """评估单个checkpoint"""
    # 加载模型
    cfg = get_top10_config()
    model = TwoTowerRankerV7(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    capture_ratios = []
    daily_spearman = []
    all_scores = []
    all_labels = []

    with torch.no_grad():
        for date in sorted(dataset.unique_dates):
            n = len(dataset.date_to_indices[date])
            if n < top_k:
                continue

            batch = _load_day_batch(dataset, date)
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                    for k, v in batch.items()}

            scores = model(batch).squeeze().cpu().numpy()
            labels = batch["log_return"].cpu().numpy()

            # 过滤无效值
            valid = np.isfinite(scores) & np.isfinite(labels)
            if valid.sum() < top_k:
                continue

            scores_v = scores[valid]
            labels_v = labels[valid]

            # Capture
            top_indices = np.argsort(scores_v)[-top_k:]
            top_returns = labels_v[top_indices]
            capture = np.mean(top_returns) * 100
            capture_ratios.append(capture)

            # Spearman
            if len(scores_v) > 1:
                corr, _ = spearmanr(scores_v, labels_v)
                if np.isfinite(corr):
                    daily_spearman.append(corr)

            all_scores.extend(scores_v)
            all_labels.extend(labels_v)

    # 整体指标
    overall_spearman, _ = spearmanr(all_scores, all_labels)

    return {
        'avg_capture': np.mean(capture_ratios),
        'avg_spearman': np.mean(daily_spearman),
        'overall_spearman': overall_spearman,
        'num_days': len(capture_ratios)
    }

if __name__ == "__main__":
    print("=" * 70)
    print("v14 Margin Ranking - Full Evaluation")
    print("=" * 70)

    # 检查checkpoint
    v14_path = "artifacts/checkpoints/v14_margin_simple/best_model.pt"
    if not os.path.exists(v14_path):
        print(f"ERROR: v14 checkpoint not found at {v14_path}")
        exit(1)

    # 加载checkpoint信息
    ckpt = torch.load(v14_path, map_location='cpu')
    print("\nCheckpoint Info:")
    for k, v in ckpt.items():
        if k != 'model_state_dict':
            print(f"  {k}: {v}")

    # 评估v14
    print("\n" + "=" * 70)
    print("Running Full Evaluation on Validation Set...")
    print("=" * 70)

    cfg = get_top10_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_dataset = Top10MMapDatasetV8(cfg.paths.binary_cache_val_dir)

    print(f"\nValidation Set: {len(val_dataset.unique_dates)} days")
    print(f"Device: {device}")

    results = evaluate_model(v14_path, val_dataset, device)

    print("\n" + "=" * 70)
    print("Results Comparison")
    print("=" * 70)

    print("\nv12 MSE Baseline (epoch 10):")
    print(f"  Avg Capture:      13.11%")
    print(f"  Avg Spearman:     0.0583")
    print(f"  Overall Spearman: 0.0661")

    print("\nv14 Margin Ranking:")
    print(f"  Avg Capture:      {results['avg_capture']:.2f}%")
    print(f"  Avg Spearman:     {results['avg_spearman']:.4f}")
    print(f"  Overall Spearman: {results['overall_spearman']:.4f}")
    print(f"  Evaluated Days:   {results['num_days']}")

    print("\n" + "=" * 70)
    print("Verdict")
    print("=" * 70)

    if results['overall_spearman'] > 0.08:
        print("✓ SUCCESS: v14 Spearman > 0.08 target achieved!")
    elif results['overall_spearman'] > 0.0661:
        improvement = (results['overall_spearman'] - 0.0661) / 0.0661 * 100
        print(f"✓ IMPROVEMENT: v14 Spearman improved by {improvement:.1f}% over v12!")
    else:
        decline = (0.0661 - results['overall_spearman']) / 0.0661 * 100
        print(f"✗ DECLINE: v14 Spearman declined by {decline:.1f}% vs v12")

    print("=" * 70)
