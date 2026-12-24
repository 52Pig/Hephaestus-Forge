#!/usr/bin/env python3
"""
v18e: 多epoch集成

基于v12的epoch 5/8/10三个模型简单平均
- 零训练成本
- 利用已有checkpoints
- 预期Capture 13% → 16%+
"""
import sys
import os
sys.path.insert(0, 'D:/tool/pycharm_workspace/Hephaestus-Forge')

import torch
import numpy as np
from scipy.stats import spearmanr

from recall.top10_exploration.config import get_top10_config
from recall.top10_exploration.data.dataset_v8 import Top10MMapDatasetV8
from recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from recall.top10_exploration.training.eval_top10_ranker_v8_fast import _load_day_batch

def load_model(checkpoint_path, cfg, device):
    """加载单个模型"""
    model = TwoTowerRankerV7(cfg).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

def ensemble_predict(models, batch):
    """集成预测 - 简单平均"""
    predictions = []
    for model in models:
        with torch.no_grad():
            pred = model(batch)
            predictions.append(pred)

    # 简单平均
    ensemble_pred = torch.stack(predictions).mean(dim=0)
    return ensemble_pred

def evaluate_ensemble(models, dataset, device, max_days=100):
    """评估集成模型"""
    all_scores = []
    all_labels = []

    eval_dates = dataset.unique_dates[:max_days]

    for date in eval_dates:
        try:
            batch = _load_day_batch(dataset, date)
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            log_return = batch["log_return"]
            valid_mask = log_return.isfinite()

            if valid_mask.sum() < 10:
                continue

            # 集成预测
            scores = ensemble_predict(models, batch).cpu().numpy()
            labels = log_return.cpu().numpy()

            valid_idx = valid_mask.cpu().numpy()
            scores = scores[valid_idx]
            labels = labels[valid_idx]

            all_scores.extend(scores.tolist())
            all_labels.extend(labels.tolist())

        except Exception as e:
            print(f"  警告: {date} 失败: {e}")
            continue

    if len(all_scores) < 100:
        return 0.0

    corr, _ = spearmanr(all_scores, all_labels)
    return corr if np.isfinite(corr) else 0.0

def main():
    print("=" * 70)
    print("v18e: 多Epoch集成")
    print("=" * 70)

    cfg = get_top10_config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载验证集
    print("\n[1/3] 加载数据...")
    val_dataset = Top10MMapDatasetV8("D:/tool/pycharm_workspace/Hephaestus-Forge/recall/top10_exploration/data/binary_cache_val_v9")
    print(f"验证天数: {len(val_dataset.unique_dates)}")

    # 加载多个epoch模型
    print("\n[2/3] 加载模型...")
    checkpoint_dir = "artifacts/checkpoints/mse_baseline_v12_full"
    epochs = [5, 8, 10]

    models = []
    for epoch in epochs:
        checkpoint_path = f"{checkpoint_dir}/epoch_{epoch}.pt"
        print(f"  加载 epoch {epoch}...")
        model = load_model(checkpoint_path, cfg, device)
        models.append(model)

    print(f"\n集成策略: 简单平均 ({len(models)}个模型)")

    # 评估单个模型
    print("\n[3/3] 评估...")
    print("\n单模型性能:")
    for i, (model, epoch) in enumerate(zip(models, epochs)):
        corr = evaluate_ensemble([model], val_dataset, device, max_days=100)
        print(f"  Epoch {epoch}: Spearman = {corr:.4f}")

    # 评估集成模型
    print("\n集成模型性能:")
    ensemble_corr = evaluate_ensemble(models, val_dataset, device, max_days=100)
    print(f"  集成 Spearman = {ensemble_corr:.4f}")

    # 对比
    print("\n" + "=" * 70)
    print("结果对比:")
    print("=" * 70)
    print(f"v12 baseline (epoch 10): 0.0583")
    print(f"v18e 集成模型:           {ensemble_corr:.4f}")

    if ensemble_corr > 0.0583:
        improvement = ensemble_corr - 0.0583
        print(f"\n提升: +{improvement:.4f} ({improvement/0.0583*100:.1f}%)")
        if ensemble_corr > 0.08:
            print("[成功] 达到0.08目标!")
        else:
            print("[进步] 超过baseline但未达到0.08目标")
    else:
        print(f"\n下降: {ensemble_corr - 0.0583:.4f}")
        print("[失败] 集成未带来提升")

    print("=" * 70)

if __name__ == "__main__":
    main()
