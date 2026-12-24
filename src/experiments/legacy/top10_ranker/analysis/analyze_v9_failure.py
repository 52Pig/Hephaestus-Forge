# recall/top10_exploration/analysis/analyze_v9_failure.py
# coding=utf8
"""
分析 v9 GRPO 模型为什么 Capture 正（9.13%）但 Spearman 负相关（-0.0686）。

这是一个关键的失败案例：模型学会了"捕获收益"，但排序逻辑与真实收益相反。

分析维度：
1. 分数分布：v9 模型输出的分数分布特征
2. 排序逆转：对比 v9 分数排序 vs 真实收益排序
3. 高波动股偏好：检查 v9 是否倾向高波动股
4. 对比 v12：同一批股票上 v9 vs v12 的打分差异

用法：
    cd D:/tool/pycharm_workspace/Hephaestus-Forge
    python -m recall.top10_exploration.analysis.analyze_v9_failure
"""
from __future__ import annotations

import logging
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr, pearsonr
from torch.utils.data import DataLoader

from src.recall.top10_exploration.config import get_top10_config
from src.recall.top10_exploration.data.dataset_v8 import Top10MMapDatasetV8
from src.recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from src.recall.top10_exploration.training.train_top10_ranker_v8 import (
    full_day_collate_fn,
    _move_batch_to_device,
    _index_batch,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

EVAL_CHUNK = 512
SAMPLE_DAYS = 50  # 采样分析的天数


def _load_day_batch(dataset: Top10MMapDatasetV8, date: str):
    """加载某一天的全部样本"""
    indices = dataset.date_to_indices[date]
    batch = [dataset[i] for i in indices]
    return full_day_collate_fn(batch)


def analyze_single_day(
    date: str,
    batch: Dict,
    v9_model,
    v12_model,
    device: torch.device,
) -> Dict:
    """分析单日的模型行为"""
    batch = _move_batch_to_device(batch, device)

    log_return = batch["log_return"]
    valid_mask = log_return.isfinite()
    n_valid = int(valid_mask.sum().item())

    if n_valid < 20:  # 太少样本跳过
        return None

    valid_idx = valid_mask.nonzero(as_tuple=True)[0]
    sub_batch = _index_batch(batch, valid_idx)

    # 获取真实收益
    labels = sub_batch["log_return"].float().cpu().numpy()

    # 获取波动率特征（如果有）
    tech_scalars = sub_batch.get("right_tech_scalars")
    volatility = None
    if tech_scalars is not None and tech_scalars.shape[1] >= 6:
        # Vol20 是 tech_scalars 的第6维（索引5）
        volatility = tech_scalars[:, 5].cpu().numpy()

    # v9 模型打分（不分块，避免左塔维度不匹配）
    v9_model.eval()
    with torch.no_grad():
        v9_scores = v9_model(sub_batch).float().cpu().numpy()

    # v12 模型打分（不分块，避免左塔维度不匹配）
    v12_model.eval()
    with torch.no_grad():
        v12_scores = v12_model(sub_batch).float().cpu().numpy()

    # 计算相关系数
    v9_spearman, _ = spearmanr(v9_scores, labels)
    v12_spearman, _ = spearmanr(v12_scores, labels)

    v9_pearson, _ = pearsonr(v9_scores, labels)
    v12_pearson, _ = pearsonr(v12_scores, labels)

    # 计算 Top-10 overlap
    v9_top10_idx = np.argsort(v9_scores)[-10:]
    v12_top10_idx = np.argsort(v12_scores)[-10:]
    true_top10_idx = np.argsort(labels)[-10:]

    v9_overlap = len(set(v9_top10_idx) & set(true_top10_idx))
    v12_overlap = len(set(v12_top10_idx) & set(true_top10_idx))

    # 分析波动率偏好
    v9_vol_corr = None
    v12_vol_corr = None
    if volatility is not None:
        v9_vol_corr, _ = spearmanr(v9_scores, volatility)
        v12_vol_corr, _ = spearmanr(v12_scores, volatility)

    return {
        "date": date,
        "n_valid": n_valid,
        "v9_spearman": v9_spearman,
        "v12_spearman": v12_spearman,
        "v9_pearson": v9_pearson,
        "v12_pearson": v12_pearson,
        "v9_top10_overlap": v9_overlap,
        "v12_top10_overlap": v12_overlap,
        "v9_vol_corr": v9_vol_corr,
        "v12_vol_corr": v12_vol_corr,
        "v9_scores": v9_scores,
        "v12_scores": v12_scores,
        "labels": labels,
        "volatility": volatility,
    }


def main():
    cfg = get_top10_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"使用设备: {device}")

    # 加载 v9 模型
    v9_checkpoint = "recall/top10_exploration/checkpoints/checkpoint_v9_epoch30.pt"
    if not os.path.exists(v9_checkpoint):
        raise FileNotFoundError(f"v9 模型不存在: {v9_checkpoint}")

    logger.info(f"加载 v9 模型: {v9_checkpoint}")
    v9_model = TwoTowerRankerV7(cfg).to(device)
    v9_ckpt = torch.load(v9_checkpoint, map_location=device, weights_only=False)
    v9_model.load_state_dict(v9_ckpt["model_state_dict"])
    v9_model.eval()

    # 加载 v12 模型
    v12_checkpoint = "checkpoints/mse_baseline_v12_full/final_model.pt"
    if not os.path.exists(v12_checkpoint):
        raise FileNotFoundError(f"v12 模型不存在: {v12_checkpoint}")

    logger.info(f"加载 v12 模型: {v12_checkpoint}")
    v12_model = TwoTowerRankerV7(cfg).to(device)
    v12_ckpt = torch.load(v12_checkpoint, map_location=device, weights_only=False)
    v12_model.load_state_dict(v12_ckpt["model_state_dict"])
    v12_model.eval()

    # 加载验证集（使用 v9 的缓存）
    val_cache_dir = "recall/top10_exploration/data/binary_cache_val_v9"
    if not os.path.exists(val_cache_dir):
        raise FileNotFoundError(f"验证集缓存不存在: {val_cache_dir}")

    logger.info(f"加载验证集: {val_cache_dir}")
    val_dataset = Top10MMapDatasetV8(val_cache_dir)
    logger.info(f"验证集: {len(val_dataset.unique_dates)} 个交易日")

    # 采样分析
    dates = sorted(val_dataset.unique_dates)
    sample_dates = dates[::len(dates)//SAMPLE_DAYS][:SAMPLE_DAYS]

    logger.info(f"分析 {len(sample_dates)} 个采样日期...")

    results = []
    for i, date in enumerate(sample_dates):
        batch = _load_day_batch(val_dataset, date)
        result = analyze_single_day(date, batch, v9_model, v12_model, device)

        if result is not None:
            results.append(result)

            if (i + 1) % 10 == 0:
                logger.info(f"进度: {i+1}/{len(sample_dates)}")

    # 汇总分析
    logger.info("\n" + "=" * 80)
    logger.info("v9 vs v12 对比分析")
    logger.info("=" * 80)

    # 平均指标
    v9_spearman_mean = np.mean([r["v9_spearman"] for r in results if np.isfinite(r["v9_spearman"])])
    v12_spearman_mean = np.mean([r["v12_spearman"] for r in results if np.isfinite(r["v12_spearman"])])

    v9_overlap_mean = np.mean([r["v9_top10_overlap"] for r in results])
    v12_overlap_mean = np.mean([r["v12_top10_overlap"] for r in results])

    logger.info(f"\n排序相关性 (Spearman):")
    logger.info(f"  v9  平均: {v9_spearman_mean:.4f} (负相关说明排序逆转)")
    logger.info(f"  v12 平均: {v12_spearman_mean:.4f}")

    logger.info(f"\nTop-10 Overlap (真实前10重叠数):")
    logger.info(f"  v9  平均: {v9_overlap_mean:.2f} / 10")
    logger.info(f"  v12 平均: {v12_overlap_mean:.2f} / 10")

    # 波动率偏好
    v9_vol_corrs = [r["v9_vol_corr"] for r in results if r["v9_vol_corr"] is not None]
    v12_vol_corrs = [r["v12_vol_corr"] for r in results if r["v12_vol_corr"] is not None]

    if v9_vol_corrs:
        logger.info(f"\n波动率偏好 (分数 vs Vol20 相关性):")
        logger.info(f"  v9  平均: {np.mean(v9_vol_corrs):.4f}")
        logger.info(f"  v12 平均: {np.mean(v12_vol_corrs):.4f}")

    # 找出最典型的逆转案例
    logger.info(f"\n最典型的逆转案例 (v9 Spearman最负的5天):")
    sorted_results = sorted(results, key=lambda x: x["v9_spearman"])
    for i, r in enumerate(sorted_results[:5], 1):
        logger.info(f"  {i}. {r['date']}: v9 Spearman={r['v9_spearman']:.4f}, "
                   f"v12 Spearman={r['v12_spearman']:.4f}, "
                   f"v9 overlap={r['v9_top10_overlap']}, v12 overlap={r['v12_top10_overlap']}")

    logger.info("\n" + "=" * 80)
    logger.info("结论:")
    logger.info("=" * 80)

    if v9_spearman_mean < 0:
        logger.info("v9 模型平均 Spearman 为负，确认存在排序逆转问题。")
        logger.info("可能原因：")
        logger.info("  1. GRPO 训练目标与评估目标不一致")
        logger.info("  2. 高波动股在 reward 分布两端都出现，梯度方向混乱")
        logger.info("  3. head-weighted softmax 放大了错误的信号")

    if v9_overlap_mean > 5:
        logger.info(f"\nv9 虽然排序逆转，但 Top-10 overlap 仍有 {v9_overlap_mean:.1f}，")
        logger.info("说明模型学会了识别极端收益股票（高波动），但排序方向错了。")

    logger.info("\n建议：")
    logger.info("  1. 放弃 GRPO，使用 MSE 或 pairwise ranking loss")
    logger.info("  2. 如果继续尝试 RL，需要彻底重新设计 reward 和训练目标")
    logger.info("  3. v12 MSE baseline 已经证明架构有效，继续优化 v12 更有价值")


if __name__ == "__main__":
    main()
