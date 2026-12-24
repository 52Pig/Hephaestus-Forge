# recall/top10_exploration/training/train_mse_baseline_v12_full.py
# coding=utf8
"""
基于 v12 诊断实验的结论，将 MSE baseline 扩展到全量 679 天训练集。

v12 诊断实验证明：在 300 天训练子集上，MSE baseline（全量样本 + MSE 回归）
能拿到 Avg Capture=10.46%、Overall Spearman=0.0162，接近 GBDT baseline
的 11.14% / 0.0277，证明 TwoTowerRankerV7 架构本身有能力学到信号。

相比之下，v8 listwise GRPO（即使修复 demean baseline 问题后）依然在
epoch 1 就发生模型坍缩（所有输出饱和到 +20.0），无法训练。

本脚本直接采用 MSE baseline 作为生产训练方式，使用全部 679 天训练数据
（20170103-20180327），在完整 379 天验证集（20250102-20260728）上评估。

用法：
    cd "D:/tool/pycharm_workspace/Hephaestus-Forge"
    python -u -m recall.top10_exploration.training.train_mse_baseline_v12_full
"""
from __future__ import annotations

import logging
import os
import time
from collections import OrderedDict, defaultdict
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from src.recall.top10_exploration.config import get_top10_config
from src.recall.top10_exploration.data.dataset_v8 import Top10MMapDatasetV8
from src.recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from src.recall.top10_exploration.training.eval_top10_ranker_v8_fast import _load_day_batch
from src.recall.top10_exploration.training.train_top10_ranker_v8 import (
    STOCK_ID_WD,
    FullDayBatchSampler,
    HardwareGuard,
    _index_batch,
    _move_batch_to_device,
    _sanitize_features,
    full_day_collate_fn,
)

logger = logging.getLogger(__name__)

NUM_EPOCHS = 10
TRAIN_CHUNK = 512
TOP_K = 10
CHECKPOINT_DIR = "artifacts/checkpoints/mse_baseline_v12_full"


def _mse_train_step(model, batch, optimizer, device, grad_clip_norm: float) -> "list[float]":
    """全量当天样本 MSE 回归，按 TRAIN_CHUNK 切块做多步更新。"""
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
        scores = model(sub_batch).float()
        target = sub_batch["log_return"].float()
        loss = F.mse_loss(scores, target)
        if not torch.isfinite(loss):
            continue
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        if not torch.isfinite(total_norm):
            optimizer.zero_grad(set_to_none=True)
            continue
        optimizer.step()
        losses.append(loss.item())
    return losses


def _evaluate_full(model, dataset: Top10MMapDatasetV8, device: torch.device, top_k: int = TOP_K):
    model.eval()
    capture_ratios, daily_spearman = [], []
    all_scores, all_labels = [], []
    with torch.no_grad():
        for i, date in enumerate(sorted(dataset.unique_dates)):
            n = len(dataset.date_to_indices[date])
            if n < top_k:
                continue
            batch = _load_day_batch(dataset, date)
            batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            score_parts = []
            for start in range(0, n, TRAIN_CHUNK):
                end = min(start + TRAIN_CHUNK, n)
                sub = {k: (v[start:end] if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                score_parts.append(model(sub).float().cpu())
                del sub
            scores = torch.cat(score_parts).numpy()
            labels = batch["log_return"].float().cpu().numpy()
            finite = np.isfinite(labels)
            scores, labels = scores[finite], labels[finite]

            model_top_idx = np.argsort(scores)[-top_k:]
            model_top_return = labels[model_top_idx].sum()
            oracle_top_idx = np.argsort(labels)[-top_k:]
            oracle_top_return = labels[oracle_top_idx].sum()
            if oracle_top_return > 0:
                capture_ratios.append(model_top_return / oracle_top_return)
            corr, _ = spearmanr(scores, labels)
            if np.isfinite(corr):
                daily_spearman.append(corr)

            all_scores.append(scores)
            all_labels.append(labels)
            del batch, score_parts
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if (i + 1) % 50 == 0:
                logger.info("已评估 %d/%d 个交易日 (%s)", i + 1, len(dataset.unique_dates), date)
    model.train()

    scores_flat = np.concatenate(all_scores)
    labels_flat = np.concatenate(all_labels)
    avg_capture = float(np.mean(capture_ratios) * 100) if capture_ratios else float("nan")
    avg_spearman = float(np.mean(daily_spearman)) if daily_spearman else float("nan")
    overall_spearman, _ = spearmanr(scores_flat, labels_flat)

    logger.info("=" * 60)
    logger.info("MSE baseline 全量训练 完整验证集评估结果（%d 个交易日）:", len(daily_spearman))
    logger.info("  Avg Capture ratio      : %.2f%%", avg_capture)
    logger.info("  Avg daily Spearman     : %.4f", avg_spearman)
    logger.info("  Overall Spearman       : %.4f", float(overall_spearman))
    logger.info("=" * 60)

    return avg_capture, avg_spearman, overall_spearman


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = get_top10_config()
    tcfg = cfg.training
    device = torch.device(cfg.model.device if torch.cuda.is_available() else "cpu")

    train_dataset = Top10MMapDatasetV8(os.path.join(cfg.paths.root_dir, "data", "binary_cache_train_v8"))
    logger.info(
        "训练集（全量）：%d 个交易日（%s ~ %s），%d 个样本",
        len(train_dataset.unique_dates),
        train_dataset.unique_dates[0],
        train_dataset.unique_dates[-1],
        len(train_dataset),
    )

    val_dataset = Top10MMapDatasetV8(os.path.join(cfg.paths.root_dir, "data", "binary_cache_val_v8"))
    logger.info("验证集：%d 个交易日，%d 个样本", len(val_dataset.unique_dates), len(val_dataset))

    batch_sampler = FullDayBatchSampler(train_dataset, shuffle=True, min_samples_per_day=tcfg.min_samples_per_day)
    loader = DataLoader(
        train_dataset, batch_sampler=batch_sampler, collate_fn=full_day_collate_fn, num_workers=0,
    )

    model = TwoTowerRankerV7(cfg).to(device)
    stock_id_params = list(model.stock_id_embedding.parameters())
    stock_id_param_ids = {id(p) for p in stock_id_params}
    other_params = [p for p in model.parameters() if id(p) not in stock_id_param_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": stock_id_params, "weight_decay": STOCK_ID_WD},
            {"params": other_params, "weight_decay": tcfg.weight_decay},
        ],
        lr=tcfg.learning_rate,
    )

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    guard = HardwareGuard(cfg)
    guard.start()

    t0 = time.time()
    try:
        for epoch in range(1, NUM_EPOCHS + 1):
            model.train()
            losses = []
            for batch in loader:
                batch = _move_batch_to_device(batch, device)
                batch = _sanitize_features(batch)
                step_losses = _mse_train_step(model, batch, optimizer, device, tcfg.grad_clip_norm)
                losses.extend(step_losses)

                if guard.check():
                    logger.warning("HardwareGuard tripped (%s), stopping early.", guard.trip_reason)
                    return

            avg_loss = sum(losses) / len(losses) if losses else float("nan")
            logger.info("epoch=%2d avg_mse_loss=%.6f n_steps=%d", epoch, avg_loss, len(losses))

            checkpoint_path = os.path.join(CHECKPOINT_DIR, f"epoch_{epoch}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "avg_loss": avg_loss,
            }, checkpoint_path)
            logger.info("已保存 checkpoint: %s", checkpoint_path)

        logger.info("训练完成，用时 %.1f 分钟。开始在完整验证集上评估 ...", (time.time() - t0) / 60.0)
        avg_cap, avg_spear, overall_spear = _evaluate_full(model, val_dataset, device)

        final_path = os.path.join(CHECKPOINT_DIR, "final_model.pt")
        torch.save({
            "model_state_dict": model.state_dict(),
            "avg_capture": avg_cap,
            "avg_spearman": avg_spear,
            "overall_spearman": overall_spear,
        }, final_path)
        logger.info("已保存最终模型: %s", final_path)

    finally:
        guard.stop()


if __name__ == "__main__":
    main()
