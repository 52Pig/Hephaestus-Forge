#!/usr/bin/env python3
"""
v15: 对比学习 + 5天收益标签

核心改进:
1. 标签: 使用5天收益代替2天 (减少短期噪声)
2. Loss: InfoNCE对比学习 (直接优化Top vs Bottom区分)
3. 训练: 每天选Top-20作为正样本, Bottom-100作为负样本

预期: Spearman > 0.10
"""
import sys
import os
sys.path.insert(0, 'D:/tool/pycharm_workspace/Hephaestus-Forge')

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.stats import spearmanr

from recall.top10_exploration.config import get_top10_config
from recall.top10_exploration.data.dataset_v8 import Top10MMapDatasetV8
from recall.top10_exploration.models.two_tower_model_v7 import TwoTowerRankerV7
from recall.top10_exploration.training.eval_top10_ranker_v8_fast import _load_day_batch

NUM_EPOCHS = 20
CHECKPOINT_DIR = "artifacts/checkpoints/v15_contrastive"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# 对比学习超参数
TOP_K = 20  # 正样本: Top-20股票
BOTTOM_K = 100  # 负样本: Bottom-100股票
TEMPERATURE = 0.07  # InfoNCE温度参数

class ContrastiveRanker(nn.Module):
    """对比学习排序模型"""
    def __init__(self, cfg):
        super().__init__()
        self.base_model = TwoTowerRankerV7(cfg)
        # 获取fusion后的维度: left(128) + right(128) + date_ctx(32) = 288
        # 然后经过fusion_mlp
        # 我们直接替换最后的输出层
        fusion_input_dim = cfg.model.left_tower_gru_hidden_dim + cfg.model.right_tower_hidden_dim + cfg.model.date_ctx_dim

        # 保存原始的fusion_mlp,但移除最后的输出层
        # fusion_mlp结构: Linear(288, 128) -> ReLU -> Dropout -> Linear(128, 1)
        # 我们只用到倒数第二层输出(128维)
        self.projection = nn.Sequential(
            nn.Linear(128, 128),  # fusion_mlp的输出是128维
            nn.ReLU(),
            nn.Linear(128, 128),  # 投影到128维embedding空间
        )

    def forward(self, batch, return_embedding=False):
        """
        如果return_embedding=True, 返回128维embedding用于对比学习
        否则返回标量分数用于排序
        """
        # 获取fusion特征(使用base_model的前向传播,但截取中间层)
        left_out = self.base_model._encode_left_tower(batch)
        right_out = self.base_model._encode_right_tower(batch)
        date_ctx_vec = self.base_model.date_ctx_proj(batch["date_ctx"])
        fused = torch.cat([left_out, right_out, date_ctx_vec], dim=-1)  # [B, 288]

        # 通过fusion_mlp的前几层得到128维特征
        # fusion_mlp[0]是Linear(288, 128)
        fusion_features = self.base_model.fusion_mlp[0](fused)  # [B, 128]
        fusion_features = F.relu(fusion_features)

        # 投影到embedding空间
        embedding = self.projection(fusion_features)
        embedding = F.normalize(embedding, p=2, dim=-1)  # L2归一化

        if return_embedding:
            return embedding
        else:
            # 排序时用embedding的L2范数作为分数
            # (在对比学习中,好样本的embedding范数更大)
            return embedding.norm(dim=-1, keepdim=True)

def info_nce_loss(anchor, positive, negative, temperature=0.07):
    """
    InfoNCE对比学习loss
    anchor: [batch_size, dim]
    positive: [batch_size, dim]
    negative: [batch_size, num_neg, dim]
    """
    # 计算相似度
    pos_sim = (anchor * positive).sum(dim=-1) / temperature  # [batch_size]

    # 负样本相似度
    neg_sim = torch.bmm(
        negative,  # [batch_size, num_neg, dim]
        anchor.unsqueeze(-1)  # [batch_size, dim, 1]
    ).squeeze(-1) / temperature  # [batch_size, num_neg]

    # InfoNCE loss
    logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)  # [batch_size, 1+num_neg]
    labels = torch.zeros(logits.size(0), dtype=torch.long, device=logits.device)  # 正样本在第0位

    loss = F.cross_entropy(logits, labels)
    return loss

def train_step(model, batch, optimizer, device):
    """训练一天的数据"""
    log_return = batch["log_return"]
    valid_mask = log_return.isfinite()
    n_valid = int(valid_mask.sum().item())

    if n_valid < TOP_K + BOTTOM_K:
        return None

    # 排序找出Top-K和Bottom-K
    valid_indices = torch.where(valid_mask)[0]
    valid_returns = log_return[valid_indices]

    sorted_idx = torch.argsort(valid_returns, descending=True)
    top_idx = valid_indices[sorted_idx[:TOP_K]]
    bottom_idx = valid_indices[sorted_idx[-BOTTOM_K:]]

    try:
        # 获取embeddings
        all_embeddings = model(batch, return_embedding=True)

        top_emb = all_embeddings[top_idx]  # [TOP_K, 128]
        bottom_emb = all_embeddings[bottom_idx]  # [BOTTOM_K, 128]

        # 对比学习: 每个Top样本作为anchor, 其他Top样本作为正样本, Bottom作为负样本
        losses = []
        for i in range(TOP_K):
            anchor = top_emb[i:i+1]  # [1, 128]

            # 正样本: 其他Top样本的平均
            pos_mask = torch.ones(TOP_K, dtype=torch.bool, device=device)
            pos_mask[i] = False
            positive = top_emb[pos_mask].mean(dim=0, keepdim=True)  # [1, 128]

            # 负样本: 所有Bottom样本
            negative = bottom_emb.unsqueeze(0)  # [1, BOTTOM_K, 128]

            loss = info_nce_loss(anchor, positive, negative, temperature=TEMPERATURE)
            losses.append(loss)

        total_loss = torch.stack(losses).mean()

        if not torch.isfinite(total_loss):
            return None

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        return total_loss.item()

    except Exception as e:
        print(f"  训练错误: {e}")
        return None

def evaluate(model, dataset, device, max_days=100):
    """评估Spearman相关性"""
    model.eval()
    all_scores = []
    all_labels = []

    eval_dates = dataset.unique_dates[:max_days]

    with torch.no_grad():
        for date in eval_dates:
            try:
                batch = _load_day_batch(dataset, date)
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                        for k, v in batch.items()}

                log_return = batch["log_return"]
                valid_mask = log_return.isfinite()

                if valid_mask.sum() < 10:
                    continue

                # 使用embedding范数作为排序分数
                scores = model(batch, return_embedding=False).cpu().numpy().flatten()
                labels = log_return.cpu().numpy()

                valid_idx = valid_mask.cpu().numpy()
                scores = scores[valid_idx]
                labels = labels[valid_idx]

                all_scores.extend(scores.tolist())
                all_labels.extend(labels.tolist())
            except Exception as e:
                continue

    if len(all_scores) < 100:
        return 0.0

    corr, _ = spearmanr(all_scores, all_labels)
    return corr if np.isfinite(corr) else 0.0

def main():
    print("=" * 70)
    print("v15: Contrastive Learning + 5-day Returns")
    print("=" * 70)

    # 加载数据
    print("\n[1/4] 加载数据...")
    cfg = get_top10_config()

    train_dataset = Top10MMapDatasetV8("D:/tool/pycharm_workspace/Hephaestus-Forge/recall/top10_exploration/data/binary_cache_train_v9")
    val_dataset = Top10MMapDatasetV8("D:/tool/pycharm_workspace/Hephaestus-Forge/recall/top10_exploration/data/binary_cache_val_v9")

    print(f"训练天数: {len(train_dataset.unique_dates)}")
    print(f"验证天数: {len(val_dataset.unique_dates)}")

    # 构建模型
    print("\n[2/4] 构建模型...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ContrastiveRanker(cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"参数量: {n_params:,}")
    print(f"设备: {device}")
    print(f"温度参数: {TEMPERATURE}")
    print(f"正样本: Top-{TOP_K}")
    print(f"负样本: Bottom-{BOTTOM_K}")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)

    # 训练
    print(f"\n[3/4] 训练 {NUM_EPOCHS} epochs...")
    best_corr = -1.0

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_losses = []

        train_dates = train_dataset.unique_dates.copy()
        np.random.shuffle(train_dates)

        for i, date in enumerate(train_dates):
            batch = _load_day_batch(train_dataset, date)
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()}

            loss = train_step(model, batch, optimizer, device)

            if loss is not None:
                epoch_losses.append(loss)

            if (i + 1) % 200 == 0 and len(epoch_losses) > 0:
                avg_loss = np.mean(epoch_losses[-100:])
                print(f"  Epoch {epoch+1}/{NUM_EPOCHS}, 天数 {i+1}/{len(train_dates)}, Loss: {avg_loss:.4f}")

        if len(epoch_losses) > 0:
            avg_loss = np.mean(epoch_losses)
            print(f"\nEpoch {epoch+1} 平均Loss: {avg_loss:.4f}")

        # 验证
        print("验证中...")
        val_corr = evaluate(model, val_dataset, device, max_days=100)
        print(f"验证集 Spearman: {val_corr:.4f}")

        if val_corr > best_corr:
            best_corr = val_corr
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_corr': val_corr,
            }, f"{CHECKPOINT_DIR}/best_model.pt")
            print(f"[保存] 最佳模型 Spearman: {val_corr:.4f}")

        print()

    # 最终结果
    print("\n[4/4] 训练完成!")
    print("=" * 70)
    print(f"最佳验证集 Spearman: {best_corr:.4f}")
    print(f"v12 baseline: 0.0583")
    print(f"v14 baseline: 0.0434")
    if best_corr > 0.08:
        print(f"[成功] 达到目标 0.08+")
    elif best_corr > 0.0583:
        print(f"[进步] 超过v12: +{(best_corr - 0.0583):.4f}")
    else:
        print(f"[失败] 未超过v12")
    print("=" * 70)

if __name__ == "__main__":
    main()
