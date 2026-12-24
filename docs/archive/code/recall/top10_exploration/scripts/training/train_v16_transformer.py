"""
v16: Transformer架构 + 自注意力机制

突破思路:
1. 放弃Two-Tower架构,改用Transformer直接建模股票间关系
2. 每天所有股票作为一个序列,用自注意力学习相对强弱
3. 直接输出每只股票的排序分数

预期: Transformer的全局建模能力可能突破当前瓶颈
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
from recall.top10_exploration.training.eval_top10_ranker_v8_fast import _load_day_batch

NUM_EPOCHS = 15
CHECKPOINT_DIR = "artifacts/checkpoints/v16_transformer"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

class StockTransformerRanker(nn.Module):
    """基于Transformer的股票排序模型"""
    def __init__(self, cfg):
        super().__init__()

        # 特征投影
        self.stock_id_embed = nn.Embedding(cfg.model.max_stock_vocab, cfg.model.stock_id_embed_dim)

        # 计算输入特征维度
        # right features: stock_id(24) + name_emb(32) + theme_emb(32) +
        #                 price_slope(7) + volume_slope(7) + momentum(3) +
        #                 volume_feat(3) + return_seq(5) + volume_seq(5) + tech_scalars(6)
        input_dim = (cfg.model.stock_id_embed_dim +
                    cfg.feature.text_adapter_dim * 2 +  # name + theme
                    len(cfg.feature.lookback_periods) * 2 +  # price + volume slope
                    len(cfg.feature.momentum_horizons) * 2 +  # momentum + volume_feat
                    cfg.feature.momentum_horizons[-1] * 2 +  # return_seq + volume_seq
                    6)  # tech_scalars

        d_model = 256

        # 投影到统一维度
        self.input_proj = nn.Linear(input_dim, d_model)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=8,
            dim_feedforward=512,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)

        # 输出层
        self.output_head = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1)
        )

    def forward(self, batch):
        """
        输入: batch中所有股票的特征
        输出: [batch_size] 每只股票的排序分数
        """
        # 提取特征
        stock_id_emb = self.stock_id_embed(batch["right_stock_id"])  # [B, 24]

        # 拼接所有特征
        features = torch.cat([
            stock_id_emb,
            batch["right_name_emb"],
            batch["right_theme_emb"],
            batch["right_price_slope"],
            batch["right_volume_slope"],
            batch["right_momentum"],
            batch["right_volume_feat"],
            batch["right_return_seq"],
            batch["right_volume_seq"],
            batch["right_tech_scalars"]
        ], dim=-1)  # [B, input_dim]

        # 投影
        x = self.input_proj(features)  # [B, d_model]

        # 添加位置编码(简单版本:随机初始化)
        x = x.unsqueeze(0)  # [1, B, d_model] - 单个batch视为序列

        # Transformer编码
        x = self.transformer(x)  # [1, B, d_model]
        x = x.squeeze(0)  # [B, d_model]

        # 输出分数
        scores = self.output_head(x).squeeze(-1)  # [B]

        return scores

def train_step(model, batch, optimizer, device):
    """训练一天"""
    log_return = batch["log_return"]
    valid_mask = log_return.isfinite()
    n_valid = int(valid_mask.sum().item())

    if n_valid < 10:
        return None

    try:
        # 前向传播
        scores = model(batch).float()
        labels = log_return.float()

        # 只对有效样本计算loss
        valid_scores = scores[valid_mask]
        valid_labels = labels[valid_mask]

        # 使用MSE loss (简单有效)
        loss = F.mse_loss(valid_scores, valid_labels)

        if not torch.isfinite(loss):
            return None

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        return loss.item()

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

                scores = model(batch).cpu().numpy()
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
    print("v16: Transformer Ranker")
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
    model = StockTransformerRanker(cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"参数量: {n_params:,}")
    print(f"设备: {device}")
    print(f"架构: Transformer (3 layers, 8 heads)")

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
    if best_corr > 0.08:
        print(f"[成功] 达到目标!")
    elif best_corr > 0.0583:
        print(f"[进步] 超过v12: +{(best_corr - 0.0583):.4f}")
    else:
        print(f"[失败] 未超过v12")
    print("=" * 70)

if __name__ == "__main__":
    main()
