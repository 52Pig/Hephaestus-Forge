# coding=utf8
"""
多目标预测模型 - 与检查点完全匹配的版本
位置：Hephaestus-Forge/models/multi_target_predictor.py
"""
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
import numpy as np

from config.config import ModelConfig


class MultiTargetPredictor(nn.Module):
    """多目标预测模型（与检查点完全匹配）"""

    def __init__(self, config: ModelConfig, num_numerical_features: int, num_sectors: int, num_global_features: int):
        super().__init__()
        self.config = config
        self.num_numerical_features = num_numerical_features
        self.num_sectors = num_sectors
        self.num_global_features = num_global_features

        # 行业嵌入层
        self.sector_embedding = nn.Embedding(num_sectors, config.sector_embedding_dim)

        # 主特征提取器（数值特征 + 行业嵌入）
        main_input_dim = num_numerical_features + config.sector_embedding_dim
        self.feature_extractor = self._build_feature_extractor(main_input_dim, [256, 128, 64])

        # 全局特征提取器
        if num_global_features > 0:
            self.global_feature_extractor = self._build_feature_extractor(num_global_features, [256, 128, 64])
        else:
            self.global_feature_extractor = None

        # LSTM层（输入为主特征，隐藏层64）
        self.lstm = nn.LSTM(
            input_size=main_input_dim,
            hidden_size=config.lstm_hidden_size,
            num_layers=config.lstm_num_layers,
            batch_first=True,
            dropout=config.predictor_dropout_rate if config.lstm_num_layers > 1 else 0,
            bidirectional=False
        )

        # 注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=config.lstm_hidden_size,
            num_heads=config.attention_heads,
            dropout=config.predictor_dropout_rate,
            batch_first=True
        )

        # 最后的批归一化（作用在融合后的特征上，维度64）
        self.batch_norm = nn.BatchNorm1d(64) if config.predictor_use_batch_norm else None

        # 预测头（每个目标一个两层MLP）
        self.prediction_heads = nn.ModuleDict()
        # 目标列表（与检查点一致）
        target_names = [
            'next_2d_7d_log_return',
            'next_1d_buy_timing',
            'next_2d_rank_score',
            'next_2d_sector_strength',
            'next_2d_log_return_over_sectors',
            'next_2d_7d_max_drawdown',
            'next_2d_market_positive_log_return'
        ]
        for name in target_names:
            # 两层线性：64 -> 32 -> 1，中间有ReLU和Dropout
            self.prediction_heads[name] = nn.Sequential(
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Dropout(config.predictor_dropout_rate * 0.5),
                nn.Linear(32, 1)
            )

        self._init_weights()

    def _build_feature_extractor(self, input_dim: int, hidden_dims: List[int]) -> nn.Sequential:
        """构建特征提取器（线性 + BN + ReLU + Dropout）"""
        layers = []
        prev_dim = input_dim
        for i, h_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            if i < len(hidden_dims) - 1:
                layers.append(nn.Dropout(self.config.predictor_dropout_rate))
            prev_dim = h_dim
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.1)

    def forward(self, features: torch.Tensor, sectors: torch.Tensor,
                global_features: Optional[torch.Tensor] = None,
                historical_data: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        前向传播（与检查点逻辑一致）
        """
        batch_size = features.shape[0]

        # 行业嵌入
        sectors = sectors.long()
        if sectors.dim() == 1:
            sectors = sectors.unsqueeze(1)
        sector_embs = []
        for i in range(sectors.shape[1]):
            sector_embs.append(self.sector_embedding(sectors[:, i]))
        sector_feat = torch.stack(sector_embs, dim=1).mean(dim=1)  # [batch, embed_dim]

        # 主特征（数值 + 行业）
        main_input = torch.cat([features, sector_feat], dim=1)  # [batch, 237]

        # 主特征提取
        main_feat = self.feature_extractor(main_input)  # [batch, 64]

        # 全局特征提取（如果有）
        if global_features is not None and self.global_feature_extractor is not None:
            global_feat = self.global_feature_extractor(global_features)  # [batch, 64]
            # 融合方式：相加（与检查点权重分布匹配）
            fused_feat = main_feat + global_feat
        else:
            fused_feat = main_feat

        # LSTM（输入为主特征，扩展序列维度）
        lstm_input = main_input.unsqueeze(1)  # [batch, 1, 237]
        lstm_out, _ = self.lstm(lstm_input)   # [batch, 1, 64]
        lstm_feat = lstm_out[:, -1, :]        # [batch, 64]

        # 注意力（输入为LSTM输出）
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_feat = attn_out[:, -1, :]        # [batch, 64]

        # 最终特征：融合所有（相加）
        final_feat = fused_feat + lstm_feat + attn_feat

        if self.batch_norm is not None:
            final_feat = self.batch_norm(final_feat)

        # 预测
        predictions = {}
        for name, head in self.prediction_heads.items():
            pred = head(final_feat)
            if self._should_use_sigmoid(name):
                pred = torch.sigmoid(pred)
            predictions[name] = pred
        return predictions

    def _should_use_sigmoid(self, target_name: str) -> bool:
        """判断是否需要sigmoid（与检查点行为一致）"""
        sigmoid_targets = [
            'pred_next_2d_7d_log_return',
            'next_1d_buy_timing',
            'next_2d_rank_score',
            'next_2d_sector_strength',
            'next_2d_log_return_over_sectors',
            'next_2d_market_positive_log_return',
            'next_2d_7d_max_drawdown'
        ]
        return any(t in target_name for t in sigmoid_targets)

    def compute_loss(self, predictions: Dict[str, torch.Tensor],
                     targets: Dict[str, torch.Tensor],
                     loss_weights: Dict[str, float],
                     sample_weights: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """计算损失（与训练代码保持一致，可保留原样）"""
        # 此处可沿用您训练时的损失函数代码，为简洁省略，但您需要保留原文件中的 compute_loss 等方法
        # 由于本模型仅用于推理，此方法不会被调用，可以保留空实现
        return torch.tensor(0.0), {}