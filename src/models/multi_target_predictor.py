#coding=utf8


"""
多目标预测模型 - 预测6个关键指标
"""
import torch
import torch.nn as nn

from api.components import MLP
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from config.config import ModelConfig


from src.training.objectives import MultiTaskObjective, build_target_criterion
from src.training.objectives.ranking import (
    ApproxNDCGLoss,
    ListMLELoss,
    ListwiseRankingLoss,
    NeuralNDCGLoss,
    RankNetLoss,
    StableListwiseSoftmaxLoss,
)


class FeatureGrouper:
    """根据特征名称自动分类到6个语义组。"""

    GROUP_ORDER = ['price_volume', 'technical', 'market', 'kpl_sector', 'time', 'meta']

    # 分类规则（按优先级，先匹配先赢）
    META_NAMES = {
        'feature_engineered', 'minute_data_available', 'num_minute_records',
        'sector_count', 'technical_default_used'
    }

    KPL_PREFIX = 'kpl_'
    MARKET_PREFIX = 'market_'

    TIME_KEYWORDS = [
        'month', 'quarter', 'season', 'weekday', 'monday', 'friday', 'weekend',
        'holiday', 'day_of_year', 'trading_day', 'earnings_season',
        'winter_effect', 'spring_effect', 'summer_effect', 'autumn_effect',
        'monday_effect', 'friday_effect', 'month_begin_effect', 'month_end_effect',
        'quarter_end_effect', 'quarter_begin_effect', 'pre_holiday_effect',
        'year_end_effect', 'year_begin_effect', 'major_holiday_effect',
        'month_sin', 'month_cos', 'weekday_sin', 'weekday_cos',
        'day_of_year_sin', 'day_of_year_cos', 'season_sin', 'season_cos',
        'is_quarter_end', 'is_month_begin', 'is_year_end', 'is_half_year_end',
        'is_before_weekend', 'is_month_first_trading_day', 'is_monday', 'is_friday',
        'month_position', 'month_phase', 'day_of_year_norm',
        'month_sin_detailed', 'month_cos_detailed',
    ]

    PV_KEYWORDS = [
        'log_return_', 'minute_', 'intraday_', 'momentum_10min', 'momentum_30min',
    ]

    PV_EXACT_NAMES = {
        'vwap', 'price_vwap_ratio', 'buy_sell_ratio', 'large_order_ratio',
        'large_order_volume_ratio', 'large_trade_ratio', 'small_trade_ratio',
        'large_trade_depth', 'avg_trade_size_mean', 'avg_trade_size_std',
        'avg_trade_size', 'avg_impact_cost', 'liquidity_ratio', 'turnover_ratio',
        'turnover_stability', 'avg_recent_spread', 'spread_volatility',
        'recent_volume_concentration', 'volume_concentration',
        'max_consecutive_up', 'max_consecutive_down',
        'price_elasticity', 'price_elasticity_avg', 'price_elasticity_std',
        'last_5min_stability', 'morning_return', 'afternoon_return',
        'last_30min_return',
        'current_high', 'current_low', 'open_price',
        'last_price', 'price_mean', 'close', 'high', 'low',
        'volume_total', 'amount_total', 'daily_return', 'intraday_range',
        'near_limit_up', 'amplitude', 'distance_to_limit_up', 'distance_to_limit_down',
        'volatility', 'price_range', 'price_range_ratio',
        'avg_minute_amount', 'avg_minute_volume', 'avg_trade_price',
        'recent_avg_amplitude', 'recent_max_amplitude', 'avg_trade_amount',
        'return_mean',
    }

    TECH_KEYWORDS = [
        'ma5', 'ma10', 'ma20', 'ma60', 'price_ma', 'ema12', 'ema26', 'ema_diff',
        'bb_', 'rsi', 'macd', 'atr', 'bias_', 'price_position', 'price_position_60',
        'volume_ma', 'volume_ratio_ma', 'volume_std', 'volume_zscore',
        'price_volume_correlation_20', 'volume_breakout',
        'price_trend', 'trend_', 'distance_to_support', 'distance_to_resistance',
        'support_resistance_range', 'channel_position', 'breakout_',
        'ma_bullish', 'ma_bearish', 'ma_golden', 'ma_death',
        'return_std', 'return_skewness', 'return_kurtosis',
        'sharpe_ratio', 'price_percentile', 'price_zscore', 'price_z_score',
        'momentum_acceleration', 'reversal_signal', 'volatility_ratio',
        'volatility_annual', 'high_volatility', 'envelope_',
        'price_extreme', 'price_high', 'price_low', 'price_normal',
        'price_cv', 'price_iqr', 'price_iqr_ratio',
        'momentum_autocorrelation', 'momentum_consistency',
        'momentum_5', 'momentum_10', 'ma_bullish_alignment', 'ma_bearish_alignment',
        'sortino_ratio', 'volatility_range', 'minute_ma', 'minute_return_std',
        'minute_return_skew', 'minute_return_kurtosis', 'minute_return_autocorr',
        'minute_volume_std', 'minute_volume_skew', 'minute_volume_kurtosis',
        'price_efficiency', 'intraday_trend', 'price_acceleration',
        'log_return_std', 'log_return_skew', 'log_return_kurtosis',
        'log_return_range', 'log_return_positive_ratio',
    ]

    @staticmethod
    def classify(feature_names):
        """将特征名列表分类为 {group_name: [index_list]}。"""
        groups = {g: [] for g in FeatureGrouper.GROUP_ORDER}
        for i, name in enumerate(feature_names):
            low = name.lower()
            # Rule 1: Meta (exact match)
            if name in FeatureGrouper.META_NAMES:
                groups['meta'].append(i)
            # Rule 2: KPL sector
            elif low.startswith(FeatureGrouper.KPL_PREFIX):
                groups['kpl_sector'].append(i)
            # Rule 3: Market
            elif low.startswith(FeatureGrouper.MARKET_PREFIX):
                groups['market'].append(i)
            # Rule 4: Time
            elif any(kw in low for kw in FeatureGrouper.TIME_KEYWORDS):
                groups['time'].append(i)
            # Rule 5: Price-volume (checked before technical for overlapping keywords)
            elif (any(kw in low for kw in FeatureGrouper.PV_KEYWORDS) or
                  name in FeatureGrouper.PV_EXACT_NAMES):
                groups['price_volume'].append(i)
            # Rule 6: Technical
            elif any(kw in low for kw in FeatureGrouper.TECH_KEYWORDS):
                groups['technical'].append(i)
            # Rule 7: Default → price_volume
            else:
                groups['price_volume'].append(i)
        # Remove empty groups
        return {k: v for k, v in groups.items() if v}

    @staticmethod
    def verify(group_indices, feature_names):
        """打印分组统计，验证覆盖所有特征。"""
        total = sum(len(v) for v in group_indices.values())
        print(f"特征分组结果 (总计 {total} 个特征):")
        for g in FeatureGrouper.GROUP_ORDER:
            if g in group_indices:
                print(f"  {g}: {len(group_indices[g])} 个")
        uncovered = total - len(feature_names) if feature_names else 0
        if uncovered != 0:
            print(f"  [警告] 未覆盖特征数: {uncovered}")


# ======================== 分组编码器 ========================
class GroupEncoder(MLP):
    """Feature-group encoder backed by the shared configurable MLP."""

    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super().__init__(
            in_dim=input_dim,
            widths=[hidden_dim],
            out_dim=output_dim,
            act="relu",
            dropout=dropout,
            output_act="relu",
        )


class TextEmbeddingLayers(nn.Module):
    """BERT 语义查表 (冻结) + 可训练 Adapter 层。

    每个文本类型:
      text_index → BERT lookup [768-dim, frozen] → Adapter (trainable) → [output_dim]

    BERT 语义关系被完整保留，Adapter 学习任务特定的变换。
    """

    BERT_DIM = 768

    def __init__(self, vocab_sizes: dict, embed_dims: dict,
                 bert_weights: dict = None, dropout: float = 0.1):
        """
        Args:
            vocab_sizes:  {'stock_name': N, 'sw_sector': M, ...}
            embed_dims:   {'stock_name': 16, 'sw_sector': 16, 'kpl_theme': 16, 'level1': 8}
            bert_weights: {'stock_name': [N,768] ndarray, ...}  原始 BERT 向量 (768-dim, frozen)
        """
        super().__init__()
        self._vocab_sizes = vocab_sizes
        self.embed_dims = embed_dims
        self.bert_lookup = nn.ModuleDict()   # 冻结的 BERT 查表
        self.adapters = nn.ModuleDict()       # 可训练 Adapter
        total_out = 0
        self.TEXT_KEYS = ['stock_name', 'qmt_sector', 'sw_sector', 'csrc_sector',
                          'kpl_theme', 'level1']
        for key in self.TEXT_KEYS:
            vs = vocab_sizes.get(key, 1)
            ed = embed_dims.get(key, 16)
            # 冻结的 BERT 查表 (index → 768-dim BERT vector, 不可训练)
            bert_emb = nn.Embedding(max(vs, 1), self.BERT_DIM, padding_idx=None)
            if bert_weights and key in bert_weights and bert_weights[key] is not None:
                w = bert_weights[key]
                if isinstance(w, list):
                    w = torch.tensor(w, dtype=torch.float32)
                elif isinstance(w, np.ndarray):
                    w = torch.from_numpy(w).float()
                if w.ndim == 2 and w.shape[0] >= vs and w.shape[1] == self.BERT_DIM:
                    with torch.no_grad():
                        bert_emb.weight.copy_(w[:vs])
            bert_emb.weight.requires_grad_(False)  # 冻结
            self.bert_lookup[key] = bert_emb
            # 可训练 Adapter: 768 → output_dim
            adapter = nn.Sequential(
                nn.Linear(self.BERT_DIM, ed),
                nn.LayerNorm(ed),
            )
            self.adapters[key] = adapter
            total_out += ed
        self.output_dim = total_out  # 16*5 + 8 = 88
        self.output_norm = nn.LayerNorm(total_out)
        self.dropout = nn.Dropout(dropout)

    def forward(self, text_indices: dict) -> torch.Tensor:
        """
        Args:
            text_indices: {
                'stock_name': LongTensor [B],
                'sw_sector': LongTensor [B, max_sw] (0-padded, mean pooled),
                'kpl_theme': LongTensor [B, max_theme],
                'level1': LongTensor [B, max_l1],
            }
        Returns:
            [B, output_dim] 语义保持 + 任务适配的文本表示
        """
        batch_size = None
        for key in self.TEXT_KEYS:
            idx = text_indices.get(key)
            if idx is not None:
                batch_size = idx.shape[0]
                break
        if batch_size is None:
            batch_size = 1
        device = next(self.parameters()).device

        outputs = []
        for key in self.TEXT_KEYS:
            idx = text_indices.get(key)
            ed = self.embed_dims.get(key, 16)
            if idx is None:
                outputs.append(torch.zeros(batch_size, ed, device=device))
                continue
            idx = idx.to(device)
            # Step 1: 查冻结 BERT 表 (768-dim, 不可训练)
            bert_vec = self.bert_lookup[key](idx)  # [B]→[B,768] or [B,N]→[B,N,768]
            if bert_vec.ndim == 3:
                # 多值 → 均值池化 (ignore index 0 = padding)
                mask = (idx != 0).float().unsqueeze(-1)
                bert_vec = (bert_vec * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            # Step 2: 通过可训练 Adapter
            adapted = self.adapters[key](bert_vec)  # [B, 768] → [B, ed]
            outputs.append(self.dropout(adapted))
        concat = torch.cat(outputs, dim=1)  # [B, total_out]
        return self.output_norm(concat)


# ======================== 多目标预测模型 ========================
def collate_text_indices(text_indices_list):
    """将 list of text_indices dicts 合并为一个 batched dict。"""
    if not text_indices_list or all(not ti for ti in text_indices_list):
        return None
    TEXT_KEYS = ['stock_name', 'qmt_sector', 'sw_sector', 'csrc_sector', 'kpl_theme', 'level1']
    batched = {}
    for key in TEXT_KEYS:
        vals = [ti.get(key, 0) if ti else 0 for ti in text_indices_list]
        if not vals:
            continue
        if isinstance(vals[0], list):
            max_len = max(len(v) for v in vals) if vals else 1
            padded = np.zeros((len(vals), max(max_len, 1)), dtype=np.int64)
            for j, v in enumerate(vals):
                if v:
                    padded[j, :len(v)] = v[:max_len]
            batched[key] = torch.LongTensor(padded)
        else:
            batched[key] = torch.LongTensor(vals)
    return batched if batched else None

class MultiTargetPredictor(nn.Module):
    """多目标预测模型 —— 多编码器架构，按特征语义分组处理。"""

    def __init__(self, config: ModelConfig, num_numerical_features: int,
                     num_sectors: int, num_global_features: int,
                     feature_names=None, group_indices=None,
                     text_vocab_sizes: dict = None,
                     text_bert_weights: dict = None):
            super().__init__()
            self.config = config
            self.num_numerical_features = num_numerical_features
            self.num_sectors = num_sectors
            self.num_global_features = num_global_features

            # ----- 目标列 -----
            self.target_columns = getattr(config, 'target_columns', [
                'next_2d_return_over_5pct', 'next_2d_simple_return', 'next_2d_rank_score',
                'next_2d_7d_max_drawdown', 'has_limit_in_next_3d',
            ])
            self.stock_target_columns = [t for t in self.target_columns if t != 'next_2d_market_positive_log_return']
            self.market_target_name = 'next_2d_market_positive_log_return'
            self.listwise_targets = {'next_2d_rank_score'}
            self.listwise_loss_fn = RankNetLoss(temperature=0.3)
            pointwise_criteria = {
                name: build_target_criterion(name, self._should_use_sigmoid(name))
                for name in self.target_columns
                if name not in self.listwise_targets
            }
            self.pointwise_objective = (
                MultiTaskObjective(pointwise_criteria) if pointwise_criteria else None
            )

            # ----- 特征分组 -----
            if group_indices is not None:
                self.group_indices = group_indices
            elif feature_names is not None:
                self.group_indices = FeatureGrouper.classify(feature_names)
            else:
                self.group_indices = {'price_volume': list(range(num_numerical_features))}
            self.feature_names = feature_names or []
            if self.feature_names:
                FeatureGrouper.verify(self.group_indices, self.feature_names)

            # ----- 分组编码器 -----
            group_dims = getattr(config, 'group_encoder_dims', {
                'price_volume': [32, 16], 'technical': [64, 32],
                'market': [16, 8], 'kpl_sector': [16, 8],
                'time': [32, 16], 'meta': [8, 4],
            })
            self.group_encoders = nn.ModuleDict()
            for g in FeatureGrouper.GROUP_ORDER:
                if g in self.group_indices:
                    in_dim = len(self.group_indices[g])
                    h, out = group_dims[g]
                    self.group_encoders[g] = GroupEncoder(in_dim, h, out,
                                                          config.predictor_dropout_rate)

            # ----- 投影到公共维度 -----
            common_dim = getattr(config, 'cross_group_common_dim', 32)
            self.common_dim = common_dim
            self.group_projections = nn.ModuleDict()
            for g in FeatureGrouper.GROUP_ORDER:
                if g in self.group_encoders:
                    enc_out = group_dims[g][1]
                    self.group_projections[g] = nn.Linear(enc_out, common_dim)

            # ----- 跨组注意力 -----
            attn_heads = getattr(config, 'cross_group_attention_heads', 2)
            self.cross_group_attention = nn.MultiheadAttention(
                embed_dim=common_dim, num_heads=attn_heads,
                dropout=config.predictor_dropout_rate, batch_first=True
            )
            self.active_group_count = len(self.group_encoders)

            # ----- LSTM（仅处理量价特征时序） -----
            self.use_lstm = hasattr(config, 'lstm_hidden_size') and config.lstm_hidden_size > 0
            if self.use_lstm:
                pv_dim = len(self.group_indices.get('price_volume', list(range(num_numerical_features))))
                self.pv_feature_dim = pv_dim
                self.lstm = nn.LSTM(
                    input_size=pv_dim, hidden_size=config.lstm_hidden_size,
                    num_layers=config.lstm_num_layers, batch_first=True,
                    dropout=config.predictor_dropout_rate if config.lstm_num_layers > 1 else 0,
                    bidirectional=False
                )
                self.lstm_norm = nn.LayerNorm(config.lstm_hidden_size)
                self.attention = nn.MultiheadAttention(
                    embed_dim=config.lstm_hidden_size, num_heads=config.attention_heads,
                    dropout=config.predictor_dropout_rate, batch_first=True
                )
            else:
                self.pv_feature_dim = num_numerical_features

            # ----- 行业嵌入 -----
            self.sector_embedding = nn.Embedding(num_sectors, config.sector_embedding_dim)

            # ----- 可训练文本嵌入层 (BERT 初始化，训练时更新) -----
            embed_dims = {'stock_name': 16, 'qmt_sector': 16, 'sw_sector': 16,
                          'csrc_sector': 16, 'kpl_theme': 16, 'level1': 8}
            if text_vocab_sizes is None:
                text_vocab_sizes = {}
            self.text_embed_layers = TextEmbeddingLayers(
                text_vocab_sizes, embed_dims, text_bert_weights,
                dropout=config.predictor_dropout_rate
            )
            self._has_text_embeddings = bool(text_vocab_sizes)

            # ----- 融合网络 -----
            fusion_input_dim = common_dim + config.sector_embedding_dim + self.text_embed_layers.output_dim
            if self.use_lstm:
                fusion_input_dim += config.lstm_hidden_size
            fusion_hidden = getattr(config, 'fusion_hidden_dims', [128, 64])
            self.fusion_network = self._build_feature_extractor(fusion_input_dim, fusion_hidden)

            # ----- 批量归一化 -----
            self.batch_norm = nn.BatchNorm1d(fusion_hidden[-1]) if config.predictor_use_batch_norm else None

            # ----- 全局特征提取器（市场目标） -----
            if num_global_features > 0:
                self.global_feature_extractor = self._build_feature_extractor(
                    num_global_features, config.predictor_hidden_dims
                )
            else:
                self.global_feature_extractor = None

            # ----- 预测头 -----
            self.prediction_heads = nn.ModuleDict()
            self.logits_layers = nn.ModuleDict()
            self.logits_norms = nn.ModuleDict()
            self.use_sigmoid = {}
            head_input_dim = fusion_hidden[-1]

            for target_name in self.stock_target_columns:
                use_sig = self._should_use_sigmoid(target_name)
                feat_layer, logits_layer, logits_norm, _ = self._build_prediction_head(
                    head_input_dim, 1, use_sig
                )
                self.prediction_heads[target_name] = feat_layer
                self.logits_layers[target_name] = logits_layer
                self.logits_norms[target_name] = logits_norm
                self.use_sigmoid[target_name] = use_sig

            if self.market_target_name in self.target_columns:
                m_feat, m_logits, m_norm, _ = self._build_prediction_head(
                    config.predictor_hidden_dims[-1], 1, True
                )
                self.prediction_heads[self.market_target_name] = m_feat
                self.logits_layers[self.market_target_name] = m_logits
                self.logits_norms[self.market_target_name] = m_norm
                self.use_sigmoid[self.market_target_name] = True

            # 统计
            total_params = sum(p.numel() for p in self.parameters())
            print(f"模型初始化: 数值特征={num_numerical_features}, 分组={list(self.group_indices.keys())}, "
                  f"行业={num_sectors}, LSTM={'启用' if self.use_lstm else '禁用'}")
            print(f"总参数量: {total_params:,}")

            self._init_weights()

    def _should_use_sigmoid(self, target_name: str) -> bool:
            """判断目标变量是否应该使用sigmoid激活函数

            使用精确匹配。log_return 可以取负值（股票下跌），不能用sigmoid压缩到(0,1)。
            之前的子串匹配会误判：'next_2d_log_return' in 'next_2d_log_return_over_sectors'。
            """
            sigmoid_targets = {
                'next_2d_rank_score',              # 截面排名归一化，0-1
                'next_2d_7d_max_drawdown',         # 最大回撤，0-1
                'has_limit_in_next_3d',            # 涨停概率，0-1
                'next_2d_return_over_5pct',        # 大涨>5%概率，0-1
            }
            return target_name in sigmoid_targets

    def _build_feature_extractor(self, input_dim, hidden_dims):
            layers = []
            prev_dim = input_dim
            for i, hidden_dim in enumerate(hidden_dims):
                layers.append(nn.Linear(prev_dim, hidden_dim))
                if self.config.predictor_use_batch_norm:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.ReLU())
                if i < len(hidden_dims) - 1:
                    layers.append(nn.Dropout(self.config.predictor_dropout_rate))
                prev_dim = hidden_dim
            return nn.Sequential(*layers)

    def _build_prediction_head(self, input_dim, output_dim, use_sigmoid):
            # 返回 (feature_layers, logits_layer, use_sigmoid)
            feature_layers = nn.Sequential(
                nn.Linear(input_dim, input_dim // 2),
                nn.ReLU(),
                nn.Dropout(self.config.predictor_dropout_rate * 0.5)
            )
            # 输出层（线性）
            logits_layer = nn.Linear(input_dim // 2, output_dim)
            # LayerNorm 放在 logits 之后，稳定输出范围
            logits_norm = nn.LayerNorm(output_dim) if output_dim > 1 else nn.Identity()
            return feature_layers, logits_layer, logits_norm, use_sigmoid

            # layers = [
            #     nn.Linear(input_dim, input_dim // 2),
            #     nn.ReLU(),
            #     nn.Dropout(self.config.predictor_dropout_rate * 0.5),
            #     nn.Linear(input_dim // 2, output_dim)
            # ]
            # if use_sigmoid:
            #     layers.append(nn.Sigmoid())
            # return nn.Sequential(*layers)


    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name_param, param in module.named_parameters():
                    if 'weight' in name_param:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name_param:
                        nn.init.zeros_(param)
            elif isinstance(module, nn.Embedding):
                if hasattr(self, 'text_embed_layers') and hasattr(self.text_embed_layers, 'bert_lookup'):
                    if module in self.text_embed_layers.bert_lookup.values():
                        continue
                nn.init.normal_(module.weight, mean=0, std=0.1)


# ======================== 工具函数 ========================



    def forward(self, features: torch.Tensor, sectors: torch.Tensor,
                global_features: Optional[torch.Tensor] = None,
                historical_data: Optional[torch.Tensor] = None, return_logits=False,
                dates: Optional[List[str]] = None,
                zero_out_groups: Optional[set] = None,
                text_indices: Optional[dict] = None):
        """前向传播 —— 7 阶段多编码器架构。"""
        batch_size = features.shape[0]

        # Phase 1: 特征分组
        group_inputs = {}
        for g in FeatureGrouper.GROUP_ORDER:
            if g in self.group_indices:
                indices = self.group_indices[g]
                group_inputs[g] = features[:, indices]

        # Phase 2: 分组编码
        group_encoded = {}
        for g in FeatureGrouper.GROUP_ORDER:
            if g in group_inputs:
                enc = self.group_encoders[g](group_inputs[g])
                if zero_out_groups and g in zero_out_groups:
                    enc = torch.zeros_like(enc)
                group_encoded[g] = enc

        # Phase 3: 投影 + 跨组注意力
        projected = []
        for g in FeatureGrouper.GROUP_ORDER:
            if g in group_encoded:
                projected.append(self.group_projections[g](group_encoded[g]))
        group_stack = torch.stack(projected, dim=1)
        attn_out, _ = self.cross_group_attention(group_stack, group_stack, group_stack)

        # Phase 4: 行业嵌入
        sectors = sectors.long()
        sector_embs = []
        for i in range(sectors.shape[1]):
            sector_embs.append(self.sector_embedding(sectors[:, i]))
        if sector_embs:
            sector_feat = torch.stack(sector_embs, dim=1).mean(dim=1)
        else:
            sector_feat = torch.zeros(batch_size, self.config.sector_embedding_dim, device=features.device)

        # Phase 5: LSTM 时序（仅量价特征）
        if historical_data is not None and self.use_lstm:
            pv_indices = self.group_indices.get('price_volume', list(range(self.num_numerical_features)))
            lstm_in = historical_data[:, :, pv_indices]
            lstm_out, _ = self.lstm(lstm_in)
            lstm_out = self.lstm_norm(lstm_out)
            attn_seq, _ = self.attention(lstm_out, lstm_out, lstm_out)
            temporal_feat = attn_seq[:, -1, :]
        elif self.use_lstm:
            temporal_feat = torch.zeros(batch_size, self.config.lstm_hidden_size, device=features.device)
        else:
            temporal_feat = None

        # Phase 6: 逐目标预测
        if text_indices is not None and self._has_text_embeddings:
            text_emb = self.text_embed_layers(text_indices)
        else:
            text_emb = torch.zeros(batch_size, self.text_embed_layers.output_dim, device=features.device)

        predictions = {}
        logits_dict = {} if return_logits else None

        for target_name in self.stock_target_columns:
            group_rep = attn_out.mean(dim=1)
            parts = [group_rep, sector_feat, text_emb]
            if self.use_lstm:
                parts.append(temporal_feat)
            fused = torch.cat(parts, dim=1)

            extracted = self.fusion_network(fused)
            if self.batch_norm:
                extracted = self.batch_norm(extracted)

            feat = self.prediction_heads[target_name](extracted)
            logits = self.logits_layers[target_name](feat)
            logits = self.logits_norms[target_name](logits.unsqueeze(-1)).squeeze(-1)

            if self.use_sigmoid[target_name]:
                logits = torch.clamp(logits, -5.0, 5.0)
                pred = torch.sigmoid(logits)
            else:
                pred = logits
            predictions[target_name] = pred.squeeze()
            if return_logits:
                logits_dict[target_name] = logits

        # Phase 7: 市场目标
        if self.market_target_name in self.target_columns:
            if global_features is not None and global_features.shape[1] > 0 and self.global_feature_extractor is not None:
                g_extracted = self.global_feature_extractor(global_features)
                m_feat = self.prediction_heads[self.market_target_name](g_extracted)
                m_logits = self.logits_layers[self.market_target_name](m_feat)
                m_logits = self.logits_norms[self.market_target_name](m_logits.unsqueeze(-1)).squeeze(-1)
                market_pred = torch.sigmoid(m_logits) if self.use_sigmoid[self.market_target_name] else m_logits
            else:
                market_pred = torch.full((batch_size, 1), 0.5, device=features.device)
                m_logits = None
            predictions[self.market_target_name] = market_pred
            if return_logits:
                logits_dict[self.market_target_name] = m_logits if m_logits is not None else market_pred

        if dates is not None:
            self._last_forward_dates = dates
        if return_logits:
            return predictions, logits_dict
        else:
            return predictions

    def compute_loss(self, predictions, targets, loss_weights, sample_weights=None,
                     dates=None, is_near_limit_up=None, logits_dict=None):
        """Compute configured multi-task objectives and date-grouped ranking terms."""
        reference = next(iter(predictions.values()), None)
        if reference is None:
            raise ValueError("predictions must contain at least one target")
        total_loss = reference.sum() * 0.0
        individual_losses = {}

        pointwise_predictions = {}
        pointwise_targets = {}

        if dates is None:
            dates = [""] * reference.shape[0]
        unique_dates = sorted(set(dates))
        date_to_idx = {date: index for index, date in enumerate(unique_dates)}
        date_indices = torch.tensor(
            [date_to_idx[date] for date in dates],
            device=reference.device,
        )

        for target_name, prediction in predictions.items():
            if target_name not in targets:
                continue
            target = targets[target_name]
            prediction = prediction.squeeze()

            if torch.isnan(prediction).any() or torch.isinf(prediction).any():
                prediction = torch.nan_to_num(
                    prediction, nan=0.5, posinf=1.0, neginf=0.0
                )
            if torch.isnan(target).any() or torch.isinf(target).any():
                target = torch.nan_to_num(
                    target, nan=0.5, posinf=1.0, neginf=0.0
                )

            if target_name in self.listwise_targets:
                relevance = targets.get("next_2d_simple_return", target)
                loss_prediction = (
                    logits_dict[target_name].squeeze()
                    if logits_dict is not None
                    else prediction
                )
                loss = self._compute_listwise_loss(
                    loss_prediction,
                    relevance,
                    date_indices,
                    sample_weights,
                    is_near_limit_up,
                )
                total_loss = total_loss + loss * loss_weights.get(target_name, 1.0)
                individual_losses[target_name] = loss.detach().item()
                continue

            is_binary = self._should_use_sigmoid(target_name)
            if is_binary:
                prediction = torch.clamp(prediction, 1e-7, 1 - 1e-7)

            pointwise_predictions[target_name] = prediction
            pointwise_targets[target_name] = target
        if pointwise_predictions and self.pointwise_objective is None:
            self.pointwise_objective = MultiTaskObjective({
                name: build_target_criterion(name, self._should_use_sigmoid(name))
                for name in pointwise_predictions
            })
        elif self.pointwise_objective is not None:
            for name in pointwise_predictions:
                if name not in self.pointwise_objective.task_names:
                    self.pointwise_objective.add_task(
                        name, build_target_criterion(
                            name, self._should_use_sigmoid(name)
                        )
                    )
        if pointwise_predictions:
            objective_result = self.pointwise_objective(
                predictions=pointwise_predictions,
                targets=pointwise_targets,
                sample_weights=sample_weights,
                task_weights=loss_weights,
            )
            total_loss = total_loss + objective_result.total
            individual_losses.update(
                {
                    name: value.detach().item()
                    for name, value in objective_result.per_task.items()
                }
            )

        return total_loss, individual_losses


    def _compute_listwise_loss(self, predictions, targets, date_indices,
                               sample_weights=None, is_near_limit_up=None):
        """按日期分组的 listwise 排序损失。"""
        device = predictions.device
        unique_dates = torch.unique(date_indices)
        total_loss = torch.tensor(0.0, device=device)
        valid_groups = 0
        for date_idx in unique_dates:
            mask = (date_indices == date_idx)
            group_size = mask.sum().item()
            if group_size < 2:
                continue
            group_pred = predictions[mask]
            group_target = targets[mask]
            if sample_weights is not None:
                group_weights = sample_weights[mask].squeeze()
                group_weights = group_weights / (group_weights.sum() + 1e-8)
            else:
                group_weights = None
            loss = self.listwise_loss_fn(group_pred, group_target)
            total_loss += loss
            valid_groups += 1
        if valid_groups > 0:
            return total_loss / valid_groups
        else:
            return torch.tensor(0.0, device=device, requires_grad=True)

    def normalize_losses(self, individual_losses):
        """标准化损失值。"""
        normalized = {}
        for name, loss in individual_losses.items():
            if name == 'next_2d_log_return_over_sectors':
                normalized[name] = loss * 10.0
            else:
                normalized[name] = loss
        return normalized

    def predict_batch(self, dataloader, device: str):
        """批量预测。"""
        all_predictions = {}
        all_targets = {}
        self.eval()
        with torch.no_grad():
            for batch in dataloader:
                features = batch['features'].to(device)
                sectors = batch['sectors'].to(device)
                historical = batch.get('historical_features')
                if historical is not None:
                    historical = historical.to(device)
                preds = self(features, sectors, historical_data=historical)
                for k, v in preds.items():
                    v_np = v.cpu().numpy()
                    if v_np.ndim == 0:
                        v_np = np.array([v_np])
                    all_predictions.setdefault(k, []).append(v_np)
                if 'targets' in batch:
                    for k, v in batch['targets'].items():
                        v_np = v.cpu().numpy() if hasattr(v, 'cpu') else np.array(v)
                        if v_np.ndim == 0:
                            v_np = np.array([v_np])
                        all_targets.setdefault(k, []).append(v_np)
        for k in all_predictions:
            all_predictions[k] = np.concatenate(all_predictions[k], axis=0) if all_predictions[k] else np.array([])
        for k in all_targets:
            all_targets[k] = np.concatenate(all_targets[k], axis=0) if all_targets[k] else np.array([])
        return all_predictions, all_targets

    def save(self, path: str):
        """保存模型。"""
        bert_weights = {}
        if self._has_text_embeddings:
            for key, bert_lookup in self.text_embed_layers.bert_lookup.items():
                bert_weights[key] = bert_lookup.weight.data.cpu().numpy()
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config,
            'num_numerical_features': self.num_numerical_features,
            'num_sectors': self.num_sectors,
            'num_global_features': self.num_global_features,
            'target_columns': self.target_columns,
            'listwise_targets': self.listwise_targets,
            'feature_names': self.feature_names,
            'group_indices': self.group_indices,
            'text_vocab_sizes': getattr(self.text_embed_layers, '_vocab_sizes', {}),
            'text_bert_weights': bert_weights,
            'model_format_version': 4,
        }, path)
        print(f"[Model] saved to {path}")

    @classmethod
    def load(cls, path: str, device: str = 'cpu', feature_names=None,
             text_vocab_sizes=None, text_bert_weights=None):
        """加载模型，兼容新旧 checkpoint。"""
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        fn = checkpoint.get('feature_names', feature_names)
        gi = checkpoint.get('group_indices', None)
        ngf = checkpoint.get('num_global_features', 0)
        tvs = checkpoint.get('text_vocab_sizes', text_vocab_sizes)
        tbw = checkpoint.get('text_bert_weights', text_bert_weights)
        model = cls(
            config=checkpoint['config'],
            num_numerical_features=checkpoint['num_numerical_features'],
            num_sectors=checkpoint['num_sectors'],
            num_global_features=ngf,
            feature_names=fn,
            group_indices=gi,
            text_vocab_sizes=tvs,
            text_bert_weights=tbw,
        )
        if 'listwise_targets' in checkpoint:
            model.listwise_targets = checkpoint['listwise_targets']
        state_key = 'model_state_dict' if 'model_state_dict' in checkpoint else 'predictor_state_dict'
        state_dict = checkpoint[state_key]
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[Model] missing {len(missing)} keys (new layers init randomly)")
        if unexpected:
            print(f"[Model] ignoring {len(unexpected)} obsolete keys")
        model.to(device)
        return model
