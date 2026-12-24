#coding=utf8


"""
多目标预测模型 - 预测6个关键指标
"""
import torch
import torch.nn as nn

from src.training.objectives import MultiTaskObjective, build_target_criterion
from typing import Dict, List, Tuple, Optional, Any
import numpy as np

from config.config import ModelConfig


class MultiTargetPredictor(nn.Module):
    """多目标预测模型"""

    def __init__(self, config: ModelConfig, num_numerical_features: int, num_sectors: int, num_global_features: int):
        """
        初始化模型

        Args:
            config: 模型配置
            num_numerical_features: 数值特征数量
            num_sectors: 行业类别数量
        """
        super().__init__()
        self.config = config
        self.num_numerical_features = num_numerical_features
        self.num_sectors = num_sectors
        self.num_global_features = num_global_features

        # 行业嵌入层
        self.sector_embedding = nn.Embedding(num_sectors, config.sector_embedding_dim)
        self.use_lstm = hasattr(config, 'lstm_hidden_size') and config.lstm_hidden_size > 0
        # 总特征维度 = 数值特征 + 行业嵌入特征
        total_feature_dim = num_numerical_features + config.sector_embedding_dim
        if self.use_lstm:
            total_feature_dim += config.lstm_hidden_size
        self.feature_extractor = self._build_feature_extractor(
            total_feature_dim, config.predictor_hidden_dims
        )

        # LSTM和注意力（可选，保留原有）
        if self.use_lstm:
            self.lstm = nn.LSTM(
                input_size=num_numerical_features,
                hidden_size=config.lstm_hidden_size,
                num_layers=config.lstm_num_layers,
                batch_first=True,
                dropout=config.predictor_dropout_rate if config.lstm_num_layers > 1 else 0,
                bidirectional=False
            )
            # 添加LayerNorm对LSTM输出进行归一化
            self.lstm_norm = nn.LayerNorm(config.lstm_hidden_size)

            self.attention = nn.MultiheadAttention(
                embed_dim=config.lstm_hidden_size,
                num_heads=config.attention_heads,
                dropout=config.predictor_dropout_rate,
                batch_first=True
            )
            self.use_lstm = True
        else:
            self.use_lstm = False

        # 批量归一化
        self.batch_norm = nn.BatchNorm1d(config.predictor_hidden_dims[-1]) if config.predictor_use_batch_norm else None

        # 全局特征提取器（用于市场目标）
        if num_global_features > 0:
            self.global_feature_extractor = self._build_feature_extractor(
                num_global_features, config.predictor_hidden_dims
            )
        else:
            self.global_feature_extractor = None
        # 打印调试信息
        print(
            f"模型初始化: 数值特征={num_numerical_features}, 行业数量={num_sectors}, 行业嵌入维度={config.sector_embedding_dim}")
        print(f"总特征维度: {total_feature_dim}")

        # 目标变量列表（从配置中获取）
        self.target_columns = getattr(config, 'target_columns', [
            'next_2d_7d_log_return',
            'next_1d_buy_timing',
            'next_2d_rank_score',
            'next_2d_sector_strength',
            'next_2d_log_return_over_sectors',
            'next_2d_market_positive_log_return',
            'next_2d_7d_max_drawdown'
        ])
        self.stock_target_columns = [t for t in self.target_columns if t != 'next_2d_market_positive_log_return']
        self.market_target_name = 'next_2d_market_positive_log_return'
        pointwise_criteria = {
            name: build_target_criterion(name, self._should_use_sigmoid(name))
            for name in self.target_columns
        }
        self.pointwise_objective = (
            MultiTaskObjective(pointwise_criteria) if pointwise_criteria else None
        )
        # 个股预测头（每个目标一个头）
        self.prediction_heads = nn.ModuleDict()     # 存储特征提取部分
        self.logits_layers = nn.ModuleDict()  # 存储最后的 Linear 层
        self.use_sigmoid = {}  # 记录是否使用 sigmoid

        for target_name in self.stock_target_columns:
            use_sigmoid = self._should_use_sigmoid(target_name)
            feat_layer, logits_layer, _ = self._build_prediction_head(
                config.predictor_hidden_dims[-1], 1, use_sigmoid
            )
            self.prediction_heads[target_name] = feat_layer
            self.logits_layers[target_name] = logits_layer
            self.use_sigmoid[target_name] = use_sigmoid

            # self.prediction_heads[target_name] = self._build_prediction_head(
            #     config.predictor_hidden_dims[-1], 1, use_sigmoid
            # )

        # 市场目标预测头
        if self.market_target_name in self.target_columns:
            use_sigmoid_market = True
            market_feat_layer, market_logits_layer, _ = self._build_prediction_head(
                config.predictor_hidden_dims[-1], 1, use_sigmoid_market
            )
            self.prediction_heads[self.market_target_name] = market_feat_layer
            self.logits_layers[self.market_target_name] = market_logits_layer
            self.use_sigmoid[self.market_target_name] = use_sigmoid_market

            # # 市场目标使用sigmoid，因为是概率
            # self.prediction_heads[self.market_target_name] = self._build_prediction_head(
            #     config.predictor_hidden_dims[-1], 1, True
            # )

        # 初始化权重
        self._init_weights()

    def _should_use_sigmoid(self, target_name: str) -> bool:
        """判断目标变量是否应该使用sigmoid激活函数"""
        # 分类目标或概率目标使用sigmoid
        sigmoid_targets = [
            'next_1d_buy_timing',  # 买入时机，应该是0-1之间的概率
            'next_2d_7d_log_return',
            'next_2d_rank_score',  # 排名得分，通常0-1
            'next_2d_sector_strength',  # 行业强度，0-1
            'next_2d_log_return_over_sectors',  # 板块超额，0-1
            'next_2d_market_positive_log_return',  # 市场正收益，0-1
            'next_2d_7d_max_drawdown',  # 最大回撤，0-1
            'has_limit_in_next_3d'
        ]

        return any(sigmoid_name in target_name for sigmoid_name in sigmoid_targets)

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
        feature_layers = [
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.config.predictor_dropout_rate * 0.5)
        ]
        logits_layer = nn.Linear(input_dim // 2, output_dim)
        return nn.Sequential(*feature_layers), logits_layer, use_sigmoid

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
                nn.init.normal_(module.weight, mean=0, std=0.1)

    def forward(self, features: torch.Tensor, sectors: torch.Tensor,
                global_features: Optional[torch.Tensor] = None,
                historical_data: Optional[torch.Tensor] = None, return_logits=False):
        """
        前向传播

        Args:
            features: 数值特征 [batch_size, num_features]
            sectors: 行业索引 [batch_size, num_sectors]
            historical_data: 历史数据 [batch_size, seq_len, feature_dim]

        Returns:
            预测结果字典
        """
        batch_size = features.shape[0]

        # 处理行业特征
        # 确保sectors是长整型
        sectors = sectors.long()
        sector_features = []
        num_sector_tags = sectors.shape[1]
        for i in range(num_sector_tags):
            sector_emb = self.sector_embedding(sectors[:, i])  # [batch_size, embed_dim]
            sector_features.append(sector_emb)

        # 平均池化行业特征
        if sector_features:
            sector_features = torch.stack(sector_features, dim=1)  # [batch_size, num_sectors, embed_dim]
            sector_features = torch.mean(sector_features, dim=1)  # [batch_size, embed_dim]
        else:
            # 如果没有行业特征，使用零向量
            sector_features = torch.zeros(batch_size, self.config.sector_embedding_dim, device=features.device)

        # 个股特征合并
        if historical_data is not None and self.use_lstm:
            # 使用LSTM处理时间序列
            lstm_input = historical_data

            # 通过LSTM
            lstm_output, (hidden_state, cell_state) = self.lstm(lstm_input) # lstm_output: [batch, seq_len, hidden]
            # 对LSTM输出进行LayerNorm
            lstm_output = self.lstm_norm(lstm_output)
            # 应用注意力
            attn_output, attn_weights = self.attention(
                lstm_output, lstm_output, lstm_output
            )

            # 取最后一个时间步
            temporal_features = attn_output[:, -1, :]  # [batch_size, hidden_size]

            # 合并特征
            combined_features = torch.cat([features, sector_features, temporal_features], dim=1)
        else:
            # 无历史数据，仅使用当前特征
            combined_features = torch.cat([features, sector_features], dim=1)

        # 个股特征提取
        extracted_features = self.feature_extractor(combined_features)
        # 批量归一化
        if self.batch_norm:
            extracted_features = self.batch_norm(extracted_features)
        # 个股预测
        predictions = {}
        logits_dict = {} if return_logits else None
        for target_name in self.stock_target_columns:
            feat = self.prediction_heads[target_name](extracted_features)  # 中间特征
            logits = self.logits_layers[target_name](feat)  # 线性输出
            if self.use_sigmoid[target_name]:
                pred = torch.sigmoid(logits)
            else:
                pred = logits
            predictions[target_name] = pred
            if return_logits:
                logits_dict[target_name] = logits

            #
            # pred = self.prediction_heads[target_name](extracted_features)
            # predictions[target_name] = pred

        # 市场目标预测（使用全局特征）
        if self.market_target_name in self.target_columns:
            if global_features is not None and global_features.shape[
                1] > 0 and self.global_feature_extractor is not None:
                # 提取全局特征
                global_extracted = self.global_feature_extractor(global_features)  # [batch_size, hidden_dim]
                # 通过市场目标的特征层
                market_feat = self.prediction_heads[self.market_target_name](global_extracted)
                # 计算 logits
                market_logits = self.logits_layers[self.market_target_name](market_feat)
                if self.use_sigmoid[self.market_target_name]:
                    market_pred = torch.sigmoid(market_logits)
                else:
                    market_pred = market_logits
            else:
                # 没有全局特征时，返回默认值 0.5
                market_pred = torch.full((batch_size, 1), 0.5, device=features.device)
                market_logits = None
            predictions[self.market_target_name] = market_pred
            if return_logits:
                logits_dict[self.market_target_name] = market_logits if market_logits is not None else market_pred

        # 市场目标预测（使用全局特征）
        # if self.market_target_name in self.prediction_heads:
        #     if global_features is not None and global_features.shape[1] > 0 and self.global_feature_extractor is not None:
        #         global_extracted = self.global_feature_extractor(global_features)
        #         market_pred = self.prediction_heads[self.market_target_name](global_extracted)
        #     else:
        #         # 如果没有全局特征，返回默认值0.5
        #         market_pred = torch.full((batch_size, 1), 0.5, device=features.device)
        #     predictions[self.market_target_name] = market_pred

        if return_logits:
            return predictions, logits_dict
        else:
            return predictions

    def compute_loss(self, predictions: Dict[str, torch.Tensor],
                     targets: Dict[str, torch.Tensor],
                     loss_weights: Dict[str, float]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute per-target losses through the shared multi-task objective."""
        if not predictions:
            raise ValueError("predictions must contain at least one target")

        pointwise_predictions = {}
        pointwise_targets = {}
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
        if not pointwise_predictions:
            reference = next(iter(predictions.values()))
            return reference.sum() * 0.0, {}

        result = self.pointwise_objective(
            predictions=pointwise_predictions,
            targets=pointwise_targets,
            task_weights=loss_weights,
        )
        return result.total, {
            name: loss.detach().item()
            for name, loss in result.per_task.items()
        }


    def normalize_losses(self, individual_losses):
        """标准化各个目标的损失值"""
        normalized = {}
        for name, loss in individual_losses.items():
            if name == 'next_2d_log_return_over_sectors':
                # 这个目标的损失值太小，需要放大
                normalized[name] = loss * 10.0  # 经验放大系数
            else:
                normalized[name] = loss
        return normalized

    def predict_batch(self, dataloader, device: str) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """
        批量预测

        Args:
            dataloader: 数据加载器
            device: 设备

        Returns:
            预测值和真实值
        """
        self.eval()

        all_predictions = {k: [] for k in self.prediction_heads.keys()}
        all_targets = {k: [] for k in self.prediction_heads.keys()}

        with torch.no_grad():
            for batch in dataloader:
                # 移动到设备
                features = batch['features'].to(device)
                sectors = batch['sectors'].to(device)
                # 准备目标（假设目标按顺序排列在batch['targets']中）
                targets = {}
                for i, target_name in enumerate(self.target_columns):
                    if i < batch['targets'].shape[1]:
                        targets[target_name] = batch['targets'][:, i].to(device)

                # targets = {k: batch['targets'][:, i].to(device)
                #            for i, k in enumerate(self.prediction_heads.keys())}

                # 预测
                predictions = self(features, sectors)

                # 收集结果
                for k in predictions.keys():
                    all_predictions[k].append(predictions[k].cpu().numpy())
                    all_targets[k].append(targets[k].cpu().numpy())

        # # 合并结果
        # for k in all_predictions.keys():
        #     all_predictions[k] = np.concatenate(all_predictions[k], axis=0)
        #     all_targets[k] = np.concatenate(all_targets[k], axis=0)
        # 合并结果
        for k in all_predictions.keys():
            all_predictions[k] = np.concatenate(all_predictions[k], axis=0) if all_predictions[k] else np.array([])

        for k in all_targets.keys():
            all_targets[k] = np.concatenate(all_targets[k], axis=0) if all_targets[k] else np.array([])

        return all_predictions, all_targets

    def save(self, path: str):
        """保存模型"""
        torch.save({
            'model_state_dict': self.state_dict(),
            'config': self.config,
            'num_numerical_features': self.num_numerical_features,
            'num_sectors': self.num_sectors,
            'target_columns': self.target_columns
        }, path)
        print(f"预测模型保存到: {path}")

    @classmethod
    def load(cls, path: str, device: str = 'cpu'):
        """加载模型"""
        checkpoint = torch.load(path, map_location=device)

        model = cls(
            checkpoint['config'],
            checkpoint['num_numerical_features'],
            checkpoint['num_sectors']
        )

        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)

        return model
