#coding=utf8


"""
多目标预测模型 - 预测6个关键指标
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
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

        # 总特征维度 = 数值特征 + 行业嵌入特征
        total_feature_dim = num_numerical_features + config.sector_embedding_dim
        self.feature_extractor = self._build_feature_extractor(
            total_feature_dim, config.predictor_hidden_dims
        )


        # 打印调试信息
        print(
            f"模型初始化: 数值特征={num_numerical_features}, 行业数量={num_sectors}, 行业嵌入维度={config.sector_embedding_dim}")
        print(f"总特征维度: {total_feature_dim}")

        # LSTM层（用于处理时间序列）
        self.lstm = nn.LSTM(
            input_size=total_feature_dim,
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

        # 特征提取层
        feature_extractor_input_dim = total_feature_dim
        print(f"特征提取器输入维度: {feature_extractor_input_dim}")
        self.feature_extractor = self._build_feature_extractor(
            feature_extractor_input_dim,
            config.predictor_hidden_dims
        )

        # 多头预测层
        # 根据配置创建预测头
        self.prediction_heads = nn.ModuleDict()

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
        # 根据目标变量类型确定是否使用sigmoid
        for target_name in self.target_columns:
            use_sigmoid = self._should_use_sigmoid(target_name)
            self.prediction_heads[target_name] = self._build_prediction_head(
                config.predictor_hidden_dims[-1], 1, use_sigmoid
            )

        # 批量归一化
        self.batch_norm = nn.BatchNorm1d(config.predictor_hidden_dims[-1]) if config.predictor_use_batch_norm else None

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
            'next_2d_market_positive_log_return',  # 市场正收益，0-1
            'next_2d_7d_max_drawdown'  # 最大回撤，0-1
        ]
        ## 训练样本里已经做过目标的sigmoid
        # sigmoid_targets = []
        return any(sigmoid_name in target_name for sigmoid_name in sigmoid_targets)

    def _build_feature_extractor(self, input_dim: int, hidden_dims: List[int]) -> nn.Sequential:
        """构建特征提取器"""
        layers = []

        prev_dim = input_dim
        for i, hidden_dim in enumerate(hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))

            if self.config.predictor_use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))

            layers.append(nn.ReLU())

            if i < len(hidden_dims) - 1:  # 除了最后一层都加dropout
                layers.append(nn.Dropout(self.config.predictor_dropout_rate))

            prev_dim = hidden_dim

        return nn.Sequential(*layers)

    def _build_prediction_head(self, input_dim: int, output_dim: int, use_sigmoid: bool) -> nn.Sequential:
        """构建预测头"""
        layers = [
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Dropout(self.config.predictor_dropout_rate * 0.5),
            nn.Linear(input_dim // 2, output_dim)
        ]

        if use_sigmoid:
            layers.append(nn.Sigmoid())

        return nn.Sequential(*layers)

    def _init_weights(self):
        """初始化模型权重"""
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
                global_features=None) -> Dict[str, torch.Tensor]:
        """
        前向传播

        Args:
            features: 数值特征 [batch_size, num_features]
            sectors: 行业索引 [batch_size, num_sectors]
            historical_data: 历史数据 [batch_size, seq_len, feature_dim]

        Returns:
            预测结果字典
        """
        # 检查输入是否有NaN或Inf
        if torch.isnan(features).any() or torch.isinf(features).any():
            print("警告: 输入特征包含NaN或Inf")
            features = torch.nan_to_num(features, nan=0.0, posinf=1.0, neginf=0.0)

        batch_size = features.shape[0]

        # 处理行业特征
        # 确保sectors是长整型
        sectors = sectors.long()

        # 检查sectors维度
        if sectors.dim() == 1:
            # 如果是一维，假设只有一个行业标签
            sectors = sectors.unsqueeze(1)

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

        # 无历史数据，仅使用当前特征
        combined_features = torch.cat([features, sector_features], dim=1)

        # 特征提取
        extracted_features = self.feature_extractor(combined_features)

        # 批量归一化
        if self.batch_norm is not None:
            extracted_features = self.batch_norm(extracted_features)

        # 多头预测
        predictions = {}
        for target_name, head in self.prediction_heads.items():
            pred = head(extracted_features)

            # 对分类目标应用Sigmoid（如果head中没有）
            if self._should_use_sigmoid(target_name):
                pred = torch.sigmoid(pred)

            # 确保预测值在合理范围内
            if 'log_return' in target_name:
                pred = torch.clamp(pred, -2.0, 2.0)  # 限制收益率在±200%以内

            predictions[target_name] = pred

            # predictions[target_name] = head(extracted_features)

        return predictions

    def compute_loss(self, predictions: Dict[str, torch.Tensor],
                     targets: Dict[str, torch.Tensor],
                     loss_weights: Dict[str, float]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算多目标损失

        Args:
            predictions: 预测值字典
            targets: 真实值字典
            loss_weights: 损失权重

        Returns:
            总损失和各目标损失字典
        """
        total_loss = 0.0
        individual_losses = {}

        # 定义不同的损失函数
        bce_loss = nn.BCELoss(reduction='mean')
        mse_loss = nn.MSELoss(reduction='mean')
        huber_loss = nn.HuberLoss(reduction='mean', delta=1.0)
        smooth_l1_loss = nn.SmoothL1Loss(reduction='mean', beta=0.1)  # 对异常值更鲁棒

        for target_name, pred in predictions.items():
            if target_name not in targets:
                continue
            target = targets[target_name]
            pred = pred.squeeze()
            target = target

            # 检查NaN和Inf
            if torch.isnan(pred).any() or torch.isinf(pred).any():
                print(f"警告: {target_name} 预测值包含NaN或Inf")
                pred = torch.nan_to_num(pred, nan=0.5, posinf=1.0, neginf=0.0)

            if torch.isnan(target).any() or torch.isinf(target).any():
                print(f"警告: {target_name} 目标值包含NaN或Inf")
                target = torch.nan_to_num(target, nan=0.5, posinf=1.0, neginf=0.0)

            # # 根据目标类型选择损失函数
            if self._should_use_sigmoid(target_name):
                # 确保预测值在(0,1)范围内，避免log(0)
                pred = torch.clamp(pred, 1e-7, 1 - 1e-7)
                loss = bce_loss(pred, target)

                # # 这些目标在0-1之间，使用BCE损失
                # loss = bce_loss(pred.squeeze(), target)
            elif 'log_return' in target_name:
                # 对于收益率预测，使用SmoothL1Loss，对异常值更鲁棒
                loss = smooth_l1_loss(pred, target)
                # 收益率预测，使用Huber损失（对异常值更鲁棒）
                # loss = huber_loss(pred.squeeze(), target)
            else:
                # 其他目标使用MSE损失
                loss = mse_loss(pred.squeeze(), target)
            #
            # # 其他目标使用MSE损失
            # loss = mse_loss(pred.squeeze(), target)

            # # 根据目标类型选择损失函数
            # if target_name in ['intraday_buy_timing', 'max_drawdown', 'sector_strength']:
            #     # 这些目标在0-1之间，使用BCE损失
            #     loss = bce_loss(pred.squeeze(), target)
            # elif target_name in ['next_day_log_return', 'mid_long_log_return', "market_positive_log_return_ratio_2d"]:
            #     # 收益率预测，使用Huber损失（对异常值更鲁棒）
            #     loss = huber_loss(pred.squeeze(), target)
            # else:
            #     # 其他目标使用MSE损失
            #     loss = mse_loss(pred.squeeze(), target)

            # 加权损失
            weighted_loss = loss * loss_weights.get(target_name, 1.0)
            total_loss += weighted_loss
            individual_losses[target_name] = loss.detach().item()

        # individual_losses = self.normalize_losses(individual_losses)
        return total_loss, individual_losses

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