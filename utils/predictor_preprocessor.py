# coding=utf8
"""
预测模型预处理模块 - 处理推理时的特征归一化和行业编码

"""
import pickle
import numpy as np
import torch
from typing import Dict, List, Any, Optional
from dataclasses import dataclass


@dataclass
class PredictorPreprocessor:
    """预测模型预处理器"""
    feature_scalers: Dict[str, Any]
    sector_to_idx: Dict[str, int]
    max_sectors_per_stock: int
    numerical_features: List[str]
    target_columns: List[str]

    @classmethod
    def load_from_file(cls, scaler_path: str) -> 'PredictorPreprocessor':
        """从文件加载预处理器"""
        with open(scaler_path, 'rb') as f:
            scaler_data = pickle.load(f)

        return cls(
            feature_scalers=scaler_data['feature_scalers'],
            sector_to_idx=scaler_data['sector_to_idx'],
            max_sectors_per_stock=scaler_data['max_sectors_per_stock'],
            numerical_features=scaler_data['numerical_features'],
            target_columns=scaler_data['target_columns']
        )

    def preprocess_features(self, stock_data: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        预处理单个股票数据用于推理

        Args:
            stock_data: 包含以下字段的字典:
                - features: 特征字典
                - sectors: 行业列表
                - stock_code: 股票代码
                - date: 日期

        Returns:
            处理后的张量字典
        """
        # 提取数值特征
        numerical_features = []
        for feature_name in self.numerical_features:
            if feature_name in stock_data['features']:
                # 确保特征值是标量，不是列表
                feature_value = stock_data['features'][feature_name]
                if isinstance(feature_value, (list, np.ndarray)):
                    # 如果是列表，取第一个元素或平均值
                    if len(feature_value) > 0:
                        numerical_features.append(float(feature_value[0]))
                    else:
                        numerical_features.append(0.0)
                else:
                    numerical_features.append(float(feature_value))
            else:
                numerical_features.append(0.0)  # 填充缺失值

        # 转换为numpy数组
        features_array = np.array(numerical_features, dtype=np.float32).reshape(1, -1)

        # 应用特征标准化
        if 'features' in self.feature_scalers:
            features_array = self.feature_scalers['features'].transform(features_array)

        # 处理行业信息
        sectors = stock_data.get('sectors', [])
        sector_indices = []
        for sector in sectors:
            if sector in self.sector_to_idx:
                sector_indices.append(self.sector_to_idx[sector])
            else:
                # 如果出现未见过的行业，使用未知行业标记0
                sector_indices.append(0)

        # 填充到固定长度
        if len(sector_indices) < self.max_sectors_per_stock:
            sector_indices.extend([0] * (self.max_sectors_per_stock - len(sector_indices)))
        else:
            # 如果超过最大长度，截断
            sector_indices = sector_indices[:self.max_sectors_per_stock]

        # 转换为张量
        features_tensor = torch.FloatTensor(features_array)
        sectors_tensor = torch.LongTensor([sector_indices])  # 添加batch维度

        return {
            'features': features_tensor,
            'sectors': sectors_tensor,
            'stock_code': stock_data.get('stock_code', ''),
            'date': stock_data.get('date', '')
        }

    def batch_preprocess(self, batch_stock_data: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        批量预处理股票数据

        Args:
            batch_stock_data: 股票数据列表

        Returns:
            批处理后的张量字典
        """
        batch_features = []
        batch_sectors = []
        batch_stock_codes = []
        batch_dates = []

        for stock_data in batch_stock_data:
            # 预处理单个数据
            processed = self.preprocess_features(stock_data)
            batch_features.append(processed['features'])
            batch_sectors.append(processed['sectors'])
            batch_stock_codes.append(processed['stock_code'])
            batch_dates.append(processed['date'])

        # 堆叠成批次
        features_tensor = torch.cat(batch_features, dim=0)
        sectors_tensor = torch.cat(batch_sectors, dim=0)

        return {
            'features': features_tensor,
            'sectors': sectors_tensor,
            'stock_codes': batch_stock_codes,
            'dates': batch_dates
        }

    def denormalize_predictions(self, predictions: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
        """
        反归一化预测值

        Args:
            predictions: 模型预测的字典

        Returns:
            反归一化后的预测值
        """
        denormalized = {}

        for target_name, pred_tensor in predictions.items():
            pred_np = pred_tensor.cpu().numpy()

            # 如果是分类目标（0-1范围），直接返回
            if target_name in ['intraday_buy_timing', 'max_drawdown', 'sector_strength']:
                denormalized[target_name] = pred_np
                continue

            # 如果是连续目标且我们有对应的scaler，进行反归一化
            if 'targets' in self.feature_scalers:
                # 确定目标在target_columns中的索引
                try:
                    target_idx = self.target_columns.index(target_name)

                    # 检查是否是连续目标（next_day, mid_long, excess, market_positive）
                    if target_name in ['next_day_log_return', 'mid_long_log_return',
                                       'excess_log_return_over_sectors', 'market_positive_log_return_ratio_2d']:
                        # 创建完整的目标向量进行逆变换
                        dummy_targets = np.zeros((len(pred_np), len(self.target_columns)))
                        # 找到连续目标的索引位置
                        continuous_indices = [1, 2, 5, 6]  # 假设这是config中的顺序
                        for i, idx in enumerate(continuous_indices):
                            if idx < len(self.target_columns):
                                # 对于当前目标，使用预测值；对于其他连续目标，使用0
                                if self.target_columns[idx] == target_name:
                                    dummy_targets[:, i] = pred_np.flatten()

                        # 反归一化
                        denormalized_continuous = self.feature_scalers['targets'].inverse_transform(
                            dummy_targets[:, :3])  # 只取前3个连续目标

                        # 提取当前目标的预测值
                        current_idx = continuous_indices.index(target_idx) if target_idx in continuous_indices else -1
                        if current_idx >= 0:
                            denormalized[target_name] = denormalized_continuous[:, current_idx:current_idx + 1]
                            continue
                except (ValueError, IndexError):
                    pass

            # 如果没有对应的scaler或不是连续目标，直接返回
            denormalized[target_name] = pred_np

        return denormalized