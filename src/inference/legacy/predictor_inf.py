# coding=utf8
"""
预测器推理程序 - 对2025年数据进行推理回测
位置：Hephaestus-Forge/inference/predictor_inf.py

【修改说明】
- 移除了所有目标反归一化相关代码，简化推理流程（因为训练时目标未标准化，模型输出已通过sigmoid限制在合理范围）。
- 综合评分直接使用归一化预测值加权，可选对每个目标进行MinMax缩放（默认关闭）。
- 保存的预测值添加 "_norm" 后缀以明确为归一化值。
- 评估方法改为仅打印预测值统计，避免与未标准化的真实值比较。
"""

import os
import sys
import argparse
import json
import pandas as pd
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import glob
from datetime import datetime
import matplotlib.pyplot as plt
import pickle

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from src.data.unified_data_loader import UnifiedDataLoader
from src.recall.models.multi_target.multi_target_predictor import MultiTargetPredictor
from utils.metrics import PredictionMetrics, TradingMetrics
from utils.visualization import Visualizer
from src.data.mmap_dataset import MMapStockDataset

class PredictorInference:
    """预测器推理类"""

    def __init__(self, config_path: str, device: str = 'cuda', custom_weights_path: str = None):
        """初始化推理器"""
        # 加载配置
        self.config = Config.load(config_path)

        # 设置设备
        if device == 'cuda' and torch.cuda.is_available():
            self.device = torch.device('cuda')
            print(f"使用GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device('cpu')
            print("使用CPU")

        self.config.model.device = str(self.device)
        self.seq_len = getattr(self.config.data, 'seq_len', 20)

        # 初始化模型
        self.model = None
        self.feature_scalers = None
        self.sector_to_idx = None
        self.max_sectors_per_stock = None
        self.numerical_features = None
        self.global_features_list = None
        self.global_features_indices = None
        self.target_columns = None

        # 自适应权重相关
        self.custom_weights = None
        self.adaptive_weights_state = None

        # 如果提供了自定义权重路径，加载它们
        if custom_weights_path:
            self.load_custom_weights(custom_weights_path)

        # 预测结果存储（归一化值）——修改：删除 denormalized_predictions 属性
        self.predictions = {}
        self.targets = {}          # 保存标准化后的真实值（如果存在）
        self.stock_codes = []
        self.dates = []

        # 综合评分存储
        self.composite_scores = None
        self.sorted_indices = None

        # 初始化可视化
        self.visualizer = Visualizer(output_dir="./artifacts/inference_results")

    def load_custom_weights(self, weights_path: str):
        """加载自定义权重"""
        print(f"加载自定义权重: {weights_path}")

        if not os.path.exists(weights_path):
            print(f"警告: 权重文件不存在 {weights_path}")
            return

        try:
            with open(weights_path, 'rb') as f:
                weights_data = pickle.load(f)

            # 检查文件类型
            if isinstance(weights_data, dict):
                if 'current_weights' in weights_data:
                    # 自适应权重状态文件
                    self.custom_weights = weights_data['current_weights']
                    self.adaptive_weights_state = weights_data
                    print(f"加载自适应权重状态")
                    print(f"当前权重: {self.custom_weights}")
                else:
                    # 普通权重字典
                    self.custom_weights = weights_data
                    print(f"加载权重字典: {self.custom_weights}")
            elif isinstance(weights_data, list) or isinstance(weights_data, np.ndarray):
                # 数组格式的权重
                self.custom_weights = weights_data
                print(f"加载权重数组，形状: {weights_data.shape}")
            else:
                print(f"未知的权重格式: {type(weights_data)}")
                return

            print("自定义权重加载成功")

        except Exception as e:
            print(f"加载自定义权重失败: {e}")

    # ==================== 修改点：删除 _denormalize_predictions 方法 ====================

    def calculate_composite_scores(self, predictions: Dict[str, np.ndarray] = None,
                                   weights: Dict[str, float] = None,
                                   normalize_scores: bool = True,
                                   scale_targets: bool = False) -> np.ndarray:
        """
        计算综合评分

        Args:
            predictions: 预测结果字典，如果为None则使用self.predictions
            weights: 权重字典，如果为None则使用自定义权重或默认权重
            normalize_scores: 是否将评分归一化到0-100范围
            scale_targets: 是否对每个目标的预测值进行MinMax缩放至[0,1]后再加权（默认False，简化处理）

        Returns:
            综合评分数组
        """
        if predictions is None:
            predictions = self.predictions

        if not predictions:
            print("警告: 没有预测数据，无法计算综合评分")
            return None

        # 确定使用的权重
        if weights is not None:
            use_weights = weights
        elif self.custom_weights is not None:
            use_weights = self.custom_weights
        else:
            # 使用默认权重
            use_weights = {
                'next_2d_market_positive_log_return': 2.0,  # 市场最重要
                'next_2d_rank_score': 3.0,                  # 排名次之
                'next_2d_7d_max_drawdown': 1.5,             # 回撤
                'next_2d_7d_log_return': 0.5,               # 收益率
                'next_1d_buy_timing': 0.3,                  # 买入时机
                'next_2d_log_return_over_sectors': 0.2,     # 超额收益
                'next_2d_sector_strength': 0.1,             # 板块强度
                'has_limit_in_next_3d': 5.2                 # 未来3天内是否涨停
            }
            print("使用默认权重")

        # 过滤出预测中存在的目标
        available_weights = {k: v for k, v in use_weights.items() if k in predictions}
        if not available_weights:
            print("错误: 没有可用的权重匹配预测目标")
            return None
        print(f"计算综合评分，使用权重: {available_weights}")

        num_samples = len(next(iter(predictions.values())))
        composite_scores = np.zeros(num_samples)
        total_weight = 0.0

        for target_name, weight in available_weights.items():
            target_scores = predictions[target_name].flatten()
            if len(target_scores) != num_samples:
                print(f"警告: {target_name} 的预测值与样本数量不匹配，跳过")
                continue

            if scale_targets:
                # 缩放到 [0,1] 后再加权（避免个别目标始终靠近0或1导致权重失衡）
                min_val = target_scores.min()
                max_val = target_scores.max()
                if max_val > min_val:
                    scaled = (target_scores - min_val) / (max_val - min_val)
                else:
                    scaled = np.zeros_like(target_scores)   # 所有值相同则赋0
                composite_scores += weight * scaled
            else:
                # 直接使用原始预测值（模型输出已通过sigmoid在0-1左右，可直接加权）
                composite_scores += weight * target_scores

            total_weight += abs(weight)

        # 如果总权重为0，归一化会出错
        if total_weight > 0 and normalize_scores:
            # 归一化到0-100范围
            composite_scores = (composite_scores / total_weight) * 100
            print(f"综合评分已归一化到0-100范围")

        # 保存结果
        self.composite_scores = composite_scores

        # 排序索引（从高到低）
        self.sorted_indices = np.argsort(composite_scores)[::-1]

        return composite_scores

    def select_top_stocks_by_composite_score(self,
                                             top_k: int = 20,
                                             min_score_threshold: float = None) -> Dict[str, Any]:
        """
        根据综合评分选择排名前K的股票

        Args:
            top_k: 返回前K个股票
            min_score_threshold: 最低综合评分阈值

        Returns:
            包含股票信息和详细预测的字典
        """
        if self.composite_scores is None or self.sorted_indices is None:
            print("错误: 尚未计算综合评分，请先调用 calculate_composite_scores()")
            return {}
        # ===== 第一步：构建基础有效性掩码 =====
        if min_score_threshold is not None:
            valid_mask = self.composite_scores >= min_score_threshold
        else:
            valid_mask = np.ones(len(self.composite_scores), dtype=bool)
        # ===== 第二步：过滤涨停股 =====
        if hasattr(self, 'is_near_limit_up') and self.is_near_limit_up is not None:
            # 确保长度一致
            if len(self.is_near_limit_up) == len(valid_mask):
                limit_up_mask = ~self.is_near_limit_up.astype(bool)  # 涨停为True，取反后保留非涨停
                valid_mask = valid_mask & limit_up_mask
                print(f"涨停过滤: 共过滤掉 {self.is_near_limit_up.sum()} 个涨停样本")
            else:
                print(f"警告: 涨停标记长度 ({len(self.is_near_limit_up)}) 与样本数 ({len(valid_mask)}) 不匹配，跳过过滤")
        # 获取有效样本的索引
        valid_indices = np.where(valid_mask)[0]
        if len(valid_indices) == 0:
            print(f"警告: 没有符合条件的股票（评分阈值 {min_score_threshold} 或涨停过滤后无股票）")
            return {}
        # 在有效股票中按评分排序
        valid_scores = self.composite_scores[valid_indices]
        sorted_valid_indices = valid_indices[np.argsort(valid_scores)[::-1]]
        top_indices = sorted_valid_indices[:top_k]
        # # 应用阈值筛选
        # if min_score_threshold is not None:
        #     valid_mask = self.composite_scores >= min_score_threshold
        #     valid_indices = np.where(valid_mask)[0]
        #     if len(valid_indices) == 0:
        #         print(f"警告: 没有股票的评分达到阈值 {min_score_threshold}")
        #         return {}
        #
        #     # 在有效股票中排序
        #     valid_scores = self.composite_scores[valid_indices]
        #     sorted_valid_indices = valid_indices[np.argsort(valid_scores)[::-1]]
        #     top_indices = sorted_valid_indices[:top_k]
        # else:
        #     # 直接使用排序结果
        #     top_indices = self.sorted_indices[:top_k]

        # 准备结果
        result = {
            'top_k': top_k,
            'selected_indices': top_indices.tolist(),
            'composite_scores': self.composite_scores[top_indices].tolist(),
            'stock_info': [],
            'detailed_predictions': {}
        }

        # 获取股票基本信息
        for i, idx in enumerate(top_indices):
            stock_info = {
                'rank': i + 1,
                'index': int(idx),
                'stock_code': self.stock_codes[idx] if idx < len(self.stock_codes) else f"Stock_{idx}",
                'date': self.dates[idx] if idx < len(self.dates) else "Unknown",
                'composite_score': float(self.composite_scores[idx])
            }
            result['stock_info'].append(stock_info)

        # 获取详细预测值（归一化值）
        for target_name, pred_values in self.predictions.items():
            if len(pred_values) > 0:
                result['detailed_predictions'][target_name] = pred_values[top_indices].flatten().tolist()

        print(f"\n已选择前 {len(top_indices)} 只股票:")
        for i, info in enumerate(result['stock_info'][:10]):  # 只打印前10个
            print(f"  {info['rank']:2d}. {info['stock_code']} (日期: {info['date']}): {info['composite_score']:.2f}")

        return result

    def load_model(self, model_path: str):
        """加载训练好的模型"""
        print(f"加载模型: {model_path}")

        # 方法1: 尝试使用weights_only=False加载
        try:
            # 对于PyTorch 2.6+，使用weights_only=False
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        except TypeError as e:
            # 如果weights_only参数不被支持（旧版本PyTorch），则使用无此参数的加载方式
            if 'weights_only' in str(e):
                checkpoint = torch.load(model_path, map_location=self.device)
            else:
                raise e
        except pickle.UnpicklingError as e:
            # 如果仍然失败，尝试使用更兼容的方式
            print(f"标准加载方式失败: {e}")
            print("尝试使用更兼容的方式加载...")
            try:
                # 使用额外的pickle加载选项
                checkpoint = torch.load(
                    model_path,
                    map_location=self.device,
                    pickle_module=pickle,
                    weights_only=False
                )
            except Exception as e2:
                print(f"兼容加载方式也失败: {e2}")
                raise e2

        # 从检查点获取配置
        model_config = checkpoint['config'].model
        num_numerical_features = checkpoint['num_numerical_features']
        num_sectors = checkpoint['num_sectors']
        # 获取全局特征数量
        # 优先从检查点配置中获取
        if hasattr(checkpoint['config'], 'data') and hasattr(checkpoint['config'].data, 'global_features'):
            num_global_features = len(checkpoint['config'].data.global_features)
            print(f"从检查点获取全局特征数量: {num_global_features}")
        elif hasattr(self.config, 'data') and hasattr(self.config.data, 'global_features'):
            num_global_features = len(self.config.data.global_features)
            print(f"从当前配置获取全局特征数量: {num_global_features}")
        else:
            num_global_features = 0
            print("警告: 未找到全局特征配置，使用默认值 0")

        # 初始化模型
        self.model = MultiTargetPredictor(
            config=model_config,
            num_numerical_features=num_numerical_features,
            num_sectors=num_sectors,
            num_global_features=num_global_features
        ).to(self.device)

        # 加载模型权重
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"模型加载完成")
        print(f"数值特征数量: {num_numerical_features}")
        print(f"行业数量: {num_sectors}")
        print(f"全局特征数量: {num_global_features}")
        print(f"预测目标: {list(self.model.prediction_heads.keys())}")

        return self.model

    def _should_log_transform(self, feature_name: str) -> bool:
        """
        判断特征是否需要对数变换（log1p）
        规则：特征名包含某些关键词且不包含排除词
        （与训练代码中的 MemoryEfficientStockDataset._should_log_transform 完全一致）
        """
        name_lower = feature_name.lower()
        # 包含这些词的特征通常需要取对数（原始量）
        include_keywords = ['volume', 'amount', 'price', 'trade', 'vwap', 'ma', 'ema', 'bb', 'atr']
        # 包含这些词的特征通常是比率或统计量，不应取对数
        exclude_keywords = [
            'ratio', 'zscore', 'std', 'skew', 'kurtosis', 'autocorr', 'corr', 'cv', 'iqr',
            'percentile', 'position', 'efficiency', 'trend', 'strength', 'consistency',
            'acceleration', 'reversal', 'elasticity', 'spread', 'impact', 'depth',
            'concentration', 'stability', 'mean', 'return', 'volatility', 'range',
            'amplitude', 'distance', 'momentum'
        ]
        # 优先检查排除词
        for exc in exclude_keywords:
            if exc in name_lower:
                return False
        # 再检查包含词
        for inc in include_keywords:
            if inc in name_lower:
                return True
        return False

    def load_scalers(self, scalers_path: str):
        """加载标准化器和相关配置"""
        print(f"加载标准化器: {scalers_path}")

        if os.path.exists(scalers_path):
            try:
                with open(scalers_path, 'rb') as f:
                    scalers = pickle.load(f)

                if 'feature_scalers' in scalers:
                    self.feature_scalers = scalers['feature_scalers']
                    print(f"特征标准化器已加载")

                if 'sector_to_idx' in scalers:
                    self.sector_to_idx = scalers['sector_to_idx']
                    print(f"行业映射已加载: {len(self.sector_to_idx)} 个行业")

                if 'max_sectors_per_stock' in scalers:
                    self.max_sectors_per_stock = scalers['max_sectors_per_stock']
                    print(f"最大行业数: {self.max_sectors_per_stock}")

                if 'numerical_features' in scalers:
                    self.numerical_features = scalers['numerical_features']
                    print(f"数值特征列表已加载: {len(self.numerical_features)} 个特征")

                if 'global_features' in scalers:
                    self.global_features_list = scalers['global_features']
                    print(f"全局特征列表已加载: {len(self.global_features_list)} 个特征")

                if 'target_columns' in scalers:
                    self.target_columns = scalers['target_columns']
                    print(f"目标列已加载: {len(self.target_columns)} 个目标")
            except Exception as e:
                print(f"加载标准化器失败: {e}")
        else:
            print(f"警告: 标准化器文件不存在 {scalers_path}")

            # 尝试从配置中获取
            if hasattr(self.config, 'data'):
                self.numerical_features = getattr(self.config.data, 'numerical_features', [])
                self.target_columns = getattr(self.config.data, 'target_columns', [])

        # 从配置中获取全局特征列表并计算索引
        if hasattr(self.config, 'data') and hasattr(self.config.data, 'global_features'):
            self.global_features_list = getattr(self.config.data, 'global_features', [])
            if self.numerical_features is not None:
                self.global_features_indices = []
                for gf in self.global_features_list:
                    if gf in self.numerical_features:
                        self.global_features_indices.append(self.numerical_features.index(gf))
                    else:
                        print(f"警告: 全局特征 {gf} 不在 numerical_features 中")
                print(f"全局特征索引: {self.global_features_indices} (共 {len(self.global_features_indices)} 个)")
        else:
            print("配置中未定义 global_features，将不启用全局特征")
        return self.feature_scalers, self.sector_to_idx

    def _apply_scalers_to_data(self, features: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """应用标准化器到数据（仅特征标准化，目标不进行标准化，因为训练时目标未标准化）"""
        features_scaled = features.copy()
        targets_scaled = targets.copy()

        # 标准化特征
        if self.feature_scalers and 'features' in self.feature_scalers:
            try:
                features_scaled = self.feature_scalers['features'].transform(features)
                print(f"特征标准化完成")
            except Exception as e:
                print(f"标准化特征时出错: {e}")

        # 注意：目标标准化器在训练时被注释，因此此处不对目标做任何变换
        # 如果训练时确实标准化了目标，则需要加载目标scaler并进行逆变换，但根据训练代码，目标未标准化，故跳过

        return features_scaled, targets_scaled

    def prepare_2025_data(self, data_dir: str):
        """准备2025年的回测数据，包含历史序列构建"""
        print(f"准备2025年回测数据: {data_dir}")

        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"数据目录不存在: {data_dir}")

        # 直接使用 MMapStockDataset 加载测试集
        dataset = MMapStockDataset(data_dir, mode='test')

        # 查找所有数据文件
        file_pattern = os.path.join(data_dir, "train_targets_*.jsonl")
        file_list = glob.glob(file_pattern)
        if not file_list:
            file_pattern = os.path.join(data_dir, "*.jsonl")
            file_list = glob.glob(file_pattern)
        if not file_list:
            raise FileNotFoundError(f"在目录 {data_dir} 中没有找到数据文件")

        file_list = sorted(file_list)
        print(f"找到 {len(file_list)} 个数据文件")

        # ========== 第一步：扫描所有文件，按股票分组 ==========
        from collections import defaultdict
        stock_records = defaultdict(list)  # stock_code -> list of (date, features, targets, sectors)

        print("正在扫描数据文件并收集记录...")
        for file_idx, filepath in enumerate(file_list):
            if file_idx % 10 == 0:
                print(f"处理文件 [{file_idx + 1}/{len(file_list)}]: {os.path.basename(filepath)}")

            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        data = json.loads(line.strip())
                        stock_code = data['stock_code']
                        date = data['date']

                        # 提取数值特征
                        numerical_features = []
                        for feat_name in self.numerical_features:
                            if feat_name in data['features']:
                                val = data['features'][feat_name]
                                if isinstance(val, (list, np.ndarray)):
                                    val = float(val[0]) if len(val) > 0 else 0.0
                                else:
                                    val = float(val)
                                # 对数变换（与训练一致）
                                if self._should_log_transform(feat_name):
                                    val = np.log1p(max(val, 0.0))
                                numerical_features.append(val)
                            else:
                                numerical_features.append(0.0)

                        # 提取目标
                        targets = []
                        for target_name in self.target_columns:
                            if target_name in data['targets']:
                                val = data['targets'][target_name]
                                if isinstance(val, (list, np.ndarray)):
                                    targets.append(float(val[0]) if len(val) > 0 else 0.0)
                                else:
                                    targets.append(float(val))
                            else:
                                targets.append(0.0)

                        # 处理行业
                        sectors = data['features'].get('sectors', [])
                        sector_indices = [self.sector_to_idx.get(s, 0) for s in sectors]

                        # 当天是否接近涨停标记
                        near_limit_up = data['features'].get('near_limit_up', 0.0)
                        is_near_limit_up = (near_limit_up > 0)
                        # 暂存为列表，稍后填充到固定长度
                        stock_records[stock_code].append({
                            'date': date,
                            'features': numerical_features,
                            'targets': targets,
                            'sectors': sector_indices,
                            'is_near_limit_up': is_near_limit_up
                        })
                    except Exception as e:
                        continue

        print(f"收集完成，共 {len(stock_records)} 只股票")

        # ========== 第二步：对每只股票按日期排序，构建特征矩阵并标准化 ==========
        seq_len = getattr(self.config, 'seq_len', 20)  # 从配置中获取，或使用默认值
        feature_dim = len(self.numerical_features)
        target_dim = len(self.target_columns)
        max_sectors = self.max_sectors_per_stock  # 从scaler加载

        all_features = []  # 所有样本的当前特征 [num_samples, feature_dim]
        all_targets = []  # 所有样本的目标 [num_samples, target_dim]
        all_sectors = []  # 所有样本的行业 [num_samples, max_sectors]
        all_historical = []  # 所有样本的历史序列 [num_samples, seq_len, feature_dim]
        all_global_features = []  # 所有样本的全局特征 [num_samples, num_global_features]
        all_stock_codes = []
        all_dates = []
        all_is_near_limit_up = []  # [num_samples] 涨停标记

        # 遍历每只股票
        for stock_code, records in stock_records.items():
            # 按日期排序
            records.sort(key=lambda x: x['date'])
            dates = [r['date'] for r in records]
            T = len(records)

            if T <= seq_len:
                # 股票历史太短，无法形成有效样本
                print(f"股票 {stock_code} 有 {T} 天数据，seq_len={self.seq_len}")
                continue

            # 构建该股票的特征矩阵 (T, feature_dim)
            features_matrix = np.array([r['features'] for r in records], dtype=np.float32)

            # 应用特征标准化（如果已加载scaler）
            if self.feature_scalers and 'features' in self.feature_scalers:
                features_matrix = self.feature_scalers['features'].transform(features_matrix)

            # 构建行业矩阵 (T, max_sectors)
            sectors_matrix = np.zeros((T, max_sectors), dtype=np.int32)
            for t, rec in enumerate(records):
                sec_indices = rec['sectors']
                if sec_indices:
                    length = min(len(sec_indices), max_sectors)
                    sectors_matrix[t, :length] = sec_indices[:length]

            # 目标矩阵 (T, target_dim)
            targets_matrix = np.array([r['targets'] for r in records], dtype=np.float32)
            # 涨停标记序列
            limit_up_seq = np.array([r['is_near_limit_up'] for r in records], dtype=bool)

            # 为每个有效时间步生成样本（从 seq_len 开始）
            for t in range(seq_len, T):
                # 当前时刻特征
                curr_features = features_matrix[t]
                # 历史特征 [seq_len, feature_dim]
                hist_features = features_matrix[t - seq_len:t]
                # 当前行业
                curr_sectors = sectors_matrix[t]
                # 当前目标
                curr_targets = targets_matrix[t]
                # 当前涨停标记
                curr_limit_up = limit_up_seq[t]
                # 全局特征（从当前特征中提取）
                if self.global_features_indices:
                    global_feat = curr_features[self.global_features_indices]
                else:
                    global_feat = np.array([], dtype=np.float32)

                all_features.append(curr_features)
                all_targets.append(curr_targets)
                all_sectors.append(curr_sectors)
                all_historical.append(hist_features)
                all_global_features.append(global_feat)
                all_stock_codes.append(stock_code)
                all_dates.append(dates[t])
                all_is_near_limit_up.append(curr_limit_up)

        # 转换为数组
        features_array = np.stack(all_features, axis=0) if all_features else np.array([])
        targets_array = np.stack(all_targets, axis=0) if all_targets else np.array([])
        sectors_array = np.stack(all_sectors, axis=0) if all_sectors else np.array([])
        historical_array = np.stack(all_historical, axis=0) if all_historical else np.array([])
        global_array = np.stack(all_global_features, axis=0) if all_global_features and all_global_features[
            0].size > 0 else None
        limit_up_array = np.array(all_is_near_limit_up, dtype=bool) if all_is_near_limit_up else np.array([])
        print(f"\n2025年数据加载完成")
        print(f"样本数量: {len(all_stock_codes)}")
        print(f"特征形状: {features_array.shape}")
        print(f"历史序列形状: {historical_array.shape}")
        print(f"目标形状: {targets_array.shape}")
        print(f"行业形状: {sectors_array.shape}")
        print(f"涨停样本数量: {limit_up_array.sum()}")
        if global_array is not None:
            print(f"全局特征形状: {global_array.shape}")

        # 保存原始目标值（未标准化）
        self.raw_targets = targets_array.copy()
        # 保存涨停标记供选股使用
        self.is_near_limit_up = limit_up_array
        return {
            'features': features_array,
            'historical_features': historical_array,
            'global_features': global_array,
            'targets': targets_array,
            'sectors': sectors_array,
            'stock_codes': all_stock_codes,
            'dates': all_dates,
            'is_near_limit_up': limit_up_array
        }

    def _load_single_file(self, filepath: str):
        """加载单个数据文件，返回 (features, global_features, targets, sectors, stock_codes, dates)"""
        import json

        features_list = []
        global_features_list = []  # 存储全局特征
        targets_list = []
        sectors_list = []
        stock_codes_list = []
        dates_list = []

        # 获取数值特征列表
        numerical_features = self.numerical_features if self.numerical_features else []
        if not numerical_features and hasattr(self.config, 'data'):
            numerical_features = getattr(self.config.data, 'numerical_features', [])

        # 获取目标列
        target_columns = self.target_columns if self.target_columns else []
        if not target_columns and hasattr(self.config, 'data'):
            target_columns = getattr(self.config.data, 'target_columns', [])

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()
        except UnicodeDecodeError:
            # 尝试其他编码
            with open(filepath, 'r', encoding='gbk') as f:
                lines = f.readlines()

        # 移除行数限制，处理所有行
        for line in lines:
            # try:
            data = json.loads(line.strip())

            # 提取数值特征
            numerical_features_list = []
            for feature_name in numerical_features:
                if feature_name in data['features']:
                    val = data['features'][feature_name]
                    if isinstance(val, (list, np.ndarray)):
                        val = float(val[0]) if len(val) > 0 else 0.0
                    else:
                        val = float(val)

                    # ===== 添加 log 变换（与训练一致）=====
                    if self._should_log_transform(feature_name):
                        # 确保值非负，log1p(0)=0 安全
                        val = np.log1p(max(val, 0.0))
                    # ====================================

                    numerical_features_list.append(val)
                else:
                    numerical_features_list.append(0.0)

            # 提取全局特征（如果有索引）
            if self.global_features_indices is not None:
                global_features = [numerical_features_list[i] for i in self.global_features_indices]
                global_features_list.append(global_features)

            # 提取目标
            targets = []
            for target_name in target_columns:
                if target_name in data['targets']:
                    val = data['targets'][target_name]
                    if isinstance(val, (list, np.ndarray)):
                        targets.append(float(val[0]) if len(val) > 0 else 0.0)
                    else:
                        targets.append(float(val))
                else:
                    targets.append(0.0)

            # 处理行业
            sectors = data.get('features', {}).get('sectors', [])
            sector_indices = []

            if self.sector_to_idx is not None:
                for sector in sectors:
                    if sector in self.sector_to_idx:
                        sector_indices.append(self.sector_to_idx[sector])
                    else:
                        # 如果出现未见过的行业，使用0（未知行业）
                        sector_indices.append(0)

            # 填充行业向量
            if self.max_sectors_per_stock is not None:
                target_length = self.max_sectors_per_stock
            else:
                target_length = 12  # 默认值

            if len(sector_indices) < target_length:
                sector_indices.extend([0] * (target_length - len(sector_indices)))
            elif len(sector_indices) > target_length:
                sector_indices = sector_indices[:target_length]

            features_list.append(numerical_features_list)
            targets_list.append(targets)
            sectors_list.append(sector_indices)
            stock_codes_list.append(data['stock_code'])
            dates_list.append(data['date'])

            # except Exception as e:
            #     # 跳过错误行
            #     continue

        if len(features_list) == 0:
            return np.array([]), np.array([]), np.array([]), [], []

        return (np.array(features_list, dtype=np.float32),
                np.array(global_features_list, dtype=np.float32) if global_features_list else None,
                np.array(targets_list, dtype=np.float32),
                np.array(sectors_list, dtype=np.int32),
                stock_codes_list,
                dates_list)

    def inference(self, data: Dict[str, np.ndarray], batch_size: int = 64, calculate_composite: bool = True):
        """执行推理，不再进行反归一化"""
        print("开始推理...")

        # 准备数据
        features = data['features']
        historical_features = data['historical_features']
        global_features = data.get('global_features', None)
        sectors = data['sectors']
        targets = data['targets']
        stock_codes = data['stock_codes']
        dates = data['dates']
        is_near_limit_up = data.get('is_near_limit_up', None)

        num_samples = len(features)
        print(f"总样本数: {num_samples}, 批次大小: {batch_size}")

        # # 转换为张量
        # features_tensor = torch.FloatTensor(features).to(self.device)
        # historical_tensor = torch.FloatTensor(historical_features).to(self.device)  # [N, seq_len, feat_dim]
        # sectors_tensor = torch.LongTensor(sectors).to(self.device)
        # if global_features is not None:
        #     global_features_tensor = torch.FloatTensor(global_features).to(self.device)
        # else:
        #     global_features_tensor = None

        # 批量推理
        self.model.eval()
        all_predictions = {k: [] for k in self.model.prediction_heads.keys()}

        with torch.no_grad():
            for i in range(0, num_samples, batch_size):
                end_idx = min(i + batch_size, num_samples)
                # --- 关键修改：在循环内分批创建张量 ---
                # 从 numpy 数组中切片取出当前批次
                batch_features = features[i:end_idx]
                batch_historical = historical_features[i:end_idx]
                batch_sectors = sectors[i:end_idx]
                if global_features is not None:
                    batch_global = global_features[i:end_idx]
                else:
                    batch_global = None
                # 转换为 tensor 并移动到设备
                features_tensor = torch.FloatTensor(batch_features).to(self.device)
                historical_tensor = torch.FloatTensor(batch_historical).to(self.device)
                sectors_tensor = torch.LongTensor(batch_sectors).to(self.device)
                global_tensor = torch.FloatTensor(batch_global).to(self.device) if batch_global is not None else None

                # 推理
                batch_dates = dates[i:end_idx] if dates is not None else None
                batch_predictions = self.model(
                    features_tensor, sectors_tensor,
                    global_features=global_tensor,
                    historical_data=historical_tensor,
                dates = batch_dates
                )
                # 收集结果
                for k, v in batch_predictions.items():
                    all_predictions[k].append(v.cpu().numpy())

                if (i // batch_size) % 50 == 0:  # 每50批次打印一次进度
                    print(f"已处理 {end_idx}/{num_samples} 个样本")
                # 可选：手动清理显存
                del features_tensor, historical_tensor, sectors_tensor, global_tensor, batch_predictions
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
        # print(f"推理完成: {len(features_tensor)}/{len(features_tensor)} 个样本")

        # 合并结果
        for k in all_predictions.keys():
            if all_predictions[k]:
                all_predictions[k] = np.concatenate(all_predictions[k], axis=0)
            else:
                all_predictions[k] = np.array([])

        # 保存归一化后的预测结果
        self.predictions = all_predictions

        # 保存标准化后的真实值（如果存在）
        target_keys = list(self.model.prediction_heads.keys())
        self.targets = {}
        #for i, k in enumerate(target_keys):
            # if i < targets.shape[1]:
            #     # 注意：这里的目标值可能是标准化后的（如果在prepare_2025_data中应用了标准化），但训练时目标未标准化，
            #     # 因此 targets 是原始值。我们仍然保存它们，但后续评估应使用预测值统计而非与真实值对比。
            #     self.targets[k] = targets[:, i]
        if targets is not None and targets.ndim >= 2 and targets.shape[1] > 0:
            for i, k in enumerate(target_keys):
                if i < targets.shape[1]:
                    self.targets[k] = targets[:, i]
        else:
            print("警告: 目标数据为空或形状异常，跳过保存目标值")

        self.stock_codes = stock_codes
        self.dates = dates
        self.is_near_limit_up = is_near_limit_up
        # 计算综合评分（如果需要）
        if calculate_composite:
            print("\n计算综合评分...")
            self.calculate_composite_scores(scale_targets=False)  # 默认不缩放，直接加权

            # 打印评分统计
            if self.composite_scores is not None:
                print(f"综合评分统计:")
                print(f"  样本数: {len(self.composite_scores)}")
                print(f"  最小值: {self.composite_scores.min():.2f}")
                print(f"  最大值: {self.composite_scores.max():.2f}")
                print(f"  平均值: {self.composite_scores.mean():.2f}")
                print(f"  标准差: {self.composite_scores.std():.2f}")
                print(f"  中位数: {np.median(self.composite_scores):.2f}")

                # 计算分数分布
                bins = [0, 20, 40, 60, 80, 100]
                if self.composite_scores.max() <= 1.0:  # 如果是0-1范围
                    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]

                hist, bin_edges = np.histogram(self.composite_scores, bins=bins)
                for i in range(len(hist)):
                    percentage = hist[i] / len(self.composite_scores) * 100
                    print(f"  分数在 {bin_edges[i]:.1f}-{bin_edges[i + 1]:.1f}: {hist[i]}个 ({percentage:.1f}%)")

        print("推理完成")

        return self.predictions

    def visualize_composite_scores(self):
        """可视化综合评分分布"""
        if self.composite_scores is None:
            print("错误: 尚未计算综合评分")
            return

        print("\n=== 综合评分可视化 ===")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1. 评分直方图
        axes[0, 0].hist(self.composite_scores, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        axes[0, 0].set_xlabel('Composite Score')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Composite Scores')
        axes[0, 0].grid(True, alpha=0.3)

        # 添加统计信息
        stats_text = (f'Mean: {self.composite_scores.mean():.2f}\n'
                      f'Std: {self.composite_scores.std():.2f}\n'
                      f'Min: {self.composite_scores.min():.2f}\n'
                      f'Max: {self.composite_scores.max():.2f}\n'
                      f'N: {len(self.composite_scores)}')
        axes[0, 0].text(0.95, 0.95, stats_text,
                        transform=axes[0, 0].transAxes,
                        fontsize=10,
                        verticalalignment='top',
                        horizontalalignment='right',
                        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # 2. 评分箱线图
        axes[0, 1].boxplot(self.composite_scores, vert=False, patch_artist=True,
                           boxprops=dict(facecolor='lightblue'))
        axes[0, 1].set_xlabel('Composite Score')
        axes[0, 1].set_title('Box Plot of Composite Scores')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. 评分随时间变化（如果有多日数据）
        if len(self.dates) > 0:
            try:
                # 尝试按日期分组
                dates_df = pd.DataFrame({
                    'date': self.dates,
                    'score': self.composite_scores
                })

                # 转换日期格式
                dates_df['date'] = pd.to_datetime(dates_df['date'], errors='coerce')
                dates_df = dates_df.dropna()

                if len(dates_df) > 0:
                    # 按日期计算平均评分
                    daily_scores = dates_df.groupby('date')['score'].mean().reset_index()
                    daily_scores = daily_scores.sort_values('date')

                    axes[1, 0].plot(daily_scores['date'], daily_scores['score'],
                                    marker='o', linestyle='-', linewidth=2, markersize=4)
                    axes[1, 0].set_xlabel('Date')
                    axes[1, 0].set_ylabel('Average Composite Score')
                    axes[1, 0].set_title('Average Composite Score Over Time')
                    axes[1, 0].grid(True, alpha=0.3)

                    # 格式化x轴日期
                    plt.setp(axes[1, 0].xaxis.get_majorticklabels(), rotation=45)
            except Exception as e:
                print(f"时间序列可视化失败: {e}")
                axes[1, 0].text(0.5, 0.5, '时间序列可视化失败',
                                transform=axes[1, 0].transAxes,
                                horizontalalignment='center',
                                verticalalignment='center')

        # 4. 评分与各目标的相关性（使用归一化预测值）
        if self.predictions:
            # 选择几个关键目标
            key_targets = ['next_1d_buy_timing', 'next_2d_7d_log_return',
                           'next_2d_rank_score', 'next_2d_7d_max_drawdown']

            correlations = []
            target_names = []

            for target in key_targets:
                if target in self.predictions and len(self.predictions[target]) == len(self.composite_scores):
                    corr = np.corrcoef(self.composite_scores, self.predictions[target].flatten())[0, 1]
                    correlations.append(abs(corr))  # 使用绝对值
                    target_names.append(target)

            if correlations:
                x_pos = np.arange(len(correlations))
                bars = axes[1, 1].bar(x_pos, correlations, alpha=0.7, color='coral')
                axes[1, 1].set_xlabel('Target')
                axes[1, 1].set_ylabel('Absolute Correlation')
                axes[1, 1].set_title('Correlation with Composite Score')
                axes[1, 1].set_xticks(x_pos)
                axes[1, 1].set_xticklabels(target_names, rotation=45)
                axes[1, 1].grid(True, alpha=0.3, axis='y')

                # 在柱子上添加数值
                for bar, corr in zip(bars, correlations):
                    height = bar.get_height()
                    axes[1, 1].text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                                    f'{corr:.3f}', ha='center', va='bottom')

        plt.tight_layout()

        # 保存图表
        composite_plot_path = os.path.join(self.visualizer.output_dir, 'composite_scores_analysis.png')
        plt.savefig(composite_plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"综合评分分析图已保存: {composite_plot_path}")

    def evaluate_predictions(self):
        """
        评估预测结果（简化版，仅打印预测值统计，不与真实值比较）
        因为真实值未标准化，直接比较无意义。
        """
        print("\n=== 预测值统计（归一化后）===")
        for target_name, pred_values in self.predictions.items():
            print(f"{target_name}:")
            print(f"  min={pred_values.min():.4f}, max={pred_values.max():.4f}, "
                  f"mean={pred_values.mean():.4f}, std={pred_values.std():.4f}")
        return {}

    def analyze_trading_signals(self):
        """
        分析交易信号（简化版，仅统计买入信号分布）
        """
        print("\n=== 交易信号分析 ===")

        if 'next_1d_buy_timing' in self.predictions:
            buy_signals = self.predictions['next_1d_buy_timing'].flatten()

            signal_stats = {
                'total_samples': len(buy_signals),
                'buy_signals (signal>0.5)': np.sum(buy_signals > 0.5),
                'buy_ratio': np.mean(buy_signals > 0.5),
                'mean_signal': np.mean(buy_signals),
                'std_signal': np.std(buy_signals),
                'min_signal': np.min(buy_signals),
                'max_signal': np.max(buy_signals)
            }

            print(f"日内买入时机信号统计:")
            for key, value in signal_stats.items():
                if 'ratio' in key:
                    print(f"  {key}: {value:.2%}")
                elif isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")
            return signal_stats
        else:
            print("没有买入时机预测数据，跳过分析")
            return {}

    def save_predictions(self, output_path: str = None, include_composite: bool = True):
        """保存预测结果（归一化值），默认保存到backtest.csv"""
        if output_path is None:
            output_path = "./artifacts/inference_results/backtest.csv"
            print(f"使用默认输出路径: {output_path}")
        else:
            print(f"保存预测结果到: {output_path}")

        # 确保输出目录存在
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # 创建结果字典
        results = {
            'stock_codes': self.stock_codes,
            'dates': self.dates,
            'predictions': {},  # 归一化的预测值
            'targets': {}       # 标准化后的真实值（如果有）
        }

        # 添加归一化的预测值
        for target_name, pred_values in self.predictions.items():
            results['predictions'][target_name] = pred_values.flatten().tolist()

        # 添加综合评分
        if include_composite and self.composite_scores is not None:
            results['composite_scores'] = self.composite_scores.tolist()

            if self.sorted_indices is not None:
                results['sorted_indices'] = self.sorted_indices.tolist()

            # 添加使用的权重信息
            if self.custom_weights is not None:
                results['weights_used'] = self.custom_weights
            else:
                results['weights_used'] = 'default'

        # 添加真实值（原始值，未标准化）
        if hasattr(self, 'raw_targets') and self.target_columns:
            for i, target_name in enumerate(self.target_columns):
                if i < self.raw_targets.shape[1]:
                    results['targets'][target_name] = self.raw_targets[:, i].tolist()

        # 添加元数据
        results['metadata'] = {
            'inference_date': datetime.now().strftime('%Y%m%d_%H%M%S'),
            'num_samples': len(self.stock_codes),
            'date_range': [min(self.dates), max(self.dates)] if self.dates else [],
            'targets': list(self.predictions.keys()),
            'normalization_applied': self.feature_scalers is not None,
            'composite_scores_calculated': include_composite and self.composite_scores is not None,
            'custom_weights_used': self.custom_weights is not None
        }

        # 保存为JSON（可选）
        output_json_path = output_path.replace('.csv', '.json')
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"预测结果已保存为JSON: {output_json_path}")

        # 保存为CSV格式以便分析（包含综合评分）
        self._save_predictions_to_csv(output_path, include_composite)

        return output_path

    def _save_predictions_to_csv(self, csv_path: str, include_composite: bool = True):
        """保存预测结果为CSV格式（包含归一化预测值）"""
        print(f"创建CSV文件: {csv_path}")

        # 创建DataFrame
        data_dict = {
            'stock_code': self.stock_codes,
            'date': self.dates
        }

        # 添加归一化的预测值
        for target_name, pred_values in self.predictions.items():
            # 确保预测值是一维数组
            if pred_values.ndim > 1:
                pred_values = pred_values.flatten()
            data_dict[f'pred_{target_name}'] = pred_values

        # 添加综合评分
        if include_composite and self.composite_scores is not None:
            data_dict['composite_score'] = self.composite_scores

            # 添加排名
            if self.sorted_indices is not None:
                # 创建一个从索引到排名的映射
                rank_array = np.zeros_like(self.composite_scores)
                for rank, idx in enumerate(self.sorted_indices):
                    rank_array[idx] = rank + 1
                data_dict['rank'] = rank_array

        # 添加真实值（原始值）
        if hasattr(self, 'raw_targets') and self.target_columns:
            for i, target_name in enumerate(self.target_columns):
                if i < self.raw_targets.shape[1]:
                    true_values = self.raw_targets[:, i]
                    data_dict[f'true_{target_name}'] = true_values

        # 创建DataFrame
        df = pd.DataFrame(data_dict)

        # 检查数据
        print(f"DataFrame形状: {df.shape}")
        print(f"列名: {df.columns.tolist()}")
        print(f"前几行数据:")
        print(df.head())

        # 如果包含排名，按排名排序
        if 'rank' in df.columns:
            df = df.sort_values('rank')

        # 保存CSV文件
        try:
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"预测结果已成功保存为CSV: {csv_path}")

            # 验证文件大小
            file_size = os.path.getsize(csv_path)
            print(f"CSV文件大小: {file_size / 1024 / 1024:.2f} MB")

            # 读取前几行验证
            test_df = pd.read_csv(csv_path, nrows=5)
            print("CSV文件验证 - 前5行:")
            print(test_df)

        except Exception as e:
            print(f"保存CSV文件时出错: {e}")

            # 尝试另一种编码
            try:
                df.to_csv(csv_path, index=False, encoding='utf-8')
                print(f"使用UTF-8编码保存成功: {csv_path}")
            except Exception as e2:
                print(f"使用UTF-8编码也失败: {e2}")

                # 尝试保存为不带BOM的UTF-8
                try:
                    df.to_csv(csv_path, index=False, encoding='utf_8_sig')
                    print(f"使用utf_8_sig编码保存成功: {csv_path}")
                except Exception as e3:
                    print(f"所有编码尝试都失败: {e3}")

    def visualize_results(self):
        """可视化预测结果（使用归一化预测值）"""
        print("\n=== 生成可视化图表 ===")

        # 确保有数据
        if not self.predictions:
            print("没有预测数据，跳过可视化")
            return

        # 由于真实值未标准化，不再绘制预测值与真实值对比图
        # 1. 绘制信号分布
        if 'next_1d_buy_timing' in self.predictions:
            buy_signals = self.predictions['next_1d_buy_timing'].flatten()

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            # 信号直方图
            axes[0].hist(buy_signals, bins=50, alpha=0.7, color='blue')
            axes[0].set_xlabel('Signal Strength')
            axes[0].set_ylabel('Frequency')
            axes[0].set_title('Distribution of Intraday Buy Signals (Normalized)')
            axes[0].axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='Threshold=0.5')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            # 信号随时间变化
            if len(self.dates) > 0:
                # 按日期分组计算平均信号
                date_df = pd.DataFrame({
                    'date': self.dates,
                    'signal': buy_signals
                })
                daily_signals = date_df.groupby('date')['signal'].mean().reset_index()

                # 绘制时直接使用numpy数组，避免pandas索引问题
                x_indices = range(len(daily_signals))
                y_signals = daily_signals['signal'].values  # 转换为numpy数组

                axes[1].plot(x_indices, y_signals, marker='o', linestyle='-')
                axes[1].set_xlabel('Time Index')
                axes[1].set_ylabel('Average Signal')
                axes[1].set_title('Average Buy Signal Over Time')
                axes[1].grid(True, alpha=0.3)
                axes[1].axhline(y=0.5, color='red', linestyle='--', alpha=0.5)

            plt.tight_layout()
            signal_plot_path = os.path.join(self.visualizer.output_dir, 'buy_signal_analysis.png')
            plt.savefig(signal_plot_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"已生成买入信号分析图: {signal_plot_path}")

        # 2. 收益预测分布（归一化值）
        if 'next_2d_7d_log_return' in self.predictions:
            pred_returns = self.predictions['next_2d_7d_log_return'].flatten()

            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(pred_returns, bins=50, alpha=0.7, color='green')
            ax.set_xlabel('Predicted Return (Normalized)')
            ax.set_ylabel('Frequency')
            ax.set_title('Distribution of Predicted Returns')
            ax.grid(True, alpha=0.3)

            return_plot_path = os.path.join(self.visualizer.output_dir, 'return_distribution.png')
            plt.savefig(return_plot_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"已生成收益预测分布图: {return_plot_path}")

    def run_backtest_simple(self):
        """
        简单回测：基于归一化预测信号进行模拟交易（简化版）
        注意：由于真实收益未标准化，此处仅作为示例，不保证数值合理。
        """
        print("\n=== 简单回测分析 ===")

        if 'next_1d_buy_timing' not in self.predictions:
            print("缺少买入时机预测数据，跳过回测")
            return {}

        buy_signals = self.predictions['next_1d_buy_timing'].flatten()

        # 尝试获取真实收益（原始值）
        if hasattr(self, 'raw_targets') and self.target_columns:
            try:
                target_idx = self.target_columns.index('next_2d_7d_log_return')
                if target_idx < self.raw_targets.shape[1]:
                    next_day_returns = self.raw_targets[:, target_idx].flatten()
                else:
                    print("无法找到次日收益数据，跳过回测")
                    return {}
            except ValueError:
                print("无法找到次日收益数据，跳过回测")
                return {}
        else:
            print("无法找到真实收益数据，跳过回测")
            return {}

        # 简单策略：当买入信号大于阈值时买入，次日卖出
        threshold = 0.7
        trade_mask = buy_signals > threshold

        if np.sum(trade_mask) == 0:
            print(f"没有找到买入信号大于{threshold}的交易机会")
            return {}

        # 计算策略收益
        strategy_returns = next_day_returns[trade_mask]

        print(f"\n策略收益统计:")
        print(f"  交易次数: {len(strategy_returns)}")
        print(f"  最小收益: {strategy_returns.min():.6f}")
        print(f"  最大收益: {strategy_returns.max():.6f}")
        print(f"  平均收益: {strategy_returns.mean():.6f}")

        # 计算基准收益（每日等权买入所有股票）
        benchmark_returns = next_day_returns

        # 限制极端值
        strategy_returns = np.clip(strategy_returns, -0.3, 0.3)
        benchmark_returns = np.clip(benchmark_returns, -0.3, 0.3)

        # 计算累计收益
        if len(strategy_returns) > 0:
            strategy_cumulative = np.cumprod(1 + strategy_returns) - 1
        else:
            strategy_cumulative = np.array([0])

        if len(benchmark_returns) > 0:
            benchmark_cumulative = np.cumprod(1 + benchmark_returns) - 1
        else:
            benchmark_cumulative = np.array([0])

        backtest_results = {
            'num_trades': len(strategy_returns),
            'win_rate': np.mean(strategy_returns > 0) if len(strategy_returns) > 0 else 0,
            'avg_return': np.mean(strategy_returns) if len(strategy_returns) > 0 else 0,
            'total_return': strategy_cumulative[-1] if len(strategy_cumulative) > 0 else 0,
            'benchmark_return': benchmark_cumulative[-1] if len(benchmark_cumulative) > 0 else 0,
            'sharpe_ratio': (np.mean(strategy_returns) / (np.std(strategy_returns) + 1e-8)) * np.sqrt(252) if len(strategy_returns) > 0 else 0,
            'max_drawdown': 0  # 简化处理
        }

        print("\n回测结果:")
        for key, value in backtest_results.items():
            if 'rate' in key or 'return' in key or 'drawdown' in key:
                print(f"  {key}: {value:.2%}")
            else:
                print(f"  {key}: {value:.4f}")

        return backtest_results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='预测器推理回测程序')

    # 必需参数
    parser.add_argument('--model', type=str, required=True,
                        help='训练好的模型文件路径')
    parser.add_argument('--config', type=str, required=True,
                        help='配置文件路径')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='2025年回测数据目录')

    # 可选参数
    parser.add_argument('--output', type=str, default='./artifacts/inference_results/backtest.csv',
                        help='预测结果输出路径，默认为backtest.csv')
    parser.add_argument('--scalers', type=str, default=None,
                        help='标准化器文件路径（可选）')
    parser.add_argument('--weights', type=str, default=None,
                        help='自定义权重文件路径（可选）')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='推理批次大小，默认128')
    parser.add_argument('--device', type=str, choices=['cuda', 'cpu'], default='cuda',
                        help='推理设备')
    parser.add_argument('--run_backtest', action='store_true',
                        help='是否运行简单回测')
    parser.add_argument('--top_k', type=int, default=20,
                        help='选择排名前K的股票')
    parser.add_argument('--no_composite', action='store_true',
                        help='不计算综合评分')
    parser.add_argument('--min_score', type=float, default=None,
                        help='综合评分最低阈值')
    parser.add_argument('--save_all_data', action='store_true', default=True,
                        help='保存所有推理数据到CSV文件')
    parser.add_argument('--skip_visualization', action='store_true',
                        help='跳过可视化步骤')
    parser.add_argument('--skip_evaluation', action='store_true',
                        help='跳过评估步骤')

    args = parser.parse_args()

    # 初始化推理器
    print("初始化预测器推理器...")
    inference = PredictorInference(config_path=args.config, device=args.device, custom_weights_path=args.weights)

    # 加载模型
    inference.load_model(args.model)

    # 加载标准化器（如果提供）
    if args.scalers and os.path.exists(args.scalers):
        inference.load_scalers(args.scalers)
    else:
        # 尝试在checkpoints目录下查找标准化器
        model_dir = os.path.dirname(args.model)
        scalers_path = os.path.join(model_dir, 'predictor_scalers.pkl')
        if os.path.exists(scalers_path):
            inference.load_scalers(scalers_path)
        else:
            # 尝试其他可能的标准化器文件
            possible_scalers = [
                './artifacts/checkpoints/predictor_scalers.pkl',
                './data/feature_scalers.pkl',
                './feature_scalers.pkl'
            ]
            for scaler_path in possible_scalers:
                if os.path.exists(scaler_path):
                    inference.load_scalers(scaler_path)
                    break

    # 准备2025年数据
    data = inference.prepare_2025_data(args.data_dir)

    # 执行推理
    predictions = inference.inference(data, batch_size=args.batch_size, calculate_composite=not args.no_composite)

    # 如果计算了综合评分，可以选择前K个股票
    if not args.no_composite and inference.composite_scores is not None:
        top_stocks = inference.select_top_stocks_by_composite_score(
            top_k=args.top_k,
            min_score_threshold=args.min_score
        )

        # 保存选股结果
        if top_stocks:
            top_stocks_path = args.output.replace('.csv', '_top_stocks.json')
            with open(top_stocks_path, 'w', encoding='utf-8') as f:
                json.dump(top_stocks, f, ensure_ascii=False, indent=2)
            print(f"前{args.top_k}只股票已保存到: {top_stocks_path}")

    # 可视化综合评分
    if not args.no_composite and not args.skip_visualization:
        inference.visualize_composite_scores()

    # 评估预测结果（简化版）
    if not args.skip_evaluation:
        evaluation = inference.evaluate_predictions()

    # 分析交易信号
    if not args.skip_evaluation:
        signal_analysis = inference.analyze_trading_signals()

    # 可视化结果
    if not args.skip_visualization:
        inference.visualize_results()

    # 运行简单回测（如果启用）
    backtest_results = {}
    if args.run_backtest:
        backtest_results = inference.run_backtest_simple()

    # 保存预测结果到CSV
    output_path = inference.save_predictions(args.output)

    print(f"\n{'=' * 60}")
    print("推理回测完成!")
    print(f"所有推理数据已保存到: {output_path}")
    print(f"CSV文件大小: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
    print(f"样本数量: {len(inference.stock_codes)}")
    print(f"可视化图表保存到: {inference.visualizer.output_dir}")
    print(f"{'=' * 60}")

    # 生成汇总报告
    report_path = os.path.join(inference.visualizer.output_dir, 'inference_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write("预测器推理回测报告\n")
        f.write("=" * 60 + "\n\n")

        f.write(f"模型文件: {args.model}\n")
        f.write(f"数据目录: {args.data_dir}\n")
        f.write(f"样本数量: {len(inference.stock_codes)}\n")
        f.write(f"日期范围: {min(inference.dates) if inference.dates else 'N/A'} - "
                f"{max(inference.dates) if inference.dates else 'N/A'}\n")
        f.write(f"输出文件: {output_path}\n")
        f.write(f"CSV文件大小: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB\n\n")

        f.write("预测目标:\n")
        for target_name in inference.predictions.keys():
            f.write(f"  - {target_name} (归一化值)\n")

        if not args.skip_evaluation:
            f.write("\n预测值统计:\n")
            for target_name, pred_values in inference.predictions.items():
                f.write(f"\n{target_name}:\n")
                f.write(f"  min: {pred_values.min():.4f}\n")
                f.write(f"  max: {pred_values.max():.4f}\n")
                f.write(f"  mean: {pred_values.mean():.4f}\n")
                f.write(f"  std: {pred_values.std():.4f}\n")

        if not args.skip_evaluation and signal_analysis:
            f.write("\n交易信号分析:\n")
            for key, value in signal_analysis.items():
                if 'ratio' in key:
                    f.write(f"  {key}: {value:.2%}\n")
                elif isinstance(value, float):
                    f.write(f"  {key}: {value:.4f}\n")
                else:
                    f.write(f"  {key}: {value}\n")

        if backtest_results:
            f.write("\n简单回测结果:\n")
            for key, value in backtest_results.items():
                if 'rate' in key or 'return' in key or 'drawdown' in key:
                    f.write(f"  {key}: {value:.2%}\n")
                else:
                    f.write(f"  {key}: {value:.4f}\n")

        # 添加CSV文件信息
        try:
            csv_df = pd.read_csv(output_path, nrows=5)
            f.write(f"\nCSV文件预览 (前5行):\n")
            f.write(csv_df.to_string(index=False))
        except Exception as e:
            f.write(f"\nCSV文件读取失败: {e}\n")

    print(f"详细报告已保存到: {report_path}")


if __name__ == "__main__":
    main()
