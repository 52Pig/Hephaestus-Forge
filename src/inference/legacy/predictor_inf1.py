# coding=utf8
"""
预测器推理程序 - 对2025年数据进行推理回测
位置：Hephaestus-Forge/inference/predictor_inf.py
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

        # 预测结果反归一化后的值
        self.denormalized_predictions = {}

        # 初始化可视化
        self.visualizer = Visualizer(output_dir="./artifacts/inference_results")

        # 预测结果存储
        self.predictions = {}
        self.targets = {}
        self.stock_codes = []
        self.dates = []

        # 综合评分存储
        self.composite_scores = None
        self.sorted_indices = None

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

    def calculate_composite_scores(self, predictions: Dict[str, np.ndarray] = None,
                                   weights: Dict[str, float] = None,
                                   normalize_scores: bool = True) -> np.ndarray:
        """
        计算综合评分

        Args:
            predictions: 预测结果字典，如果为None则使用self.predictions
            weights: 权重字典，如果为None则使用自定义权重或默认权重
            normalize_scores: 是否将评分归一化到0-100范围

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
            'next_2d_7d_max_drawdown': 1.5,              # 回撤
            'next_2d_7d_log_return': 0.5,                # 收益率
            'next_1d_buy_timing': 0.3,                    # 买入时机
            'next_2d_log_return_over_sectors': 0.2,       # 超额收益
            'next_2d_sector_strength': 0.1                # 板块强度
            }
            print("使用默认权重")
        # 过滤出预测中存在的目标
        available_weights = {k: v for k, v in use_weights.items() if k in predictions}
        if not available_weights:
            print("错误: 没有可用的权重匹配预测目标")
            return None
        print(f"计算综合评分，使用权重: {use_weights}")

        # 初始化综合评分数组
        num_samples = len(next(iter(predictions.values())))
        composite_scores = np.zeros(num_samples)
        # 计算加权和
        total_weight = 0.0
        for target_name, weight in available_weights.items():
            target_scores = predictions[target_name].flatten()
            if len(target_scores) == num_samples:
                composite_scores += weight * target_scores
                total_weight += abs(weight)
        # for target_name, weight in use_weights.items():
        #     if target_name in predictions:
        #         target_scores = predictions[target_name].flatten()
        #
        #         # 确保长度匹配
        #         if len(target_scores) == num_samples:
        #             composite_scores += weight * target_scores
        #             total_weight += abs(weight)  # 使用绝对值，因为max_drawdown已经是正向指标
        #         else:
        #             print(f"警告: {target_name} 的预测值与样本数量不匹配")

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

        # 应用阈值筛选
        if min_score_threshold is not None:
            valid_mask = self.composite_scores >= min_score_threshold
            valid_indices = np.where(valid_mask)[0]
            if len(valid_indices) == 0:
                print(f"警告: 没有股票的评分达到阈值 {min_score_threshold}")
                return {}

            # 在有效股票中排序
            valid_scores = self.composite_scores[valid_indices]
            sorted_valid_indices = valid_indices[np.argsort(valid_scores)[::-1]]
            top_indices = sorted_valid_indices[:top_k]
        else:
            # 直接使用排序结果
            top_indices = self.sorted_indices[:top_k]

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

        # 获取详细预测值
        for target_name, pred_values in self.predictions.items():
            if len(pred_values) > 0:
                result['detailed_predictions'][target_name] = pred_values[top_indices].flatten().tolist()

        # 获取反归一化的详细预测值
        for target_name, pred_values in self.denormalized_predictions.items():
            if len(pred_values) > 0:
                if 'detailed_predictions_denormalized' not in result:
                    result['detailed_predictions_denormalized'] = {}
                result['detailed_predictions_denormalized'][target_name] = pred_values[top_indices].flatten().tolist()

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
        """应用标准化器到数据"""
        features_scaled = features.copy()
        targets_scaled = targets.copy()

        # 标准化特征
        if self.feature_scalers and 'features' in self.feature_scalers:
            try:
                features_scaled = self.feature_scalers['features'].transform(features)
                print(f"特征标准化完成")
            except Exception as e:
                print(f"标准化特征时出错: {e}")

        # 标准化连续目标
        if self.feature_scalers and 'targets' in self.feature_scalers and targets.shape[1] >= 6:
            try:
                # 只标准化连续目标 (next_day, mid_long, excess)
                continuous_targets = targets[:, [1, 2, 5]]
                scaled_continuous = self.feature_scalers['targets'].transform(continuous_targets)
                targets_scaled[:, [1, 2, 5]] = scaled_continuous
                print(f"连续目标标准化完成")
            except Exception as e:
                print(f"标准化目标时出错: {e}")

        return features_scaled, targets_scaled

    def _denormalize_predictions(self, predictions: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """反归一化预测值"""
        denormalized = {}

        for target_name, pred_values in predictions.items():
            pred_np = pred_values.copy()

            print(f"\n反归一化调试: {target_name}")
            print(f"  归一化预测值范围: [{pred_np.min():.6f}, {pred_np.max():.6f}]")

            # 如果是分类目标（0-1范围），直接返回
            if target_name in ['intraday_buy_timing', 'max_drawdown', 'sector_strength']:
                denormalized[target_name] = pred_np
                continue

            # 如果是连续目标且我们有对应的scaler，进行反归一化
            if self.feature_scalers and 'targets' in self.feature_scalers:
                try:
                    # 获取原始目标值的统计信息
                    if hasattr(self.feature_scalers['targets'], 'mean_'):
                        print(f"  标准化器均值: {self.feature_scalers['targets'].mean_}")
                        print(f"  标准化器方差: {self.feature_scalers['targets'].scale_}")

                    # 创建完整的目标向量进行逆变换
                    num_samples = len(pred_np)
                    dummy_targets = np.zeros((num_samples, 3))

                    # 映射目标名称到索引
                    target_mapping = {
                        'next_day_log_return': 0,
                        'mid_long_log_return': 1,
                        'excess_log_return_over_sectors': 2
                    }

                    if target_name in target_mapping:
                        idx = target_mapping[target_name]
                        dummy_targets[:, idx] = pred_np.flatten()

                        print(
                            f"  标准化前dummy值: [{dummy_targets[:, idx].min():.6f}, {dummy_targets[:, idx].max():.6f}]")

                        # 反归一化
                        denormalized_continuous = self.feature_scalers['targets'].inverse_transform(dummy_targets)
                        pred_np = denormalized_continuous[:, idx:idx + 1]

                        print(f"  反归一化后范围: [{pred_np.min():.6f}, {pred_np.max():.6f}]")
                except Exception as e:
                    print(f"  反归一化错误: {e}")

            # 如果没有对应的scaler或不是连续目标，直接返回
            denormalized[target_name] = pred_np

        return denormalized

    def prepare_2025_data(self, data_dir: str):
        """准备2025年的回测数据"""
        print(f"准备2025年回测数据: {data_dir}")

        # 检查数据目录是否存在
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"数据目录不存在: {data_dir}")

        # 查找2025年的数据文件
        file_pattern = os.path.join(data_dir, "train_targets_*.jsonl")
        file_list = glob.glob(file_pattern)

        if not file_list:
            # 尝试其他可能的文件模式
            file_pattern = os.path.join(data_dir, "*.jsonl")
            file_list = glob.glob(file_pattern)

        if not file_list:
            raise FileNotFoundError(f"在目录 {data_dir} 中没有找到数据文件")

        print(f"找到 {len(file_list)} 个数据文件")

        # 只选择2025年的文件（如果文件名中包含日期）
        year_files = []
        for file_path in file_list:
            # 从文件名中提取日期信息
            file_name = os.path.basename(file_path)
            try:
                # 尝试提取日期部分
                if 'train_targets_' in file_name:
                    date_part = file_name.split('_')[2].split('.')[0]
                else:
                    # 其他文件名格式，尝试直接解析
                    date_part = file_name.split('.')[0]

                # 检查是否是日期格式
                if len(date_part) >= 8 and date_part.isdigit():
                    year = int(date_part[:4])

                    #if year == 2026:
                    #    year_files.append(file_path)
                    year_files.append(file_path)
                else:
                    # 如果不是日期格式，直接包含
                    year_files.append(file_path)
            except:
                # 如果解析失败，直接包含
                year_files.append(file_path)

        print(f"2025年数据文件: {len(year_files)} 个")

        if not year_files:
            # 如果没有找到2025年的文件，使用所有文件
            print("警告: 未找到2025年的数据文件，使用所有可用文件")
            year_files = file_list

        # 按日期排序
        year_files = sorted(year_files)

        # 加载并处理数据
        all_features = []
        all_global_features = []
        all_targets = []
        all_sectors = []
        all_stock_codes = []
        all_dates = []

        # 移除文件数量限制，处理所有文件
        print(f"处理所有 {len(year_files)} 个文件...")

        for file_idx, filepath in enumerate(year_files):
            if file_idx % 10 == 0:  # 每10个文件打印一次进度
                print(f"处理文件 [{file_idx + 1}/{len(year_files)}]: {os.path.basename(filepath)}")

            features, global_features, targets, sectors, stock_codes, dates = self._load_single_file(filepath)

            if len(features) > 0:
                all_features.append(features)
                if global_features is not None:
                    all_global_features.append(global_features)
                all_targets.append(targets)
                all_sectors.append(sectors)
                all_stock_codes.extend(stock_codes)
                all_dates.extend(dates)

        if len(all_features) == 0:
            raise ValueError("没有加载到有效数据")

        # 合并所有数据
        features_array = np.vstack(all_features)
        targets_array = np.vstack(all_targets)
        sectors_array = np.vstack(all_sectors)
        if all_global_features:
            global_features_array = np.vstack(all_global_features)
            print(f"全局特征形状: {global_features_array.shape}")
        else:
            global_features_array = None
            print("警告: 没有加载到全局特征")
        # 保存原始目标值（用于评估）
        self.raw_targets = targets_array.copy()

        print(f"2025年数据加载完成")
        print(f"特征形状: {features_array.shape}")
        print(f"目标形状: {targets_array.shape}")
        print(f"行业形状: {sectors_array.shape}")
        print(f"样本数量: {len(all_stock_codes)}")
        print(f"日期范围: {min(all_dates) if all_dates else 'N/A'} 到 {max(all_dates) if all_dates else 'N/A'}")

        # 应用标准化（如果已加载标准化器）
        if self.feature_scalers is not None:
            features_array, targets_array = self._apply_scalers_to_data(features_array, targets_array)

        return {
            'features': features_array,
            'global_features': global_features_array,
            'targets': targets_array,  # 可能已经标准化
            'sectors': sectors_array,
            'stock_codes': all_stock_codes,
            'dates': all_dates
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
            try:
                data = json.loads(line.strip())

                # 提取数值特征
                numerical_features_list = []
                for feature_name in numerical_features:
                    if feature_name in data['features']:
                        val = data['features'][feature_name]
                        if isinstance(val, (list, np.ndarray)):
                            numerical_features_list.append(float(val[0]) if len(val) > 0 else 0.0)
                        else:
                            numerical_features_list.append(float(val))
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

            except Exception as e:
                # 跳过错误行
                continue

        if len(features_list) == 0:
            return np.array([]), np.array([]), np.array([]), [], []

        return (np.array(features_list, dtype=np.float32),
                np.array(global_features_list, dtype=np.float32) if global_features_list else None,
                np.array(targets_list, dtype=np.float32),
                np.array(sectors_list, dtype=np.int32),
                stock_codes_list,
                dates_list)

    def inference(self, data: Dict[str, np.ndarray], batch_size: int = 64, calculate_composite: bool = True):
        """执行推理"""
        print("开始推理...")

        # 准备数据
        features = data['features']
        global_features = data.get('global_features', None)
        sectors = data['sectors']
        targets = data['targets']
        stock_codes = data['stock_codes']
        dates = data['dates']

        # 转换为张量
        features_tensor = torch.FloatTensor(features).to(self.device)
        sectors_tensor = torch.LongTensor(sectors).to(self.device)
        if global_features is not None:
            global_features_tensor = torch.FloatTensor(global_features).to(self.device)
        else:
            global_features_tensor = None
        # 批量推理
        self.model.eval()
        all_predictions = {k: [] for k in self.model.prediction_heads.keys()}

        with torch.no_grad():
            for i in range(0, len(features_tensor), batch_size):
                end_idx = min(i + batch_size, len(features_tensor))

                batch_features = features_tensor[i:end_idx]
                batch_sectors = sectors_tensor[i:end_idx]
                batch_global = global_features_tensor[i:end_idx] if global_features_tensor is not None else None
                # 推理
                # batch_predictions = self.model(batch_features, batch_sectors)
                batch_predictions = self.model(batch_features, batch_sectors, global_features=batch_global)
                # 收集结果
                for k, v in batch_predictions.items():
                    all_predictions[k].append(v.cpu().numpy())

                if (i // batch_size) % 50 == 0:  # 每50批次打印一次进度
                    print(f"已处理 {end_idx}/{len(features_tensor)} 个样本")

        print(f"推理完成: {len(features_tensor)}/{len(features_tensor)} 个样本")

        # 合并结果
        for k in all_predictions.keys():
            if all_predictions[k]:
                all_predictions[k] = np.concatenate(all_predictions[k], axis=0)
            else:
                all_predictions[k] = np.array([])

        # 保存归一化后的预测结果
        self.predictions = all_predictions

        # 反归一化预测结果
        if self.feature_scalers:
            print("反归一化预测结果...")
            self.denormalized_predictions = self._denormalize_predictions(all_predictions)
            print("反归一化完成")
        else:
            print("警告: 没有找到归一化器，使用原始预测结果")
            self.denormalized_predictions = all_predictions.copy()

        # 只保存存在的目标
        target_keys = list(self.model.prediction_heads.keys())
        self.targets = {}
        for i, k in enumerate(target_keys):
            if i < targets.shape[1]:
                # 注意：这里的目标值可能是归一化后的（如果在prepare_2025_data中应用了归一化）
                self.targets[k] = targets[:, i]

        self.stock_codes = stock_codes
        self.dates = dates
        # 计算综合评分（如果需要）
        if calculate_composite:
            print("\n计算综合评分...")
            self.calculate_composite_scores()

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

        return self.denormalized_predictions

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

        # 4. 评分与各目标的相关性
        if self.predictions:
            # 选择几个关键目标
            key_targets = ['intraday_buy_timing', 'next_day_log_return',
                           'mid_long_log_return', 'max_drawdown']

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
        """评估预测结果（使用反归一化后的预测值）"""
        print("\n=== 预测结果评估 ===")

        evaluation_results = {}

        for target_name in self.denormalized_predictions.keys():
            predictions = self.denormalized_predictions[target_name].flatten()

            # 确保目标存在
            if hasattr(self, 'raw_targets'):
                # 使用原始目标值（未归一化）进行评估
                if self.target_columns and target_name in self.target_columns:
                    try:
                        target_idx = self.target_columns.index(target_name)
                        if target_idx < self.raw_targets.shape[1]:
                            true_values = self.raw_targets[:, target_idx]
                        else:
                            print(f"{target_name}: 索引超出范围，跳过评估")
                            continue
                    except ValueError:
                        print(f"{target_name}: 不在目标列中，跳过评估")
                        continue
            elif target_name in self.targets:
                # 使用归一化后的目标值进行评估（如果原始目标值不可用）
                true_values = self.targets[target_name].flatten()
            else:
                print(f"{target_name}: 没有对应的真实值，跳过评估")
                continue

            # 检查长度是否匹配
            if len(predictions) != len(true_values):
                print(f"{target_name}: 预测值和真实值长度不匹配 ({len(predictions)} vs {len(true_values)})，跳过评估")
                continue

            # 计算评估指标
            metrics = PredictionMetrics.calculate_all_metrics(predictions, true_values)

            evaluation_results[target_name] = metrics

            print(f"\n{target_name}:")
            for metric_name, value in metrics.items():
                print(f"  {metric_name}: {value:.6f}")

        return evaluation_results

    def analyze_trading_signals(self):
        """分析交易信号（使用反归一化后的预测值）"""
        print("\n=== 交易信号分析 ===")

        # 检查是否有日内买入时机预测
        if 'intraday_buy_timing' in self.denormalized_predictions:
            buy_signals = self.denormalized_predictions['intraday_buy_timing'].flatten()

            # 统计信号分布
            signal_stats = {
                'total_samples': len(buy_signals),
                'buy_signals': np.sum(buy_signals > 0.5),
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

            # 分析信号与收益的关系（使用反归一化的收益预测）
            if 'next_day_log_return' in self.denormalized_predictions:
                next_day_returns = self.denormalized_predictions['next_day_log_return'].flatten()

                # 按信号强度分组
                bins = [0.0, 0.3, 0.5, 0.7, 1.0]
                signal_bins = np.digitize(buy_signals, bins=bins)
                bin_returns = []

                for bin_idx in range(1, len(bins)):
                    mask = signal_bins == bin_idx
                    if np.sum(mask) > 0:
                        avg_return = np.mean(next_day_returns[mask])
                        bin_returns.append(avg_return)
                        print(
                            f"  信号强度组{bin_idx} (范围: {bins[bin_idx - 1]:.1f}-{bins[bin_idx]:.1f}) 的平均次日收益: {avg_return:.4%}")

                # 计算信号有效性
                high_signal_mask = buy_signals > 0.7
                low_signal_mask = buy_signals < 0.3

                if np.sum(high_signal_mask) > 0 and np.sum(low_signal_mask) > 0:
                    high_return = np.mean(next_day_returns[high_signal_mask])
                    low_return = np.mean(next_day_returns[low_signal_mask])
                    signal_effectiveness = high_return - low_return

                    print(f"\n信号有效性分析:")
                    print(f"  高信号组({np.sum(high_signal_mask)}个样本)平均收益: {high_return:.4%}")
                    print(f"  低信号组({np.sum(low_signal_mask)}个样本)平均收益: {low_return:.4%}")
                    print(f"  信号有效性(高-低): {signal_effectiveness:.4%}")

        return signal_stats if 'signal_stats' in locals() else {}

    def save_predictions(self, output_path: str = None, include_composite: bool = True):
        """保存预测结果（包含综合评分），默认保存到backtest.csv"""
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
            'predictions_normalized': {},  # 归一化的预测值
            'predictions_denormalized': {},  # 反归一化的预测值
            'targets': {}
        }

        # 添加归一化的预测值
        for target_name, pred_values in self.predictions.items():
            results['predictions_normalized'][target_name] = pred_values.flatten().tolist()

        # 添加反归一化的预测值
        for target_name, pred_values in self.denormalized_predictions.items():
            results['predictions_denormalized'][target_name] = pred_values.flatten().tolist()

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

        # 添加真实值（使用原始目标值）
        if hasattr(self, 'raw_targets'):
            for i, target_name in enumerate(self.target_columns if self.target_columns else []):
                if i < self.raw_targets.shape[1]:
                    results['targets'][target_name] = self.raw_targets[:, i].tolist()

        # 添加元数据
        results['metadata'] = {
            'inference_date': datetime.now().strftime('%Y%m%d_%H%M%S'),
            'num_samples': len(self.stock_codes),
            'date_range': [min(self.dates), max(self.dates)] if self.dates else [],
            'targets': list(self.predictions.keys()),
            'normalization_applied': self.feature_scalers is not None,
            'denormalization_applied': len(self.denormalized_predictions) > 0,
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
        """保存预测结果为CSV格式（包含综合评分）"""
        print(f"创建CSV文件: {csv_path}")

        # 创建DataFrame
        data_dict = {
            'stock_code': self.stock_codes,
            'date': self.dates
        }

        # 添加反归一化的预测值
        for target_name, pred_values in self.denormalized_predictions.items():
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
        if hasattr(self, 'raw_targets'):
            for i, target_name in enumerate(self.target_columns if self.target_columns else []):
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
        """可视化预测结果（使用反归一化的预测值）"""
        print("\n=== 生成可视化图表 ===")

        # 确保有数据
        if not self.denormalized_predictions or not self.targets:
            print("没有预测数据，跳过可视化")
            return

        # 1. 绘制预测值与真实值对比
        self.visualizer.plot_predictions_vs_targets(self.denormalized_predictions, self.targets)
        print("已生成预测值与真实值对比图")

        # 2. 绘制信号分布
        if 'intraday_buy_timing' in self.denormalized_predictions:
            buy_signals = self.denormalized_predictions['intraday_buy_timing'].flatten()

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            # 信号直方图
            axes[0].hist(buy_signals, bins=50, alpha=0.7, color='blue')
            axes[0].set_xlabel('Signal Strength')
            axes[0].set_ylabel('Frequency')
            axes[0].set_title('Distribution of Intraday Buy Signals')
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

        # 3. 绘制收益预测准确度（使用反归一化的收益预测）
        if 'next_day_log_return' in self.denormalized_predictions:
            pred_returns = self.denormalized_predictions['next_day_log_return'].flatten()

            # 获取真实收益（原始值）
            if hasattr(self, 'raw_targets') and self.target_columns:
                try:
                    target_idx = self.target_columns.index('next_day_log_return')
                    true_returns = self.raw_targets[:, target_idx].flatten()
                except ValueError:
                    # 如果目标列中找不到，尝试使用归一化后的目标值
                    if 'next_day_log_return' in self.targets:
                        true_returns = self.targets['next_day_log_return'].flatten()
                    else:
                        print("无法找到真实收益数据，跳过收益预测分析")
                        return
            elif 'next_day_log_return' in self.targets:
                true_returns = self.targets['next_day_log_return'].flatten()
            else:
                print("无法找到真实收益数据，跳过收益预测分析")
                return

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            # 收益预测散点图
            axes[0].scatter(true_returns, pred_returns, alpha=0.5, s=10)
            axes[0].set_xlabel('True Next Day Return')
            axes[0].set_ylabel('Predicted Next Day Return')
            axes[0].set_title('Return Prediction Accuracy (Denormalized)')

            # 添加对角线
            min_val = min(true_returns.min(), pred_returns.min())
            max_val = max(true_returns.max(), pred_returns.max())
            axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7)

            # 添加R²
            from sklearn.metrics import r2_score
            r2 = r2_score(true_returns, pred_returns)
            axes[0].text(0.05, 0.95, f'R² = {r2:.3f}',
                         transform=axes[0].transAxes,
                         fontsize=12,
                         verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

            # 预测误差分布
            errors = pred_returns - true_returns
            axes[1].hist(errors, bins=50, alpha=0.7, color='green')
            axes[1].set_xlabel('Prediction Error')
            axes[1].set_ylabel('Frequency')
            axes[1].set_title('Distribution of Prediction Errors')
            axes[1].axvline(x=0, color='red', linestyle='--', alpha=0.5)
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            return_plot_path = os.path.join(self.visualizer.output_dir, 'return_prediction_analysis.png')
            plt.savefig(return_plot_path, dpi=300, bbox_inches='tight')
            plt.close()

            print(f"已生成收益预测分析图: {return_plot_path}")

    def run_backtest_simple(self):
        """简单回测：基于反归一化后的预测信号进行模拟交易"""
        print("\n=== 简单回测分析 ===")

        if 'intraday_buy_timing' not in self.denormalized_predictions:
            print("缺少买入时机预测数据，跳过回测")
            return {}

        buy_signals = self.denormalized_predictions['intraday_buy_timing'].flatten()

        # 获取真实收益（原始值）
        if hasattr(self, 'raw_targets') and self.target_columns:
            try:
                target_idx = self.target_columns.index('next_day_log_return')
                next_day_returns = self.raw_targets[:, target_idx].flatten()

                # 添加数据验证
                print(f"\n原始收益率统计:")
                print(f"  样本数: {len(next_day_returns)}")
                print(f"  最小值: {next_day_returns.min():.6f}")
                print(f"  最大值: {next_day_returns.max():.6f}")
                print(f"  平均值: {next_day_returns.mean():.6f}")
                print(f"  标准差: {next_day_returns.std():.6f}")

                # 检查异常值
                mask_inf = np.isinf(next_day_returns)
                mask_nan = np.isnan(next_day_returns)
                mask_high = np.abs(next_day_returns) > 0.5  # 超过50%的收益率为异常

                if np.any(mask_inf):
                    print(f"  警告: 发现 {np.sum(mask_inf)} 个无穷大值")
                if np.any(mask_nan):
                    print(f"  警告: 发现 {np.sum(mask_nan)} 个NaN值")
                if np.any(mask_high):
                    print(f"  警告: 发现 {np.sum(mask_high)} 个超过50%的异常收益率")

            except ValueError:
                # 如果目标列中找不到，尝试使用归一化后的目标值
                if 'next_day_log_return' in self.targets:
                    next_day_returns = self.targets['next_day_log_return'].flatten()
                else:
                    print("无法找到次日收益数据，跳过回测")
                    return {}
        elif 'next_day_log_return' in self.targets:
            next_day_returns = self.targets['next_day_log_return'].flatten()
        else:
            print("无法找到次日收益数据，跳过回测")
            return {}

        # 清理异常值
        if np.any(np.isnan(next_day_returns)) or np.any(np.isinf(next_day_returns)):
            print("清理异常值...")
            valid_mask = ~(np.isnan(next_day_returns) | np.isinf(next_day_returns))
            next_day_returns = next_day_returns[valid_mask]
            buy_signals = buy_signals[valid_mask] if len(buy_signals) == len(valid_mask) else buy_signals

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

        # 确保收益率为合理范围
        strategy_returns = np.clip(strategy_returns, -0.3, 0.3)  # 限制在±30%以内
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

        # 计算交易统计
        backtest_results = {
            'num_trades': len(strategy_returns),
            'win_rate': np.mean(strategy_returns > 0) if len(strategy_returns) > 0 else 0,
            'avg_return': np.mean(strategy_returns) if len(strategy_returns) > 0 else 0,
            'total_return': strategy_cumulative[-1] if len(strategy_cumulative) > 0 else 0,
            'benchmark_return': benchmark_cumulative[-1] if len(benchmark_cumulative) > 0 else 0,
            'sharpe_ratio': TradingMetrics.calculate_sharpe_ratio(strategy_returns) if len(strategy_returns) > 0 else 0,
            'max_drawdown': TradingMetrics.calculate_max_drawdown(
                np.cumprod(1 + strategy_returns) if len(strategy_returns) > 0 else np.array([1])
            )[0] if len(strategy_returns) > 0 else 0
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

    # 评估预测结果（使用反归一化后的预测值）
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
        for target_name in inference.denormalized_predictions.keys():
            f.write(f"  - {target_name} (已反归一化)\n")

        if not args.skip_evaluation:
            f.write("\n评估指标汇总:\n")
            for target_name, metrics in evaluation.items():
                f.write(f"\n{target_name}:\n")
                for metric_name, value in metrics.items():
                    f.write(f"  {metric_name}: {value:.6f}\n")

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
