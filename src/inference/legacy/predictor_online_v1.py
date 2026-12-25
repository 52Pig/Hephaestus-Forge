# coding=utf8
"""
预测器推理程序（最终修复版）
位置：Hephaestus-Forge/inference/predictor_inf_v2.py

【主要改进】
- 从检查点提取训练时的全局特征列表，确保与训练一致。
- 修复综合评分可视化中的索引错误。
- 添加可选的预测值缩放开关（默认关闭），用于调整输出范围。
- 增加详细的调试输出，便于验证各环节。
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
from src.recall.models.multi_target.multi_target_predictor import MultiTargetPredictor  # 使用训练时的模型类
from utils.metrics import PredictionMetrics, TradingMetrics
from utils.visualization import Visualizer


class PredictorInference:
    """预测器推理类（最终修复版）"""

    def __init__(self, config_path: str, device: str = 'cuda', custom_weights_path: str = None):
        """初始化推理器"""
        self.config = Config.load(config_path)

        if device == 'cuda' and torch.cuda.is_available():
            self.device = torch.device('cuda')
            print(f"使用GPU: {torch.cuda.get_device_name(0)}")
        else:
            self.device = torch.device('cpu')
            print("使用CPU")

        self.config.model.device = str(self.device)

        self.model = None
        self.feature_scalers = None
        self.sector_to_idx = None
        self.max_sectors_per_stock = None
        self.numerical_features = None
        self.global_features_list = None
        self.global_features_indices = None
        self.target_columns = None
        self.training_global_features = None  # 保存训练时的全局特征列表

        self.custom_weights = None
        self.adaptive_weights_state = None
        if custom_weights_path:
            self.load_custom_weights(custom_weights_path)

        self.predictions = {}
        self.targets = {}
        self.stock_codes = []
        self.dates = []

        self.composite_scores = None
        self.sorted_indices = None

        self.visualizer = Visualizer(output_dir="./artifacts/inference_results")

    def load_custom_weights(self, weights_path: str):
        print(f"加载自定义权重: {weights_path}")
        if not os.path.exists(weights_path):
            print(f"警告: 权重文件不存在 {weights_path}")
            return
        try:
            with open(weights_path, 'rb') as f:
                weights_data = pickle.load(f)
            if isinstance(weights_data, dict):
                if 'current_weights' in weights_data:
                    self.custom_weights = weights_data['current_weights']
                    self.adaptive_weights_state = weights_data
                    print(f"加载自适应权重状态: {self.custom_weights}")
                else:
                    self.custom_weights = weights_data
                    print(f"加载权重字典: {self.custom_weights}")
            elif isinstance(weights_data, (list, np.ndarray)):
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
                                   normalize_scores: bool = True,
                                   scale_targets: bool = False) -> np.ndarray:
        if predictions is None:
            predictions = self.predictions
        if not predictions:
            print("警告: 没有预测数据，无法计算综合评分")
            return None

        if weights is not None:
            use_weights = weights
        elif self.custom_weights is not None:
            use_weights = self.custom_weights
        else:
            use_weights = {
                'next_2d_market_positive_log_return': 2.0,
                'next_2d_rank_score': 3.0,
                'next_2d_7d_max_drawdown': 1.5,
                'next_2d_7d_log_return': 0.5,
                'next_1d_buy_timing': 0.3,
                'next_2d_log_return_over_sectors': 0.2,
                'next_2d_sector_strength': 0.1
            }
            print("使用默认权重")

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
                min_val = target_scores.min()
                max_val = target_scores.max()
                if max_val > min_val:
                    scaled = (target_scores - min_val) / (max_val - min_val)
                else:
                    scaled = np.zeros_like(target_scores)
                composite_scores += weight * scaled
            else:
                composite_scores += weight * target_scores
            total_weight += abs(weight)

        if total_weight > 0 and normalize_scores:
            composite_scores = (composite_scores / total_weight) * 100
            print(f"综合评分已归一化到0-100范围")

        self.composite_scores = composite_scores
        self.sorted_indices = np.argsort(composite_scores)[::-1]
        return composite_scores

    def select_top_stocks_by_composite_score(self,
                                             top_k: int = 20,
                                             min_score_threshold: float = None) -> Dict[str, Any]:
        if self.composite_scores is None or self.sorted_indices is None:
            print("错误: 尚未计算综合评分")
            return {}

        if min_score_threshold is not None:
            valid_mask = self.composite_scores >= min_score_threshold
            valid_indices = np.where(valid_mask)[0]
            if len(valid_indices) == 0:
                print(f"警告: 没有股票的评分达到阈值 {min_score_threshold}")
                return {}
            valid_scores = self.composite_scores[valid_indices]
            sorted_valid_indices = valid_indices[np.argsort(valid_scores)[::-1]]
            top_indices = sorted_valid_indices[:top_k]
        else:
            top_indices = self.sorted_indices[:top_k]

        result = {
            'top_k': top_k,
            'selected_indices': top_indices.tolist(),
            'composite_scores': self.composite_scores[top_indices].tolist(),
            'stock_info': [],
            'detailed_predictions': {}
        }

        for i, idx in enumerate(top_indices):
            stock_info = {
                'rank': i + 1,
                'index': int(idx),
                'stock_code': self.stock_codes[idx] if idx < len(self.stock_codes) else f"Stock_{idx}",
                'date': self.dates[idx] if idx < len(self.dates) else "Unknown",
                'composite_score': float(self.composite_scores[idx])
            }
            result['stock_info'].append(stock_info)

        for target_name, pred_values in self.predictions.items():
            if len(pred_values) > 0:
                result['detailed_predictions'][target_name] = pred_values[top_indices].flatten().tolist()

        print(f"\n已选择前 {len(top_indices)} 只股票:")
        for i, info in enumerate(result['stock_info'][:10]):
            print(f"  {info['rank']:2d}. {info['stock_code']} (日期: {info['date']}): {info['composite_score']:.2f}")

        return result

    def load_model(self, model_path: str):
        print(f"加载模型: {model_path}")

        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(model_path, map_location=self.device)
        except pickle.UnpicklingError as e:
            print(f"标准加载方式失败: {e}")
            try:
                checkpoint = torch.load(model_path, map_location=self.device, pickle_module=pickle, weights_only=False)
            except Exception as e2:
                print(f"兼容加载方式也失败: {e2}")
                raise e2

        model_config = checkpoint['config'].model
        num_numerical_features = checkpoint['num_numerical_features']
        num_sectors = checkpoint['num_sectors']

        # 从检查点获取训练时的全局特征列表
        if hasattr(checkpoint['config'], 'data') and hasattr(checkpoint['config'].data, 'global_features'):
            self.training_global_features = checkpoint['config'].data.global_features
            print(f"从检查点获取训练时全局特征列表: {len(self.training_global_features)} 个特征")
            print(f"前5个全局特征: {self.training_global_features[:5]}")
        else:
            self.training_global_features = None
            print("警告: 检查点中未找到 global_features 配置")

        if self.training_global_features is not None:
            num_global_features = len(self.training_global_features)
        elif hasattr(checkpoint['config'], 'data') and hasattr(checkpoint['config'].data, 'global_features'):
            num_global_features = len(checkpoint['config'].data.global_features)
        elif hasattr(self.config, 'data') and hasattr(self.config.data, 'global_features'):
            num_global_features = len(self.config.data.global_features)
        else:
            num_global_features = 0

        self.model = MultiTargetPredictor(
            config=model_config,
            num_numerical_features=num_numerical_features,
            num_sectors=num_sectors,
            num_global_features=num_global_features
        ).to(self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        self.model.eval()

        print(f"模型加载完成")
        print(f"数值特征数量: {num_numerical_features}")
        print(f"行业数量: {num_sectors}")
        print(f"全局特征数量: {num_global_features}")
        print(f"预测目标: {list(self.model.prediction_heads.keys())}")

        return self.model

    def _should_log_transform(self, feature_name: str) -> bool:
        name_lower = feature_name.lower()
        include_keywords = ['volume', 'amount', 'price', 'trade', 'vwap', 'ma', 'ema', 'bb', 'atr']
        exclude_keywords = [
            'ratio', 'zscore', 'std', 'skew', 'kurtosis', 'autocorr', 'corr', 'cv', 'iqr',
            'percentile', 'position', 'efficiency', 'trend', 'strength', 'consistency',
            'acceleration', 'reversal', 'elasticity', 'spread', 'impact', 'depth',
            'concentration', 'stability', 'mean', 'return', 'volatility', 'range',
            'amplitude', 'distance', 'momentum'
        ]
        for exc in exclude_keywords:
            if exc in name_lower:
                return False
        for inc in include_keywords:
            if inc in name_lower:
                return True
        return False

    def load_scalers(self, scalers_path: str):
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

                # 全局特征列表：优先从scalers加载，其次使用训练时的配置
                if 'global_features' in scalers:
                    self.global_features_list = scalers['global_features']
                    print(f"全局特征列表已从scalers加载: {len(self.global_features_list)} 个特征")
                elif hasattr(self, 'training_global_features') and self.training_global_features is not None:
                    self.global_features_list = self.training_global_features
                    print(f"从训练配置获取全局特征列表: {len(self.global_features_list)} 个特征")
                    print(f"前5个全局特征: {self.global_features_list[:5]}")
                else:
                    if hasattr(self.config, 'data') and hasattr(self.config.data, 'global_features'):
                        self.global_features_list = self.config.data.global_features
                        print("从当前配置获取全局特征列表（未从scalers或训练配置加载）")
                    else:
                        self.global_features_list = []
                        print("未找到全局特征列表，将不使用全局特征")

                if 'target_columns' in scalers:
                    self.target_columns = scalers['target_columns']
                    print(f"目标列已加载: {len(self.target_columns)} 个目标")

            except Exception as e:
                print(f"加载标准化器失败: {e}")
        else:
            print(f"警告: 标准化器文件不存在 {scalers_path}")
            if hasattr(self.config, 'data'):
                self.numerical_features = getattr(self.config.data, 'numerical_features', [])
                self.target_columns = getattr(self.config.data, 'target_columns', [])
            if hasattr(self, 'training_global_features') and self.training_global_features is not None:
                self.global_features_list = self.training_global_features
                print(f"从训练配置获取全局特征列表: {len(self.global_features_list)} 个特征")
            elif hasattr(self.config, 'data') and hasattr(self.config.data, 'global_features'):
                self.global_features_list = self.config.data.global_features
                print("从当前配置获取全局特征列表")
            else:
                self.global_features_list = []

        # 计算全局特征索引
        if self.numerical_features is not None and self.global_features_list:
            self.global_features_indices = []
            for gf in self.global_features_list:
                if gf in self.numerical_features:
                    self.global_features_indices.append(self.numerical_features.index(gf))
                else:
                    print(f"警告: 全局特征 {gf} 不在 numerical_features 中")
            print(f"全局特征索引: {self.global_features_indices} (共 {len(self.global_features_indices)} 个)")
        else:
            self.global_features_indices = None
            print("无法计算全局特征索引：numerical_features 或 global_features_list 为空")

        return self.feature_scalers, self.sector_to_idx

    def _apply_scalers_to_data(self, features: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        features_scaled = features.copy()
        targets_scaled = targets.copy()

        if self.feature_scalers and 'features' in self.feature_scalers:
            try:
                features_scaled = self.feature_scalers['features'].transform(features)
                print(f"特征标准化完成")
                # 打印标准化后特征的统计信息，便于调试
                print(f"标准化后特征: mean={features_scaled.mean():.4f}, std={features_scaled.std():.4f}")
            except Exception as e:
                print(f"标准化特征时出错: {e}")

        return features_scaled, targets_scaled

    def prepare_2025_data(self, data_dir: str):
        print(f"准备2025年回测数据: {data_dir}")

        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"数据目录不存在: {data_dir}")

        file_pattern = os.path.join(data_dir, "train_targets_*.jsonl")
        file_list = glob.glob(file_pattern)
        if not file_list:
            file_pattern = os.path.join(data_dir, "*.jsonl")
            file_list = glob.glob(file_pattern)
        if not file_list:
            raise FileNotFoundError(f"在目录 {data_dir} 中没有找到数据文件")

        print(f"找到 {len(file_list)} 个数据文件")
        year_files = []
        for file_path in file_list:
            file_name = os.path.basename(file_path)
            try:
                if 'train_targets_' in file_name:
                    date_part = file_name.split('_')[2].split('.')[0]
                else:
                    date_part = file_name.split('.')[0]
                if len(date_part) >= 8 and date_part.isdigit():
                    year_files.append(file_path)
                else:
                    year_files.append(file_path)
            except:
                year_files.append(file_path)

        print(f"2025年数据文件: {len(year_files)} 个")
        if not year_files:
            print("警告: 未找到2025年的数据文件，使用所有可用文件")
            year_files = file_list

        year_files = sorted(year_files)
        all_features = []
        all_global_features = []
        all_targets = []
        all_sectors = []
        all_stock_codes = []
        all_dates = []

        print(f"处理所有 {len(year_files)} 个文件...")
        for file_idx, filepath in enumerate(year_files):
            if file_idx % 10 == 0:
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

        features_array = np.vstack(all_features)
        targets_array = np.vstack(all_targets)
        sectors_array = np.vstack(all_sectors)
        if all_global_features:
            global_features_array = np.vstack(all_global_features)
            print(f"全局特征形状: {global_features_array.shape}")
        else:
            global_features_array = None
            print("警告: 没有加载到全局特征")

        self.raw_targets = targets_array.copy()

        print(f"2025年数据加载完成")
        print(f"特征形状: {features_array.shape}")
        print(f"目标形状: {targets_array.shape}")
        print(f"行业形状: {sectors_array.shape}")
        print(f"样本数量: {len(all_stock_codes)}")
        print(f"日期范围: {min(all_dates) if all_dates else 'N/A'} 到 {max(all_dates) if all_dates else 'N/A'}")

        if self.feature_scalers is not None:
            features_array, targets_array = self._apply_scalers_to_data(features_array, targets_array)

        return {
            'features': features_array,
            'global_features': global_features_array,
            'targets': targets_array,
            'sectors': sectors_array,
            'stock_codes': all_stock_codes,
            'dates': all_dates
        }

    def _load_single_file(self, filepath: str):
        import json

        features_list = []
        global_features_list = []
        targets_list = []
        sectors_list = []
        stock_codes_list = []
        dates_list = []

        numerical_features = self.numerical_features if self.numerical_features else []
        if not numerical_features and hasattr(self.config, 'data'):
            numerical_features = getattr(self.config.data, 'numerical_features', [])

        target_columns = self.target_columns if self.target_columns else []
        if not target_columns and hasattr(self.config, 'data'):
            target_columns = getattr(self.config.data, 'target_columns', [])

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()
        except UnicodeDecodeError:
            with open(filepath, 'r', encoding='gbk') as f:
                lines = f.readlines()

        for line in lines:
            try:
                data = json.loads(line.strip())

                numerical_features_list = []
                for feature_name in numerical_features:
                    if feature_name in data['features']:
                        val = data['features'][feature_name]
                        if isinstance(val, (list, np.ndarray)):
                            val = float(val[0]) if len(val) > 0 else 0.0
                        else:
                            val = float(val)
                        if self._should_log_transform(feature_name):
                            val = np.log1p(max(val, 0.0))
                        numerical_features_list.append(val)
                    else:
                        numerical_features_list.append(0.0)

                if self.global_features_indices is not None:
                    global_features = [numerical_features_list[i] for i in self.global_features_indices]
                    global_features_list.append(global_features)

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

                sectors = data.get('features', {}).get('sectors', [])
                sector_indices = []
                if self.sector_to_idx is not None:
                    for sector in sectors:
                        if sector in self.sector_to_idx:
                            sector_indices.append(self.sector_to_idx[sector])
                        else:
                            sector_indices.append(0)

                if self.max_sectors_per_stock is not None:
                    target_length = self.max_sectors_per_stock
                else:
                    target_length = 12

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
        print("开始推理...")

        features = data['features']
        global_features = data.get('global_features', None)
        sectors = data['sectors']
        targets = data['targets']
        stock_codes = data['stock_codes']
        dates = data['dates']

        features_tensor = torch.FloatTensor(features).to(self.device)
        sectors_tensor = torch.LongTensor(sectors).to(self.device)
        if global_features is not None:
            global_features_tensor = torch.FloatTensor(global_features).to(self.device)
            print(f"全局特征张量形状: {global_features_tensor.shape}")
            # 打印第一批全局特征的统计信息
            if len(global_features_tensor) > 0:
                first_global = global_features_tensor[0]
                print(f"第一个样本的全局特征: {first_global.cpu().numpy()}")
        else:
            global_features_tensor = None

        self.model.eval()
        all_predictions = {k: [] for k in self.model.prediction_heads.keys()}

        with torch.no_grad():
            for i in range(0, len(features_tensor), batch_size):
                end_idx = min(i + batch_size, len(features_tensor))

                batch_features = features_tensor[i:end_idx]
                batch_sectors = sectors_tensor[i:end_idx]
                batch_global = global_features_tensor[i:end_idx] if global_features_tensor is not None else None

                batch_predictions = self.model(batch_features, batch_sectors, global_features=batch_global)

                for k, v in batch_predictions.items():
                    all_predictions[k].append(v.cpu().numpy())

                if i == 0:
                    for k, v in batch_predictions.items():
                        print(f"First batch {k}: mean={v.mean().item():.4f}, std={v.std().item():.4f}, min={v.min().item():.4f}, max={v.max().item():.4f}")

                if (i // batch_size) % 50 == 0:
                    print(f"已处理 {end_idx}/{len(features_tensor)} 个样本")

        print(f"推理完成: {len(features_tensor)}/{len(features_tensor)} 个样本")

        for k in all_predictions.keys():
            if all_predictions[k]:
                all_predictions[k] = np.concatenate(all_predictions[k], axis=0)
            else:
                all_predictions[k] = np.array([])

        self.predictions = all_predictions

        target_keys = list(self.model.prediction_heads.keys())
        self.targets = {}
        for i, k in enumerate(target_keys):
            if i < targets.shape[1]:
                self.targets[k] = targets[:, i]

        self.stock_codes = stock_codes
        self.dates = dates

        print("模型预测头顺序:", list(self.model.prediction_heads.keys()))
        print("加载的目标列顺序:", self.target_columns)

        if calculate_composite:
            print("\n计算综合评分...")
            self.calculate_composite_scores(scale_targets=False)

            if self.composite_scores is not None:
                print(f"综合评分统计:")
                print(f"  样本数: {len(self.composite_scores)}")
                print(f"  最小值: {self.composite_scores.min():.2f}")
                print(f"  最大值: {self.composite_scores.max():.2f}")
                print(f"  平均值: {self.composite_scores.mean():.2f}")
                print(f"  标准差: {self.composite_scores.std():.2f}")
                print(f"  中位数: {np.median(self.composite_scores):.2f}")

                bins = [0, 20, 40, 60, 80, 100]
                if self.composite_scores.max() <= 1.0:
                    bins = [0, 0.2, 0.4, 0.6, 0.8, 1.0]

                hist, bin_edges = np.histogram(self.composite_scores, bins=bins)
                for i in range(len(hist)):
                    percentage = hist[i] / len(self.composite_scores) * 100
                    print(f"  分数在 {bin_edges[i]:.1f}-{bin_edges[i + 1]:.1f}: {hist[i]}个 ({percentage:.1f}%)")

        print("推理完成")
        return self.predictions

    def visualize_composite_scores(self):
        if self.composite_scores is None:
            print("错误: 尚未计算综合评分")
            return

        print("\n=== 综合评分可视化 ===")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        axes[0, 0].hist(self.composite_scores, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        axes[0, 0].set_xlabel('Composite Score')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].set_title('Distribution of Composite Scores')
        axes[0, 0].grid(True, alpha=0.3)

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

        axes[0, 1].boxplot(self.composite_scores, vert=False, patch_artist=True,
                           boxprops=dict(facecolor='lightblue'))
        axes[0, 1].set_xlabel('Composite Score')
        axes[0, 1].set_title('Box Plot of Composite Scores')
        axes[0, 1].grid(True, alpha=0.3)

        if len(self.dates) > 0:
            try:
                dates_df = pd.DataFrame({
                    'date': self.dates,
                    'score': self.composite_scores
                })
                dates_df['date'] = pd.to_datetime(dates_df['date'], errors='coerce')
                dates_df = dates_df.dropna()
                if len(dates_df) > 0:
                    daily_scores = dates_df.groupby('date')['score'].mean().reset_index()
                    daily_scores = daily_scores.sort_values('date')
                    axes[1, 0].plot(daily_scores['date'], daily_scores['score'],
                                    marker='o', linestyle='-', linewidth=2, markersize=4)
                    axes[1, 0].set_xlabel('Date')
                    axes[1, 0].set_ylabel('Average Composite Score')
                    axes[1, 0].set_title('Average Composite Score Over Time')
                    axes[1, 0].grid(True, alpha=0.3)
                    plt.setp(axes[1, 0].xaxis.get_majorticklabels(), rotation=45)
            except Exception as e:
                print(f"时间序列可视化失败: {e}")
                axes[1, 0].text(0.5, 0.5, '时间序列可视化失败',
                                transform=axes[1, 0].transAxes,
                                horizontalalignment='center',
                                verticalalignment='center')

        if self.predictions:
            key_targets = ['next_1d_buy_timing', 'next_2d_7d_log_return',
                           'next_2d_rank_score', 'next_2d_7d_max_drawdown']
            correlations = []
            target_names = []
            for target in key_targets:
                if target in self.predictions and len(self.predictions[target]) == len(self.composite_scores):
                    corr = np.corrcoef(self.composite_scores, self.predictions[target].flatten())[0, 1]
                    correlations.append(abs(corr))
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
                for bar, corr in zip(bars, correlations):
                    height = bar.get_height()
                    axes[1, 1].text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                                    f'{corr:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        composite_plot_path = os.path.join(self.visualizer.output_dir, 'composite_scores_analysis.png')
        plt.savefig(composite_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"综合评分分析图已保存: {composite_plot_path}")

    def evaluate_predictions(self):
        print("\n=== 预测值统计（归一化后）===")
        for target_name, pred_values in self.predictions.items():
            print(f"{target_name}:")
            print(f"  min={pred_values.min():.4f}, max={pred_values.max():.4f}, "
                  f"mean={pred_values.mean():.4f}, std={pred_values.std():.4f}")
        return {}

    def analyze_trading_signals(self):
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
        if output_path is None:
            output_path = "./artifacts/inference_results/backtest.csv"
            print(f"使用默认输出路径: {output_path}")
        else:
            print(f"保存预测结果到: {output_path}")

        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        results = {
            'stock_codes': self.stock_codes,
            'dates': self.dates,
            'predictions': {},
            'targets': {}
        }

        for target_name, pred_values in self.predictions.items():
            results['predictions'][target_name] = pred_values.flatten().tolist()

        if include_composite and self.composite_scores is not None:
            results['composite_scores'] = self.composite_scores.tolist()
            if self.sorted_indices is not None:
                results['sorted_indices'] = self.sorted_indices.tolist()
            if self.custom_weights is not None:
                results['weights_used'] = self.custom_weights
            else:
                results['weights_used'] = 'default'

        if hasattr(self, 'raw_targets') and self.target_columns:
            for i, target_name in enumerate(self.target_columns):
                if i < self.raw_targets.shape[1]:
                    results['targets'][target_name] = self.raw_targets[:, i].tolist()

        results['metadata'] = {
            'inference_date': datetime.now().strftime('%Y%m%d_%H%M%S'),
            'num_samples': len(self.stock_codes),
            'date_range': [min(self.dates), max(self.dates)] if self.dates else [],
            'targets': list(self.predictions.keys()),
            'normalization_applied': self.feature_scalers is not None,
            'composite_scores_calculated': include_composite and self.composite_scores is not None,
            'custom_weights_used': self.custom_weights is not None
        }

        output_json_path = output_path.replace('.csv', '.json')
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"预测结果已保存为JSON: {output_json_path}")

        self._save_predictions_to_csv(output_path, include_composite)
        return output_path

    def _save_predictions_to_csv(self, csv_path: str, include_composite: bool = True):
        print(f"创建CSV文件: {csv_path}")

        data_dict = {
            'stock_code': self.stock_codes,
            'date': self.dates
        }

        for target_name, pred_values in self.predictions.items():
            if pred_values.ndim > 1:
                pred_values = pred_values.flatten()
            data_dict[f'pred_{target_name}'] = pred_values

        if include_composite and self.composite_scores is not None:
            data_dict['composite_score'] = self.composite_scores
            if self.sorted_indices is not None:
                rank_array = np.zeros_like(self.composite_scores)
                for rank, idx in enumerate(self.sorted_indices):
                    rank_array[idx] = rank + 1
                data_dict['rank'] = rank_array

        if hasattr(self, 'raw_targets') and self.target_columns:
            for i, target_name in enumerate(self.target_columns):
                if i < self.raw_targets.shape[1]:
                    true_values = self.raw_targets[:, i]
                    data_dict[f'true_{target_name}'] = true_values

        df = pd.DataFrame(data_dict)
        print(f"DataFrame形状: {df.shape}")
        print(f"列名: {df.columns.tolist()}")
        print(df.head())

        if 'rank' in df.columns:
            df = df.sort_values('rank')

        try:
            df.to_csv(csv_path, index=False, encoding='utf-8-sig')
            print(f"预测结果已成功保存为CSV: {csv_path}")
            file_size = os.path.getsize(csv_path)
            print(f"CSV文件大小: {file_size / 1024 / 1024:.2f} MB")
            test_df = pd.read_csv(csv_path, nrows=5)
            print("CSV文件验证 - 前5行:")
            print(test_df)
        except Exception as e:
            print(f"保存CSV文件时出错: {e}")
            try:
                df.to_csv(csv_path, index=False, encoding='utf-8')
                print(f"使用UTF-8编码保存成功: {csv_path}")
            except Exception as e2:
                print(f"使用UTF-8编码也失败: {e2}")
                try:
                    df.to_csv(csv_path, index=False, encoding='utf_8_sig')
                    print(f"使用utf_8_sig编码保存成功: {csv_path}")
                except Exception as e3:
                    print(f"所有编码尝试都失败: {e3}")

    def visualize_results(self):
        print("\n=== 生成可视化图表 ===")

        if not self.predictions:
            print("没有预测数据，跳过可视化")
            return

        if 'next_1d_buy_timing' in self.predictions:
            buy_signals = self.predictions['next_1d_buy_timing'].flatten()
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            axes[0].hist(buy_signals, bins=50, alpha=0.7, color='blue')
            axes[0].set_xlabel('Signal Strength')
            axes[0].set_ylabel('Frequency')
            axes[0].set_title('Distribution of Intraday Buy Signals (Normalized)')
            axes[0].axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='Threshold=0.5')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            if len(self.dates) > 0:
                date_df = pd.DataFrame({
                    'date': self.dates,
                    'signal': buy_signals
                })
                daily_signals = date_df.groupby('date')['signal'].mean().reset_index()
                x_indices = range(len(daily_signals))
                y_signals = daily_signals['signal'].values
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
        print("\n=== 简单回测分析 ===")

        if 'next_1d_buy_timing' not in self.predictions:
            print("缺少买入时机预测数据，跳过回测")
            return {}

        buy_signals = self.predictions['next_1d_buy_timing'].flatten()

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

        threshold = 0.7
        trade_mask = buy_signals > threshold

        if np.sum(trade_mask) == 0:
            print(f"没有找到买入信号大于{threshold}的交易机会")
            return {}

        strategy_returns = next_day_returns[trade_mask]

        print(f"\n策略收益统计:")
        print(f"  交易次数: {len(strategy_returns)}")
        print(f"  最小收益: {strategy_returns.min():.6f}")
        print(f"  最大收益: {strategy_returns.max():.6f}")
        print(f"  平均收益: {strategy_returns.mean():.6f}")

        benchmark_returns = next_day_returns

        strategy_returns = np.clip(strategy_returns, -0.3, 0.3)
        benchmark_returns = np.clip(benchmark_returns, -0.3, 0.3)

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
            'max_drawdown': 0
        }

        print("\n回测结果:")
        for key, value in backtest_results.items():
            if 'rate' in key or 'return' in key or 'drawdown' in key:
                print(f"  {key}: {value:.2%}")
            else:
                print(f"  {key}: {value:.4f}")

        return backtest_results


def main():
    parser = argparse.ArgumentParser(description='预测器推理回测程序（最终修复版）')

    parser.add_argument('--model', type=str, required=True,
                        help='训练好的模型文件路径')
    parser.add_argument('--config', type=str, required=True,
                        help='配置文件路径')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='2025年回测数据目录')
    parser.add_argument('--output', type=str, default='./artifacts/inference_results/backtest.csv',
                        help='预测结果输出路径')
    parser.add_argument('--scalers', type=str, default=None,
                        help='标准化器文件路径')
    parser.add_argument('--weights', type=str, default=None,
                        help='自定义权重文件路径')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='推理批次大小')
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

    print("初始化预测器推理器...")
    inference = PredictorInference(config_path=args.config, device=args.device, custom_weights_path=args.weights)

    inference.load_model(args.model)

    if args.scalers and os.path.exists(args.scalers):
        inference.load_scalers(args.scalers)
    else:
        model_dir = os.path.dirname(args.model)
        scalers_path = os.path.join(model_dir, 'predictor_scalers.pkl')
        if os.path.exists(scalers_path):
            inference.load_scalers(scalers_path)
        else:
            possible_scalers = [
                './artifacts/checkpoints/predictor_scalers.pkl',
                './data/feature_scalers.pkl',
                './feature_scalers.pkl'
            ]
            for scaler_path in possible_scalers:
                if os.path.exists(scaler_path):
                    inference.load_scalers(scaler_path)
                    break

    data = inference.prepare_2025_data(args.data_dir)
    predictions = inference.inference(data, batch_size=args.batch_size, calculate_composite=not args.no_composite)

    if not args.no_composite and inference.composite_scores is not None:
        top_stocks = inference.select_top_stocks_by_composite_score(
            top_k=args.top_k,
            min_score_threshold=args.min_score
        )
        if top_stocks:
            top_stocks_path = args.output.replace('.csv', '_top_stocks.json')
            with open(top_stocks_path, 'w', encoding='utf-8') as f:
                json.dump(top_stocks, f, ensure_ascii=False, indent=2)
            print(f"前{args.top_k}只股票已保存到: {top_stocks_path}")

    if not args.no_composite and not args.skip_visualization:
        inference.visualize_composite_scores()

    if not args.skip_evaluation:
        inference.evaluate_predictions()

    if not args.skip_evaluation:
        signal_analysis = inference.analyze_trading_signals()

    if not args.skip_visualization:
        inference.visualize_results()

    backtest_results = {}
    if args.run_backtest:
        backtest_results = inference.run_backtest_simple()

    output_path = inference.save_predictions(args.output)

    print(f"\n{'=' * 60}")
    print("推理回测完成!")
    print(f"所有推理数据已保存到: {output_path}")
    print(f"CSV文件大小: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")
    print(f"样本数量: {len(inference.stock_codes)}")
    print(f"可视化图表保存到: {inference.visualizer.output_dir}")
    print(f"{'=' * 60}")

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
        try:
            csv_df = pd.read_csv(output_path, nrows=5)
            f.write(f"\nCSV文件预览 (前5行):\n")
            f.write(csv_df.to_string(index=False))
        except Exception as e:
            f.write(f"\nCSV文件读取失败: {e}\n")

    print(f"详细报告已保存到: {report_path}")


if __name__ == "__main__":
    main()
