# coding=utf8
"""
预测器推理程序 - 修正版本
位置：Hephaestus-Forge/inference/predictor_inference_fixed.py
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
from sklearn.preprocessing import StandardScaler

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from src.data.data_preprocessor import DataPreprocessor, FeatureConfig
from src.recall.models.multi_target.multi_target_predictor import MultiTargetPredictor
from utils.metrics import PredictionMetrics, TradingMetrics
from utils.visualization import Visualizer


class FixedPredictorInference:
    """修正版的预测器推理类"""

    def __init__(self, config_path: str, device: str = 'cuda'):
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

        # 初始化数据预处理器
        feature_config = FeatureConfig()
        self.preprocessor = DataPreprocessor(feature_config)

        # 初始化模型
        self.model = None
        self.feature_scalers = None
        self.sector_to_idx = None
        self.max_sectors_per_stock = None

        # 特征列名（需要与训练时一致）
        self.feature_columns = [
            'last_price', 'price_mean', 'price_std', 'volume_total',
            'volume_mean', 'volume_std', 'return_mean', 'return_std',
            'return_skew', 'return_kurtosis', 'ma_5', 'ma_10'
        ]

        # 目标列名
        self.target_columns = [
            'intraday_buy_timing', 'next_day_log_return', 'mid_long_log_return',
            'max_drawdown', 'sector_strength', 'excess_log_return_over_sectors',
            'market_positive_log_return_ratio_2d'
        ]

        # 初始化可视化
        self.visualizer = Visualizer(output_dir="./artifacts/inference_results_fixed")

        # 预测结果存储
        self.predictions = {}
        self.targets = {}
        self.stock_codes = []
        self.dates = []
        self.raw_features = []
        self.raw_targets = []

    def load_model(self, model_path: str):
        """加载训练好的模型"""
        print(f"加载模型: {model_path}")

        try:
            # 尝试使用weights_only=False加载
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

        print(f"模型配置: 数值特征={num_numerical_features}, 行业数量={num_sectors}")

        # 检查特征维度是否匹配
        if num_numerical_features != len(self.feature_columns):
            print(f"警告: 模型期望 {num_numerical_features} 个特征，但当前有 {len(self.feature_columns)} 个特征")
            print("尝试调整特征维度...")

        # 初始化模型
        self.model = MultiTargetPredictor(
            config=model_config,
            num_numerical_features=num_numerical_features,
            num_sectors=num_sectors
        ).to(self.device)

        # 加载模型权重
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        print(f"模型加载完成")
        print(f"预测目标: {list(self.model.prediction_heads.keys())}")

        return self.model

    def create_synthetic_scalers(self):
        """创建合成的标准化器（当没有真实标准化器时使用）"""
        print("创建合成的标准化器...")

        # 为每个特征创建假想的标准化器
        # 假设特征大致在[-5, 5]范围内
        self.feature_scalers = {}

        # 特征标准化器
        feature_scaler = StandardScaler()
        # 创建假想的均值和标准差
        n_features = len(self.feature_columns)
        mean = np.zeros(n_features)
        scale = np.ones(n_features) * 0.5  # 假设标准差为0.5

        # 设置标准化器参数
        feature_scaler.mean_ = mean
        feature_scaler.scale_ = scale
        feature_scaler.var_ = scale ** 2
        feature_scaler.n_features_in_ = n_features
        feature_scaler.n_samples_seen_ = 1000

        self.feature_scalers['features'] = feature_scaler

        # 目标标准化器（只标准化连续目标）
        target_scaler = StandardScaler()
        n_targets = 3  # next_day_log_return, mid_long_log_return, excess_log_return_over_sectors
        target_mean = np.zeros(n_targets)
        target_scale = np.ones(n_targets) * 0.01  # 假设收益的标准差为1%

        target_scaler.mean_ = target_mean
        target_scaler.scale_ = target_scale
        target_scaler.var_ = target_scale ** 2
        target_scaler.n_features_in_ = n_targets
        target_scaler.n_samples_seen_ = 1000

        self.feature_scalers['targets'] = target_scaler

        print("合成标准化器已创建")
        return self.feature_scalers

    def load_scalers(self, scalers_path: str):
        """加载标准化器"""
        print(f"加载标准化器: {scalers_path}")

        if os.path.exists(scalers_path):
            try:
                with open(scalers_path, 'rb') as f:
                    scalers = pickle.load(f)

                self.feature_scalers = scalers
                print(f"标准化器已加载")

                if 'sector_to_idx' in scalers:
                    self.sector_to_idx = scalers['sector_to_idx']
                    print(f"行业映射已加载: {len(self.sector_to_idx)} 个行业")

            except Exception as e:
                print(f"加载标准化器失败: {e}")
                print("创建合成标准化器...")
                self.create_synthetic_scalers()
        else:
            print(f"警告: 标准化器文件不存在 {scalers_path}")
            print("创建合成标准化器...")
            self.create_synthetic_scalers()

        return self.feature_scalers

    def extract_features_from_data(self, data: Dict) -> Tuple[np.ndarray, np.ndarray, List, List]:
        """从原始数据中提取特征"""
        print("从原始数据提取特征...")

        features_list = []
        targets_list = []
        sectors_list = []
        stock_codes = []
        dates = []

        # 处理数据
        for i, record in enumerate(data):
            try:
                # 提取数值特征
                numerical_features = []
                for feature_name in self.feature_columns:
                    if feature_name in record['features']:
                        val = record['features'][feature_name]
                        if isinstance(val, (list, np.ndarray)):
                            numerical_features.append(float(val[0]) if len(val) > 0 else 0.0)
                        else:
                            numerical_features.append(float(val))
                    else:
                        numerical_features.append(0.0)

                # 提取目标
                targets = []
                for target_name in self.target_columns:
                    if target_name in record['targets']:
                        val = record['targets'][target_name]
                        if isinstance(val, (list, np.ndarray)):
                            targets.append(float(val[0]) if len(val) > 0 else 0.0)
                        else:
                            targets.append(float(val))
                    else:
                        targets.append(0.0)

                # 处理行业
                sectors = record.get('features', {}).get('sectors', [])
                sector_indices = []

                if self.sector_to_idx is not None:
                    for sector in sectors:
                        if sector in self.sector_to_idx:
                            sector_indices.append(self.sector_to_idx[sector])

                # 填充行业向量
                if self.max_sectors_per_stock is not None:
                    target_length = self.max_sectors_per_stock
                else:
                    target_length = 12

                if len(sector_indices) < target_length:
                    sector_indices.extend([0] * (target_length - len(sector_indices)))
                elif len(sector_indices) > target_length:
                    sector_indices = sector_indices[:target_length]

                features_list.append(numerical_features)
                targets_list.append(targets)
                sectors_list.append(sector_indices)
                stock_codes.append(record['stock_code'])
                dates.append(record['date'])

            except Exception as e:
                if i < 10:  # 只打印前10个错误
                    print(f"处理第{i}条记录时出错: {e}")
                continue

        if len(features_list) == 0:
            raise ValueError("没有提取到有效特征")

        # 转换为numpy数组
        features_array = np.array(features_list, dtype=np.float32)
        targets_array = np.array(targets_list, dtype=np.float32)
        sectors_array = np.array(sectors_list, dtype=np.int32)

        print(f"特征提取完成")
        print(f"特征形状: {features_array.shape}")
        print(f"目标形状: {targets_array.shape}")
        print(f"行业形状: {sectors_array.shape}")

        return features_array, targets_array, sectors_array, stock_codes, dates

    def apply_feature_scaling(self, features: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """应用特征标准化"""
        print("应用特征标准化...")

        if self.feature_scalers is None:
            print("警告: 没有标准化器，跳过标准化")
            return features, targets

        # 标准化特征
        if 'features' in self.feature_scalers:
            try:
                features = self.feature_scalers['features'].transform(features)
                print(f"特征已标准化")
            except Exception as e:
                print(f"标准化特征时出错: {e}")

        # 标准化目标（只标准化连续目标）
        if 'targets' in self.feature_scalers and targets.shape[1] >= 6:
            try:
                # 只标准化连续目标：next_day_log_return, mid_long_log_return, excess_log_return_over_sectors
                continuous_targets = targets[:, [1, 2, 5]]
                scaled_continuous = self.feature_scalers['targets'].transform(continuous_targets)
                targets[:, [1, 2, 5]] = scaled_continuous
                print(f"连续目标已标准化")
            except Exception as e:
                print(f"标准化目标时出错: {e}")

        return features, targets

    def reverse_target_scaling(self, predictions: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """反转目标标准化"""
        if self.feature_scalers is None or 'targets' not in self.feature_scalers:
            return predictions

        print("反转目标标准化...")

        try:
            target_scaler = self.feature_scalers['targets']

            # 需要反标准化的目标
            targets_to_reverse = ['next_day_log_return', 'mid_long_log_return', 'excess_log_return_over_sectors']

            for target_name in targets_to_reverse:
                if target_name in predictions:
                    pred_values = predictions[target_name]

                    # 确定在scaler中的位置
                    if target_name == 'next_day_log_return':
                        idx = 0
                    elif target_name == 'mid_long_log_return':
                        idx = 1
                    elif target_name == 'excess_log_return_over_sectors':
                        idx = 2
                    else:
                        continue

                    # 反标准化
                    mean = target_scaler.mean_[idx]
                    scale = target_scaler.scale_[idx]
                    predictions[target_name] = pred_values * scale + mean

                    print(f"{target_name} 已反标准化: mean={mean:.6f}, scale={scale:.6f}")

        except Exception as e:
            print(f"反标准化目标时出错: {e}")

        return predictions

    def load_and_prepare_data(self, data_dir: str, max_samples: int = 50000):
        """加载并准备数据"""
        print(f"加载数据: {data_dir}")

        # 查找数据文件
        file_pattern = os.path.join(data_dir, "*.jsonl")
        file_list = glob.glob(file_pattern)

        if not file_list:
            raise FileNotFoundError(f"在目录 {data_dir} 中没有找到数据文件")

        print(f"找到 {len(file_list)} 个数据文件")

        # 加载数据
        all_data = []
        for file_idx, filepath in enumerate(file_list[:10]):  # 只处理前10个文件
            print(f"加载文件 [{file_idx + 1}/10]: {os.path.basename(filepath)}")

            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            for line in lines[:1000]:  # 每个文件只取前1000行
                try:
                    data = json.loads(line.strip())
                    all_data.append(data)
                except:
                    continue

            if len(all_data) >= max_samples:
                break

        print(f"加载了 {len(all_data)} 条记录")

        # 提取特征
        features, targets, sectors, stock_codes, dates = self.extract_features_from_data(all_data)

        # 保存原始数据
        self.raw_features = features.copy()
        self.raw_targets = targets.copy()

        # 应用标准化
        features, targets = self.apply_feature_scaling(features, targets)

        return {
            'features': features,
            'targets': targets,
            'sectors': sectors,
            'stock_codes': stock_codes,
            'dates': dates,
            'raw_features': self.raw_features,
            'raw_targets': self.raw_targets
        }

    def inference(self, data: Dict[str, np.ndarray], batch_size: int = 64):
        """执行推理"""
        print("开始推理...")

        # 准备数据
        features = data['features']
        sectors = data['sectors']
        targets = data['targets']
        stock_codes = data['stock_codes']
        dates = data['dates']

        # 转换为张量
        features_tensor = torch.FloatTensor(features).to(self.device)
        sectors_tensor = torch.LongTensor(sectors).to(self.device)

        # 批量推理
        self.model.eval()
        all_predictions = {k: [] for k in self.model.prediction_heads.keys()}

        with torch.no_grad():
            for i in range(0, len(features_tensor), batch_size):
                end_idx = min(i + batch_size, len(features_tensor))

                batch_features = features_tensor[i:end_idx]
                batch_sectors = sectors_tensor[i:end_idx]

                # 推理
                batch_predictions = self.model(batch_features, batch_sectors)

                # 收集结果
                for k, v in batch_predictions.items():
                    all_predictions[k].append(v.cpu().numpy())

                if (i // batch_size) % 10 == 0:
                    print(f"已处理 {end_idx}/{len(features_tensor)} 个样本")

        # 合并结果
        for k in all_predictions.keys():
            if all_predictions[k]:
                all_predictions[k] = np.concatenate(all_predictions[k], axis=0)
            else:
                all_predictions[k] = np.array([])

        # 反标准化预测结果
        all_predictions = self.reverse_target_scaling(all_predictions)

        # 保存结果
        self.predictions = all_predictions

        # 保存真实值（反标准化后）
        self.targets = {}
        for i, target_name in enumerate(self.target_columns):
            if i < targets.shape[1]:
                self.targets[target_name] = targets[:, i]

        # 如果目标被标准化了，也需要反标准化
        if self.feature_scalers is not None and 'targets' in self.feature_scalers:
            self.targets = self.reverse_target_scaling(self.targets)

        self.stock_codes = stock_codes
        self.dates = dates

        # 检查预测值范围
        print("\n预测值范围检查:")
        for target_name, pred_values in self.predictions.items():
            pred_flat = pred_values.flatten()
            print(f"{target_name}: min={pred_flat.min():.6f}, max={pred_flat.max():.6f}, mean={pred_flat.mean():.6f}")

        print("推理完成")

        return self.predictions

    def evaluate_predictions(self):
        """评估预测结果"""
        print("\n=== 预测结果评估 ===")

        evaluation_results = {}

        for target_name in self.predictions.keys():
            predictions = self.predictions[target_name].flatten()

            # 确保目标存在
            if target_name in self.targets and len(self.targets[target_name]) == len(predictions):
                true_values = self.targets[target_name].flatten()

                # 检查数据范围
                print(f"\n{target_name} 数据范围:")
                print(
                    f"  预测值: min={predictions.min():.6f}, max={predictions.max():.6f}, mean={predictions.mean():.6f}")
                print(
                    f"  真实值: min={true_values.min():.6f}, max={true_values.max():.6f}, mean={true_values.mean():.6f}")

                # 计算评估指标
                metrics = PredictionMetrics.calculate_all_metrics(predictions, true_values)

                evaluation_results[target_name] = metrics

                print(f"  评估指标:")
                for metric_name, value in metrics.items():
                    print(f"    {metric_name}: {value:.6f}")
            else:
                print(f"\n{target_name}: 没有对应的真实值，跳过评估")

        return evaluation_results

    def analyze_trading_signals(self):
        """分析交易信号"""
        print("\n=== 交易信号分析 ===")

        # 检查是否有日内买入时机预测
        if 'intraday_buy_timing' in self.predictions:
            buy_signals = self.predictions['intraday_buy_timing'].flatten()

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

            # 分析信号与收益的关系
            if 'next_day_log_return' in self.targets:
                next_day_returns = self.targets['next_day_log_return']

                # 按信号强度分组
                bins = [0.0, 0.3, 0.5, 0.7, 1.0]
                signal_bins = np.digitize(buy_signals, bins=bins)

                for bin_idx in range(1, len(bins)):
                    mask = signal_bins == bin_idx
                    if np.sum(mask) > 0:
                        avg_return = np.mean(next_day_returns[mask])
                        print(
                            f"  信号强度组{bin_idx} (范围: {bins[bin_idx - 1]:.1f}-{bins[bin_idx]:.1f}) 的平均次日收益: {avg_return:.4%}")

        return signal_stats if 'signal_stats' in locals() else {}

    def run_backtest(self):
        """运行回测"""
        print("\n=== 回测分析 ===")

        if 'intraday_buy_timing' not in self.predictions or 'next_day_log_return' not in self.targets:
            print("缺少必要的预测或目标数据，跳过回测")
            return {}

        buy_signals = self.predictions['intraday_buy_timing'].flatten()
        next_day_returns = self.targets['next_day_log_return'].flatten()

        # 检查收益数据
        print(
            f"收益数据统计: min={next_day_returns.min():.4%}, max={next_day_returns.max():.4%}, mean={next_day_returns.mean():.4%}")

        # 简单策略：当买入信号大于阈值时买入，次日卖出
        threshold = 0.5
        trade_mask = buy_signals > threshold

        if np.sum(trade_mask) == 0:
            print(f"没有找到买入信号大于{threshold}的交易机会")
            return {}

        # 计算策略收益
        strategy_returns = next_day_returns[trade_mask]

        # 计算交易统计
        if len(strategy_returns) > 0:
            # 计算累计收益
            strategy_cumulative = np.cumprod(1 + strategy_returns) - 1

            # 计算各项指标
            backtest_results = {
                'num_trades': len(strategy_returns),
                'win_rate': np.mean(strategy_returns > 0),
                'avg_return': np.mean(strategy_returns),
                'total_return': strategy_cumulative[-1] if len(strategy_cumulative) > 0 else 0,
                'sharpe_ratio': TradingMetrics.calculate_sharpe_ratio(strategy_returns),
                'max_drawdown': TradingMetrics.calculate_max_drawdown(
                    np.cumprod(1 + strategy_returns) if len(strategy_returns) > 0 else np.array([1])
                )[0],
                'avg_win': np.mean(strategy_returns[strategy_returns > 0]) if np.sum(strategy_returns > 0) > 0 else 0,
                'avg_loss': np.mean(strategy_returns[strategy_returns < 0]) if np.sum(strategy_returns < 0) > 0 else 0,
            }

            print("回测结果:")
            for key, value in backtest_results.items():
                if 'rate' in key or 'return' in key or 'drawdown' in key:
                    print(f"  {key}: {value:.2%}")
                else:
                    print(f"  {key}: {value:.4f}")

            return backtest_results
        else:
            print("没有有效的交易信号")
            return {}

    def save_results(self, output_path: str):
        """保存结果"""
        print(f"保存结果到: {output_path}")

        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # 保存预测结果
        results = {
            'stock_codes': self.stock_codes,
            'dates': self.dates,
            'predictions': {k: v.tolist() for k, v in self.predictions.items()},
            'targets': {k: v.tolist() for k, v in self.targets.items()},
            'metadata': {
                'inference_date': datetime.now().strftime('%Y%m%d_%H%M%S'),
                'num_samples': len(self.stock_codes),
                'targets': list(self.predictions.keys())
            }
        }

        # 保存为JSON
        json_path = output_path if output_path.endswith('.json') else output_path + '.json'
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"结果已保存到: {json_path}")

        return json_path


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='修正版预测器推理程序')

    parser.add_argument('--model', type=str, required=True,
                        help='训练好的模型文件路径')
    parser.add_argument('--config', type=str, required=True,
                        help='配置文件路径')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='数据目录')
    parser.add_argument('--output', type=str, default='./artifacts/outputs/inference_results_fixed.json',
                        help='输出文件路径')
    parser.add_argument('--scalers', type=str, default=None,
                        help='标准化器文件路径（可选）')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批次大小')
    parser.add_argument('--device', type=str, choices=['cuda', 'cpu'], default='cuda',
                        help='设备')
    parser.add_argument('--max_samples', type=int, default=50000,
                        help='最大样本数')

    args = parser.parse_args()

    # 初始化推理器
    print("初始化修正版推理器...")
    inference = FixedPredictorInference(config_path=args.config, device=args.device)

    # 加载模型
    inference.load_model(args.model)

    # 加载标准化器
    if args.scalers:
        inference.load_scalers(args.scalers)
    else:
        # 尝试自动查找标准化器
        scaler_paths = [
            args.scalers,
            os.path.join(os.path.dirname(args.model), 'feature_scalers.pkl'),
            './artifacts/checkpoints/feature_scalers.pkl',
            './data/feature_scalers.pkl',
        ]

        for scaler_path in scaler_paths:
            if scaler_path and os.path.exists(scaler_path):
                inference.load_scalers(scaler_path)
                break
        else:
            print("未找到标准化器文件，将使用合成标准化器")

    # 加载数据
    data = inference.load_and_prepare_data(args.data_dir, max_samples=args.max_samples)

    # 执行推理
    predictions = inference.inference(data, batch_size=args.batch_size)

    # 评估结果
    evaluation = inference.evaluate_predictions()

    # 分析信号
    signal_analysis = inference.analyze_trading_signals()

    # 运行回测
    backtest_results = inference.run_backtest()

    # 保存结果
    output_path = inference.save_results(args.output)

    print(f"\n{'=' * 60}")
    print("推理完成!")
    print(f"结果已保存到: {output_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
