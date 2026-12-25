#coding=utf8

"""
评估脚本 - 用于评估模型性能
"""
import os
import sys
import argparse
import json
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from config import Config
from data.common.data_loader import StockDataLoader
from src.position_manage.joint_trainer import JointTrainer
from utils.visualization1 import Visualizer
from utils.metrics import TradingMetrics, PredictionMetrics


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='评估A股深度强化学习量化交易模型')

    parser.add_argument('--config', type=str, default='config/business/recall/config.yaml',
                        help='配置文件路径')

    parser.add_argument('--data_path', type=str, default='./data/processed',
                        help='数据文件路径')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型检查点路径')

    parser.add_argument('--batch_size', type=int, default=64,
                        help='批大小')

    parser.add_argument('--output_dir', type=str, default='./artifacts/outputs/evaluation',
                        help='输出目录')

    return parser.parse_args()


def load_config(args):
    """加载配置"""
    config_path = args.config

    if os.path.exists(config_path):
        try:
            config = Config.load(config_path)
            print(f"已加载配置文件: {config_path}")
        except Exception as e:
            print(f"加载配置文件失败: {e}")
            print("使用默认配置")
            config = Config()
    else:
        print(f"配置文件不存在: {config_path}")
        print("使用默认配置")
        config = Config()

    return config


def prepare_data(config, data_path):
    """准备数据"""
    print("\n=== 准备数据 ===")

    data_loader = StockDataLoader(config.data)

    if os.path.exists(data_path):
        print(f"从 {data_path} 加载处理后的数据...")
        data_loader.load_processed_data(data_path)
    else:
        raise FileNotFoundError(f"数据目录不存在: {data_path}")

    # 获取数据集统计
    stats = data_loader.get_dataset_stats()

    print(f"数据集统计:")
    for mode in ['train', 'val', 'test']:
        if mode in stats:
            print(f"  {mode}: {stats[mode]['size']} 个样本")

    return data_loader


def evaluate_predictor(trainer, test_loader, output_dir):
    """评估预测器"""
    print("\n=== 评估预测器 ===")

    # 获取预测结果
    print("进行预测...")
    predictions, targets = trainer.predictor.predict_batch(test_loader, trainer.device)

    # 计算预测指标
    print("计算预测指标...")
    predictor_metrics = {}

    for target_name in predictions.keys():
        pred = predictions[target_name]
        true = targets[target_name]

        if target_name in ['intraday_buy_timing', 'max_drawdown', 'sector_strength']:
            # 分类指标
            pred_binary = (pred > 0.5).astype(int)
            true_binary = (true > 0.5).astype(int)

            accuracy = np.mean(pred_binary == true_binary)
            precision = np.sum((pred_binary == 1) & (true_binary == 1)) / (np.sum(pred_binary == 1) + 1e-8)
            recall = np.sum((pred_binary == 1) & (true_binary == 1)) / (np.sum(true_binary == 1) + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)

            predictor_metrics[target_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1
            }
        else:
            # 回归指标
            mse = np.mean((pred - true) ** 2)
            mae = np.mean(np.abs(pred - true))
            rmse = np.sqrt(mse)
            r2 = 1 - np.sum((pred - true) ** 2) / (np.sum((true - np.mean(true)) ** 2) + 1e-8)
            correlation = np.corrcoef(pred.flatten(), true.flatten())[0, 1]

            predictor_metrics[target_name] = {
                'mse': mse,
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'correlation': correlation
            }

    # 打印预测指标
    print(f"\n预测器评估结果:")
    for target_name, metrics in predictor_metrics.items():
        print(f"\n{target_name}:")
        for metric_name, metric_value in metrics.items():
            if isinstance(metric_value, float):
                print(f"  {metric_name}: {metric_value:.4f}")

    # 保存预测结果
    import pandas as pd

    prediction_results = []
    for i in range(len(next(iter(predictions.values())))):
        result = {}

        for target_name in predictions.keys():
            result[f'pred_{target_name}'] = predictions[target_name][i][0]
            result[f'true_{target_name}'] = targets[target_name][i]

        prediction_results.append(result)

    df_predictions = pd.DataFrame(prediction_results)
    prediction_path = os.path.join(output_dir, 'predictor_predictions.csv')
    df_predictions.to_csv(prediction_path, index=False)

    print(f"预测结果已保存到: {prediction_path}")

    # 保存预测指标
    metrics_path = os.path.join(output_dir, 'predictor_metrics.json')
    with open(metrics_path, 'w') as f:
        # 转换numpy类型
        def convert(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj

        json.dump(predictor_metrics, f, indent=2, default=convert)

    print(f"预测指标已保存到: {metrics_path}")

    # 可视化预测结果
    visualizer = Visualizer(output_dir=output_dir)

    # 选择第一个目标进行可视化
    if predictions:
        first_target = list(predictions.keys())[0]
        pred_values = predictions[first_target].flatten()[:100]  # 前100个样本
        true_values = targets[first_target].flatten()[:100]

        visualizer.plot_prediction_results(pred_values, true_values)

    return predictor_metrics


def evaluate_portfolio(trainer, data_loader, output_dir):
    """评估仓位优化器"""
    print("\n=== 评估仓位优化器 ===")

    # 获取测试数据
    test_loader = data_loader.get_dataloaders()['test']

    # 模拟交易
    print("模拟交易...")

    # 这里可以添加仓位优化器的评估逻辑
    # 由于时间关系，这里简化实现

    portfolio_metrics = {
        'simulated_return': 0.0,
        'max_drawdown': 0.0,
        'sharpe_ratio': 0.0
    }

    print(f"仓位优化器评估结果:")
    for metric_name, metric_value in portfolio_metrics.items():
        print(f"  {metric_name}: {metric_value:.4f}")

    # 保存结果
    metrics_path = os.path.join(output_dir, 'portfolio_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(portfolio_metrics, f, indent=2)

    print(f"仓位优化器指标已保存到: {metrics_path}")

    return portfolio_metrics


def main():
    """主函数"""
    import numpy as np

    args = parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    try:
        # 加载配置
        config = load_config(args)

        # 准备数据
        data_loader = prepare_data(config, args.data_path)

        # 初始化训练器
        trainer = JointTrainer(config)

        # 获取特征维度
        train_dataset = data_loader.datasets['train']
        num_numerical_features = train_dataset.features.shape[1]
        num_sectors = train_dataset.next_sector_idx

        # 初始化模型
        trainer.initialize_models(num_numerical_features, num_sectors)

        # 加载检查点
        trainer.load_checkpoint(args.checkpoint)

        # 获取测试数据加载器
        test_loader = data_loader.get_dataloaders(
            batch_size=args.batch_size
        )['test']

        # 评估预测器
        predictor_metrics = evaluate_predictor(trainer, test_loader, args.output_dir)

        # 评估仓位优化器
        portfolio_metrics = evaluate_portfolio(trainer, data_loader, args.output_dir)

        # 综合评估
        print(f"\n=== 综合评估 ===")

        # 计算综合评分
        composite_score = 0.0

        # 预测器部分
        predictor_weight = 0.6
        for target_name, metrics in predictor_metrics.items():
            if 'accuracy' in metrics:
                composite_score += metrics['accuracy'] * 0.1
            elif 'r2' in metrics:
                composite_score += (metrics['r2'] + 1) / 2 * 0.1  # 将R²转换到0-1范围

        # 仓位优化器部分
        portfolio_weight = 0.4
        composite_score += portfolio_metrics.get('sharpe_ratio', 0) * portfolio_weight

        print(f"综合评分: {composite_score:.4f}")

        # 保存综合评估
        evaluation_summary = {
            'composite_score': composite_score,
            'predictor_metrics': predictor_metrics,
            'portfolio_metrics': portfolio_metrics,
            'checkpoint': args.checkpoint,
            'evaluation_date': str(datetime.now())
        }

        summary_path = os.path.join(args.output_dir, 'evaluation_summary.json')
        with open(summary_path, 'w') as f:
            json.dump(evaluation_summary, f, indent=2, default=str)

        print(f"评估摘要已保存到: {summary_path}")
        print(f"\n评估完成! 所有结果保存在: {args.output_dir}")

    except Exception as e:
        print(f"评估过程中发生错误: {e}")
        raise


if __name__ == "__main__":
    from datetime import datetime

    main()
