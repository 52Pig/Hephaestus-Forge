#coding=utf8
"""
主程序入口
"""
import os
import sys
import argparse
import numpy as np
import yaml
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import Config
from data.common.data_loader import StockDataLoader
from src.position_manage.joint_trainer import JointTrainer
from utils.visualization1 import Visualizer


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='A股深度强化学习量化交易系统')

    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'evaluate', 'predict'],
                        help='运行模式: train, evaluate, predict')

    parser.add_argument('--config', type=str, default='config/business/recall/config.yaml',
                        help='配置文件路径')

    parser.add_argument('--data_path', type=str, default='./data/raw/sample_data.jsonl',
                        help='数据文件路径')

    parser.add_argument('--checkpoint', type=str, default=None,
                        help='模型检查点路径')

    parser.add_argument('--epochs', type=int, default=None,
                        help='训练轮数')

    parser.add_argument('--batch_size', type=int, default=None,
                        help='批大小')

    parser.add_argument('--output_dir', type=str, default='./output',
                        help='输出目录')

    return parser.parse_args()


def load_config(config_path: str) -> Config:
    """加载配置"""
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
        config.save(config_path)
        print(f"已创建默认配置文件: {config_path}")

    return config


def train_mode(args, config):
    """训练模式"""
    print("\n=== 训练模式 ===")

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载数据
    print("加载数据...")
    data_loader = StockDataLoader(config.data)

    # if os.path.exists(config.data.processed_data_path):
    #     print(f"从 {config.data.processed_data_path} 加载处理后的数据...")
    #     data_loader.load_processed_data(config.data.processed_data_path)
    # else:
    #     print(f"从 {args.data_path} 加载原始数据...")
    #     data_loader.load_from_jsonl(args.data_path)
    #
    #     # 创建数据集
    #     print("创建数据集...")
    #     data_loader.create_datasets()
    #
    #     # 保存处理后的数据
    #     print("保存处理后的数据...")
    #     data_loader.save_processed_data(config.data.processed_data_path)
    # 检查原始数据文件是否存在
    if os.path.exists(args.data_path):
        print(f"从 {args.data_path} 加载原始数据...")
        data_loader.load_from_jsonl_files(args.data_path)

        # 创建数据集
        print("创建数据集...")
        data_loader.create_datasets()

        # 保存处理后的数据
        print("保存处理后的数据...")
        data_loader.save_processed_data(config.data.processed_data_path)
    else:
        print(f"警告: 数据文件 {args.data_path} 不存在")
        print("请先创建示例数据文件:")
        print("python create_sample_data.py")
        return None



    # 获取数据统计信息
    stats = data_loader.get_dataset_stats()
    print(f"\n数据集统计:")
    for mode, stat in stats.items():
        print(f"  {mode}: {stat['size']} 个样本, {stat['num_stocks']} 只股票")

    # 获取数据加载器
    dataloaders = data_loader.get_dataloaders(
        batch_size=args.batch_size or config.training.batch_size
    )

    # 初始化训练器
    print("初始化训练器...")
    trainer = JointTrainer(config)

    # 获取特征维度
    train_dataset = data_loader.datasets['train']
    num_numerical_features = train_dataset.features.shape[1]
    num_sectors = train_dataset.next_sector_idx

    # 初始化模型
    trainer.initialize_models(num_numerical_features, num_sectors)

    # 加载检查点（如果存在）
    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f"加载检查点: {args.checkpoint}")
        trainer.load_checkpoint(args.checkpoint)

    # 开始训练
    print("开始训练...")
    history = trainer.train(
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        num_epochs=args.epochs or config.training.num_epochs
    )

    # 保存训练历史
    import json
    history_path = os.path.join(args.output_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        # 转换numpy类型为Python类型
        def convert(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(item) for item in obj]
            else:
                return obj

        json.dump(convert(history), f, indent=2)

    print(f"训练历史已保存到: {history_path}")

    # 可视化训练过程
    visualizer = Visualizer(output_dir=args.output_dir)
    visualizer.plot_training_history(history)

    return trainer


def evaluate_mode(args, config):
    """评估模式"""
    print("\n=== 评估模式 ===")

    if not args.checkpoint:
        print("错误: 评估模式需要指定检查点路径 (--checkpoint)")
        return

    # 加载数据
    print("加载数据...")
    data_loader = StockDataLoader(config.data)

    if os.path.exists(config.data.processed_data_path):
        data_loader.load_processed_data(config.data.processed_data_path)
    else:
        print("错误: 未找到处理后的数据，请先运行训练模式")
        return

    # 获取数据加载器
    dataloaders = data_loader.get_dataloaders(
        batch_size=args.batch_size or config.training.batch_size
    )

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

    # 评估模型
    print("评估模型...")
    metrics = trainer.evaluate(dataloaders['test'])

    print(f"\n评估结果:")
    for metric_name, metric_value in metrics.items():
        if isinstance(metric_value, dict):
            print(f"  {metric_name}:")
            for k, v in metric_value.items():
                print(f"    {k}: {v:.4f}")
        else:
            print(f"  {metric_name}: {metric_value:.4f}")

    # 保存评估结果
    import json
    eval_path = os.path.join(args.output_dir, 'evaluation_results.json')
    with open(eval_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"评估结果已保存到: {eval_path}")

    return metrics


def predict_mode(args, config):
    """预测模式"""
    print("\n=== 预测模式 ===")

    if not args.checkpoint:
        print("错误: 预测模式需要指定检查点路径 (--checkpoint)")
        return

    # 加载数据
    print("加载数据...")
    data_loader = StockDataLoader(config.data)

    if os.path.exists(config.data.processed_data_path):
        data_loader.load_processed_data(config.data.processed_data_path)
    else:
        print("错误: 未找到处理后的数据，请先运行训练模式")
        return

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

    # 进行预测
    print("进行预测...")

    # 使用测试数据进行预测
    test_loader = data_loader.get_dataloaders()['test']

    # 获取预测结果
    predictions, targets = trainer.predictor.predict_batch(test_loader, trainer.device)

    # 保存预测结果
    import pandas as pd

    # 创建预测结果DataFrame
    prediction_results = []

    for i, (pred_dict, target_dict) in enumerate(zip(
            [{k: v[i] for k, v in predictions.items()} for i in range(len(next(iter(predictions.values()))))],
            [{k: v[i] for k, v in targets.items()} for i in range(len(next(iter(targets.values()))))]
    )):
        result = {}

        for target_name in config.data.target_columns:
            result[f'pred_{target_name}'] = pred_dict.get(target_name, [0.0])[0]
            result[f'true_{target_name}'] = target_dict.get(target_name, [0.0])[0]

        prediction_results.append(result)

    df_predictions = pd.DataFrame(prediction_results)

    # 保存到CSV
    prediction_path = os.path.join(args.output_dir, 'predictions.csv')
    df_predictions.to_csv(prediction_path, index=False)

    print(f"预测结果已保存到: {prediction_path}")

    # 计算预测准确率
    print(f"\n预测准确率:")

    for target_name in config.data.target_columns:
        if f'pred_{target_name}' in df_predictions.columns and f'true_{target_name}' in df_predictions.columns:
            pred_col = df_predictions[f'pred_{target_name}']
            true_col = df_predictions[f'true_{target_name}']

            if target_name in ['intraday_buy_timing', 'max_drawdown', 'sector_strength']:
                # 分类准确率（阈值0.5）
                pred_binary = (pred_col > 0.5).astype(int)
                true_binary = (true_col > 0.5).astype(int)
                accuracy = (pred_binary == true_binary).mean()
                print(f"  {target_name}: {accuracy:.2%}")
            else:
                # 相关系数
                correlation = pred_col.corr(true_col)
                print(f"  {target_name}: 相关系数 = {correlation:.4f}")

    return df_predictions


def main():
    """主函数"""
    args = parse_args()

    # 加载配置
    config = load_config(args.config)

    # 覆盖命令行参数
    if args.epochs:
        config.training.num_epochs = args.epochs

    if args.batch_size:
        config.training.batch_size = args.batch_size

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 根据模式执行相应操作
    if args.mode == 'train':
        train_mode(args, config)

    elif args.mode == 'evaluate':
        evaluate_mode(args, config)

    elif args.mode == 'predict':
        predict_mode(args, config)

    else:
        print(f"未知模式: {args.mode}")
        return

    print(f"\n{args.mode} 模式完成!")


if __name__ == "__main__":
    main()
