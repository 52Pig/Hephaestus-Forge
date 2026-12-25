#coding=utf8


"""
训练脚本 - 用于训练模型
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
from utils.logger import Logger


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='训练A股深度强化学习量化交易模型')

    parser.add_argument('--config', type=str, default='./config/business/recall/config.yaml',
                        help='配置文件路径')

    parser.add_argument('--data_path', type=str, default='./data/raw/sample_data.jsonl',
                        help='数据文件路径')

    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')

    parser.add_argument('--batch_size', type=int, default=64,
                        help='批大小')

    parser.add_argument('--learning_rate', type=float, default=3e-4,
                        help='学习率')

    parser.add_argument('--checkpoint', type=str, default=None,
                        help='继续训练的检查点路径')

    parser.add_argument('--output_dir', type=str, default='./artifacts/outputs/training',
                        help='输出目录')

    parser.add_argument('--use_wandb', action='store_true',
                        help='是否使用WandB记录实验')

    parser.add_argument('--wandb_project', type=str, default='a_stock_drl_trading',
                        help='WandB项目名称')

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

    # 覆盖命令行参数
    config.training.num_epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.learning_rate
    config.training.use_wandb = args.use_wandb
    config.training.wandb_project = args.wandb_project

    return config


def prepare_data(config, data_path):
    """准备数据"""
    print("\n=== 准备数据 ===")

    data_loader = StockDataLoader(config.data)

    # 检查是否有处理好的数据
    processed_data_dir = config.data.processed_data_path

    if os.path.exists(processed_data_dir):
        print(f"从 {processed_data_dir} 加载处理后的数据...")
        data_loader.load_processed_data(processed_data_dir)
    else:
        print(f"从 {data_path} 加载原始数据...")

        if not os.path.exists(data_path):
            raise FileNotFoundError(f"数据文件不存在: {data_path}")

        data_loader.load_from_jsonl(data_path)

        print(f"创建数据集...")
        data_loader.create_datasets()

        print(f"保存处理后的数据...")
        data_loader.save_processed_data(processed_data_dir)

    # 获取数据统计信息
    stats = data_loader.get_dataset_stats()

    print(f"\n数据集统计:")
    for mode in ['train', 'val', 'test']:
        if mode in stats:
            print(f"  {mode}: {stats[mode]['size']} 个样本")

    return data_loader


def train_model(config, data_loader, checkpoint_path, output_dir):
    """训练模型"""
    print("\n=== 训练模型 ===")

    # 获取数据加载器
    dataloaders = data_loader.get_dataloaders(batch_size=config.training.batch_size)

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
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"加载检查点: {checkpoint_path}")
        trainer.load_checkpoint(checkpoint_path)

    # 开始训练
    print("开始训练...")
    history = trainer.train(
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        num_epochs=config.training.num_epochs
    )

    # 保存训练历史
    history_path = os.path.join(output_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2, default=str)

    print(f"训练历史已保存到: {history_path}")

    # 可视化训练过程
    visualizer = Visualizer(output_dir=output_dir)
    visualizer.plot_training_history(history)

    return trainer, history


def evaluate_model(trainer, data_loader, output_dir):
    """评估模型"""
    print("\n=== 评估模型 ===")

    # 获取测试数据加载器
    test_loader = data_loader.get_dataloaders()['test']

    # 评估模型
    metrics = trainer.evaluate(test_loader)

    print(f"\n评估结果:")
    for metric_name, metric_value in metrics.items():
        if isinstance(metric_value, dict):
            print(f"  {metric_name}:")
            for k, v in metric_value.items():
                if isinstance(v, (int, float)):
                    print(f"    {k}: {v:.4f}")
        elif isinstance(metric_value, (int, float)):
            print(f"  {metric_name}: {metric_value:.4f}")

    # 保存评估结果
    metrics_path = os.path.join(output_dir, 'evaluation_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"评估结果已保存到: {metrics_path}")

    return metrics


def main():
    """主函数"""
    args = parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 初始化日志
    logger = Logger(
        log_dir=os.path.join(args.output_dir, 'logs'),
        use_wandb=args.use_wandb,
        project_name=args.wandb_project
    )

    try:
        # 加载配置
        config = load_config(args)

        # 记录配置
        logger.log_experiment_config(config.__dict__)

        # 准备数据
        data_loader = prepare_data(config, args.data_path)

        # 训练模型
        trainer, history = train_model(config, data_loader, args.checkpoint, args.output_dir)

        # 评估模型
        metrics = evaluate_model(trainer, data_loader, args.output_dir)

        # 保存最终模型
        final_model_path = os.path.join(args.output_dir, 'final_model.pth')
        trainer.save_checkpoint(is_best=False, filename=final_model_path)

        print(f"\n训练完成!")
        print(f"最终模型已保存到: {final_model_path}")
        print(f"所有输出文件保存在: {args.output_dir}")

    except Exception as e:
        logger.error(f"训练过程中发生错误: {e}")
        raise

    finally:
        logger.close()


if __name__ == "__main__":
    main()
