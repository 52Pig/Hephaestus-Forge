# coding=utf8
"""
分析训练结果
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path


def analyze_training_results(result_dir: str = "./output_efficient"):
    """分析训练结果"""
    result_dir = Path(result_dir)

    # 加载训练历史
    history_path = result_dir / "training_history.json"

    if not history_path.exists():
        print(f"训练历史文件不存在: {history_path}")
        return

    with open(history_path, 'r') as f:
        history = json.load(f)

    print("=== 训练结果分析 ===")

    # 分析总损失
    if 'train_loss' in history and 'total' in history['train_loss']:
        train_losses = history['train_loss']['total']
        val_losses = history['val_loss']['total']

        print(f"训练轮数: {len(train_losses)}")
        print(f"最终训练损失: {train_losses[-1]:.6f}")
        print(f"最终验证损失: {val_losses[-1]:.6f}")

        # 计算改进百分比
        if len(train_losses) > 1:
            train_improvement = (train_losses[0] - train_losses[-1]) / train_losses[0] * 100
            val_improvement = (val_losses[0] - val_losses[-1]) / val_losses[0] * 100
            print(f"训练损失改进: {train_improvement:.2f}%")
            print(f"验证损失改进: {val_improvement:.2f}%")

        # 查找最佳验证损失
        best_val_epoch = np.argmin(val_losses)
        print(f"最佳验证损失在第 {best_val_epoch + 1} 轮: {val_losses[best_val_epoch]:.6f}")

        # 检查过拟合
        if len(val_losses) > 1:
            final_train_val_ratio = train_losses[-1] / (val_losses[-1] + 1e-8)
            print(f"最终训练/验证损失比: {final_train_val_ratio:.3f}")

            if final_train_val_ratio < 0.8:
                print("警告: 可能过拟合（训练损失远低于验证损失）")
            elif final_train_val_ratio > 1.2:
                print("警告: 可能欠拟合（训练损失远高于验证损失）")

    # 分析各目标损失
    if 'train_loss' in history:
        print("\n=== 各目标损失分析 ===")

        # 获取所有目标键（排除'total'）
        target_keys = [k for k in history['train_loss'].keys() if k != 'total']

        for target_key in target_keys:
            if target_key in history['train_loss'] and target_key in history['val_loss']:
                train_target_loss = history['train_loss'][target_key]
                val_target_loss = history['val_loss'][target_key]

                if train_target_loss and val_target_loss:
                    print(f"\n{target_key}:")
                    print(f"  最终训练损失: {train_target_loss[-1]:.6f}")
                    print(f"  最终验证损失: {val_target_loss[-1]:.6f}")

                    if len(train_target_loss) > 1:
                        train_improvement = (train_target_loss[0] - train_target_loss[-1]) / (
                                    train_target_loss[0] + 1e-8) * 100
                        val_improvement = (val_target_loss[0] - val_target_loss[-1]) / (val_target_loss[0] + 1e-8) * 100
                        print(f"  训练改进: {train_improvement:.2f}%")
                        print(f"  验证改进: {val_improvement:.2f}%")

    # 分析学习率
    if 'learning_rate' in history:
        print("\n=== 学习率分析 ===")
        lr_history = history['learning_rate']
        print(f"初始学习率: {lr_history[0]:.6f}")
        print(f"最终学习率: {lr_history[-1]:.6f}")

        if len(lr_history) > 1:
            lr_reduction = (lr_history[0] - lr_history[-1]) / lr_history[0] * 100
            print(f"学习率降低: {lr_reduction:.2f}%")

    # 创建综合报告
    report_path = result_dir / "training_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=== A股量化交易系统训练报告 ===\n\n")

        if 'train_loss' in history and 'total' in history['train_loss']:
            train_losses = history['train_loss']['total']
            val_losses = history['val_loss']['total']

            f.write(f"训练轮数: {len(train_losses)}\n")
            f.write(f"最终训练损失: {train_losses[-1]:.6f}\n")
            f.write(f"最终验证损失: {val_losses[-1]:.6f}\n")

            if len(train_losses) > 1:
                train_improvement = (train_losses[0] - train_losses[-1]) / train_losses[0] * 100
                val_improvement = (val_losses[0] - val_losses[-1]) / val_losses[0] * 100
                f.write(f"训练损失改进: {train_improvement:.2f}%\n")
                f.write(f"验证损失改进: {val_improvement:.2f}%\n")

        f.write("\n=== 训练建议 ===\n")

        # 根据结果给出建议
        if 'train_loss' in history and 'total' in history['train_loss']:
            final_train_loss = history['train_loss']['total'][-1]
            final_val_loss = history['val_loss']['total'][-1]

            if final_train_loss > 1.0 and final_val_loss > 1.0:
                f.write("1. 损失较高，建议:\n")
                f.write("   - 检查数据预处理和标准化\n")
                f.write("   - 降低学习率\n")
                f.write("   - 增加训练轮数\n")

            train_val_ratio = final_train_loss / (final_val_loss + 1e-8)
            if train_val_ratio < 0.8:
                f.write("2. 可能过拟合，建议:\n")
                f.write("   - 增加Dropout率\n")
                f.write("   - 使用数据增强\n")
                f.write("   - 减少模型复杂度\n")
                f.write("   - 使用早停\n")
            elif train_val_ratio > 1.2:
                f.write("3. 可能欠拟合，建议:\n")
                f.write("   - 增加模型复杂度\n")
                f.write("   - 增加训练轮数\n")
                f.write("   - 提高学习率\n")
                f.write("   - 减少正则化\n")

    print(f"\n训练报告已保存到: {report_path}")


if __name__ == "__main__":
    analyze_training_results("./output_efficient")