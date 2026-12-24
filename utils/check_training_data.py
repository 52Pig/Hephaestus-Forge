# coding=utf8
"""
训练数据检查工具
位置：Hephaestus-Forge/utils/check_training_data.py
"""
import os
import sys
import json
import glob
import numpy as np
import pandas as pd
from collections import defaultdict


def check_feature_dimensions(data_dir: str, max_files: int = 5):
    """检查训练数据的特征维度"""
    print(f"检查训练数据: {data_dir}")

    # 查找数据文件
    file_pattern = os.path.join(data_dir, "train_targets_*.jsonl")
    file_list = glob.glob(file_pattern)

    if not file_list:
        file_pattern = os.path.join(data_dir, "*.jsonl")
        file_list = glob.glob(file_pattern)

    if not file_list:
        print("未找到数据文件")
        return

    print(f"找到 {len(file_list)} 个数据文件")

    # 分析前几个文件
    all_features = defaultdict(list)
    feature_counts = defaultdict(int)
    target_counts = defaultdict(int)

    for file_idx, filepath in enumerate(file_list[:max_files]):
        print(f"分析文件 {file_idx + 1}/{max_files}: {os.path.basename(filepath)}")

        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()[:100]  # 只分析前100行

        for line in lines:
            try:
                data = json.loads(line.strip())

                # 分析特征
                features = data.get('features', {})
                for key, value in features.items():
                    all_features[key].append(value)
                    feature_counts[key] += 1

                # 分析目标
                targets = data.get('targets', {})
                for key, value in targets.items():
                    target_counts[key] += 1

            except:
                continue

    print("\n=== 特征分析 ===")
    print(f"发现 {len(feature_counts)} 个不同特征:")

    for feature_name, count in sorted(feature_counts.items(), key=lambda x: x[1], reverse=True)[:20]:
        values = all_features.get(feature_name, [])
        if values:
            sample = values[0]
            print(f"  {feature_name}: 出现次数={count}, 示例={sample}, 类型={type(sample)}")

    print("\n=== 目标分析 ===")
    print(f"发现 {len(target_counts)} 个不同目标:")

    for target_name, count in sorted(target_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {target_name}: 出现次数={count}")

    # 检查数值特征
    print("\n=== 数值特征检查 ===")
    numerical_features = []
    for feature_name in feature_counts.keys():
        values = all_features.get(feature_name, [])
        if values:
            sample = values[0]
            if isinstance(sample, (int, float)) or (
                    isinstance(sample, list) and len(sample) > 0 and isinstance(sample[0], (int, float))):
                numerical_features.append(feature_name)

    print(f"数值特征 ({len(numerical_features)} 个):")
    for feat in sorted(numerical_features):
        print(f"  - {feat}")

    return numerical_features


def check_model_requirements(model_path: str):
    """检查模型需要的特征维度"""
    import torch

    print(f"\n=== 检查模型要求 ===")

    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        num_features = checkpoint.get('num_numerical_features', '未知')
        num_sectors = checkpoint.get('num_sectors', '未知')

        print(f"模型要求:")
        print(f"  数值特征数量: {num_features}")
        print(f"  行业数量: {num_sectors}")

        return num_features

    except Exception as e:
        print(f"加载模型失败: {e}")
        return None


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='检查训练数据特征维度')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='训练数据目录')
    parser.add_argument('--model', type=str, default=None,
                        help='模型文件路径（可选）')

    args = parser.parse_args()

    # 检查数据特征
    numerical_features = check_feature_dimensions(args.data_dir)

    # 检查模型要求
    if args.model and os.path.exists(args.model):
        model_num_features = check_model_requirements(args.model)

        if model_num_features and numerical_features:
            print(f"\n=== 特征维度匹配检查 ===")
            print(f"模型期望特征数量: {model_num_features}")
            print(f"数据实际特征数量: {len(numerical_features)}")

            if model_num_features != len(numerical_features):
                print(f"警告: 特征维度不匹配!")

                # 建议的特征列表
                print(f"\n建议使用以下 {model_num_features} 个特征:")
                if len(numerical_features) >= model_num_features:
                    suggested_features = numerical_features[:model_num_features]
                else:
                    suggested_features = numerical_features + ['placeholder'] * (
                                model_num_features - len(numerical_features))

                for i, feat in enumerate(suggested_features):
                    print(f"  {i + 1}. {feat}")


if __name__ == "__main__":
    main()