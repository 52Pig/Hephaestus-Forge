# coding=utf8
"""
特征维度匹配检查工具
位置：Hephaestus-Forge/utils/feature_matcher.py
"""
import os
import sys
import json
import glob
import numpy as np
import torch


def check_model_features(model_path: str):
    """检查模型的特征维度要求"""
    print(f"检查模型: {model_path}")

    try:
        # 尝试加载模型
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

        print("模型检查点包含的键:")
        for key in checkpoint.keys():
            print(f"  - {key}")

        # 提取特征维度信息
        if 'num_numerical_features' in checkpoint:
            num_features = checkpoint['num_numerical_features']
            print(f"\n模型期望的数值特征数量: {num_features}")
        else:
            print("警告: 模型检查点中没有num_numerical_features")
            num_features = None

        if 'num_sectors' in checkpoint:
            num_sectors = checkpoint['num_sectors']
            print(f"模型期望的行业数量: {num_sectors}")
        else:
            print("警告: 模型检查点中没有num_sectors")
            num_sectors = None

        return num_features, num_sectors

    except Exception as e:
        print(f"加载模型失败: {e}")
        return None, None


def check_data_features(data_dir: str, sample_file: str = None):
    """检查数据的特征维度"""
    print(f"\n检查数据目录: {data_dir}")

    # 查找数据文件
    file_pattern = os.path.join(data_dir, "*.jsonl")
    file_list = glob.glob(file_pattern)

    if not file_list:
        print("未找到数据文件")
        return []

    if sample_file is None:
        sample_file = file_list[0]

    print(f"分析文件: {os.path.basename(sample_file)}")

    # 分析第一个文件的特征
    numerical_features = []
    with open(sample_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()[:10]  # 只分析前10行

    for i, line in enumerate(lines):
        try:
            data = json.loads(line.strip())
            features = data.get('features', {})

            # 提取数值特征
            for key, value in features.items():
                if key != 'sectors' and key != 'stock_name':
                    if isinstance(value, (int, float)):
                        if key not in numerical_features:
                            numerical_features.append(key)
                    elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], (int, float)):
                        if key not in numerical_features:
                            numerical_features.append(key)
        except:
            continue

    print(f"数据中的数值特征 ({len(numerical_features)} 个):")
    for i, feat in enumerate(numerical_features):
        print(f"  {i + 1:2d}. {feat}")

    return numerical_features


def suggest_feature_mapping(model_features: int, data_features: list):
    """建议特征映射"""
    print(f"\n=== 特征映射建议 ===")

    if model_features is None:
        print("无法确定模型期望的特征数量")
        return

    if len(data_features) < model_features:
        print(f"警告: 数据特征数量 ({len(data_features)}) 少于模型期望 ({model_features})")
        print("需要添加占位符特征")

        # 建议的特征列表
        suggested = data_features[:] + [f'placeholder_{i}' for i in range(model_features - len(data_features))]

    elif len(data_features) > model_features:
        print(f"警告: 数据特征数量 ({len(data_features)}) 多于模型期望 ({model_features})")
        print(f"建议使用前 {model_features} 个特征:")

        suggested = data_features[:model_features]

    else:
        print(f"完美匹配: 数据特征数量 ({len(data_features)}) 等于模型期望 ({model_features})")
        suggested = data_features

    print("\n建议的特征列表:")
    for i, feat in enumerate(suggested):
        print(f"  {i + 1:2d}. {feat}")

    return suggested


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='特征维度匹配检查工具')
    parser.add_argument('--model', type=str, required=True,
                        help='模型文件路径')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='数据目录')
    parser.add_argument('--sample_file', type=str, default=None,
                        help='样本文件路径（可选）')

    args = parser.parse_args()

    print("特征维度匹配检查工具")
    print("=" * 50)

    # 检查模型
    model_features, model_sectors = check_model_features(args.model)

    # 检查数据
    data_features = check_data_features(args.data_dir, args.sample_file)

    # 建议映射
    if model_features is not None and data_features:
        suggest_feature_mapping(model_features, data_features)

    print("\n" + "=" * 50)
    print("检查完成")


if __name__ == "__main__":
    main()