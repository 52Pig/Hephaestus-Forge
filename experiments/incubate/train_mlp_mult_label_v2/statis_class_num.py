import os
import re
import glob
import numpy as np
from datetime import datetime
from collections import defaultdict


def extract_date_from_filename(filename):
    """从文件名中提取日期"""
    match = re.search(r'/(\d{8})_clean\.txt$', filename)
    if match:
        return datetime.strptime(match.group(1), '%Y%m%d')
    return None


def preprocess_value(value, feature_name):
    """预处理单个特征值"""
    if isinstance(value, str):
        # 移除逗号和百分号
        value = value.replace(',', '').replace('%', '').strip()

        # 空值处理
        if not value:
            if feature_name in ['open', 'high', 'low', 'close', 'volume', 'weight', 'label']:
                return 0.0
            elif feature_name == 'code':
                return 0
            else:
                return value

        # 尝试类型转换
        try:
            if feature_name in ['open', 'high', 'low', 'close', 'volume', 'weight', 'label']:
                return float(value)
            elif feature_name == 'code':
                return int(value)
        except ValueError:
            pass

    return value


def count_class_samples(data_path):
    """
    统计指定目录中所有文件的类别样本分布

    参数:
        data_path: 包含数据文件的目录路径

    返回:
        class_counts: 每个类别的样本计数字典
        total_samples: 总样本数
    """
    # 初始化类别计数器
    class_counts = defaultdict(int)
    total_samples = 0

    # 查找所有数据文件
    data_files = []
    file_pattern = f'{data_path}/*'
    for cur_file in glob.iglob(file_pattern):
        if "clean" in cur_file:
            data_files.append(cur_file.replace('\\', '/'))

    # 按日期排序文件
    data_files = sorted(data_files, key=lambda x: extract_date_from_filename(x))

    print(f"找到 {len(data_files)} 个数据文件，开始统计类别分布...")

    # 遍历所有文件
    for file_idx, file_path in enumerate(data_files):
        file_samples = 0
        print(f"处理文件 {file_idx + 1}/{len(data_files)}: {os.path.basename(file_path)}")

        with open(file_path, 'r') as f:
            # 读取表头
            headers_line = f.readline().strip()
            headers = headers_line.split('\t')
            header_map = {h.strip(): i for i, h in enumerate(headers)}

            # 遍历文件中的每一行
            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split('\t')
                if len(parts) != len(headers):
                    continue

                # 提取标签
                label_idx = header_map.get('label')
                if label_idx is None or label_idx >= len(parts):
                    continue

                # 预处理标签值
                label_value = preprocess_value(parts[label_idx], 'label')

                try:
                    # 将标签转换为整数类别
                    label = int(round(float(label_value)))
                    # 确保类别在0-20范围内
                    label = max(0, min(20, label))

                    # 更新计数器
                    class_counts[label] += 1
                    total_samples += 1
                    file_samples += 1
                except (ValueError, TypeError):
                    continue

        print(f"  文件样本数: {file_samples}")

    return class_counts, total_samples


def print_class_distribution(class_counts, total_samples):
    """打印类别分布统计结果"""
    print("\n类别分布统计结果:")
    print("=" * 50)
    print(f"{'类别':<8} | {'样本数':<12} | {'占比(%)':<10}")
    print("-" * 50)

    # 计算并打印每个类别的统计信息
    for class_idx in range(0, 21):
        count = class_counts.get(class_idx, 0)
        percentage = (count / total_samples) * 100 if total_samples > 0 else 0

        # 特殊标记类别0
        class_name = f"类别 {class_idx}"
        if class_idx == 0:
            class_name = "类别 0 (无标签)"

        print(f"{class_name:<10} | {count:<12} | {percentage:.4f}%")

    print("=" * 50)
    print(f"总样本数: {total_samples}")


if __name__ == "__main__":
    # 设置数据目录路径
    DATA_PATH = "D:/tool/dataset/train_data/"

    # 统计类别样本分布
    class_counts, total_samples = count_class_samples(DATA_PATH)

    # 打印统计结果
    print_class_distribution(class_counts, total_samples)

    # 可选：保存结果到文件
    with open("class_distribution_report.txt", "w") as report_file:
        report_file.write("类别分布统计报告\n")
        report_file.write("=" * 50 + "\n")
        report_file.write(f"{'类别':<8} | {'样本数':<12} | {'占比(%)':<10}\n")
        report_file.write("-" * 50 + "\n")

        for class_idx in range(0, 21):
            count = class_counts.get(class_idx, 0)
            percentage = (count / total_samples) * 100 if total_samples > 0 else 0
            class_name = f"类别 {class_idx}" if class_idx != 0 else "类别 0 (无标签)"
            report_file.write(f"{class_name:<10} | {count:<12} | {percentage:.4f}%\n")

        report_file.write("=" * 50 + "\n")
        report_file.write(f"总样本数: {total_samples}\n")

    print("统计报告已保存到 class_distribution_report.txt")