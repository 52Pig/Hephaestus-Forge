"""
预测模型推理脚本 - 使用训练好的多目标预测模型进行预测
位置：Hephaestus-Forge/inference/predictor_inference.py
"""
import os
import torch
import numpy as np
import pandas as pd
import json
from typing import Dict, List, Any, Tuple
import argparse
import sys
import warnings

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 在导入模型之前添加安全全局变量
import torch.serialization
from config import Config

# 将Config类添加到安全全局变量中
torch.serialization.add_safe_globals([Config])

from src.recall.models.multi_target.multi_target_predictor import MultiTargetPredictor

warnings.filterwarnings('ignore')


class PredictorInference:
    """预测模型推理引擎"""

    def __init__(self, predictor_path, config_path='config.yaml'):
        """
        初始化预测推理引擎

        Args:
            predictor_path: 预测模型路径
            config_path: 配置文件路径
        """
        # 加载配置
        self.config = Config.load(config_path)
        self.device = torch.device(self.config.model.device)

        # 加载预测模型
        self.predictor = self._load_predictor(predictor_path)

        # 获取目标列名
        self.target_columns = self._get_target_columns()

        print("预测推理引擎初始化完成")
        print(f"设备: {self.device}")
        print(f"目标列: {self.target_columns}")

    def _load_predictor(self, model_path):
        """加载预测模型"""
        try:
            # 尝试使用weights_only=True（更安全）
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
            print(f"成功加载模型检查点: {model_path}")
        except Exception as e:
            print(f"使用weights_only=True加载失败，尝试weights_only=False: {e}")
            try:
                # 回退到weights_only=False
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
                print(f"使用weights_only=False成功加载模型检查点: {model_path}")
            except Exception as e2:
                print(f"加载模型失败，尝试使用CPU: {e2}")
                self.device = torch.device('cpu')
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

        # 验证检查点格式
        required_keys = ['num_numerical_features', 'num_sectors', 'model_state_dict']
        for key in required_keys:
            if key not in checkpoint:
                raise ValueError(f"检查点缺少必需的键: {key}")

        # 从checkpoint获取模型参数
        num_numerical_features = checkpoint['num_numerical_features']
        num_sectors = checkpoint['num_sectors']

        # 获取模型配置
        if 'config' in checkpoint:
            model_config = checkpoint['config'].model
        else:
            # 使用默认配置
            model_config = self.config.model

        # 初始化模型
        predictor = MultiTargetPredictor(
            config=model_config,
            num_numerical_features=num_numerical_features,
            num_sectors=num_sectors
        ).to(self.device)

        # 加载权重
        predictor.load_state_dict(checkpoint['model_state_dict'])
        predictor.eval()

        print(f"预测模型已加载: {model_path}")
        print(f"特征维度: {num_numerical_features}, 行业数量: {num_sectors}")

        return predictor

    def _get_target_columns(self):
        """获取目标列"""
        return [
            'intraday_buy_timing',
            'next_day_log_return',
            'mid_long_log_return',
            'max_drawdown',
            'sector_strength',
            'excess_log_return_over_sectors',
            'market_positive_log_return_ratio_2d'
        ]

    def predict_single(self, features: List[float], sectors: List[int]) -> Dict[str, float]:
        """
        单样本预测

        Args:
            features: 数值特征列表 [num_features]
            sectors: 行业标签列表 [num_sectors]

        Returns:
            预测结果字典
        """
        # 转换为张量
        features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        sectors_tensor = torch.LongTensor(sectors).unsqueeze(0).to(self.device)

        with torch.no_grad():
            predictions = self.predictor(features_tensor, sectors_tensor)

        # 转换为Python标量
        result = {}
        for target_name, pred_tensor in predictions.items():
            result[target_name] = float(pred_tensor.cpu().numpy()[0, 0])

        return result

    def predict_batch(self, features_list: List[List[float]],
                     sectors_list: List[List[int]]) -> List[Dict[str, float]]:
        """
        批量预测

        Args:
            features_list: 特征列表 [batch_size, num_features]
            sectors_list: 行业标签列表 [batch_size, num_sectors]

        Returns:
            预测结果列表
        """
        if not features_list or not sectors_list:
            return []

        # 转换为张量
        features_tensor = torch.FloatTensor(features_list).to(self.device)
        sectors_tensor = torch.LongTensor(sectors_list).to(self.device)

        with torch.no_grad():
            predictions = self.predictor(features_tensor, sectors_tensor)

        # 组织结果
        batch_results = []
        for i in range(len(features_list)):
            result = {}
            for target_name, pred_tensor in predictions.items():
                result[target_name] = float(pred_tensor[i, 0].cpu().numpy())
            batch_results.append(result)

        return batch_results

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        对DataFrame进行预测

        Args:
            df: 包含特征和行业的数据框

        Returns:
            包含预测结果的数据框
        """
        # 提取特征和行业
        features_list = []
        sectors_list = []
        valid_indices = []

        for idx, row in df.iterrows():
            try:
                # 尝试不同的特征列名
                features = None
                if 'features' in row:
                    if isinstance(row['features'], str):
                        try:
                            features = json.loads(row['features'].replace("'", '"'))
                        except:
                            # 尝试其他格式
                            features = eval(row['features'])
                    else:
                        features = row['features']
                elif all([f'feature_{i}' in row for i in range(12)]):
                    features = [row[f'feature_{i}'] for i in range(12)]
                else:
                    # 尝试所有数值列
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) >= 12:
                        features = row[numeric_cols[:12]].tolist()
                    else:
                        raise ValueError("无法找到足够的特征列")

                # 尝试不同的行业列名
                sectors = []
                if 'sectors' in row:
                    if isinstance(row['sectors'], str):
                        try:
                            sectors = json.loads(row['sectors'].replace("'", '"'))
                        except:
                            sectors = eval(row['sectors'])
                    else:
                        sectors = row['sectors']
                elif 'sector' in row:
                    sectors = [int(row['sector'])]
                elif 'industry' in row:
                    sectors = [int(row['industry'])]
                else:
                    # 默认使用第一个行业
                    sectors = [0]

                # 验证特征维度
                if len(features) != 12:
                    print(f"警告: 第{idx}行特征维度为{len(features)}，应为12")
                    # 尝试截断或填充
                    if len(features) > 12:
                        features = features[:12]
                    else:
                        features = features + [0.0] * (12 - len(features))

                features_list.append(features)
                sectors_list.append(sectors)
                valid_indices.append(idx)

            except Exception as e:
                print(f"解析第{idx}行数据失败: {e}")
                continue

        if not features_list:
            print("错误: 没有成功解析任何数据")
            return pd.DataFrame()

        print(f"成功解析 {len(features_list)} 个样本")

        # 批量预测
        predictions_list = self.predict_batch(features_list, sectors_list)

        # 创建结果DataFrame
        results = []
        for idx, pred_dict in zip(valid_indices, predictions_list):
            result_row = {'index': idx}

            # 添加原始数据（如果存在）
            for col in df.columns:
                if col not in pred_dict:
                    result_row[col] = df.at[idx, col]

            # 添加预测结果
            for target_name, value in pred_dict.items():
                result_row[f'pred_{target_name}'] = value

            results.append(result_row)

        return pd.DataFrame(results)

    def compute_composite_score(self, predictions: Dict[str, float]) -> float:
        """
        计算综合评分

        Args:
            predictions: 预测结果字典

        Returns:
            综合评分
        """
        # 权重配置
        weights = {
            'intraday_buy_timing': 0.15,
            'next_day_log_return': 0.15,
            'mid_long_log_return': 0.15,
            'max_drawdown': -0.15,  # 负权重，因为回撤越小越好
            'sector_strength': 0.15,
            'excess_log_return_over_sectors': 0.15,
            'market_positive_log_return_ratio_2d': 0.10
        }

        score = 0.0
        for target_name, value in predictions.items():
            weight = weights.get(target_name, 0.0)
            if target_name == 'max_drawdown':
                # 对于回撤，值越小越好，所以用1-value
                score += weight * (1.0 - value)
            else:
                score += weight * value

        return score

    def save_predictions(self, predictions_list: List[Dict], output_path: str):
        """
        保存预测结果到文件

        Args:
            predictions_list: 预测结果列表
            output_path: 输出文件路径
        """
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # 转换为可序列化的格式
        serializable_list = []
        for pred in predictions_list:
            serializable_list.append({
                k: float(v) if isinstance(v, (np.float32, np.float64)) else v
                for k, v in pred.items()
            })

        # 根据文件扩展名选择保存格式
        ext = os.path.splitext(output_path)[1].lower()

        if ext == '.json':
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(serializable_list, f, ensure_ascii=False, indent=2)

        elif ext == '.csv':
            df = pd.DataFrame(serializable_list)
            df.to_csv(output_path, index=False, encoding='utf-8')

        elif ext == '.parquet':
            df = pd.DataFrame(serializable_list)
            df.to_parquet(output_path, index=False)

        else:
            raise ValueError(f"不支持的输出格式: {ext}")

        print(f"预测结果已保存到: {output_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='预测模型推理')
    parser.add_argument('--model', type=str, required=True,
                        help='预测模型路径，如：./artifacts/checkpoints/best_predictor_model.pth')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='配置文件路径')
    parser.add_argument('--input', type=str, default=None,
                        help='输入数据路径（CSV/Parquet/JSON格式）')
    parser.add_argument('--output', type=str, default='predictions.json',
                        help='输出文件路径')
    parser.add_argument('--batch_size', type=int, default=1000,
                        help='批处理大小')
    parser.add_argument('--sample_data', action='store_true',
                        help='生成示例数据进行测试')

    args = parser.parse_args()

    # 初始化推理引擎
    inference = PredictorInference(
        predictor_path=args.model,
        config_path=args.config
    )

    print(f"预测模型: {args.model}")
    print(f"配置文件: {args.config}")

    # 如果有输入数据，进行批量推理
    if args.input and os.path.exists(args.input):
        print(f"\n加载输入数据: {args.input}")

        # 根据文件格式加载数据
        ext = os.path.splitext(args.input)[1].lower()

        try:
            if ext == '.csv':
                df = pd.read_csv(args.input)
            elif ext == '.parquet':
                df = pd.read_parquet(args.input)
            elif ext == '.json':
                df = pd.read_json(args.input)
            else:
                raise ValueError(f"不支持的文件格式: {ext}")

            print(f"数据形状: {df.shape}")
            print(f"数据列名: {list(df.columns)}")

            # 显示前几行数据
            print("\n数据预览:")
            print(df.head())

            # 批量预测
            print("\n开始批量预测...")
            result_df = inference.predict_dataframe(df)

            if not result_df.empty:
                print(f"预测完成，共 {len(result_df)} 个样本")

                # 计算综合评分
                print("\n计算综合评分...")
                composite_scores = []
                for idx, row in result_df.iterrows():
                    pred_dict = {}
                    for target in inference.target_columns:
                        col_name = f'pred_{target}'
                        if col_name in row:
                            pred_dict[target] = row[col_name]

                    if pred_dict:
                        score = inference.compute_composite_score(pred_dict)
                        composite_scores.append(score)
                    else:
                        composite_scores.append(0.0)

                result_df['composite_score'] = composite_scores

                # 保存结果
                inference.save_predictions(
                    result_df.to_dict('records'),
                    args.output
                )

                # 打印统计信息
                print("\n预测结果统计:")
                pred_cols = [f'pred_{col}' for col in inference.target_columns]
                pred_cols = [col for col in pred_cols if col in result_df.columns]

                if pred_cols:
                    print(result_df[pred_cols].describe())

                    # 打印Top 10
                    print("\n综合评分Top 10:")
                    top_df = result_df.nlargest(10, 'composite_score')
                    for i, (idx, row) in enumerate(top_df.iterrows(), 1):
                        print(f"\n第{i}名: (综合评分: {row['composite_score']:.4f})")
                        for target in inference.target_columns:
                            col_name = f'pred_{target}'
                            if col_name in row:
                                print(f"  {target}: {row[col_name]:.6f}")
            else:
                print("没有成功预测任何样本")

        except Exception as e:
            print(f"处理输入数据失败: {e}")
            import traceback
            traceback.print_exc()

    elif args.sample_data:
        # 生成示例数据
        print("\n生成示例数据进行测试...")

        # 创建示例数据
        sample_features = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
        sample_sectors = [100, 200, 300, 400, 500, 600, 700, 800, 100, 200, 300, 400]

        print(f"示例特征: {sample_features}")
        print(f"示例行业: {sample_sectors}")

        # 单样本预测
        result = inference.predict_single(sample_features, sample_sectors)

        print(f"\n示例预测结果:")
        for target_name, value in result.items():
            print(f"  {target_name}: {value:.6f}")

        # 计算综合评分
        score = inference.compute_composite_score(result)
        print(f"综合评分: {score:.4f}")

    else:
        print("\n使用示例:")
        print("1. 对输入数据进行批量预测:")
        print("   python predictor_inference.py --model ./artifacts/checkpoints/best_predictor_model.pth --input data.csv --output predictions.json")
        print("\n2. 生成示例数据进行测试:")
        print("   python predictor_inference.py --model ./artifacts/checkpoints/best_predictor_model.pth --sample_data")
        print("\n3. 自定义批处理大小:")
        print("   python predictor_inference.py --model ./artifacts/checkpoints/best_predictor_model.pth --input data.csv --output predictions.json --batch_size 500")

        # 展示模型信息
        print(f"\n模型信息:")
        print(f"  设备: {inference.device}")
        print(f"  特征维度: {inference.predictor.num_numerical_features}")
        print(f"  行业数量: {inference.predictor.num_sectors}")
        print(f"  预测目标数: {len(inference.target_columns)}")

    print("\n预测推理完成")


if __name__ == "__main__":
    main()
