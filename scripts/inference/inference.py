"""
推理脚本 - 使用训练好的模型进行预测和组合优化
位置：Hephaestus-Forge/inference.py
"""
import os
import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Any
import argparse
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.recall.models.multi_target.multi_target_predictor import MultiTargetPredictor
from src.position_manage.models.portfolio.portfolio_optimizer import PPOPortfolioOptimizer
from config import Config


class TradingInference:
    """交易推理引擎"""

    def __init__(self, predictor_path, portfolio_path, config_path='config/business/recall/config.yaml'):
        # 加载配置
        self.config = Config.load(config_path)
        self.device = torch.device(self.config.model.device)

        # 加载预测模型
        self.predictor = self.load_predictor(predictor_path)

        # 加载组合优化模型
        self.portfolio = self.load_portfolio(portfolio_path)

        print("推理引擎初始化完成")
        print(f"设备: {self.device}")

    def load_predictor(self, model_path):
        """加载预测模型"""
        checkpoint = torch.load(model_path, map_location=self.device)

        # 从checkpoint获取模型参数
        num_numerical_features = checkpoint['num_numerical_features']
        num_sectors = checkpoint['num_sectors']

        # 初始化模型
        predictor = MultiTargetPredictor(
            config=checkpoint['config'].model,
            num_numerical_features=num_numerical_features,
            num_sectors=num_sectors
        ).to(self.device)

        # 加载权重
        predictor.load_state_dict(checkpoint['model_state_dict'])
        predictor.eval()

        print(f"预测模型已加载: {model_path}")
        print(f"特征维度: {num_numerical_features}, 行业数量: {num_sectors}")

        return predictor

    def load_portfolio(self, model_path):
        """加载组合优化模型"""
        checkpoint = torch.load(model_path, map_location=self.device)

        # 计算状态维度
        state_dim = 7 * self.config.ppo.top_n + 5

        # 初始化模型
        portfolio = PPOPortfolioOptimizer(
            state_dim=state_dim,
            action_dim=self.config.ppo.top_n,
            config=self.config.model,
            ppo_config=self.config.ppo
        ).to(self.device)

        # 加载权重
        portfolio.load_state_dict(checkpoint['portfolio_state_dict'])

        print(f"组合优化模型已加载: {model_path}")

        return portfolio

    def predict_single(self, features, sectors):
        """
        单样本预测

        Args:
            features: 数值特征 [num_features]
            sectors: 行业标签 [num_sectors]

        Returns:
            预测结果字典
        """
        # 转换为张量
        features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
        sectors_tensor = torch.LongTensor(sectors).unsqueeze(0).to(self.device)

        with torch.no_grad():
            predictions = self.predictor(features_tensor, sectors_tensor)

        # 转换为numpy
        result = {}
        for target_name, pred_tensor in predictions.items():
            result[target_name] = pred_tensor.cpu().numpy()[0, 0]

        return result

    def predict_batch(self, features_list, sectors_list):
        """
        批量预测

        Args:
            features_list: 特征列表 [batch_size, num_features]
            sectors_list: 行业标签列表 [batch_size, num_sectors]

        Returns:
            预测结果列表
        """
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
                result[target_name] = pred_tensor[i, 0].cpu().numpy()
            batch_results.append(result)

        return batch_results

    def optimize_portfolio(self, predictions_list, features_list):
        """
        优化投资组合

        Args:
            predictions_list: 预测结果列表
            features_list: 特征列表

        Returns:
            权重分配 [top_n]
        """
        if len(predictions_list) == 0:
            return np.zeros(self.config.ppo.top_n)

        batch_size = len(predictions_list)

        # 创建预测字典
        predictions_dict = {}
        for target_name in self._get_target_columns():
            pred_values = []
            for pred in predictions_list:
                pred_values.append(pred[target_name])
            predictions_dict[target_name] = torch.FloatTensor(pred_values).unsqueeze(-1).to(self.device)

        # 特征张量
        features_tensor = torch.FloatTensor(features_list).to(self.device)

        # 构建状态
        state = self._build_ppo_state(predictions_dict, features_tensor, self.config.ppo.top_n)

        # 获取优化权重
        with torch.no_grad():
            actions, _, _ = self.portfolio.act(state)

        # 转换为numpy
        weights = actions[0].cpu().numpy()

        return weights

    def _build_ppo_state(self, predictions, features, top_n=10):
        """构建PPO状态"""
        batch_size = features.shape[0]

        # 计算综合评分
        scores = self._compute_composite_score(predictions)

        # 选择top_n个股票
        if batch_size >= top_n:
            top_indices = torch.topk(scores, top_n).indices
        else:
            top_indices = torch.arange(batch_size).repeat(top_n // batch_size + 1)[:top_n]

        # 构建状态向量
        state_features = []

        # 添加top_n个股票的7个预测指标
        for i in range(top_n):
            idx = top_indices[i % len(top_indices)]

            for target_name in self._get_target_columns():
                if target_name in predictions:
                    pred_value = predictions[target_name][idx, 0]
                    state_features.append(pred_value.unsqueeze(0))

        # 添加市场状态
        if len(top_indices) > 0:
            first_idx = top_indices[0]
            market_state = features[first_idx, :5]
            for j in range(5):
                state_features.append(market_state[j].unsqueeze(0))
        else:
            for j in range(5):
                state_features.append(torch.tensor(0.0, device=self.device).unsqueeze(0))

        # 拼接特征
        state_vector = torch.cat(state_features, dim=0)
        state = state_vector.unsqueeze(0)

        return state

    def _compute_composite_score(self, predictions):
        """计算综合评分"""
        batch_size = next(iter(predictions.values())).shape[0]
        scores = torch.zeros(batch_size, device=self.device)

        weights = {
            'intraday': 0.15,
            'short_term': 0.15,
            'mid_term': 0.15,
            'risk': 0.15,
            'sector': 0.15,
            'excess': 0.15,
            'market_positive': 0.10
        }

        for i in range(batch_size):
            score = 0.0
            for target_name, pred_tensor in predictions.items():
                pred_value = pred_tensor[i, 0]

                if target_name == 'intraday_buy_timing':
                    score += weights['intraday'] * pred_value
                elif target_name == 'next_day_log_return':
                    score += weights['short_term'] * pred_value
                elif target_name == 'mid_long_log_return':
                    score += weights['mid_term'] * pred_value
                elif target_name == 'max_drawdown':
                    score += weights['risk'] * (1 - pred_value)
                elif target_name == 'sector_strength':
                    score += weights['sector'] * pred_value
                elif target_name == 'excess_log_return_over_sectors':
                    score += weights['excess'] * pred_value
                elif target_name == 'market_positive_log_return_ratio_2d':
                    score += weights['market_positive'] * pred_value

            scores[i] = score

        return scores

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

    def get_stock_recommendations(self, stock_data, top_k=10):
        """
        获取股票推荐

        Args:
            stock_data: 股票数据列表，每个元素包含features和sectors
            top_k: 推荐股票数量

        Returns:
            推荐股票和权重
        """
        if not stock_data:
            return []

        # 提取特征和行业标签
        features_list = [data['features'] for data in stock_data]
        sectors_list = [data['sectors'] for data in stock_data]
        stock_codes = [data.get('code', f'STOCK_{i}') for i, data in enumerate(stock_data)]

        # 批量预测
        predictions_list = self.predict_batch(features_list, sectors_list)

        # 优化投资组合
        weights = self.optimize_portfolio(predictions_list, features_list)

        # 创建推荐列表
        recommendations = []
        for i in range(min(top_k, len(stock_codes))):
            if weights[i] > 0.01:  # 只返回权重大于1%的股票
                recommendations.append({
                    'rank': i + 1,
                    'stock_code': stock_codes[i],
                    'weight': float(weights[i]),
                    'predictions': predictions_list[i]
                })

        return recommendations


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='量化交易推理')
    parser.add_argument('--predictor_model', type=str, required=True,
                        help='预测模型路径，如：./artifacts/checkpoints/best_predictor_model.pth')
    parser.add_argument('--portfolio_model', type=str, required=True,
                        help='组合优化模型路径，如：./artifacts/checkpoints/final_portfolio_model.pth')
    parser.add_argument('--config', type=str, default='config/business/recall/config.yaml',
                        help='配置文件路径')
    parser.add_argument('--test_data', type=str, default=None,
                        help='测试数据路径（CSV格式）')

    args = parser.parse_args()

    # 初始化推理引擎
    inference = TradingInference(
        predictor_path=args.predictor_model,
        portfolio_path=args.portfolio_model,
        config_path=args.config
    )

    print("推理引擎初始化成功")
    print(f"预测模型: {args.predictor_model}")
    print(f"组合优化模型: {args.portfolio_model}")

    # 如果有测试数据，进行批量推理
    if args.test_data and os.path.exists(args.test_data):
        print(f"\n加载测试数据: {args.test_data}")

        # 这里需要根据实际数据格式进行加载
        # 假设数据是CSV格式，包含特征和行业标签
        try:
            import pandas as pd
            df = pd.read_csv(args.test_data)

            # 示例：假设数据有features和sectors列
            if 'features' in df.columns and 'sectors' in df.columns:
                stock_data = []
                for idx, row in df.iterrows():
                    # 解析特征和行业标签
                    features = eval(row['features']) if isinstance(row['features'], str) else row['features']
                    sectors = eval(row['sectors']) if isinstance(row['sectors'], str) else row['sectors']

                    stock_data.append({
                        'code': row.get('code', f'STOCK_{idx}'),
                        'features': features,
                        'sectors': sectors
                    })

                # 获取推荐
                recommendations = inference.get_stock_recommendations(stock_data, top_k=10)

                print(f"\n股票推荐结果:")
                for rec in recommendations:
                    print(f"  第{rec['rank']}名: {rec['stock_code']}, 权重: {rec['weight']:.4f}")
                    print(f"    预测结果:")
                    for target_name, value in rec['predictions'].items():
                        print(f"      {target_name}: {value:.6f}")

        except Exception as e:
            print(f"加载测试数据失败: {e}")

    else:
        print("\n使用示例：")
        print("1. 单样本预测:")
        print("   features = [特征值列表]")
        print("   sectors = [行业标签列表]")
        print("   result = inference.predict_single(features, sectors)")
        print("\n2. 批量预测和组合优化:")
        print("   stock_data = [")
        print("     {'features': [...], 'sectors': [...], 'code': '000001'}")
        print("   ]")
        print("   recommendations = inference.get_stock_recommendations(stock_data)")

    print("\n推理完成")


if __name__ == "__main__":
    main()
