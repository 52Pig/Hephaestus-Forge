"""
组合优化推理脚本 - 使用预测结果进行投资组合优化
位置：Hephaestus-Forge/inference/portfolio_inference.py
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
from datetime import datetime

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import Config

warnings.filterwarnings('ignore')


class PortfolioOptimizer:
    """投资组合优化器"""

    def __init__(self, config_path='conf/config.yaml', top_n=10):
        """
        初始化投资组合优化器

        Args:
            config_path: 配置文件路径
            top_n: 选择股票数量
        """
        # 加载配置
        self.config = Config.load(config_path)
        self.top_n = top_n
        self.device = torch.device(self.config.model.device)

        # 权重配置
        self.weights = self._get_default_weights()

        print("投资组合优化器初始化完成")
        print(f"设备: {self.device}")
        print(f"选择股票数量: {top_n}")

    def _get_default_weights(self) -> Dict[str, float]:
        """获取默认权重配置"""
        return {
            'intraday_buy_timing': 0.15,
            'next_day_log_return': 0.15,
            'mid_long_log_return': 0.15,
            'max_drawdown': -0.15,  # 负权重，因为回撤越小越好
            'sector_strength': 0.15,
            'excess_log_return_over_sectors': 0.15,
            'market_positive_log_return_ratio_2d': 0.10
        }

    def compute_composite_score(self, predictions: Dict[str, float]) -> float:
        """
        计算综合评分

        Args:
            predictions: 预测结果字典

        Returns:
            综合评分
        """
        score = 0.0
        for target_name, value in predictions.items():
            weight = self.weights.get(target_name, 0.0)
            if target_name == 'max_drawdown':
                # 对于回撤，值越小越好，所以用1-value
                score += weight * (1.0 - value)
            else:
                score += weight * value

        return score

    def simple_portfolio_optimization(self,
                                      predictions_list: List[Dict[str, float]],
                                      stock_codes: List[str] = None) -> List[Dict[str, Any]]:
        """
        简单投资组合优化（等权重）

        Args:
            predictions_list: 预测结果列表
            stock_codes: 股票代码列表

        Returns:
            投资组合推荐列表
        """
        if not predictions_list:
            return []

        # 计算综合评分
        scored_stocks = []
        for i, pred in enumerate(predictions_list):
            stock_code = stock_codes[i] if stock_codes else f'STOCK_{i + 1:04d}'
            score = self.compute_composite_score(pred)

            scored_stocks.append({
                'stock_code': stock_code,
                'score': score,
                'predictions': pred,
                'original_rank': i + 1
            })

        # 按评分排序
        scored_stocks.sort(key=lambda x: x['score'], reverse=True)

        # 选择top_n
        selected_stocks = scored_stocks[:self.top_n]

        if not selected_stocks:
            return []

        # 计算等权重
        total_weight = 1.0
        weight_per_stock = total_weight / len(selected_stocks)

        # 创建投资组合
        portfolio = []
        for i, stock in enumerate(selected_stocks, 1):
            portfolio.append({
                'rank': i,
                'stock_code': stock['stock_code'],
                'weight': weight_per_stock,
                'score': stock['score'],
                'original_rank': stock['original_rank'],
                'predictions': stock['predictions']
            })

        return portfolio

    def risk_adjusted_portfolio(self,
                                predictions_list: List[Dict[str, float]],
                                stock_codes: List[str] = None,
                                risk_aversion: float = 0.5) -> List[Dict[str, Any]]:
        """
        风险调整的投资组合优化

        Args:
            predictions_list: 预测结果列表
            stock_codes: 股票代码列表
            risk_aversion: 风险厌恶系数（0-1）

        Returns:
            投资组合推荐列表
        """
        if not predictions_list:
            return []

        # 计算每个股票的收益和风险评分
        stock_scores = []
        for i, pred in enumerate(predictions_list):
            stock_code = stock_codes[i] if stock_codes else f'STOCK_{i + 1:04d}'

            # 收益评分（基于收益率预测）
            return_score = 0.0
            return_weights = 0.0
            for target, weight in self.weights.items():
                if 'return' in target.lower():
                    return_score += weight * pred.get(target, 0.0)
                    return_weights += weight

            # 风险评分（基于回撤）
            risk_score = 0.0
            risk_weights = 0.0
            for target, weight in self.weights.items():
                if 'drawdown' in target.lower():
                    risk_score += abs(weight) * (1.0 - pred.get(target, 0.5))
                    risk_weights += abs(weight)

            # 归一化
            if return_weights > 0:
                return_score /= return_weights
            if risk_weights > 0:
                risk_score /= risk_weights

            # 综合评分（考虑风险调整）
            # 风险调整后的评分 = 收益评分 - risk_aversion * 风险评分
            adjusted_score = return_score - risk_aversion * risk_score

            stock_scores.append({
                'stock_code': stock_code,
                'return_score': return_score,
                'risk_score': risk_score,
                'adjusted_score': adjusted_score,
                'predictions': pred,
                'original_rank': i + 1
            })

        # 按调整后评分排序
        stock_scores.sort(key=lambda x: x['adjusted_score'], reverse=True)

        # 选择top_n
        selected_stocks = stock_scores[:self.top_n]

        if not selected_stocks:
            return []

        # 基于调整后评分的权重分配
        total_score = sum(stock['adjusted_score'] for stock in selected_stocks)

        # 创建投资组合
        portfolio = []
        for i, stock in enumerate(selected_stocks, 1):
            if total_score > 0:
                weight = stock['adjusted_score'] / total_score
            else:
                weight = 1.0 / len(selected_stocks)

            portfolio.append({
                'rank': i,
                'stock_code': stock['stock_code'],
                'weight': weight,
                'return_score': stock['return_score'],
                'risk_score': stock['risk_score'],
                'adjusted_score': stock['adjusted_score'],
                'original_rank': stock['original_rank'],
                'predictions': stock['predictions']
            })

        return portfolio

    def sector_diversified_portfolio(self,
                                     predictions_list: List[Dict[str, float]],
                                     sectors_list: List[List[int]],
                                     stock_codes: List[str] = None,
                                     max_per_sector: int = 2) -> List[Dict[str, Any]]:
        """
        行业分散的投资组合优化

        Args:
            predictions_list: 预测结果列表
            sectors_list: 行业列表
            stock_codes: 股票代码列表
            max_per_sector: 每个行业最大股票数

        Returns:
            投资组合推荐列表
        """
        if not predictions_list:
            return []

        # 计算综合评分
        stock_scores = []
        for i, (pred, sectors) in enumerate(zip(predictions_list, sectors_list)):
            stock_code = stock_codes[i] if stock_codes else f'STOCK_{i + 1:04d}'
            score = self.compute_composite_score(pred)

            # 获取主要行业（假设第一个行业为主行业）
            main_sector = sectors[0] if sectors else -1

            stock_scores.append({
                'stock_code': stock_code,
                'score': score,
                'main_sector': main_sector,
                'sectors': sectors,
                'predictions': pred,
                'original_rank': i + 1
            })

        # 按评分排序
        stock_scores.sort(key=lambda x: x['score'], reverse=True)

        # 行业分散选择
        selected_stocks = []
        sector_count = {}

        for stock in stock_scores:
            if len(selected_stocks) >= self.top_n:
                break

            main_sector = stock['main_sector']

            # 检查行业配额
            if main_sector in sector_count:
                if sector_count[main_sector] >= max_per_sector:
                    continue

            # 添加到投资组合
            selected_stocks.append(stock)

            # 更新行业计数
            if main_sector not in sector_count:
                sector_count[main_sector] = 0
            sector_count[main_sector] += 1

        if not selected_stocks:
            return []

        # 计算权重（基于评分）
        total_score = sum(stock['score'] for stock in selected_stocks)

        # 创建投资组合
        portfolio = []
        for i, stock in enumerate(selected_stocks, 1):
            if total_score > 0:
                weight = stock['score'] / total_score
            else:
                weight = 1.0 / len(selected_stocks)

            portfolio.append({
                'rank': i,
                'stock_code': stock['stock_code'],
                'weight': weight,
                'score': stock['score'],
                'main_sector': stock['main_sector'],
                'sectors': stock['sectors'],
                'original_rank': stock['original_rank'],
                'predictions': stock['predictions']
            })

        # 打印行业分布
        sector_distribution = {}
        for item in portfolio:
            sector = item['main_sector']
            sector_distribution[sector] = sector_distribution.get(sector, 0) + 1

        print(f"行业分布: {sector_distribution}")

        return portfolio

    def optimize_portfolio(self,
                           predictions_list: List[Dict[str, float]],
                           stock_codes: List[str] = None,
                           sectors_list: List[List[int]] = None,
                           strategy: str = 'simple',
                           **kwargs) -> List[Dict[str, Any]]:
        """
        投资组合优化主函数

        Args:
            predictions_list: 预测结果列表
            stock_codes: 股票代码列表
            sectors_list: 行业列表
            strategy: 优化策略（'simple', 'risk_adjusted', 'sector_diversified'）
            **kwargs: 策略特定参数

        Returns:
            投资组合推荐列表
        """
        if strategy == 'simple':
            return self.simple_portfolio_optimization(predictions_list, stock_codes)

        elif strategy == 'risk_adjusted':
            risk_aversion = kwargs.get('risk_aversion', 0.5)
            return self.risk_adjusted_portfolio(
                predictions_list, stock_codes, risk_aversion
            )

        elif strategy == 'sector_diversified':
            if sectors_list is None:
                print("警告：行业分散策略需要sectors_list参数，回退到简单策略")
                return self.simple_portfolio_optimization(predictions_list, stock_codes)

            max_per_sector = kwargs.get('max_per_sector', 2)
            return self.sector_diversified_portfolio(
                predictions_list, sectors_list, stock_codes, max_per_sector
            )

        else:
            raise ValueError(f"未知的投资组合策略: {strategy}")

    def analyze_portfolio(self, portfolio: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        分析投资组合

        Args:
            portfolio: 投资组合列表

        Returns:
            分析结果字典
        """
        if not portfolio:
            return {}

        total_weight = sum(item['weight'] for item in portfolio)
        avg_score = np.mean([item.get('score', 0) for item in portfolio])
        avg_return = np.mean([item['predictions'].get('next_day_log_return', 0) for item in portfolio])
        avg_risk = np.mean([item['predictions'].get('max_drawdown', 0) for item in portfolio])

        # 计算夏普比率（简化版）
        returns = [item['predictions'].get('next_day_log_return', 0) for item in portfolio]
        weights = [item['weight'] for item in portfolio]

        portfolio_return = np.dot(returns, weights)
        portfolio_std = np.std(returns)

        if portfolio_std > 0:
            sharpe_ratio = portfolio_return / portfolio_std
        else:
            sharpe_ratio = 0

        analysis = {
            'portfolio_size': len(portfolio),
            'total_weight': total_weight,
            'average_score': float(avg_score),
            'average_return': float(avg_return),
            'average_risk': float(avg_risk),
            'portfolio_return': float(portfolio_return),
            'portfolio_std': float(portfolio_std),
            'sharpe_ratio': float(sharpe_ratio),
            'concentration': len(portfolio) / self.top_n,  # 集中度
            'analysis_time': datetime.now().isoformat()
        }

        return analysis

    def save_portfolio(self, portfolio: List[Dict[str, Any]],
                       analysis: Dict[str, Any],
                       output_path: str):
        """
        保存投资组合结果

        Args:
            portfolio: 投资组合列表
            analysis: 分析结果
            output_path: 输出文件路径
        """
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # 准备保存的数据
        save_data = {
            'metadata': {
                'generation_time': datetime.now().isoformat(),
                'top_n': self.top_n,
                'strategy': 'simple'  # 可以根据实际情况调整
            },
            'analysis': analysis,
            'portfolio': portfolio
        }

        # 根据文件扩展名选择保存格式
        ext = os.path.splitext(output_path)[1].lower()

        if ext == '.json':
            # 转换numpy类型为Python类型
            def convert_to_serializable(obj):
                if isinstance(obj, (np.float32, np.float64)):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                else:
                    return obj

            serializable_data = convert_to_serializable(save_data)

            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(serializable_data, f, ensure_ascii=False, indent=2)

        elif ext == '.csv':
            # 提取投资组合表格
            portfolio_df = pd.DataFrame([
                {
                    'rank': item['rank'],
                    'stock_code': item['stock_code'],
                    'weight': item['weight'],
                    'score': item.get('score', 0),
                    'next_day_return': item['predictions'].get('next_day_log_return', 0),
                    'max_drawdown': item['predictions'].get('max_drawdown', 0)
                }
                for item in portfolio
            ])

            portfolio_df.to_csv(output_path, index=False, encoding='utf-8')

        else:
            raise ValueError(f"不支持的输出格式: {ext}")

        print(f"投资组合结果已保存到: {output_path}")


def load_predictions(input_path: str) -> Tuple[List[Dict], List[str], List[List[int]]]:
    """
    加载预测结果

    Args:
        input_path: 输入文件路径

    Returns:
        (预测结果列表, 股票代码列表, 行业列表)
    """
    ext = os.path.splitext(input_path)[1].lower()

    if ext == '.json':
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 尝试不同的数据格式
        if isinstance(data, dict) and 'portfolio' in data:
            # 完整的投资组合文件
            portfolio = data['portfolio']
            predictions = [item['predictions'] for item in portfolio]
            stock_codes = [item['stock_code'] for item in portfolio]
            sectors_list = [item.get('sectors', []) for item in portfolio]

        elif isinstance(data, list) and len(data) > 0:
            # 预测结果列表
            predictions = []
            stock_codes = []
            sectors_list = []

            for item in data:
                if isinstance(item, dict):
                    # 提取预测结果
                    pred = {}
                    for key in ['intraday_buy_timing', 'next_day_log_return',
                                'mid_long_log_return', 'max_drawdown',
                                'sector_strength', 'excess_log_return_over_sectors',
                                'market_positive_log_return_ratio_2d']:
                        if key in item:
                            pred[key] = item[key]
                        elif f'pred_{key}' in item:
                            pred[key] = item[f'pred_{key}']

                    if pred:
                        predictions.append(pred)
                        stock_codes.append(item.get('stock_code', item.get('code', '')))
                        sectors_list.append(item.get('sectors', []))

        else:
            raise ValueError("无法解析JSON文件格式")

    elif ext == '.csv':
        df = pd.read_csv(input_path)

        predictions = []
        stock_codes = []
        sectors_list = []

        for _, row in df.iterrows():
            pred = {}
            for key in ['intraday_buy_timing', 'next_day_log_return',
                        'mid_long_log_return', 'max_drawdown',
                        'sector_strength', 'excess_log_return_over_sectors',
                        'market_positive_log_return_ratio_2d']:
                if key in row:
                    pred[key] = row[key]
                elif f'pred_{key}' in row:
                    pred[key] = row[f'pred_{key}']

            if pred:
                predictions.append(pred)
                stock_codes.append(row.get('stock_code', row.get('code', '')))

                # 尝试解析行业
                sectors = []
                if 'sectors' in row:
                    try:
                        if isinstance(row['sectors'], str):
                            sectors = json.loads(row['sectors'].replace("'", '"'))
                        else:
                            sectors = row['sectors']
                    except:
                        pass

                sectors_list.append(sectors)

    else:
        raise ValueError(f"不支持的文件格式: {ext}")

    return predictions, stock_codes, sectors_list


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='投资组合优化推理')
    parser.add_argument('--input', type=str, required=True,
                        help='输入文件路径（包含预测结果的JSON/CSV文件）')
    parser.add_argument('--config', type=str, default='conf/config.yaml',
                        help='配置文件路径')
    parser.add_argument('--output', type=str, default='portfolio.json',
                        help='输出文件路径')
    parser.add_argument('--top_n', type=int, default=10,
                        help='选择股票数量')
    parser.add_argument('--strategy', type=str, default='simple',
                        choices=['simple', 'risk_adjusted', 'sector_diversified'],
                        help='投资组合优化策略')
    parser.add_argument('--risk_aversion', type=float, default=0.5,
                        help='风险厌恶系数（仅对risk_adjusted策略有效）')
    parser.add_argument('--max_per_sector', type=int, default=2,
                        help='每个行业最大股票数（仅对sector_diversified策略有效）')

    args = parser.parse_args()

    # 初始化投资组合优化器
    optimizer = PortfolioOptimizer(
        config_path=args.config,
        top_n=args.top_n
    )

    print(f"输入文件: {args.input}")
    print(f"输出文件: {args.output}")
    print(f"优化策略: {args.strategy}")
    print(f"选择股票数: {args.top_n}")

    # 加载预测结果
    print(f"\n加载预测结果...")
    predictions_list, stock_codes, sectors_list = load_predictions(args.input)

    if not predictions_list:
        print("错误: 没有找到预测结果")
        return

    print(f"成功加载 {len(predictions_list)} 个股票的预测结果")

    # 执行投资组合优化
    print(f"\n执行投资组合优化...")

    if args.strategy == 'sector_diversified' and not sectors_list:
        print("警告: sector_diversified策略需要行业信息，回退到simple策略")
        args.strategy = 'simple'

    portfolio = optimizer.optimize_portfolio(
        predictions_list=predictions_list,
        stock_codes=stock_codes,
        sectors_list=sectors_list,
        strategy=args.strategy,
        risk_aversion=args.risk_aversion,
        max_per_sector=args.max_per_sector
    )

    if not portfolio:
        print("错误: 无法生成投资组合")
        return

    print(f"生成投资组合包含 {len(portfolio)} 个股票")

    # 分析投资组合
    print(f"\n分析投资组合...")
    analysis = optimizer.analyze_portfolio(portfolio)

    # 打印投资组合
    print(f"\n投资组合推荐:")
    for item in portfolio:
        print(f"\n第{item['rank']}名: {item['stock_code']}")
        print(f"  权重: {item['weight']:.4f}")
        print(f"  评分: {item.get('score', 0):.4f}")

        # 显示关键预测指标
        key_targets = ['next_day_log_return', 'mid_long_log_return', 'max_drawdown']
        for target in key_targets:
            if target in item['predictions']:
                print(f"  {target}: {item['predictions'][target]:.6f}")

    # 打印分析结果
    print(f"\n投资组合分析:")
    for key, value in analysis.items():
        if key not in ['analysis_time', 'portfolio_size']:
            print(f"  {key}: {value:.4f}")

    # 保存结果
    optimizer.save_portfolio(portfolio, analysis, args.output)

    print("\n投资组合优化完成")


if __name__ == "__main__":
    main()