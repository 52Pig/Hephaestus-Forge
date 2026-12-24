# coding=utf8

"""
组合优化训练样本生成器
"""
import os, sys
import json
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
import random
from collections import defaultdict
import logging
import glob
from dateutil.parser import parse


class PortfolioTrainingSampleGenerator:
    """组合优化训练样本生成器"""

    def __init__(self,
                 feature_dir: str,
                 num_combinations_per_day: int = 100,  # M值，每天构建多少个组合
                 top_n: int = 10,  # 每个组合的股票数量
                 state_dim: int = 75  # 状态维度：7*top_n+5
                 ):
        """
        初始化

        Args:
            feature_dir: 特征数据目录（来自多目标预测的数据）
            num_combinations_per_day: 每天构建的组合数量
            top_n: 每个组合的股票数量
            state_dim: 状态维度
        """
        self.feature_dir = feature_dir
        self.M = num_combinations_per_day
        self.top_n = top_n
        self.state_dim = state_dim

        # 配置日志
        self.logger = logging.getLogger(__name__)

        # 目标列（7个预测目标）- 根据LowMemoryFeatureProcessor的输出
        self.target_columns = [
            'intraday_buy_timing',
            'next_day_log_return',
            'mid_long_log_return',
            'max_drawdown',
            'sector_strength',
            'excess_log_return_over_sectors',
            'market_positive_log_return_ratio_2d'
        ]

        # 数值特征列（根据LowMemoryFeatureProcessor的输出）
        self.feature_columns = [
            'last_price', 'price_mean', 'volume_total',
            'log_return_mean', 'log_return_std', 'log_return_skew',
            'log_return_kurtosis', 'log_return_range', 'log_return_positive_ratio',
            'volatility', 'price_range', 'price_range_ratio',
            'total_mv', 'circ_mv'  # 添加市值特征
        ]

        # 缓存数据
        self.date_data_cache = {}

        # 交易日历缓存
        self.trading_dates = []
        self._init_trading_calendar()

        self.logger.info(f"初始化组合优化样本生成器: M={self.M}, top_n={self.top_n}, state_dim={self.state_dim}")

    def _init_trading_calendar(self):
        """初始化交易日历"""
        self.logger.info("初始化交易日历...")

        # 从特征数据文件获取所有日期
        file_pattern = os.path.join(self.feature_dir, "train_targets_*.jsonl")
        feature_files = glob.glob(file_pattern)

        for file_path in feature_files:
            try:
                # 从文件名提取日期
                filename = os.path.basename(file_path)
                date_str = filename.replace("train_targets_", "").replace(".jsonl", "")

                # 验证日期格式
                if len(date_str) == 8 and date_str.isdigit():
                    self.trading_dates.append(date_str)
            except Exception as e:
                self.logger.warning(f"解析文件名 {filename} 时出错: {e}")

        # 排序日期
        self.trading_dates = sorted(set(self.trading_dates))
        self.logger.info(f"加载了 {len(self.trading_dates)} 个交易日")

    def get_next_trading_day(self, date_str: str, offset: int = 1) -> Optional[str]:
        """获取下一个交易日"""
        try:
            if date_str not in self.trading_dates:
                return None

            current_idx = self.trading_dates.index(date_str)
            next_idx = current_idx + offset

            if 0 <= next_idx < len(self.trading_dates):
                return self.trading_dates[next_idx]
            else:
                return None
        except Exception as e:
            self.logger.error(f"获取下一个交易日出错: {e}")
            return None

    def load_daily_data(self, date_str: str) -> Dict:
        """
        加载单日数据 - 修改为读取新的JSON格式

        Args:
            date_str: 日期字符串

        Returns:
            字典：{股票代码: {特征: 值, 目标: 值, 行业: 列表}}
        """
        if date_str in self.date_data_cache:
            return self.date_data_cache[date_str]

        file_path = os.path.join(self.feature_dir, f"train_targets_{date_str}.jsonl")
        if not os.path.exists(file_path):
            self.logger.warning(f"数据文件不存在: {file_path}")
            return {}

        daily_data = {}
        processed_count = 0

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue

                try:
                    sample = json.loads(line.strip())

                    # 验证样本格式
                    if 'stock_code' not in sample or 'targets' not in sample or 'features' not in sample:
                        self.logger.warning(f"样本格式不正确: {sample.keys()}")
                        continue

                    stock_code = sample['stock_code']

                    # 提取数值特征
                    features = sample.get('features', {})
                    numeric_features = []

                    for col in self.feature_columns:
                        if col in features:
                            value = features[col]
                            # 确保值是数值类型
                            if isinstance(value, (int, float)):
                                numeric_features.append(float(value))
                            else:
                                numeric_features.append(0.0)
                        else:
                            numeric_features.append(0.0)  # 默认值

                    # 提取目标值
                    targets = sample.get('targets', {})
                    target_values = []

                    for col in self.target_columns:
                        if col in targets:
                            value = targets[col]
                            if isinstance(value, (int, float)):
                                target_values.append(float(value))
                            else:
                                target_values.append(0.0)
                        else:
                            target_values.append(0.0)

                    # 提取行业信息
                    sectors = features.get('sectors', [])
                    if not isinstance(sectors, list):
                        sectors = []

                    daily_data[stock_code] = {
                        'numeric_features': np.array(numeric_features, dtype=np.float32),
                        'targets': np.array(target_values, dtype=np.float32),
                        'sectors': sectors,
                        'date': date_str,
                        'raw_sample': sample  # 保存原始样本用于调试
                    }

                    processed_count += 1

                except Exception as e:
                    self.logger.error(f"解析股票数据失败: {e}")
                    continue

        self.date_data_cache[date_str] = daily_data
        self.logger.info(f"加载日期 {date_str} 数据: {processed_count} 只股票")

        return daily_data

    def build_state_from_stocks(self, stock_codes: List[str], daily_data: Dict) -> np.ndarray:
        """
        从股票列表构建状态向量

        Args:
            stock_codes: 股票代码列表
            daily_data: 当日数据

        Returns:
            状态向量 [state_dim]
        """
        state_features = []

        # 确保有足够的股票
        if len(stock_codes) < self.top_n:
            # 补充缺失的股票
            stock_codes = stock_codes + [''] * (self.top_n - len(stock_codes))

        for stock_code in stock_codes:
            if not stock_code or stock_code not in daily_data:
                # 如果股票不存在，用零填充
                state_features.extend([0.0] * 7)
                continue

            stock_data = daily_data[stock_code]
            targets = stock_data['targets']

            # 添加7个预测指标
            for i in range(min(7, len(targets))):
                state_features.append(float(targets[i]))

            # 如果目标值不足7个，用零填充
            if len(targets) < 7:
                state_features.extend([0.0] * (7 - len(targets)))

        # 添加市场状态特征（使用前5个数值特征的平均值）
        market_features = np.zeros(5, dtype=np.float32)
        count = 0

        for stock_code in stock_codes:
            if stock_code and stock_code in daily_data:
                stock_data = daily_data[stock_code]
                features = stock_data['numeric_features']
                if len(features) >= 5:
                    market_features += features[:5]
                    count += 1

        if count > 0:
            market_features = market_features / count
        state_features.extend(market_features.tolist())

        # 确保状态维度正确
        if len(state_features) < self.state_dim:
            # 用零填充
            state_features.extend([0.0] * (self.state_dim - len(state_features)))
        elif len(state_features) > self.state_dim:
            # 截断
            state_features = state_features[:self.state_dim]

        return np.array(state_features, dtype=np.float32)

    def calculate_composite_score(self, targets: np.ndarray) -> float:
        """
        计算股票综合评分（用于选择股票）

        Args:
            targets: 7个目标值

        Returns:
            综合评分
        """
        if len(targets) < 7:
            return 0.0

        # 权重配置（可调整）
        weights = {
            'intraday_buy_timing': 0.15,
            'next_day_log_return': 0.15,
            'mid_long_log_return': 0.15,
            'max_drawdown': -0.15,  # 回撤越小越好，所以用负权重
            'sector_strength': 0.15,
            'excess_log_return_over_sectors': 0.15,
            'market_positive_log_return_ratio_2d': 0.10
        }

        score = 0.0
        for i, (key, weight) in enumerate(weights.items()):
            if i < len(targets):
                value = float(targets[i])
                if key == 'max_drawdown':
                    # max_drawdown是[0,1]，越小越好，所以用1-value
                    score += weight * (1 - value)
                else:
                    score += weight * value

        return score

    def calculate_optimal_weights(self, stock_codes: List[str],
                                  daily_data: Dict,
                                  next_day_data: Optional[Dict] = None) -> np.ndarray:
        """
        计算最优权重（用于debug和监督学习）

        Args:
            stock_codes: 股票列表
            daily_data: 当日数据
            next_day_data: 次日数据（用于计算真实收益）

        Returns:
            最优权重向量 [top_n]
        """
        # 方法1：基于预测收益计算权重
        if next_day_data is None:
            # 使用预测的次日收益
            predicted_returns = []
            for stock_code in stock_codes:
                if stock_code in daily_data:
                    # next_day_log_return是第1个目标（索引1）
                    targets = daily_data[stock_code]['targets']
                    if len(targets) > 1:
                        pred_return = float(targets[1])  # next_day_log_return
                    else:
                        pred_return = 0.0
                    predicted_returns.append(pred_return)
                else:
                    predicted_returns.append(0.0)

            # 使用softmax将预测收益转换为权重
            predicted_returns = np.array(predicted_returns)

            # 防止极端值
            predicted_returns = np.clip(predicted_returns, -3, 3)

            # softmax
            exp_returns = np.exp(predicted_returns)
            weights = exp_returns / (np.sum(exp_returns) + 1e-8)

            return weights

        # 方法2：使用真实次日收益计算最优权重
        else:
            # 计算每只股票的真实收益
            real_returns = []
            valid_stocks = []

            for stock_code in stock_codes:
                if (stock_code in daily_data and
                        stock_code in next_day_data):

                    # 获取当前价格和次日价格
                    # 从numeric_features中获取价格（第一个特征应该是last_price）
                    current_features = daily_data[stock_code]['numeric_features']
                    next_features = next_day_data[stock_code]['numeric_features']

                    if len(current_features) > 0 and len(next_features) > 0:
                        current_price = float(current_features[0])  # last_price
                        next_price = float(next_features[0])  # last_price of next day

                        if current_price > 0 and next_price > 0:
                            # 计算对数收益
                            log_return = np.log(next_price / current_price)
                            real_returns.append(log_return)
                            valid_stocks.append(stock_code)

            if not real_returns:
                # 如果没有有效数据，返回均匀权重
                return np.ones(self.top_n) / self.top_n

            # 使用均值-方差优化（简化版）
            mean_returns = np.array(real_returns)

            # 计算协方差矩阵（简化：假设独立）
            cov_matrix = np.diag(np.ones(len(mean_returns)) * 0.1)  # 简化

            # 优化权重（简化：使用均值归一化的权重）
            weights = mean_returns - np.min(mean_returns) + 0.01  # 确保非负
            weights = weights / (np.sum(weights) + 1e-8)

            # 扩展到原始维度
            full_weights = np.zeros(self.top_n)
            for i, stock_code in enumerate(stock_codes):
                if stock_code in valid_stocks:
                    idx = valid_stocks.index(stock_code)
                    full_weights[i] = weights[idx]
                else:
                    full_weights[i] = 0.0

            # 归一化
            if np.sum(full_weights) > 0:
                full_weights = full_weights / np.sum(full_weights)
            else:
                full_weights = np.ones(self.top_n) / self.top_n

            return full_weights

    def build_portfolio_sample(self,
                               date_str: str,
                               daily_data: Dict,
                               next_day_data: Optional[Dict] = None) -> Dict[str, Any]:
        """
        构建一个投资组合样本

        Args:
            date_str: 日期
            daily_data: 当日数据
            next_day_data: 次日数据

        Returns:
            投资组合样本
        """
        # 获取所有可用股票
        available_stocks = list(daily_data.keys())
        if len(available_stocks) < self.top_n:
            self.logger.warning(f"日期 {date_str} 可用股票不足: {len(available_stocks)} < {self.top_n}")
            return None

        # 计算每只股票的综合评分
        stock_scores = []
        for stock_code in available_stocks:
            stock_data = daily_data[stock_code]
            score = self.calculate_composite_score(stock_data['targets'])
            stock_scores.append((stock_code, score))

        # 按评分排序
        stock_scores.sort(key=lambda x: x[1], reverse=True)

        # 方法1：选择评分最高的股票
        top_stocks = [s[0] for s in stock_scores[:self.top_n]]

        # 方法2：随机抽样确保多样性（可选）
        # 这里我们使用评分加权的随机抽样
        scores = np.array([s[1] for s in stock_scores])
        scores = np.maximum(scores, 0)  # 确保非负
        scores = scores / (np.sum(scores) + 1e-8)

        # 随机选择，但权重由评分决定
        if len(available_stocks) > self.top_n * 2:
            try:
                selected_indices = np.random.choice(
                    len(available_stocks),
                    size=self.top_n,
                    replace=False,
                    p=scores[:len(available_stocks)] / np.sum(scores[:len(available_stocks)])
                )
                selected_stocks = [available_stocks[i] for i in selected_indices]
            except:
                selected_stocks = top_stocks
        else:
            selected_stocks = top_stocks

        # 构建状态
        state = self.build_state_from_stocks(selected_stocks, daily_data)

        # 计算最优权重（用于监督学习）
        optimal_weights = self.calculate_optimal_weights(
            selected_stocks, daily_data, next_day_data
        )

        # 计算综合评分
        composite_scores = []
        for stock_code in selected_stocks:
            if stock_code in daily_data:
                score = self.calculate_composite_score(daily_data[stock_code]['targets'])
                composite_scores.append(score)
            else:
                composite_scores.append(0.0)

        sample = {
            'date': date_str,
            'stock_codes': selected_stocks,
            'state': state.tolist(),  # 转换为列表便于JSON序列化
            'optimal_weights': optimal_weights.tolist(),
            'composite_scores': composite_scores,
            'metadata': {
                'num_stocks': self.top_n,
                'state_dim': self.state_dim,
                'sample_type': 'weighted_random'
            }
        }

        return sample

    def generate_daily_samples(self, date_str: str) -> List[Dict]:
        """
        生成单日的多个投资组合样本

        Args:
            date_str: 日期

        Returns:
            样本列表
        """
        self.logger.info(f"生成日期 {date_str} 的投资组合样本")

        # 加载当日数据
        daily_data = self.load_daily_data(date_str)
        if not daily_data:
            self.logger.warning(f"日期 {date_str} 无数据")
            return []

        # 加载次日数据（用于计算真实收益）
        next_date_str = self.get_next_trading_day(date_str, 1)
        next_day_data = None
        if next_date_str:
            next_day_data = self.load_daily_data(next_date_str)

        samples = []

        # 生成M个样本
        for i in range(self.M):
            sample = self.build_portfolio_sample(date_str, daily_data, next_day_data)
            if sample:
                samples.append(sample)

            # 进度日志
            if (i + 1) % 20 == 0:
                self.logger.debug(f"  已生成 {i + 1}/{self.M} 个样本")

        self.logger.info(f"日期 {date_str} 生成完成: {len(samples)} 个样本")

        return samples

    def generate_all_samples(self, start_date: str, end_date: str) -> Dict[str, Any]:
        """
        生成所有日期的投资组合样本

        Args:
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            包含所有样本的字典
        """
        all_samples = []
        dates_processed = []

        # 筛选指定日期范围内的交易日
        target_dates = [date for date in self.trading_dates if start_date <= date <= end_date]

        if not target_dates:
            self.logger.warning(f"在交易日历中未找到 {start_date} 到 {end_date} 的日期")
            return {'samples': [], 'metadata': {}}

        self.logger.info(f"处理日期范围: {start_date} 到 {end_date}, 共 {len(target_dates)} 天")

        # 逐日处理
        total_samples = 0
        for date_str in target_dates:
            try:
                daily_samples = self.generate_daily_samples(date_str)
                if daily_samples:
                    all_samples.extend(daily_samples)
                    dates_processed.append(date_str)
                    total_samples += len(daily_samples)

                    self.logger.info(f"累计样本: {total_samples}")

                    # 定期保存检查点
                    if len(dates_processed) % 10 == 0:
                        checkpoint_file = f"portfolio_samples_checkpoint_{date_str}.jsonl"
                        self.save_samples(all_samples, checkpoint_file)
                        self.logger.info(f"保存检查点: {checkpoint_file}")

            except Exception as e:
                self.logger.error(f"处理日期 {date_str} 时出错: {e}")
                continue

        # 整理结果
        result = {
            'samples': all_samples,
            'metadata': {
                'num_samples': len(all_samples),
                'num_dates': len(dates_processed),
                'dates_processed': dates_processed,
                'num_combinations_per_day': self.M,
                'top_n': self.top_n,
                'state_dim': self.state_dim,
                'generation_date': datetime.now().strftime('%Y%m%d_%H%M%S')
            }
        }

        return result

    def save_samples(self, samples: List[Dict], output_file: str):
        """
        保存样本到文件（JSON Lines格式）

        Args:
            samples: 样本列表
            output_file: 输出文件路径
        """
        with open(output_file, 'w', encoding='utf-8') as f:
            for sample in samples:
                f.write(json.dumps(sample, ensure_ascii=False) + '\n')

        self.logger.info(f"保存样本到: {output_file}, 共 {len(samples)} 个样本")

    def create_training_dataset(self,
                                samples: List[Dict],
                                train_ratio: float = 0.7,
                                val_ratio: float = 0.15,
                                test_ratio: float = 0.15) -> Dict[str, Any]:
        """
        创建训练/验证/测试数据集

        Args:
            samples: 所有样本
            train_ratio: 训练集比例
            val_ratio: 验证集比例
            test_ratio: 测试集比例

        Returns:
            划分后的数据集
        """
        if not samples:
            self.logger.warning("没有样本数据，无法创建数据集")
            return {}

        # 按日期分组
        date_samples = defaultdict(list)
        for sample in samples:
            date = sample.get('date', 'unknown')
            date_samples[date].append(sample)

        # 按日期排序
        sorted_dates = sorted(date_samples.keys())

        # 按时间划分（避免未来信息泄露）
        num_dates = len(sorted_dates)
        train_end = int(num_dates * train_ratio)
        val_end = train_end + int(num_dates * val_ratio)

        train_dates = sorted_dates[:train_end]
        val_dates = sorted_dates[train_end:val_end]
        test_dates = sorted_dates[val_end:]

        # 收集样本
        train_samples = []
        val_samples = []
        test_samples = []

        for date in train_dates:
            train_samples.extend(date_samples[date])

        for date in val_dates:
            val_samples.extend(date_samples[date])

        for date in test_dates:
            test_samples.extend(date_samples[date])

        self.logger.info(f"数据集划分:")
        self.logger.info(f"  训练集: {len(train_samples)} 样本 ({len(train_dates)} 天)")
        self.logger.info(f"  验证集: {len(val_samples)} 样本 ({len(val_dates)} 天)")
        self.logger.info(f"  测试集: {len(test_samples)} 样本 ({len(test_dates)} 天)")

        # 转换为numpy数组（便于训练）
        def prepare_data(sample_list):
            states = []
            optimal_weights = []

            for sample in sample_list:
                if 'state' in sample and 'optimal_weights' in sample:
                    states.append(sample['state'])
                    optimal_weights.append(sample['optimal_weights'])

            if not states:
                return {
                    'states': np.array([], dtype=np.float32),
                    'optimal_weights': np.array([], dtype=np.float32),
                    'samples': []
                }

            return {
                'states': np.array(states, dtype=np.float32),
                'optimal_weights': np.array(optimal_weights, dtype=np.float32),
                'samples': sample_list  # 保留原始样本信息
            }

        dataset = {
            'train': prepare_data(train_samples),
            'val': prepare_data(val_samples),
            'test': prepare_data(test_samples),
            'metadata': {
                'total_samples': len(samples),
                'train_size': len(train_samples),
                'val_size': len(val_samples),
                'test_size': len(test_samples),
                'state_dim': self.state_dim,
                'action_dim': self.top_n
            }
        }

        return dataset


def main():
    """主函数：生成组合优化训练样本"""
    import argparse

    parser = argparse.ArgumentParser(description='生成组合优化训练样本')
    parser.add_argument('--feature_dir', type=str, required=True,
                        help='特征数据目录（包含train_targets_*.jsonl文件）')
    parser.add_argument('--output_dir', type=str, default='./portfolio_training_data',
                        help='输出目录')
    parser.add_argument('--start_date', type=str, default='20200101',
                        help='开始日期')
    parser.add_argument('--end_date', type=str, default='20241231',
                        help='结束日期')
    parser.add_argument('--M', type=int, default=100,
                        help='每天生成多少个组合')
    parser.add_argument('--top_n', type=int, default=10,
                        help='每个组合的股票数量')

    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(args.output_dir, 'portfolio_sample_generation.log')),
            logging.StreamHandler()
        ]
    )

    # 计算状态维度
    state_dim = 7 * args.top_n + 5

    # 创建生成器
    generator = PortfolioTrainingSampleGenerator(
        feature_dir=args.feature_dir,
        num_combinations_per_day=args.M,
        top_n=args.top_n,
        state_dim=state_dim
    )

    # 生成样本
    result = generator.generate_all_samples(args.start_date, args.end_date)

    if not result['samples']:
        logging.error("没有生成任何样本，请检查输入数据和参数")
        return

    # 保存原始样本
    raw_output_file = os.path.join(args.output_dir, 'portfolio_samples_raw.jsonl')
    generator.save_samples(result['samples'], raw_output_file)

    # 创建训练数据集
    dataset = generator.create_training_dataset(result['samples'])

    # 保存训练数据集
    dataset_file = os.path.join(args.output_dir, 'portfolio_training_dataset.npz')
    np.savez_compressed(
        dataset_file,
        train_states=dataset['train']['states'],
        train_weights=dataset['train']['optimal_weights'],
        val_states=dataset['val']['states'],
        val_weights=dataset['val']['optimal_weights'],
        test_states=dataset['test']['states'],
        test_weights=dataset['test']['optimal_weights']
    )

    # 保存元数据
    metadata_file = os.path.join(args.output_dir, 'portfolio_dataset_metadata.json')
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(dataset['metadata'], f, ensure_ascii=False, indent=2)

    # 保存处理统计
    stats_file = os.path.join(args.output_dir, 'generation_stats.json')
    with open(stats_file, 'w', encoding='utf-8') as f:
        stats = {
            'total_samples': len(result['samples']),
            'num_dates': len(result['metadata']['dates_processed']),
            'M': args.M,
            'top_n': args.top_n,
            'state_dim': state_dim,
            'start_date': args.start_date,
            'end_date': args.end_date
        }
        json.dump(stats, f, ensure_ascii=False, indent=2)

    logging.info("组合优化训练样本生成完成!")
    logging.info(f"总样本数: {len(result['samples'])}")
    logging.info(f"数据集已保存到: {args.output_dir}")


if __name__ == '__main__':
    # 测试参数
    sys.argv = [
        'portfolio_train_feature.py',
        '--feature_dir', 'D:/tool/dataset/source_data/train_data',  # 修改为train_data目录
        '--output_dir', 'D:/tool/dataset/source_data/portfolio_train_data',
        '--start_date', '20240101',
        '--end_date', '20240110',
        '--M', '10',  # 减少数量以便快速测试
        '--top_n', '5'  # 减少股票数量
    ]

    try:
        main()
    except Exception as e:
        logging.error(f"程序执行出错: {e}", exc_info=True)