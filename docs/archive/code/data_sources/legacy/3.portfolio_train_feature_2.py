# coding=utf8

"""
组合优化训练样本生成器 - 增强版
为深度强化学习准备丰富特征的多时间步长样本
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any, Union
import random
from collections import defaultdict, deque
import logging
import glob
import pickle
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum


class FeatureType(Enum):
    """特征类型枚举"""
    NUMERIC = "numeric"
    TARGET = "target"
    TECHNICAL = "technical"
    INDUSTRY = "industry"
    DERIVED = "derived"
    MARKET = "market"
    TEMPORAL = "temporal"


@dataclass
class PortfolioSample:
    """投资组合样本数据结构"""
    date: str
    stock_codes: List[str]

    # 状态特征
    stock_features: np.ndarray  # [n_stocks, n_features_per_stock]
    market_features: np.ndarray  # [n_market_features]
    industry_features: np.ndarray  # [n_industries]
    temporal_features: np.ndarray  # [n_timesteps, n_temporal_features]

    # 动作和奖励
    optimal_weights: np.ndarray  # [n_stocks]
    composite_scores: np.ndarray  # [n_stocks]

    # 可选字段放在最后
    realized_returns: Optional[np.ndarray] = None  # [n_stocks]
    metadata: Dict[str, Any] = field(default_factory=dict)


class EnhancedPortfolioTrainingSampleGenerator:
    """增强版组合优化训练样本生成器"""

    def __init__(
            self,
            feature_dir: str,
            num_combinations_per_day: int = 100,
            top_n: int = 10,
            history_window: int = 5,  # 历史窗口大小
            prediction_window: int = 1,  # 预测窗口
            use_technical_indicators: bool = True,
            use_market_indicators: bool = True,
            use_industry_embeddings: bool = True
    ):
        """
        初始化增强版生成器

        Args:
            feature_dir: 特征数据目录
            num_combinations_per_day: 每天构建的组合数量
            top_n: 每个组合的股票数量
            history_window: 历史窗口大小
            prediction_window: 预测窗口
            use_technical_indicators: 是否使用技术指标
            use_market_indicators: 是否使用市场指标
            use_industry_embeddings: 是否使用行业嵌入
        """
        self.feature_dir = Path(feature_dir)
        self.M = num_combinations_per_day
        self.top_n = top_n
        self.history_window = history_window
        self.prediction_window = prediction_window

        # 特征配置
        self.use_technical_indicators = use_technical_indicators
        self.use_market_indicators = use_market_indicators
        self.use_industry_embeddings = use_industry_embeddings

        # 配置日志
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.feature_dir / 'portfolio_generation.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

        # 目标列（从原始数据）
        self.target_columns = [
            'intraday_buy_timing',
            'next_day_log_return',
            'mid_long_log_return',
            'max_drawdown',
            'sector_strength',
            'excess_log_return_over_sectors',
            'market_positive_log_return_ratio_2d'
        ]

        # 基础特征列
        self.base_feature_columns = [
            'last_price', 'price_mean', 'volume_total',
            'log_return_mean', 'log_return_std', 'log_return_skew',
            'log_return_kurtosis', 'log_return_range', 'log_return_positive_ratio',
            'volatility', 'price_range', 'price_range_ratio',
            'total_mv', 'circ_mv'
        ]

        # 技术指标（如果可用）
        if self.use_technical_indicators:
            self.technical_indicators = [
                'rsi', 'macd', 'bollinger_upper', 'bollinger_lower',
                'atr', 'obv', 'cci', 'stochastic_k', 'stochastic_d'
            ]
        else:
            self.technical_indicators = []

        # 市场指标
        if self.use_market_indicators:
            self.market_indicators = [
                'market_return', 'market_volatility', 'market_volume',
                'advance_decline_ratio', 'vix', 'risk_free_rate'
            ]
        else:
            self.market_indicators = []

        # 缓存
        self.date_data_cache = {}
        self.historical_cache = defaultdict(lambda: deque(maxlen=history_window))

        # 行业映射
        self.industry_mapping = {}
        self.initialize_industry_mapping()

        # 交易日历
        self.trading_dates = []
        self.initialize_trading_calendar()

        # 特征维度统计
        self.feature_dimensions = {}

        self.logger.info(f"初始化增强版组合优化样本生成器")
        self.logger.info(f"参数: M={self.M}, top_n={self.top_n}, history_window={self.history_window}")
        self.logger.info(f"特征配置: 技术指标={self.use_technical_indicators}, "
                         f"市场指标={self.use_market_indicators}, 行业嵌入={self.use_industry_embeddings}")

    def initialize_trading_calendar(self):
        """初始化交易日历"""
        self.logger.info("初始化交易日历...")

        # 从特征数据文件获取所有日期
        file_pattern = str(self.feature_dir / "train_targets_*.jsonl")
        feature_files = glob.glob(file_pattern)

        for file_path in feature_files:
            try:
                filename = Path(file_path).name
                date_str = filename.replace("train_targets_", "").replace(".jsonl", "")

                if len(date_str) == 8 and date_str.isdigit():
                    self.trading_dates.append(date_str)
            except Exception as e:
                self.logger.warning(f"解析文件名 {filename} 时出错: {e}")

        self.trading_dates = sorted(set(self.trading_dates))
        self.logger.info(f"加载了 {len(self.trading_dates)} 个交易日")

    def initialize_industry_mapping(self):
        """初始化行业映射"""
        # 这里可以根据实际行业分类系统初始化
        # 例如：申万一级行业、中信行业等
        common_industries = [
            '银行', '非银金融', '房地产', '医药生物', '食品饮料',
            '电子', '计算机', '通信', '传媒', '机械设备',
            '电力设备', '国防军工', '汽车', '基础化工', '石油石化',
            '有色金属', '钢铁', '煤炭', '建筑材料', '建筑装饰',
            '交通运输', '农林牧渔', '商贸零售', '社会服务', '美容护理',
            '家用电器', '轻工制造', '纺织服饰', '公用事业', '环保'
        ]

        for idx, industry in enumerate(common_industries):
            self.industry_mapping[industry] = idx

        self.logger.info(f"初始化行业映射: {len(self.industry_mapping)} 个行业")

    def load_daily_data(self, date_str: str) -> Dict:
        """加载单日数据"""
        if date_str in self.date_data_cache:
            return self.date_data_cache[date_str]

        file_path = self.feature_dir / f"train_targets_{date_str}.jsonl"
        if not file_path.exists():
            self.logger.warning(f"数据文件不存在: {file_path}")
            return {}

        daily_data = {}

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue

                try:
                    sample = json.loads(line.strip())
                    stock_code = sample.get('stock_code')

                    if not stock_code:
                        continue

                    # 提取特征
                    features = self.extract_features(sample, date_str)

                    # 更新历史缓存
                    self.historical_cache[stock_code].append(features)

                    daily_data[stock_code] = {
                        'features': features,
                        'date': date_str,
                        'raw_sample': sample
                    }

                except Exception as e:
                    self.logger.error(f"解析股票数据失败: {e}")
                    continue

        self.date_data_cache[date_str] = daily_data
        self.logger.debug(f"加载日期 {date_str} 数据: {len(daily_data)} 只股票")

        return daily_data

    def extract_features(self, sample: Dict, date_str: str) -> Dict:
        """从原始样本中提取增强特征"""
        features = {}

        # 基础特征
        raw_features = sample.get('features', {})
        raw_targets = sample.get('targets', {})

        # 数值特征
        numeric_features = []
        for col in self.base_feature_columns:
            value = raw_features.get(col, 0.0)
            if isinstance(value, (int, float)):
                numeric_features.append(float(value))
            else:
                numeric_features.append(0.0)

        # 目标特征
        target_features = []
        for col in self.target_columns:
            value = raw_targets.get(col, 0.0)
            if isinstance(value, (int, float)):
                target_features.append(float(value))
            else:
                target_features.append(0.0)

        # 技术指标（从特征中提取或计算）
        technical_features = []
        if self.use_technical_indicators:
            for indicator in self.technical_indicators:
                value = raw_features.get(indicator, 0.0)
                if isinstance(value, (int, float)):
                    technical_features.append(float(value))
                else:
                    technical_features.append(0.0)

        # 行业特征
        industry_features = []
        if self.use_industry_embeddings:
            sectors = raw_features.get('sectors', [])
            if isinstance(sectors, list):
                # 多热编码行业
                industry_vector = np.zeros(len(self.industry_mapping), dtype=np.float32)
                for sector in sectors:
                    if sector in self.industry_mapping:
                        industry_vector[self.industry_mapping[sector]] = 1.0
                industry_features = industry_vector.tolist()
            else:
                industry_features = [0.0] * len(self.industry_mapping)

        # 组合所有特征
        features['numeric'] = np.array(numeric_features, dtype=np.float32)
        features['targets'] = np.array(target_features, dtype=np.float32)
        features['technical'] = np.array(technical_features, dtype=np.float32)
        features['industry'] = np.array(industry_features, dtype=np.float32)

        # 计算衍生特征
        features['derived'] = self.calculate_derived_features(
            numeric_features, target_features, technical_features
        )

        return features

    def calculate_derived_features(self, numeric, targets, technical):
        """计算衍生特征"""
        derived = []

        # 市值特征
        if len(numeric) >= 14:
            total_mv = max(numeric[12], 1e-6)  # total_mv
            circ_mv = max(numeric[13], 1e-6)  # circ_mv
            derived.extend([
                np.log(total_mv + 1),  # 对数市值
                circ_mv / total_mv if total_mv > 0 else 0.0,  # 流通比例
            ])

        # 波动率调整收益
        if len(targets) > 1 and len(numeric) > 4:
            next_day_return = targets[1]  # next_day_log_return
            volatility = max(numeric[9], 0.01)  # volatility
            derived.append(next_day_return / volatility if volatility > 0 else 0.0)  # 夏普比率类似

        # 动量特征
        if len(technical) > 3:
            # 如果有技术指标，计算动量
            rsi = technical[0] if len(technical) > 0 else 50
            macd = technical[1] if len(technical) > 1 else 0
            derived.extend([rsi, macd])

        # 确保至少有一定数量的特征
        while len(derived) < 4:
            derived.append(0.0)

        return np.array(derived[:4], dtype=np.float32)  # 固定取前4个

    def build_market_features(self, date_str: str, selected_stocks: List[str]) -> np.ndarray:
        """构建市场特征"""
        market_features = []
        daily_data = self.load_daily_data(date_str)

        if not daily_data:
            # 返回零向量
            return np.zeros(len(self.market_indicators), dtype=np.float32)

        # 获取所有股票数据
        all_stock_features = []
        for stock_code, data in daily_data.items():
            all_stock_features.append(data['features']['numeric'])

        if not all_stock_features:
            return np.zeros(len(self.market_indicators), dtype=np.float32)

        all_features = np.array(all_stock_features)

        # 计算市场指标
        # 1. 市场平均收益
        if all_features.shape[1] > 3:
            market_return = np.mean(all_features[:, 3])  # log_return_mean
            market_features.append(market_return)

        # 2. 市场波动率
        if all_features.shape[1] > 4:
            market_vol = np.mean(all_features[:, 9])  # volatility
            market_features.append(market_vol)

        # 3. 市场成交量
        if all_features.shape[1] > 2:
            market_volume = np.mean(all_features[:, 2])  # volume_total
            market_features.append(market_volume)

        # 4. 涨跌比（简化）
        if all_features.shape[1] > 8:
            positive_ratio = np.mean(all_features[:, 8])  # log_return_positive_ratio
            market_features.append(positive_ratio)

        # 5. 市值加权特征
        if all_features.shape[1] > 12:
            market_cap = all_features[:, 12]  # total_mv
            if np.sum(market_cap) > 0:
                cap_weighted_return = np.average(all_features[:, 3], weights=market_cap)
                market_features.append(cap_weighted_return)
            else:
                market_features.append(0.0)

        # 填充缺失指标
        while len(market_features) < len(self.market_indicators):
            market_features.append(0.0)

        return np.array(market_features[:len(self.market_indicators)], dtype=np.float32)

    def build_temporal_features(self, stock_codes: List[str], date_str: str) -> np.ndarray:
        """构建时间序列特征"""
        if self.history_window <= 1:
            # 返回一个占位符
            return np.zeros((1, 1), dtype=np.float32)

        # 获取历史日期
        if date_str not in self.trading_dates:
            self.logger.warning(f"日期 {date_str} 不在交易日历中")
            return np.zeros((1, len(stock_codes) * 9), dtype=np.float32)

        date_idx = self.trading_dates.index(date_str)
        start_idx = max(0, date_idx - self.history_window)
        historical_dates = self.trading_dates[start_idx:date_idx]

        temporal_features = []

        for hist_date in historical_dates:
            daily_data = self.load_daily_data(hist_date)
            if not daily_data:
                continue

            # 为每个股票提取历史特征
            day_features = []
            for stock_code in stock_codes:
                if stock_code in daily_data:
                    features = daily_data[stock_code]['features']
                    # 组合关键特征
                    key_features = np.concatenate([
                        features['numeric'][:5],  # 前5个基础特征
                        features['targets'][:2],  # 前2个目标
                        features['derived'][:2] if len(features['derived']) > 1 else [0, 0]  # 前2个衍生特征
                    ])
                    day_features.extend(key_features.tolist())
                else:
                    # 填充缺失值
                    day_features.extend([0.0] * 9)  # 5+2+2=9个特征

            if day_features:
                temporal_features.append(day_features)

        if not temporal_features:
            # 如果没有历史数据，创建零填充数组
            n_features_per_stock = 9  # 5+2+2
            temporal_features = [np.zeros(len(stock_codes) * n_features_per_stock).tolist()]

        # 确保维度一致
        temporal_array = np.array(temporal_features, dtype=np.float32)

        # 如果历史窗口不足，在前面填充零
        if temporal_array.shape[0] < self.history_window:
            padding = np.zeros((self.history_window - temporal_array.shape[0],
                                temporal_array.shape[1]), dtype=np.float32)
            temporal_array = np.vstack([padding, temporal_array])

        return temporal_array

    def calculate_optimal_weights(self, stock_codes: List[str], date_str: str,
                                  next_date_str: Optional[str] = None) -> np.ndarray:
        """计算最优权重"""
        daily_data = self.load_daily_data(date_str)

        # 方法1: 基于预测收益
        if not next_date_str:
            predicted_returns = []
            for stock_code in stock_codes:
                if stock_code in daily_data:
                    targets = daily_data[stock_code]['features']['targets']
                    if len(targets) > 1:
                        pred_return = float(targets[1])  # next_day_log_return
                    else:
                        pred_return = 0.0
                    predicted_returns.append(pred_return)
                else:
                    predicted_returns.append(0.0)

            returns = np.array(predicted_returns)

            # 添加风险调整
            risks = np.ones_like(returns)
            for i, stock_code in enumerate(stock_codes):
                if stock_code in daily_data:
                    features = daily_data[stock_code]['features']['numeric']
                    if len(features) > 9:
                        risks[i] = max(features[9], 0.01)  # volatility

            # 夏普比率类似物
            sharpe_like = returns / (risks + 1e-8)
            sharpe_like = np.clip(sharpe_like, -2, 2)

            # softmax
            exp_scores = np.exp(sharpe_like)
            weights = exp_scores / (np.sum(exp_scores) + 1e-8)

            return weights.astype(np.float32)

        # 方法2: 基于真实收益
        else:
            next_daily_data = self.load_daily_data(next_date_str)
            real_returns = []

            for stock_code in stock_codes:
                if stock_code in daily_data and stock_code in next_daily_data:
                    curr_features = daily_data[stock_code]['features']['numeric']
                    next_features = next_daily_data[stock_code]['features']['numeric']

                    if len(curr_features) > 0 and len(next_features) > 0:
                        curr_price = float(curr_features[0])  # last_price
                        next_price = float(next_features[0])

                        if curr_price > 0 and next_price > 0:
                            log_return = np.log(next_price / curr_price)
                            real_returns.append(log_return)
                        else:
                            real_returns.append(0.0)
                    else:
                        real_returns.append(0.0)
                else:
                    real_returns.append(0.0)

            returns = np.array(real_returns)

            # 简单的均值-方差优化
            mean_return = np.mean(returns)
            std_return = np.std(returns) + 1e-8

            # 计算信息比率类似物
            information_ratio = (returns - mean_return) / std_return

            # 转换为权重
            weights = np.maximum(information_ratio, 0)  # 只做多
            if np.sum(weights) > 0:
                weights = weights / np.sum(weights)
            else:
                weights = np.ones_like(weights) / len(weights)

            return weights.astype(np.float32)

    def create_portfolio_sample(self, date_str: str, stock_codes: List[str],
                                next_date_str: Optional[str] = None) -> PortfolioSample:
        """创建投资组合样本"""
        daily_data = self.load_daily_data(date_str)

        # 1. 股票特征
        stock_features = []
        composite_scores = []

        for stock_code in stock_codes:
            if stock_code in daily_data:
                features = daily_data[stock_code]['features']

                # 组合所有股票级特征
                stock_feature_vector = np.concatenate([
                    features['numeric'],
                    features['targets'],
                    features['technical'],
                    features['industry'],
                    features['derived']
                ])
                stock_features.append(stock_feature_vector)

                # 计算综合评分
                score = self.calculate_composite_score(features['targets'])
                composite_scores.append(score)
            else:
                # 股票不存在，计算特征维度并填充零
                if not self.feature_dimensions:
                    # 第一次遇到缺失，计算特征维度
                    if daily_data:
                        sample_features = next(iter(daily_data.values()))['features']
                        self.feature_dimensions['numeric'] = len(sample_features['numeric'])
                        self.feature_dimensions['targets'] = len(sample_features['targets'])
                        self.feature_dimensions['technical'] = len(sample_features['technical'])
                        self.feature_dimensions['industry'] = len(sample_features['industry'])
                        self.feature_dimensions['derived'] = len(sample_features['derived'])

                n_features = (
                        self.feature_dimensions.get('numeric', len(self.base_feature_columns)) +
                        self.feature_dimensions.get('targets', len(self.target_columns)) +
                        self.feature_dimensions.get('technical', len(self.technical_indicators)) +
                        self.feature_dimensions.get('industry', len(self.industry_mapping)) +
                        self.feature_dimensions.get('derived', 4)
                )
                stock_features.append(np.zeros(n_features, dtype=np.float32))
                composite_scores.append(0.0)

        stock_features = np.array(stock_features, dtype=np.float32)
        composite_scores = np.array(composite_scores, dtype=np.float32)

        # 2. 市场特征
        market_features = self.build_market_features(date_str, stock_codes)

        # 3. 行业特征（基于组合）
        industry_features = self.build_industry_features(stock_codes, daily_data)

        # 4. 时间序列特征
        temporal_features = self.build_temporal_features(stock_codes, date_str)

        # 5. 最优权重
        optimal_weights = self.calculate_optimal_weights(stock_codes, date_str, next_date_str)

        # 6. 真实收益（如果可用）
        realized_returns = None
        if next_date_str:
            realized_returns = self.calculate_realized_returns(stock_codes, date_str, next_date_str)

        # 7. 元数据
        metadata = {
            'num_stocks': self.top_n,
            'feature_dim_per_stock': stock_features.shape[1],
            'market_feature_dim': market_features.shape[0],
            'industry_feature_dim': industry_features.shape[0],
            'temporal_shape': temporal_features.shape,
            'generation_time': datetime.now().isoformat(),
            'date': date_str,
            'stock_codes': stock_codes
        }

        # 创建样本对象
        sample = PortfolioSample(
            date=date_str,
            stock_codes=stock_codes,
            stock_features=stock_features,
            market_features=market_features,
            industry_features=industry_features,
            temporal_features=temporal_features,
            optimal_weights=optimal_weights,
            composite_scores=composite_scores,
            realized_returns=realized_returns,
            metadata=metadata
        )

        return sample

    def calculate_composite_score(self, targets: np.ndarray) -> float:
        """计算股票综合评分"""
        if len(targets) < 7:
            return 0.0

        weights = [0.15, 0.15, 0.15, -0.15, 0.15, 0.15, 0.10]
        score = 0.0

        for i, (weight, target) in enumerate(zip(weights, targets[:7])):
            if i == 3:  # max_drawdown
                score += weight * (1 - target)  # 越小越好
            else:
                score += weight * target

        return float(score)

    def build_industry_features(self, stock_codes: List[str], daily_data: Dict) -> np.ndarray:
        """构建组合行业特征"""
        industry_weights = np.zeros(len(self.industry_mapping), dtype=np.float32)

        valid_stocks = 0
        for stock_code in stock_codes:
            if stock_code in daily_data:
                industry_vector = daily_data[stock_code]['features']['industry']
                industry_weights += industry_vector
                valid_stocks += 1

        # 归一化
        if valid_stocks > 0:
            industry_weights = industry_weights / valid_stocks

        return industry_weights

    def calculate_realized_returns(self, stock_codes: List[str],
                                   date_str: str, next_date_str: str) -> np.ndarray:
        """计算真实收益"""
        daily_data = self.load_daily_data(date_str)
        next_daily_data = self.load_daily_data(next_date_str)

        returns = np.zeros(len(stock_codes), dtype=np.float32)

        for i, stock_code in enumerate(stock_codes):
            if stock_code in daily_data and stock_code in next_daily_data:
                curr_price = daily_data[stock_code]['features']['numeric'][0]  # last_price
                next_price = next_daily_data[stock_code]['features']['numeric'][0]

                if curr_price > 0 and next_price > 0:
                    returns[i] = np.log(next_price / curr_price)

        return returns

    def generate_daily_samples(self, date_str: str) -> List[PortfolioSample]:
        """生成单日样本"""
        self.logger.info(f"生成日期 {date_str} 的投资组合样本")

        daily_data = self.load_daily_data(date_str)
        if len(daily_data) < self.top_n:
            self.logger.warning(f"日期 {date_str} 可用股票不足: {len(daily_data)} < {self.top_n}")
            return []

        # 获取次日日期
        next_date_str = None
        if date_str in self.trading_dates:
            idx = self.trading_dates.index(date_str)
            if idx + 1 < len(self.trading_dates):
                next_date_str = self.trading_dates[idx + 1]

        # 计算股票评分
        stock_scores = []
        for stock_code, data in daily_data.items():
            score = self.calculate_composite_score(data['features']['targets'])
            stock_scores.append((stock_code, score))

        stock_scores.sort(key=lambda x: x[1], reverse=True)
        top_stocks = [s[0] for s in stock_scores[:min(len(stock_scores), self.top_n * 3)]]

        samples = []

        # 生成多样化组合
        for i in range(self.M):
            # 多样化抽样策略
            if len(top_stocks) >= self.top_n:
                # 分层抽样：前30%高评分 + 随机选择
                n_top = max(1, int(self.top_n * 0.3))
                selected = top_stocks[:n_top]  # 高评分股票

                # 从剩余中随机选择
                remaining = top_stocks[n_top:]
                if remaining and len(selected) < self.top_n:
                    n_needed = self.top_n - len(selected)
                    if len(remaining) >= n_needed:
                        additional = random.sample(remaining, n_needed)
                        selected.extend(additional)

                # 如果还不够，从所有股票中随机选择
                if len(selected) < self.top_n:
                    all_stocks = list(daily_data.keys())
                    n_needed = self.top_n - len(selected)
                    if len(all_stocks) >= n_needed:
                        additional = random.sample(all_stocks, n_needed)
                        selected.extend(additional)
            else:
                # 直接使用所有股票
                selected = top_stocks.copy()

            # 确保股票数量正确
            if len(selected) != self.top_n:
                continue

            # 创建样本
            try:
                sample = self.create_portfolio_sample(date_str, selected, next_date_str)
                samples.append(sample)
            except Exception as e:
                self.logger.error(f"创建样本失败: {e}")
                continue

        self.logger.info(f"日期 {date_str} 生成完成: {len(samples)} 个样本")
        return samples

    def save_samples(self, samples: List[PortfolioSample], output_dir: Path):
        """保存样本到目录"""
        output_dir.mkdir(parents=True, exist_ok=True)

        if not samples:
            self.logger.warning("没有样本可保存")
            return

        # 1. 保存为numpy压缩格式（适合训练）
        npz_data = {
            'stock_features': np.stack([s.stock_features for s in samples]),
            'market_features': np.stack([s.market_features for s in samples]),
            'industry_features': np.stack([s.industry_features for s in samples]),
            'temporal_features': np.stack([s.temporal_features for s in samples]),
            'optimal_weights': np.stack([s.optimal_weights for s in samples]),
            'composite_scores': np.stack([s.composite_scores for s in samples]),
            'dates': np.array([s.date for s in samples], dtype=object),
            'stock_codes': np.array([s.stock_codes for s in samples], dtype=object)
        }

        # 检查是否有realized_returns
        if samples[0].realized_returns is not None:
            npz_data['realized_returns'] = np.stack([s.realized_returns for s in samples])

        # 保存为压缩格式
        npz_path = output_dir / 'portfolio_samples.npz'
        np.savez_compressed(npz_path, **npz_data)

        # 2. 保存元数据
        metadata = {
            'num_samples': len(samples),
            'sample_dimensions': {
                'stock_features': npz_data['stock_features'].shape,
                'market_features': npz_data['market_features'].shape,
                'industry_features': npz_data['industry_features'].shape,
                'temporal_features': npz_data['temporal_features'].shape,
                'optimal_weights': npz_data['optimal_weights'].shape
            },
            'parameters': {
                'top_n': self.top_n,
                'history_window': self.history_window,
                'num_combinations_per_day': self.M,
                'use_technical_indicators': self.use_technical_indicators,
                'use_market_indicators': self.use_market_indicators,
                'use_industry_embeddings': self.use_industry_embeddings
            },
            'dates': npz_data['dates'].tolist(),
            'generation_time': datetime.now().isoformat(),
            'feature_descriptions': {
                'base_features': self.base_feature_columns,
                'target_features': self.target_columns,
                'technical_indicators': self.technical_indicators,
                'market_indicators': self.market_indicators,
                'industry_mapping': self.industry_mapping
            }
        }

        metadata_path = output_dir / 'metadata.json'
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)

        # 3. 保存为pickle格式（便于调试）
        pickle_path = output_dir / 'samples.pkl'
        with open(pickle_path, 'wb') as f:
            pickle.dump(samples, f)

        # 4. 保存为JSON Lines格式（便于查看）
        jsonl_path = output_dir / 'samples.jsonl'
        with open(jsonl_path, 'w', encoding='utf-8') as f:
            for sample in samples:
                # 转换为可序列化的字典
                sample_dict = {
                    'date': sample.date,
                    'stock_codes': sample.stock_codes,
                    'stock_features_shape': sample.stock_features.shape,
                    'market_features': sample.market_features.tolist(),
                    'industry_features': sample.industry_features.tolist(),
                    'temporal_features_shape': sample.temporal_features.shape,
                    'optimal_weights': sample.optimal_weights.tolist(),
                    'composite_scores': sample.composite_scores.tolist(),
                    'metadata': sample.metadata
                }
                if sample.realized_returns is not None:
                    sample_dict['realized_returns'] = sample.realized_returns.tolist()

                f.write(json.dumps(sample_dict, ensure_ascii=False) + '\n')

        self.logger.info(f"保存样本到: {output_dir}")
        self.logger.info(f"样本形状: 股票特征={npz_data['stock_features'].shape}")
        self.logger.info(f"          市场特征={npz_data['market_features'].shape}")
        self.logger.info(f"          行业特征={npz_data['industry_features'].shape}")
        self.logger.info(f"          时间特征={npz_data['temporal_features'].shape}")
        self.logger.info(f"          权重={npz_data['optimal_weights'].shape}")

    def create_train_val_test_split(self, samples: List[PortfolioSample],
                                    train_ratio: float = 0.7,
                                    val_ratio: float = 0.15) -> Dict[str, Any]:
        """创建训练/验证/测试集划分"""
        # 按日期分组
        date_to_samples = defaultdict(list)
        for sample in samples:
            date_to_samples[sample.date].append(sample)

        sorted_dates = sorted(date_to_samples.keys())

        # 按时间划分
        n_dates = len(sorted_dates)
        train_end = int(n_dates * train_ratio)
        val_end = train_end + int(n_dates * val_ratio)

        train_dates = sorted_dates[:train_end]
        val_dates = sorted_dates[train_end:val_end]
        test_dates = sorted_dates[val_end:]

        # 收集样本
        def collect_samples(dates_list):
            collected = []
            for date in dates_list:
                collected.extend(date_to_samples[date])
            return collected

        train_samples = collect_samples(train_dates)
        val_samples = collect_samples(val_dates)
        test_samples = collect_samples(test_dates)

        self.logger.info(f"数据集划分:")
        self.logger.info(f"  训练集: {len(train_samples)} 样本 ({len(train_dates)} 天)")
        self.logger.info(f"  验证集: {len(val_samples)} 样本 ({len(val_dates)} 天)")
        self.logger.info(f"  测试集: {len(test_samples)} 样本 ({len(test_dates)} 天)")

        return {
            'train': train_samples,
            'val': val_samples,
            'test': test_samples,
            'metadata': {
                'train_dates': train_dates,
                'val_dates': val_dates,
                'test_dates': test_dates
            }
        }


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='生成增强版组合优化训练样本')
    parser.add_argument('--feature_dir', type=str, required=True,
                        help='特征数据目录')
    parser.add_argument('--output_dir', type=str, default='./portfolio_enhanced_data',
                        help='输出目录')
    parser.add_argument('--start_date', type=str, default='20240101',
                        help='开始日期')
    parser.add_argument('--end_date', type=str, default='20241231',
                        help='结束日期')
    parser.add_argument('--M', type=int, default=20,
                        help='每天生成组合数量')
    parser.add_argument('--top_n', type=int, default=5,
                        help='每个组合股票数量')
    parser.add_argument('--history_window', type=int, default=3,
                        help='历史窗口大小')
    parser.add_argument('--test_mode', action='store_true',
                        help='测试模式，只处理少量数据')

    args = parser.parse_args()

    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 创建生成器
    generator = EnhancedPortfolioTrainingSampleGenerator(
        feature_dir=args.feature_dir,
        num_combinations_per_day=args.M,
        top_n=args.top_n,
        history_window=args.history_window,
        use_technical_indicators=True,
        use_market_indicators=True,
        use_industry_embeddings=True
    )

    # 筛选日期
    target_dates = [d for d in generator.trading_dates
                    if args.start_date <= d <= args.end_date]

    if not target_dates:
        logging.error(f"没有找到指定日期范围内的数据: {args.start_date} 到 {args.end_date}")
        return

    # 测试模式下只处理前5天
    if args.test_mode:
        target_dates = target_dates[:5]
        logging.info(f"测试模式: 只处理前 {len(target_dates)} 天")

    # 生成样本
    all_samples = []
    for date_str in target_dates:
        try:
            daily_samples = generator.generate_daily_samples(date_str)
            all_samples.extend(daily_samples)
            logging.info(f"日期 {date_str}: 生成 {len(daily_samples)} 样本，累计 {len(all_samples)}")

            # 每处理5天保存一次中间结果
            if len(all_samples) > 0 and len(all_samples) % (args.M * 5) == 0:
                checkpoint_dir = output_dir / f"checkpoint_{date_str}"
                generator.save_samples(all_samples, checkpoint_dir)
                logging.info(f"保存检查点到: {checkpoint_dir}")

        except Exception as e:
            logging.error(f"处理日期 {date_str} 时出错: {e}", exc_info=True)

    if not all_samples:
        logging.error("没有生成任何样本")
        return

    # 保存完整样本
    generator.save_samples(all_samples, output_dir)

    # 创建并保存划分
    split = generator.create_train_val_test_split(all_samples)

    for split_name, split_samples in [('train', split['train']),
                                      ('val', split['val']),
                                      ('test', split['test'])]:
        if split_samples:
            split_dir = output_dir / split_name
            generator.save_samples(split_samples, split_dir)

    logging.info("样本生成完成！")
    logging.info(f"总样本数: {len(all_samples)}")
    logging.info(f"输出目录: {output_dir}")


if __name__ == '__main__':
    # 测试运行
    if len(sys.argv) == 1:
        # 设置默认参数用于测试
        sys.argv = [
            'portfolio_enhanced.py',
            '--feature_dir', 'D:/tool/dataset/source_data/train_data',
            '--output_dir', 'D:/tool/dataset/source_data/portfolio_enhanced',
            '--start_date', '20240101',
            '--end_date', '20240105',  # 只处理5天用于测试
            '--M', '10',  # 每天10个组合
            '--top_n', '5',  # 每个组合5个股票
            '--history_window', '3',
            '--test_mode'
        ]

    try:
        main()
    except Exception as e:
        logging.error(f"程序执行出错: {e}", exc_info=True)
        sys.exit(1)