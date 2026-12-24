#coding=utf8
"""
数据预处理器 - 特征工程和数据增强
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import random
from dataclasses import dataclass


@dataclass
class FeatureConfig:
    """特征工程配置"""
    # 技术指标
    use_technical_indicators: bool = True
    technical_windows = [5, 10, 20, 60]

    # 统计特征
    use_statistical_features: bool = True
    stat_windows = [5, 10, 20]

    # 市场特征
    use_market_features: bool = True
    market_indicators = ['volume_ratio', 'price_position', 'volatility_ratio']

    # 时间特征
    use_time_features: bool = True
    time_features = ['day_of_week', 'month', 'quarter', 'is_month_end']


class DataPreprocessor:
    """数据预处理器"""

    def __init__(self, config: FeatureConfig):
        self.config = config

    def add_technical_indicators(self, prices: np.ndarray, volumes: np.ndarray = None) -> Dict[str, np.ndarray]:
        """
        添加技术指标

        Args:
            prices: 价格序列
            volumes: 成交量序列

        Returns:
            技术指标字典
        """
        indicators = {}

        # 移动平均
        for window in self.config.technical_windows:
            if len(prices) >= window:
                indicators[f'MA_{window}'] = np.convolve(prices, np.ones(window) / window, mode='valid')

        # RSI (相对强弱指数)
        if len(prices) >= 14:
            delta = np.diff(prices)
            gain = np.where(delta > 0, delta, 0)
            loss = np.where(delta < 0, -delta, 0)

            avg_gain = np.convolve(gain, np.ones(14) / 14, mode='valid')
            avg_loss = np.convolve(loss, np.ones(14) / 14, mode='valid')

            rs = avg_gain / (avg_loss + 1e-10)
            rsi = 100 - 100 / (1 + rs)
            indicators['RSI_14'] = rsi

        # 布林带
        if len(prices) >= 20:
            sma_20 = np.convolve(prices, np.ones(20) / 20, mode='valid')
            std_20 = np.array([np.std(prices[i - 20:i]) for i in range(20, len(prices) + 1)])

            upper_band = sma_20 + 2 * std_20
            lower_band = sma_20 - 2 * std_20

            indicators['BB_upper'] = upper_band
            indicators['BB_middle'] = sma_20
            indicators['BB_lower'] = lower_band
            indicators['BB_width'] = (upper_band - lower_band) / sma_20

        # MACD
        if len(prices) >= 26:
            ema_12 = self._calculate_ema(prices, 12)
            ema_26 = self._calculate_ema(prices, 26)
            macd_line = ema_12 - ema_26
            signal_line = self._calculate_ema(macd_line, 9)
            macd_hist = macd_line - signal_line

            indicators['MACD'] = macd_line
            indicators['MACD_signal'] = signal_line
            indicators['MACD_hist'] = macd_hist

        # 成交量指标
        if volumes is not None:
            if len(volumes) >= 20:
                volume_sma = np.convolve(volumes, np.ones(20) / 20, mode='valid')
                indicators['volume_sma_20'] = volume_sma
                indicators['volume_ratio'] = volumes[-1] / volume_sma[-1] if len(volume_sma) > 0 else 1.0

        return indicators

    def _calculate_ema(self, prices: np.ndarray, window: int) -> np.ndarray:
        """计算指数移动平均"""
        if len(prices) < window:
            return np.zeros_like(prices)

        ema = np.zeros_like(prices)
        multiplier = 2 / (window + 1)

        # 初始值为简单移动平均
        ema[window - 1] = np.mean(prices[:window])

        for i in range(window, len(prices)):
            ema[i] = (prices[i] - ema[i - 1]) * multiplier + ema[i - 1]

        return ema

    def add_statistical_features(self, returns: np.ndarray) -> Dict[str, float]:
        """
        添加统计特征

        Args:
            returns: 收益率序列

        Returns:
            统计特征字典
        """
        features = {}

        # 基本统计量
        features['return_mean'] = np.mean(returns)
        features['return_std'] = np.std(returns)
        features['return_skew'] = self._safe_skew(returns)
        features['return_kurtosis'] = self._safe_kurtosis(returns)

        # 风险指标
        features['sharpe_ratio'] = np.mean(returns) / (np.std(returns) + 1e-10) * np.sqrt(252)
        features['sortino_ratio'] = self._calculate_sortino_ratio(returns)

        # 极端值
        features['max_return'] = np.max(returns)
        features['min_return'] = np.min(returns)
        features['range_return'] = features['max_return'] - features['min_return']

        # 分位数
        for q in [0.05, 0.25, 0.5, 0.75, 0.95]:
            features[f'return_q{q}'] = np.percentile(returns, q * 100)

        # 自相关
        if len(returns) > 1:
            features['autocorr_1'] = np.corrcoef(returns[:-1], returns[1:])[0, 1]

        return features

    def _safe_skew(self, data: np.ndarray) -> float:
        """安全计算偏度"""
        if len(data) < 3 or np.std(data) == 0:
            return 0.0
        from scipy.stats import skew
        return skew(data)

    def _safe_kurtosis(self, data: np.ndarray) -> float:
        """安全计算峰度"""
        if len(data) < 4 or np.std(data) == 0:
            return 0.0
        from scipy.stats import kurtosis
        return kurtosis(data)

    def _calculate_sortino_ratio(self, returns: np.ndarray) -> float:
        """计算Sortino比率"""
        if len(returns) == 0 or np.std(returns) == 0:
            return 0.0

        mean_return = np.mean(returns)
        negative_returns = returns[returns < 0]

        if len(negative_returns) == 0:
            downside_std = 0.0
        else:
            downside_std = np.std(negative_returns)

        if downside_std == 0:
            return 0.0

        return mean_return / downside_std * np.sqrt(252)

    def add_market_features(self, stock_data: Dict, market_data: Dict) -> Dict[str, float]:
        """
        添加市场特征

        Args:
            stock_data: 个股数据
            market_data: 市场数据

        Returns:
            市场特征字典
        """
        features = {}

        # 相对强度
        if 'market_return' in market_data and 'stock_return' in stock_data:
            features['relative_strength'] = stock_data['stock_return'] - market_data['market_return']

        # 成交量比率
        if 'market_volume' in market_data and 'stock_volume' in stock_data:
            features['volume_ratio_to_market'] = stock_data['stock_volume'] / (market_data['market_volume'] + 1e-10)

        # Beta系数（简化的）
        if 'market_returns' in market_data and 'stock_returns' in stock_data:
            market_returns = np.array(market_data['market_returns'])
            stock_returns = np.array(stock_data['stock_returns'])

            if len(market_returns) > 1 and len(stock_returns) > 1:
                min_len = min(len(market_returns), len(stock_returns))
                cov_matrix = np.cov(stock_returns[:min_len], market_returns[:min_len])
                if cov_matrix[1, 1] > 0:
                    features['beta'] = cov_matrix[0, 1] / cov_matrix[1, 1]
                else:
                    features['beta'] = 1.0

        # 市场情绪
        if 'advance_decline_ratio' in market_data:
            features['advance_decline_ratio'] = market_data['advance_decline_ratio']

        if 'volatility_index' in market_data:
            features['vix'] = market_data['volatility_index']

        return features

    def add_time_features(self, date_str: str) -> Dict[str, float]:
        """
        添加时间特征

        Args:
            date_str: 日期字符串 (YYYYMMDD)

        Returns:
            时间特征字典
        """
        features = {}

        try:
            year = int(date_str[:4])
            month = int(date_str[4:6])
            day = int(date_str[6:8])

            # 星期几 (0=周一, 6=周日)
            import datetime
            date_obj = datetime.date(year, month, day)
            features['day_of_week'] = date_obj.weekday() / 6.0  # 归一化
            features['day_of_month'] = day / 31.0  # 归一化
            features['month'] = month / 12.0  # 归一化
            features['quarter'] = ((month - 1) // 3 + 1) / 4.0  # 归一化

            # 特殊日期
            features['is_month_end'] = 1.0 if day >= 28 else 0.0
            features['is_quarter_end'] = 1.0 if month in [3, 6, 9, 12] and day >= 28 else 0.0
            features['is_year_end'] = 1.0 if month == 12 and day >= 28 else 0.0

            # 月份的季节性
            features['season'] = ((month % 12 + 3) // 3) / 4.0  # 1-4季度

        except:
            # 如果日期解析失败，使用默认值
            features['day_of_week'] = 0.5
            features['day_of_month'] = 0.5
            features['month'] = 0.5
            features['quarter'] = 0.5
            features['is_month_end'] = 0.0
            features['is_quarter_end'] = 0.0
            features['is_year_end'] = 0.0
            features['season'] = 0.5

        return features

    def augment_data(self, features: np.ndarray, method: str = 'noise') -> np.ndarray:
        """
        数据增强

        Args:
            features: 原始特征
            method: 增强方法 ('noise', 'shuffle', 'mask')

        Returns:
            增强后的特征
        """
        if method == 'noise':
            # 添加高斯噪声
            noise = np.random.normal(0, 0.01, features.shape)
            return features + noise

        elif method == 'shuffle':
            # 随机打乱特征顺序
            shuffled = features.copy()
            np.random.shuffle(shuffled)
            return shuffled

        elif method == 'mask':
            # 随机mask部分特征
            masked = features.copy()
            mask_prob = 0.1
            mask = np.random.random(features.shape) < mask_prob
            masked[mask] = 0
            return masked

        else:
            return features

    def create_feature_pipeline(self, raw_data: Dict) -> Dict[str, Any]:
        """
        创建特征工程流水线

        Args:
            raw_data: 原始数据

        Returns:
            处理后的特征字典
        """
        processed_features = {}

        # 基本特征
        processed_features.update(raw_data.get('features', {}))

        # 添加技术指标
        if self.config.use_technical_indicators:
            prices = raw_data.get('prices', [])
            volumes = raw_data.get('volumes', [])
            if len(prices) > 0:
                technical_indicators = self.add_technical_indicators(prices, volumes)
                processed_features.update(technical_indicators)

        # 添加统计特征
        if self.config.use_statistical_features:
            returns = raw_data.get('returns', [])
            if len(returns) > 0:
                statistical_features = self.add_statistical_features(returns)
                processed_features.update(statistical_features)

        # 添加时间特征
        if self.config.use_time_features:
            date_str = raw_data.get('date', '20200101')
            time_features = self.add_time_features(date_str)
            processed_features.update(time_features)

        return processed_features