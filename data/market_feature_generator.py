#coding=utf8

"""
市场特征生成器 - 生成市场级别的特征和指标
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')


@dataclass
class MarketFeatures:
    """市场特征容器"""
    # 基础特征
    date: str
    market_return: float
    market_volatility: float
    market_volume: float
    market_capitalization: float

    # 技术指标
    market_rsi: float
    market_macd: float
    market_bollinger_position: float  # 在布林带中的位置
    market_trend: float  # 趋势强度

    # 市场情绪
    advance_decline_ratio: float  # 涨跌比
    volume_ratio: float  # 量比
    put_call_ratio: float  # 多空比

    # 波动率
    volatility_index: float  # VIX类似指标
    historical_volatility: float

    # 资金流向
    money_flow_index: float
    net_inflow: float

    # 市场状态
    is_bull: float
    is_bear: float
    is_volatile: float


class MarketFeatureGenerator:
    """市场特征生成器"""

    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self.history = {}

    def calculate_market_indicators(self, stock_data_list: List[Dict[str, Any]]) -> MarketFeatures:
        """
        计算市场级别指标

        Args:
            stock_data_list: 股票数据列表

        Returns:
            市场特征
        """
        if not stock_data_list:
            return self._get_default_features()

        # 提取日期
        date = stock_data_list[0].get('date', '20200101')

        # 收集所有股票数据
        prices = []
        returns = []
        volumes = []
        market_caps = []

        for stock_data in stock_data_list:
            features = stock_data.get('features', {})

            # 价格
            price = features.get('last_price', 0)
            prices.append(price)

            # 收益率
            log_return = features.get('log_return_mean', 0)
            returns.append(log_return)

            # 成交量
            volume = features.get('volume_total', 0)
            volumes.append(volume)

            # 市值（近似）
            market_cap = price * volume
            market_caps.append(market_cap)

        # 转换为numpy数组
        prices = np.array(prices)
        returns = np.array(returns)
        volumes = np.array(volumes)
        market_caps = np.array(market_caps)

        # 移除无效数据
        valid_mask = (prices > 0) & (volumes > 0)
        if not np.any(valid_mask):
            return self._get_default_features()

        prices = prices[valid_mask]
        returns = returns[valid_mask]
        volumes = volumes[valid_mask]
        market_caps = market_caps[valid_mask]

        # 计算市场指标
        market_return = np.mean(returns)
        market_volatility = np.std(returns) if len(returns) > 1 else 0.0
        total_volume = np.sum(volumes)
        total_market_cap = np.sum(market_caps)

        # 技术指标（基于价格加权平均）
        weighted_prices = prices * market_caps / total_market_cap
        avg_price = np.sum(weighted_prices)

        # 计算市场RSI
        market_rsi = self._calculate_market_rsi(returns)

        # 计算市场MACD
        market_macd = self._calculate_market_macd(prices, market_caps)

        # 计算布林带位置
        market_bollinger_position = self._calculate_bollinger_position(prices, market_caps)

        # 计算趋势强度
        market_trend = self._calculate_trend_strength(prices, market_caps)

        # 计算涨跌比
        advance_decline_ratio = self._calculate_advance_decline_ratio(returns)

        # 计算量比
        volume_ratio = self._calculate_volume_ratio(volumes)

        # 计算多空比（简化）
        put_call_ratio = self._calculate_put_call_ratio(prices, returns)

        # 计算波动率指数
        volatility_index = self._calculate_volatility_index(returns)
        historical_volatility = market_volatility * np.sqrt(252)  # 年化波动率

        # 计算资金流向指标
        money_flow_index = self._calculate_money_flow_index(prices, volumes)
        net_inflow = self._calculate_net_inflow(prices, returns, volumes)

        # 判断市场状态
        is_bull, is_bear, is_volatile = self._detect_market_state(
            market_return, market_volatility, advance_decline_ratio
        )

        # 创建特征对象
        features = MarketFeatures(
            date=date,
            market_return=market_return,
            market_volatility=market_volatility,
            market_volume=total_volume,
            market_capitalization=total_market_cap,
            market_rsi=market_rsi,
            market_macd=market_macd,
            market_bollinger_position=market_bollinger_position,
            market_trend=market_trend,
            advance_decline_ratio=advance_decline_ratio,
            volume_ratio=volume_ratio,
            put_call_ratio=put_call_ratio,
            volatility_index=volatility_index,
            historical_volatility=historical_volatility,
            money_flow_index=money_flow_index,
            net_inflow=net_inflow,
            is_bull=is_bull,
            is_bear=is_bear,
            is_volatile=is_volatile
        )

        # 保存到历史
        self.history[date] = features

        return features

    def _calculate_market_rsi(self, returns: np.ndarray, period: int = 14) -> float:
        """计算市场RSI"""
        if len(returns) < period:
            return 50.0

        # 计算收益和损失
        gains = returns[returns > 0]
        losses = -returns[returns < 0]

        if len(gains) == 0 and len(losses) == 0:
            return 50.0

        avg_gain = np.mean(gains) if len(gains) > 0 else 0.0
        avg_loss = np.mean(losses) if len(losses) > 0 else 0.0

        if avg_loss == 0:
            return 100.0 if avg_gain > 0 else 50.0

        rs = avg_gain / avg_loss
        rsi = 100 - 100 / (1 + rs)

        return rsi

    def _calculate_market_macd(self, prices: np.ndarray, weights: np.ndarray) -> float:
        """计算市场MACD（简化）"""
        if len(prices) < 26:
            return 0.0

        # 计算加权价格
        weighted_prices = prices * weights / np.sum(weights)

        # 计算EMA
        def calculate_ema(data, period):
            alpha = 2 / (period + 1)
            ema = np.zeros_like(data)
            ema[0] = data[0]

            for i in range(1, len(data)):
                ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]

            return ema

        # 计算12日和26日EMA
        ema_12 = calculate_ema(weighted_prices, 12)
        ema_26 = calculate_ema(weighted_prices, 26)

        # MACD线
        macd_line = ema_12 - ema_26

        # 信号线
        signal_line = calculate_ema(macd_line, 9)

        # MACD柱状图
        macd_histogram = macd_line - signal_line

        return macd_histogram[-1] if len(macd_histogram) > 0 else 0.0

    def _calculate_bollinger_position(self, prices: np.ndarray, weights: np.ndarray) -> float:
        """计算在布林带中的位置"""
        if len(prices) < 20:
            return 0.5

        # 计算加权价格
        weighted_prices = prices * weights / np.sum(weights)

        # 计算移动平均和标准差
        sma = np.mean(weighted_prices[-20:])
        std = np.std(weighted_prices[-20:])

        if std == 0:
            return 0.5

        current_price = np.mean(weighted_prices[-5:])  # 最近5天的平均
        lower_band = sma - 2 * std
        upper_band = sma + 2 * std

        # 计算位置（0=下轨，0.5=中轨，1=上轨）
        position = (current_price - lower_band) / (upper_band - lower_band)

        return np.clip(position, 0.0, 1.0)

    def _calculate_trend_strength(self, prices: np.ndarray, weights: np.ndarray) -> float:
        """计算趋势强度"""
        if len(prices) < 10:
            return 0.0

        # 计算加权价格
        weighted_prices = prices * weights / np.sum(weights)

        # 使用线性回归计算趋势
        x = np.arange(len(weighted_prices))
        coeffs = np.polyfit(x, weighted_prices, 1)

        # 趋势斜率（标准化）
        trend_slope = coeffs[0]
        max_slope = np.std(weighted_prices) * 2  # 估计最大斜率

        if max_slope == 0:
            return 0.0

        strength = trend_slope / max_slope

        return np.clip(strength, -1.0, 1.0)

    def _calculate_advance_decline_ratio(self, returns: np.ndarray) -> float:
        """计算涨跌比"""
        if len(returns) == 0:
            return 1.0

        advances = np.sum(returns > 0)
        declines = np.sum(returns < 0)

        if declines == 0:
            return float('inf') if advances > 0 else 1.0

        return advances / declines

    def _calculate_volume_ratio(self, volumes: np.ndarray) -> float:
        """计算量比"""
        if len(volumes) < 10:
            return 1.0

        current_volume = np.mean(volumes[-5:])  # 最近5天平均
        avg_volume = np.mean(volumes[-10:])  # 过去10天平均

        if avg_volume == 0:
            return 1.0

        return current_volume / avg_volume

    def _calculate_put_call_ratio(self, prices: np.ndarray, returns: np.ndarray) -> float:
        """计算多空比（简化）"""
        if len(returns) == 0:
            return 1.0

        # 计算上涨和下跌股票的比例
        bullish = np.sum(returns > 0.01)  # 涨幅大于1%
        bearish = np.sum(returns < -0.01)  # 跌幅大于1%

        if bearish == 0:
            return float('inf') if bullish > 0 else 1.0

        return bullish / bearish

    def _calculate_volatility_index(self, returns: np.ndarray) -> float:
        """计算波动率指数（简化VIX）"""
        if len(returns) < 10:
            return 20.0  # 默认值

        # 计算预期波动率
        volatility = np.std(returns) * np.sqrt(252)  # 年化波动率

        # 转换为VIX类似指标（0-100）
        vix = min(volatility * 100, 100.0)

        return vix

    def _calculate_money_flow_index(self, prices: np.ndarray, volumes: np.ndarray) -> float:
        """计算资金流量指数"""
        if len(prices) < 14:
            return 50.0

        # 计算典型价格
        typical_price = prices[-14:]  # 简化，实际需要高、低、收盘价

        # 计算资金流
        money_flow = typical_price * volumes[-14:]

        # 计算正负资金流
        positive_flow = np.sum(money_flow[1:] > money_flow[:-1])
        negative_flow = np.sum(money_flow[1:] < money_flow[:-1])

        if positive_flow + negative_flow == 0:
            return 50.0

        money_ratio = positive_flow / (positive_flow + negative_flow)
        mfi = 100 * money_ratio

        return mfi

    def _calculate_net_inflow(self, prices: np.ndarray, returns: np.ndarray, volumes: np.ndarray) -> float:
        """计算净流入"""
        if len(returns) == 0:
            return 0.0

        # 根据收益率和成交量计算资金流向
        positive_returns = returns > 0
        negative_returns = returns < 0

        inflow = np.sum(volumes[positive_returns])
        outflow = np.sum(volumes[negative_returns])

        if inflow + outflow == 0:
            return 0.0

        net_inflow_ratio = (inflow - outflow) / (inflow + outflow)

        return net_inflow_ratio

    def _detect_market_state(self, market_return: float, market_volatility: float,
                             advance_decline_ratio: float) -> Tuple[float, float, float]:
        """检测市场状态"""
        is_bull = 0.0
        is_bear = 0.0
        is_volatile = 0.0

        # 牛市条件
        if market_return > 0.001 and advance_decline_ratio > 1.2:
            is_bull = 1.0

        # 熊市条件
        elif market_return < -0.001 and advance_decline_ratio < 0.8:
            is_bear = 1.0

        # 高波动条件
        if market_volatility > 0.02:
            is_volatile = 1.0

        return is_bull, is_bear, is_volatile

    def _get_default_features(self) -> MarketFeatures:
        """获取默认特征"""
        return MarketFeatures(
            date='20200101',
            market_return=0.0,
            market_volatility=0.0,
            market_volume=0.0,
            market_capitalization=0.0,
            market_rsi=50.0,
            market_macd=0.0,
            market_bollinger_position=0.5,
            market_trend=0.0,
            advance_decline_ratio=1.0,
            volume_ratio=1.0,
            put_call_ratio=1.0,
            volatility_index=20.0,
            historical_volatility=0.0,
            money_flow_index=50.0,
            net_inflow=0.0,
            is_bull=0.0,
            is_bear=0.0,
            is_volatile=0.0
        )

    def get_historical_features(self, start_date: str, end_date: str) -> List[MarketFeatures]:
        """获取历史特征"""
        features_list = []

        for date in sorted(self.history.keys()):
            if start_date <= date <= end_date:
                features_list.append(self.history[date])

        return features_list

    def save_features(self, filepath: str):
        """保存特征到文件"""
        import pickle

        with open(filepath, 'wb') as f:
            pickle.dump(self.history, f)

    def load_features(self, filepath: str):
        """从文件加载特征"""
        import pickle

        with open(filepath, 'rb') as f:
            self.history = pickle.load(f)