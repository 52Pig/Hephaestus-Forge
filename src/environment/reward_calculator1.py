#coding=utf8

"""
奖励计算器 - 计算强化学习环境的奖励
D:\tool\pycharm_workspace\Hephaestus-Forge\environment\reward_calculator.py
"""
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass


@dataclass
class RewardComponents:
    """奖励组成部分"""
    return_reward: float = 0.0
    risk_adjusted_reward: float = 0.0
    drawdown_penalty: float = 0.0
    diversity_bonus: float = 0.0
    turnover_penalty: float = 0.0
    consistency_bonus: float = 0.0
    total_reward: float = 0.0


class RewardCalculator:
    """奖励计算器"""

    def __init__(self, config: Dict[str, Any]):
        """
        初始化奖励计算器

        Args:
            config: 奖励配置
        """
        self.config = config

        # 奖励权重
        self.weights = config.get('reward_weights', {
            'return': 1.0,
            'sharpe': 0.5,
            'drawdown': -2.0,
            'diversity': 0.1,
            'turnover': -0.1,
            'consistency': 0.2
        })

        # 风险无风险利率（年化）
        self.risk_free_rate = config.get('risk_free_rate', 0.02)

        # 交易成本
        self.transaction_cost = config.get('transaction_cost', 0.001)

        # 历史奖励记录
        self.reward_history = []

        # 历史收益率记录
        self.return_history = []

        # 历史仓位记录
        self.position_history = []

    def calculate_portfolio_reward(self, portfolio_returns: List[float],
                                   positions: Dict[str, float],
                                   market_return: float,
                                   max_drawdown: float,
                                   turnover: float,
                                   previous_reward: Optional[float] = None) -> RewardComponents:
        """
        计算投资组合奖励

        Args:
            portfolio_returns: 投资组合收益率序列（最近N期）
            positions: 持仓字典 {股票代码: 权重}
            market_return: 市场收益率
            max_drawdown: 最大回撤
            turnover: 换手率
            previous_reward: 前一期奖励（用于计算一致性）

        Returns:
            奖励组成部分
        """
        if len(portfolio_returns) == 0:
            return RewardComponents()

        # 更新历史
        self.return_history.extend(portfolio_returns)
        if len(self.return_history) > 1000:  # 限制历史长度
            self.return_history = self.return_history[-1000:]

        # 计算组合统计量
        recent_returns = np.array(portfolio_returns[-min(20, len(portfolio_returns)):])
        portfolio_return = np.mean(recent_returns)

        # 计算超额收益
        excess_return = portfolio_return - market_return

        # 计算夏普比率（简化）
        portfolio_std = np.std(recent_returns) + 1e-8
        sharpe_ratio = excess_return / portfolio_std * np.sqrt(252)

        # 计算分散度（赫芬达尔指数）
        if positions:
            position_weights = np.array(list(positions.values()))
            herfindahl_index = np.sum(position_weights ** 2)
            diversity = 1.0 / (herfindahl_index + 1e-8)
        else:
            diversity = 0.0

        # 计算一致性奖励（如果收益率方向与市场一致）
        consistency_bonus = 0.0
        if len(self.return_history) > 5:
            portfolio_trend = np.mean(self.return_history[-5:])
            market_trend = market_return

            # 如果投资组合和市场同向运动，给予奖励
            if portfolio_trend * market_trend > 0:
                consistency_bonus = abs(portfolio_trend)

        # 计算各个奖励组成部分
        components = RewardComponents()

        # 收益奖励
        components.return_reward = excess_return * 100  # 放大100倍

        # 风险调整奖励
        components.risk_adjusted_reward = sharpe_ratio

        # 回撤惩罚
        components.drawdown_penalty = max_drawdown

        # 分散度奖励
        components.diversity_bonus = diversity

        # 换手率惩罚
        components.turnover_penalty = turnover

        # 一致性奖励
        components.consistency_bonus = consistency_bonus

        # 总奖励（加权求和）
        components.total_reward = (
                self.weights['return'] * components.return_reward +
                self.weights['sharpe'] * components.risk_adjusted_reward +
                self.weights['drawdown'] * components.drawdown_penalty +
                self.weights['diversity'] * components.diversity_bonus +
                self.weights['turnover'] * components.turnover_penalty +
                self.weights['consistency'] * components.consistency_bonus
        )

        # 记录奖励历史
        self.reward_history.append(components.total_reward)
        if len(self.reward_history) > 1000:
            self.reward_history = self.reward_history[-1000:]

        return components

    def calculate_intraday_reward(self, current_positions: Dict[str, float],
                                  price_changes: Dict[str, float],
                                  transaction_costs: Dict[str, float],
                                  market_return: float,
                                  timing_accuracy: float = 0.0) -> float:
        """
        计算日内奖励

        Args:
            current_positions: 当前持仓权重
            price_changes: 价格变化率（百分比）
            transaction_costs: 交易成本（百分比）
            market_return: 市场收益率
            timing_accuracy: 择时准确率

        Returns:
            日内奖励
        """
        reward = 0.0

        # 计算持仓收益
        position_return = 0.0
        total_weight = 0.0

        for stock_code, weight in current_positions.items():
            if stock_code in price_changes:
                # 收益部分
                return_component = weight * price_changes[stock_code]
                position_return += return_component
                total_weight += weight

                # 成本部分
                cost_component = 0.0
                if stock_code in transaction_costs:
                    cost_component = weight * transaction_costs[stock_code]

                reward += return_component - cost_component

        # 归一化权重
        if total_weight > 0:
            position_return /= total_weight

        # 超额收益奖励
        excess_return = position_return - market_return
        reward += excess_return * 10  # 放大10倍

        # 择时准确率奖励
        reward += timing_accuracy * 0.5

        return reward

    def calculate_multi_period_reward(self, returns_sequence: List[float],
                                      positions_sequence: List[Dict[str, float]],
                                      market_returns: List[float],
                                      gamma: float = 0.99) -> float:
        """
        计算多期奖励（折扣累计奖励）

        Args:
            returns_sequence: 收益率序列
            positions_sequence: 持仓序列
            market_returns: 市场收益率序列
            gamma: 折扣因子

        Returns:
            多期折扣奖励
        """
        if len(returns_sequence) != len(market_returns):
            raise ValueError("Returns sequence and market returns must have same length")

        total_reward = 0.0
        discount_factor = 1.0

        for i in range(len(returns_sequence)):
            # 计算单期奖励
            if i < len(positions_sequence):
                positions = positions_sequence[i]
            else:
                positions = {}

            # 简化计算单期奖励
            excess_return = returns_sequence[i] - market_returns[i]
            period_reward = excess_return * 10  # 放大10倍

            # 添加分散度奖励
            if positions:
                position_weights = np.array(list(positions.values()))
                diversity = 1.0 / (np.sum(position_weights ** 2) + 1e-8)
                period_reward += diversity * 0.1

            # 折扣累加
            total_reward += period_reward * discount_factor
            discount_factor *= gamma

        return total_reward

    def normalize_reward(self, reward: float,
                         method: str = 'zscore') -> float:
        """
        标准化奖励

        Args:
            reward: 原始奖励
            method: 标准化方法 ('zscore', 'minmax', 'robust')

        Returns:
            标准化后的奖励
        """
        if len(self.reward_history) < 2:
            return reward

        if method == 'zscore':
            # Z-score标准化
            mean_reward = np.mean(self.reward_history)
            std_reward = np.std(self.reward_history) + 1e-8

            return (reward - mean_reward) / std_reward

        elif method == 'minmax':
            # 最小最大标准化到[-1, 1]
            min_reward = np.min(self.reward_history)
            max_reward = np.max(self.reward_history)

            if max_reward - min_reward == 0:
                return 0.0

            normalized = 2 * (reward - min_reward) / (max_reward - min_reward) - 1
            return normalized

        elif method == 'robust':
            # 鲁棒标准化（使用中位数和IQR）
            median_reward = np.median(self.reward_history)
            q75 = np.percentile(self.reward_history, 75)
            q25 = np.percentile(self.reward_history, 25)
            iqr = q75 - q25 + 1e-8

            return (reward - median_reward) / iqr

        else:
            return reward

    def calculate_adaptive_weights(self, market_state: str) -> Dict[str, float]:
        """
        根据市场状态计算自适应权重

        Args:
            market_state: 市场状态 ('bull', 'bear', 'volatile', 'normal')

        Returns:
            自适应权重
        """
        base_weights = self.weights.copy()

        if market_state == 'bull':
            # 牛市：重视收益，降低风险权重
            adaptive_weights = {
                'return': base_weights['return'] * 1.5,
                'sharpe': base_weights['sharpe'] * 0.8,
                'drawdown': base_weights['drawdown'] * 0.5,
                'diversity': base_weights['diversity'] * 1.2,
                'turnover': base_weights['turnover'] * 1.0,
                'consistency': base_weights['consistency'] * 1.0
            }

        elif market_state == 'bear':
            # 熊市：重视风险控制，降低收益权重
            adaptive_weights = {
                'return': base_weights['return'] * 0.5,
                'sharpe': base_weights['sharpe'] * 1.2,
                'drawdown': base_weights['drawdown'] * 2.0,
                'diversity': base_weights['diversity'] * 0.8,
                'turnover': base_weights['turnover'] * 0.5,
                'consistency': base_weights['consistency'] * 1.5
            }

        elif market_state == 'volatile':
            # 高波动市场：重视一致性，降低换手
            adaptive_weights = {
                'return': base_weights['return'] * 0.8,
                'sharpe': base_weights['sharpe'] * 1.0,
                'drawdown': base_weights['drawdown'] * 1.5,
                'diversity': base_weights['diversity'] * 1.0,
                'turnover': base_weights['turnover'] * 0.3,
                'consistency': base_weights['consistency'] * 2.0
            }

        else:  # normal
            adaptive_weights = base_weights

        # 归一化权重
        total = sum(adaptive_weights.values())
        if total > 0:
            adaptive_weights = {k: v / total for k, v in adaptive_weights.items()}

        return adaptive_weights

    def get_reward_stats(self) -> Dict[str, float]:
        """获取奖励统计"""
        if len(self.reward_history) == 0:
            return {}

        return {
            'mean': np.mean(self.reward_history),
            'std': np.std(self.reward_history),
            'min': np.min(self.reward_history),
            'max': np.max(self.reward_history),
            'median': np.median(self.reward_history),
            'skewness': self._calculate_skewness(self.reward_history),
            'kurtosis': self._calculate_kurtosis(self.reward_history)
        }

    def _calculate_skewness(self, data: List[float]) -> float:
        """计算偏度"""
        if len(data) < 3:
            return 0.0

        data_array = np.array(data)
        mean = np.mean(data_array)
        std = np.std(data_array) + 1e-8

        skewness = np.mean(((data_array - mean) / std) ** 3)
        return skewness

    def _calculate_kurtosis(self, data: List[float]) -> float:
        """计算峰度"""
        if len(data) < 4:
            return 0.0

        data_array = np.array(data)
        mean = np.mean(data_array)
        std = np.std(data_array) + 1e-8

        kurtosis = np.mean(((data_array - mean) / std) ** 4) - 3
        return kurtosis

    def reset(self):
        """重置奖励计算器"""
        self.reward_history = []
        self.return_history = []
        self.position_history = []

        print("Reward calculator reset")

    def save_state(self, filepath: str):
        """保存状态"""
        import pickle

        state = {
            'reward_history': self.reward_history,
            'return_history': self.return_history,
            'position_history': self.position_history,
            'config': self.config
        }

        with open(filepath, 'wb') as f:
            pickle.dump(state, f)

        print(f"Reward calculator state saved to {filepath}")

    def load_state(self, filepath: str):
        """加载状态"""
        import pickle

        with open(filepath, 'rb') as f:
            state = pickle.load(f)

        self.reward_history = state.get('reward_history', [])
        self.return_history = state.get('return_history', [])
        self.position_history = state.get('position_history', [])

        print(f"Reward calculator state loaded from {filepath}")