# coding=utf8
"""
奖励计算器 - 多目标奖励加权合成
"""
import numpy as np


class RewardCalculator:
    def __init__(self, weights: dict = None):
        """
        weights: 各成分权重，例如：
            {
                'return': 1.0,
                'sharpe': 0.5,
                'drawdown': -2.0,
                'turnover': -0.1,
                'diversity': 0.2
            }
        """
        self.weights = weights or {
            'return': 1.0,
            'sharpe': 0.5,
            'drawdown': -2.0,
            'turnover': -0.1,
            'diversity': 0.2
        }

    def compute(self, info: dict) -> float:
        """
        info: 包含各成分数值的字典，如：
            {
                'return': 0.01,
                'sharpe': 0.5,
                'drawdown': -0.05,
                'turnover': 0.1,
                'diversity': 0.8
            }
        """
        reward = 0.0
        for key, weight in self.weights.items():
            if key in info:
                reward += weight * info[key]
        return reward