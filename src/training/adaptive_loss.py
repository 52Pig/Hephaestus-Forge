# coding=utf8
"""
自适应损失权重管理器
位置：Hephaestus-Forge/training/adaptive_loss.py
"""
import numpy as np
from typing import Dict, List, Optional
import torch


class AdaptiveLossWeights:
    """
    自适应损失权重管理器
    根据每个目标的性能自动调整损失权重
    """

    def __init__(self,
                 initial_weights: Dict[str, float],
                 min_weight: float = 0.1,
                 max_weight: float = 5.0,
                 adjustment_factor: float = 1.2,
                 patience: int = 3,
                 performance_window: int = 5):
        """
        初始化自适应权重管理器

        Args:
            initial_weights: 初始权重字典
            min_weight: 最小权重限制
            max_weight: 最大权重限制
            adjustment_factor: 调整因子（大于1，如1.2表示增加20%）
            patience: 容忍期，性能连续差多少轮才调整
            performance_window: 性能评估窗口大小
        """
        self.initial_weights = initial_weights.copy()
        self.current_weights = initial_weights.copy()
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.adjustment_factor = adjustment_factor
        self.patience = patience
        self.performance_window = performance_window

        # 记录每个目标的性能历史
        self.performance_history: Dict[str, List[float]] = {
            target: [] for target in initial_weights.keys()
        }

        # 记录每个目标性能差的历史
        self.poor_performance_count: Dict[str, int] = {
            target: 0 for target in initial_weights.keys()
        }

        # 记录每个目标的最佳性能
        self.best_performance: Dict[str, float] = {
            target: float('inf') for target in initial_weights.keys()
        }

        print("初始化自适应损失权重管理器")
        print(f"初始权重: {initial_weights}")

    def update_performance(self,
                           target_name: str,
                           performance_metric: float,
                           metric_type: str = 'loss'):
        """
        更新目标性能记录

        Args:
            target_name: 目标名称
            performance_metric: 性能指标值
            metric_type: 指标类型 ('loss' 或 'score')
                           - 'loss': 越小越好
                           - 'score': 越大越好
        """
        if target_name not in self.performance_history:
            return

        # 反转分数指标，使其与损失一样（越小越好）
        if metric_type == 'score':
            performance_metric = 1.0 - min(max(performance_metric, 0.0), 1.0)

        # 记录性能
        self.performance_history[target_name].append(performance_metric)

        # 限制历史记录长度
        if len(self.performance_history[target_name]) > self.performance_window:
            self.performance_history[target_name].pop(0)

    def calculate_recent_performance(self, target_name: str) -> float:
        """计算最近的平均性能"""
        if target_name not in self.performance_history:
            return 0.0

        history = self.performance_history[target_name]
        if not history:
            return 0.0

        return np.mean(history[-min(3, len(history)):])  # 取最近3个或全部

    def should_adjust_weight(self, target_name: str) -> bool:
        """判断是否应该调整权重"""
        if target_name not in self.performance_history:
            return False

        history = self.performance_history[target_name]
        if len(history) < self.patience:
            return False

        # 检查最近patience次的性能是否都差
        recent_performance = np.mean(history[-self.patience:])
        avg_performance = np.mean(history)

        # 如果最近性能比平均性能差20%以上
        if recent_performance > avg_performance * 1.2:
            self.poor_performance_count[target_name] += 1
        else:
            self.poor_performance_count[target_name] = 0

        return self.poor_performance_count[target_name] >= self.patience

    def adjust_weight(self, target_name: str, increase: bool = True) -> float:
        """调整单个目标的权重"""
        if target_name not in self.current_weights:
            return self.current_weights.get(target_name, 1.0)

        old_weight = self.current_weights[target_name]

        if increase:
            # 增加权重（更多关注）
            new_weight = old_weight * self.adjustment_factor
            new_weight = min(new_weight, self.max_weight)
        else:
            # 减少权重（减少关注）
            new_weight = old_weight / self.adjustment_factor
            new_weight = max(new_weight, self.min_weight)

        self.current_weights[target_name] = new_weight

        # 重置计数
        self.poor_performance_count[target_name] = 0

        return new_weight

    # 改进的adaptive_update方法
    def adaptive_update(self,
                        current_performances: Dict[str, float],
                        metric_type: str = 'loss') -> Dict[str, float]:
        """
        根据当前性能自适应更新权重
        """
        # 1. 更新性能记录
        for target_name, performance in current_performances.items():
            self.update_performance(target_name, performance, metric_type)

            # 初始化最佳性能（如果是第一个epoch）
            if self.best_performance[target_name] == float('inf'):
                self.best_performance[target_name] = performance * 1.2  # 设置一个合理初始值

        # 2. 计算所有目标的平均性能
        if len(current_performances) > 0:
            avg_performance = np.mean(list(current_performances.values()))

        # 3. 调整权重：基于相对难度，而不是绝对的"好"或"差"
        for target_name in self.current_weights.keys():
            if target_name in current_performances:
                current_perf = current_performances[target_name]

                # 更新最佳性能
                if current_perf < self.best_performance[target_name]:
                    self.best_performance[target_name] = current_perf

                # 计算相对于平均性能的表现
                relative_to_avg = current_perf / avg_performance if avg_performance > 0 else 1.0

                # 调整策略：
                # - 如果性能比平均水平差50%，增加权重
                # - 如果性能比平均水平好50%，减少权重
                if relative_to_avg > 1.5:  # 表现差（损失高）
                    old_weight = self.current_weights[target_name]
                    new_weight = min(old_weight * 1.5, self.max_weight)
                    self.current_weights[target_name] = new_weight
                    print(
                        f"  [{target_name}] 表现差（{relative_to_avg:.2f}倍平均），权重增加: {old_weight:.3f} -> {new_weight:.3f}")

                elif relative_to_avg < 0.5:  # 表现好（损失低）
                    old_weight = self.current_weights[target_name]
                    new_weight = max(old_weight * 0.7, self.min_weight)
                    self.current_weights[target_name] = new_weight
                    print(
                        f"  [{target_name}] 表现好（{relative_to_avg:.2f}倍平均），权重减少: {old_weight:.3f} -> {new_weight:.3f}")

                # 温和调整：根据最近趋势
                elif len(self.performance_history[target_name]) >= 3:
                    recent_trend = self._calculate_trend(target_name)
                    if recent_trend > 0.1:  # 损失在上升
                        old_weight = self.current_weights[target_name]
                        new_weight = min(old_weight * 1.1, self.max_weight)
                        self.current_weights[target_name] = new_weight

                    elif recent_trend < -0.1:  # 损失在下降
                        old_weight = self.current_weights[target_name]
                        new_weight = max(old_weight * 0.9, self.min_weight)
                        self.current_weights[target_name] = new_weight

        return self.current_weights.copy()

    def _calculate_trend(self, target_name: str) -> float:
        """计算最近3个epoch的性能趋势"""
        history = self.performance_history[target_name]
        if len(history) < 3:
            return 0.0

        recent = np.mean(history[-2:])  # 最近2个
        older = np.mean(history[-3:-1]) if len(history) >= 3 else history[0]

        if older == 0:
            return 0.0

        return (recent - older) / older  # 相对变化率

    def get_weights(self) -> Dict[str, float]:
        """获取当前权重"""
        return self.current_weights.copy()

    def reset(self):
        """重置权重到初始值"""
        self.current_weights = self.initial_weights.copy()
        for target in self.performance_history:
            self.performance_history[target].clear()
            self.poor_performance_count[target] = 0
            self.best_performance[target] = float('inf')

    def print_status(self):
        """打印当前状态"""
        print("\n自适应权重状态:")
        for target_name in self.current_weights.keys():
            recent_perf = self.calculate_recent_performance(target_name)
            history_len = len(self.performance_history[target_name])
            print(f"  {target_name}:")
            print(f"    当前权重: {self.current_weights[target_name]:.3f}")
            print(f"    最近性能: {recent_perf:.4f}")
            print(f"    历史记录: {history_len} 条")
            print(f"    差表现计数: {self.poor_performance_count[target_name]}")