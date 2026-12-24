import os
import sys
import gymnasium as gym
import json
import datetime
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from typing import List, Dict, Tuple, Callable, Optional, Any
import warnings
import math
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import random

# 忽略特定警告
warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')
warnings.filterwarnings('ignore', category=RuntimeWarning, module='sklearn')
warnings.filterwarnings('ignore', category=UserWarning, module='stable_baselines3')
warnings.filterwarnings('ignore', category=UserWarning, module='torch')

# 设置GPU设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 重新定义token类型和操作符，按照观察到的因子格式优化
TOKENS = {
    # 截面运算符 (Cross-section)
    'cs_unary_operators': ['Abs', 'Log', 'Sign', 'Neg', 'Inv', 'Sqrt'],
    'cs_binary_operators': ['+', '-', '*', '/', '>', '<', '>=', '<=', '==', '!=', 'And', 'Or', 'Greater', 'Less'],

    # 时间序列运算符 (Time-series)
    'ts_unary_operators': ['Ref', 'Mean', 'Med', 'Sum', 'Std', 'Var', 'Max', 'Min', 'Mad', 'Delta', 'WMA', 'EMA'],
    'ts_binary_operators': ['Cov', 'Corr'],

    # 其他
    'features': ['Open', 'High', 'Low', 'Close', 'Volume'],
    # 扩展常量列表，增加负数和更多数值
    'constants': ['const_1', 'const_2', 'const_0.5', 'const_0.1', 'const_10', 'const_5', 'const_20', 'const_30',
                  'const_60', 'const_-1', 'const_-2', 'const_-0.5', 'const_-0.1', 'const_-10', 'const_-5',
                  'const_0.01', 'const_0.001', 'const_100', 'const_50', 'const_-0.05', 'const_-10', 'const_12',
                  'const_30', 'const_20', 'const_10', 'const_4', 'const_5', 'const_2'],
    'terminals': ['END']
}


# 运算符对应的函数实现 - 优化负数和除零处理
def safe_divide(a, b):
    """安全除法，避免除以零"""
    with torch.no_grad():
        # 添加小量避免除零
        b = torch.where(torch.abs(b) < 1e-10, torch.sign(b) * 1e-10, b)
        result = a / b
        result = torch.where(torch.isinf(result), torch.tensor(0.0, device=device), result)
        result = torch.where(torch.isnan(result), torch.tensor(0.0, device=device), result)
        return result


def safe_log(a):
    """安全对数，避免对零或负数取对数"""
    with torch.no_grad():
        # 对负数取绝对值，并记录符号
        sign = torch.sign(a)
        abs_a = torch.abs(a)
        # 添加小量避免log(0)
        result = torch.where(abs_a > 1e-10, torch.log(abs_a + 1e-10), torch.tensor(0.0, device=device))
        # 恢复符号
        result = sign * result
        return torch.where(torch.isnan(result), torch.tensor(0.0, device=device), result)


def safe_inv(a):
    """安全倒数，避免除以零"""
    with torch.no_grad():
        # 添加小量避免除零
        a = torch.where(torch.abs(a) < 1e-10, torch.sign(a) * 1e-10, a)
        result = 1.0 / a
        return torch.where(torch.isnan(result) | torch.isinf(result), torch.tensor(0.0, device=device), result)


def safe_sqrt(a):
    """安全平方根，避免对负数取平方根"""
    with torch.no_grad():
        # 对负数取绝对值
        abs_a = torch.abs(a)
        result = torch.sqrt(abs_a + 1e-10)
        return torch.where(torch.isnan(result), torch.tensor(0.0, device=device), result)


def safe_std(x):
    """安全标准差计算，避免自由度不足的问题"""
    if len(x) <= 1:
        return torch.tensor(0.0, device=device)
    return torch.std(x, unbiased=True)


def safe_corr(x, y):
    """安全相关系数计算"""
    if len(x) < 2:
        return torch.tensor(0.0, device=device)

    with torch.no_grad():
        # 计算协方差
        cov = torch.cov(torch.stack([x, y]))[0, 1]
        std_x = torch.std(x, unbiased=True)
        std_y = torch.std(y, unbiased=True)

        if std_x < 1e-10 or std_y < 1e-10:
            return torch.tensor(0.0, device=device)

        corr = cov / (std_x * std_y + 1e-10)
        return torch.clamp(corr, -1, 1)


def safe_cov(x, y):
    """安全协方差计算"""
    if len(x) < 2:
        return torch.tensor(0.0, device=device)

    with torch.no_grad():
        cov = torch.cov(torch.stack([x, y]))[0, 1]
        return torch.where(torch.isnan(cov) | torch.isinf(cov), torch.tensor(0.0, device=device), cov)


# 实现时间序列运算符函数 - 优化参数顺序处理
def ref_operator(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Ref(x,t) - t天前的值"""
    t_val = max(1, int(t[0].item()))
    result = torch.zeros_like(x)
    for i in range(len(x)):
        if i >= t_val:
            result[i] = x[i - t_val]
    return result


def delta_operator(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Delta(x,t) - 相对于t天前的差值"""
    t_val = max(1, int(t[0].item()))
    result = torch.zeros_like(x)
    for i in range(len(x)):
        if i >= t_val:
            result[i] = x[i] - x[i - t_val]
    return result


def ts_window_operator(x: torch.Tensor, t: torch.Tensor, func: Callable) -> torch.Tensor:
    """通用时间序列窗口运算符"""
    t_val = max(1, int(t[0].item()))
    result = torch.zeros_like(x)
    for i in range(len(x)):
        start = max(0, i - t_val + 1)
        window = x[start:i + 1]
        if len(window) > 0:
            result[i] = func(window)
    return result


def ts_binary_window_operator(x: torch.Tensor, y: torch.Tensor, t: torch.Tensor, func: Callable) -> torch.Tensor:
    """通用二元时间序列窗口运算符"""
    t_val = max(1, int(t[0].item()))
    result = torch.zeros_like(x)
    for i in range(len(x)):
        start = max(0, i - t_val + 1)
        window_x = x[start:i + 1]
        window_y = y[start:i + 1]
        if len(window_x) > 1:  # 需要至少2个点计算
            result[i] = func(window_x, window_y)
    return result


def med_operator(x: torch.Tensor) -> torch.Tensor:
    """计算中位数"""
    if len(x) == 0:
        return torch.tensor(0.0, device=device)
    sorted_x, _ = torch.sort(x)
    mid = len(sorted_x) // 2
    if len(sorted_x) % 2 == 0:
        return (sorted_x[mid - 1] + sorted_x[mid]) / 2.0
    else:
        return sorted_x[mid]


def mad_operator(x: torch.Tensor) -> torch.Tensor:
    """计算平均绝对偏差"""
    if len(x) == 0:
        return torch.tensor(0.0, device=device)
    median = med_operator(x)
    abs_dev = torch.abs(x - median)
    return torch.mean(abs_dev)


def wma_operator(x: torch.Tensor) -> torch.Tensor:
    """加权移动平均"""
    n = len(x)
    if n == 0:
        return torch.tensor(0.0, device=device)
    weights = torch.arange(1, n + 1, dtype=torch.float32, device=device)
    return torch.sum(x * weights) / torch.sum(weights)


def ema_operator(x: torch.Tensor, alpha=0.3) -> torch.Tensor:
    """指数移动平均"""
    n = len(x)
    if n == 0:
        return torch.tensor(0.0, device=device)

    result = torch.zeros(n, device=device)
    result[0] = x[0]

    for i in range(1, n):
        result[i] = alpha * x[i] + (1 - alpha) * result[i - 1]

    return result[-1]


# 更新运算符函数字典
OPERATOR_FUNCTIONS = {
    # 二元操作符
    '+': lambda a, b: a + b,
    '-': lambda a, b: a - b,
    '*': lambda a, b: a * b,
    '/': safe_divide,
    '>': lambda a, b: (a > b).float(),
    '<': lambda a, b: (a < b).float(),
    '>=': lambda a, b: (a >= b).float(),
    '<=': lambda a, b: (a <= b).float(),
    '==': lambda a, b: (a == b).float(),
    '!=': lambda a, b: (a != b).float(),
    'And': lambda a, b: torch.logical_and(a != 0, b != 0).float(),
    'Or': lambda a, b: torch.logical_or(a != 0, b != 0).float(),

    # 一元操作符
    'Abs': lambda a: torch.abs(a),
    'Log': safe_log,
    'Sqrt': safe_sqrt,
    'Sign': lambda a: torch.sign(a),
    'Inv': safe_inv,
    'Neg': lambda a: -a,

    # 截面运算符
    'Greater': lambda a, b: (a > b).float(),
    'Less': lambda a, b: (a < b).float(),

    # 时间序列运算符
    'Ref': lambda x, t: ref_operator(x, t),
    'Mean': lambda x, t: ts_window_operator(x, t, torch.mean),
    'Med': lambda x, t: ts_window_operator(x, t, med_operator),
    'Sum': lambda x, t: ts_window_operator(x, t, torch.sum),
    'Std': lambda x, t: ts_window_operator(x, t, safe_std),
    'Var': lambda x, t: ts_window_operator(x, t, lambda w: torch.var(w, unbiased=True) if len(w) > 1 else 0.0),
    'Max': lambda x, t: ts_window_operator(x, t, torch.max),
    'Min': lambda x, t: ts_window_operator(x, t, torch.min),
    'Mad': lambda x, t: ts_window_operator(x, t, mad_operator),
    'Delta': lambda x, t: delta_operator(x, t),
    'WMA': lambda x, t: ts_window_operator(x, t, wma_operator),
    'EMA': lambda x, t: ts_window_operator(x, t, ema_operator),
    'Cov': lambda x, y, t: ts_binary_window_operator(x, y, t, safe_cov),
    'Corr': lambda x, y, t: ts_binary_window_operator(x, y, t, safe_corr),
}


class AlphaGenerator:
    """生成公式化alpha因子"""

    def __init__(self, max_length=30):  # 增加最大长度以支持复杂表达式
        self.max_length = max_length
        self.token_list = self._create_token_list()
        self.token_to_idx = {token: idx for idx, token in enumerate(self.token_list)}
        self.idx_to_token = {idx: token for idx, token in enumerate(self.token_list)}

        # 定义运算符元数
        self.operator_arity = {
            # 一元运算符
            **{op: 1 for op in TOKENS['cs_unary_operators']},
            # 二元运算符
            **{op: 2 for op in TOKENS['cs_binary_operators']},
            # 时间序列一元运算符
            **{op: 2 for op in TOKENS['ts_unary_operators']},
            # 时间序列二元运算符
            **{op: 3 for op in TOKENS['ts_binary_operators']}
        }

    def _create_token_list(self) -> List[str]:
        """创建所有可能的token列表"""
        tokens = []
        for category in TOKENS:
            if category != 'terminals':  # 不包括结束符
                tokens.extend(TOKENS[category])
        tokens.append('END')  # 添加结束符
        return tokens

    def is_valid_rpn(self, tokens: List[str]) -> bool:
        """检查RPN表达式是否有效"""
        stack_size = 0
        for token in tokens:
            if token == 'END':
                continue

            if token in self.operator_arity:
                arity = self.operator_arity[token]
                if stack_size < arity:
                    return False  # 操作数不足
                stack_size -= arity - 1
            else:  # 操作数（特征或常量）
                stack_size += 1

        return stack_size == 1  # 最终栈中应剩1个结果

    def generate_expression(self, token_sequence: List[str], data: pd.DataFrame) -> torch.Tensor:
        """根据token序列生成alpha因子值"""
        # 有效性预检
        if not self.is_valid_rpn(token_sequence):
            n_samples = len(data)
            return torch.zeros(n_samples, dtype=torch.float32, device=device)

        stack = []
        n_samples = len(data)

        # 将数据转换为GPU张量
        data_tensors = {}
        for col in data.columns:
            data_tensors[col] = torch.tensor(data[col].values, dtype=torch.float32, device=device)

        # 跟踪堆栈深度
        stack_depth = 0

        for token in token_sequence:
            if token == 'END':
                break

            # 处理特征
            if token in TOKENS['features']:
                stack.append(data_tensors[token])
                stack_depth += 1

            # 处理常量（支持负常数）
            elif token in TOKENS['constants']:
                const_str = token.split('_')[1]
                try:
                    # 处理负常数
                    if const_str.startswith('-'):
                        const_value = -float(const_str[1:])
                    else:
                        const_value = float(const_str)
                except:
                    const_value = 0.0
                stack.append(torch.full((n_samples,), const_value, dtype=torch.float32, device=device))
                stack_depth += 1

            # 处理截面一元运算符
            elif token in TOKENS['cs_unary_operators']:
                if stack_depth < 1:
                    return torch.zeros(n_samples, device=device)
                a = stack.pop()
                stack_depth -= 1
                result = OPERATOR_FUNCTIONS[token](a)
                stack.append(result)
                stack_depth += 1

            # 处理截面二元运算符
            elif token in TOKENS['cs_binary_operators']:
                if stack_depth < 2:
                    return torch.zeros(n_samples, device=device)
                b = stack.pop()
                a = stack.pop()
                stack_depth -= 2
                result = OPERATOR_FUNCTIONS[token](a, b)
                stack.append(result)
                stack_depth += 1

            # 处理时间序列一元运算符 - 参数顺序：数据序列在前，时间窗口在后
            elif token in TOKENS['ts_unary_operators']:
                if stack_depth < 2:
                    return torch.zeros(n_samples, device=device)
                t = stack.pop()  # 时间窗口参数
                x = stack.pop()  # 数据序列
                stack_depth -= 2
                result = OPERATOR_FUNCTIONS[token](x, t)
                stack.append(result)
                stack_depth += 1

            # 处理时间序列二元运算符 - 参数顺序：数据序列1, 数据序列2, 时间窗口
            elif token in TOKENS['ts_binary_operators']:
                if stack_depth < 3:
                    return torch.zeros(n_samples, device=device)
                t = stack.pop()  # 时间窗口参数
                y = stack.pop()  # 第二个数据序列
                x = stack.pop()  # 第一个数据序列
                stack_depth -= 3
                result = OPERATOR_FUNCTIONS[token](x, y, t)
                stack.append(result)
                stack_depth += 1

        # 返回结果
        if stack and stack_depth == 1:
            result = stack.pop()
            # 确保结果有效
            result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)

            # 检查是否为常数序列（波动很小）
            if torch.std(result) < 1e-10:
                return torch.zeros(n_samples, dtype=torch.float32, device=device)

            return result
        return torch.zeros(n_samples, dtype=torch.float32, device=device)


class AlphaCombinationModel:
    """Alpha组合模型（线性模型）"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LinearRegression()
        self.weights = None

    def normalize(self, alpha_values: torch.Tensor) -> np.ndarray:
        """标准化alpha值（公式4）"""
        # 将GPU张量转回CPU进行标准化
        if isinstance(alpha_values, torch.Tensor):
            alpha_values = alpha_values.cpu().numpy()

        with np.errstate(invalid='ignore', divide='ignore'):
            mean_val = np.mean(alpha_values)
            std_val = np.std(alpha_values)
            if std_val > 1e-10:
                return (alpha_values - mean_val) / std_val
            return alpha_values - mean_val

    def fit(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        训练组合模型（公式5）
        X: alpha因子矩阵 (n_samples, n_features)
        y: 目标值 (n_samples,)
        返回：IC值
        """
        # 标准化每个alpha因子
        X_normalized = np.apply_along_axis(self.normalize, 0, X)
        X_normalized = np.nan_to_num(X_normalized, nan=0.0)

        # 训练线性模型
        try:
            self.model.fit(X_normalized, y)
            self.weights = self.model.coef_
        except Exception as e:
            print(f"Error in linear regression: {e}")
            return 0.0

        # 计算组合alpha值
        combined_alpha = X_normalized @ self.weights

        # 计算信息系数IC（公式1）
        ic = self.calculate_ic(combined_alpha, y)
        return ic

    def calculate_ic(self, alpha_values: torch.Tensor, y: np.ndarray) -> float:
        """计算信息系数IC（公式1）"""
        # 标准化alpha值和目标值
        alpha_norm = self.normalize(alpha_values)
        y_norm = self.normalize(y)

        # 计算Pearson相关系数
        valid_mask = (~np.isnan(alpha_norm)) & (~np.isnan(y_norm))
        if np.sum(valid_mask) < 2:
            return 0.0

        alpha_valid = alpha_norm[valid_mask]
        y_valid = y_norm[valid_mask]

        # 检查标准差是否为0（常数序列）
        if np.std(alpha_valid) < 1e-10 or np.std(y_valid) < 1e-10:
            return 0.0

        with np.errstate(invalid='ignore', divide='ignore'):
            corr = np.corrcoef(alpha_valid, y_valid)[0, 1]
            if np.isnan(corr):
                return 0.0
            return corr


class AlphaGeneratorEnv(gym.Env):
    """Alpha生成器环境（MDP）"""

    def __init__(self, data: pd.DataFrame, target: np.ndarray, existing_alphas: List[List[str]] = None):
        super(AlphaGeneratorEnv, self).__init__()
        self.data = data
        self.target = target  # 目标值（如未来收益）
        self.alpha_generator = AlphaGenerator()
        self.combination_model = AlphaCombinationModel()

        # 现有的alpha因子集合
        self.existing_alphas = existing_alphas if existing_alphas else []

        # 动作空间：所有可能的token
        self.action_space = gym.spaces.Discrete(len(self.alpha_generator.token_list))

        # 状态空间：当前token序列（固定长度）
        self.observation_space = gym.spaces.Box(
            low=0, high=len(self.alpha_generator.token_list),
            shape=(self.alpha_generator.max_length + 1,),  # 增加堆栈深度
            dtype=np.int32
        )

        self.reset()

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        """重置环境"""
        super().reset(seed=seed)
        self.current_step = 0
        self.current_sequence = []
        self.stack_depth = 0  # 堆栈深度
        self.terminated = False
        self.valid_actions = self._get_valid_actions()
        return self._get_observation(), {'valid_actions': self.valid_actions}

    def _get_observation(self) -> np.ndarray:
        """获取当前状态"""
        # 将token序列转换为索引表示
        obs = np.full(self.alpha_generator.max_length + 1, 0)  # 增加堆栈深度
        for i, token in enumerate(self.current_sequence):
            if i < self.alpha_generator.max_length:
                obs[i] = self.alpha_generator.token_to_idx[token]
        # 最后一个元素表示堆栈深度
        obs[-1] = min(self.stack_depth, self.alpha_generator.max_length)
        return obs

    def _get_valid_actions(self) -> List[int]:
        """获取有效动作（考虑堆栈深度）"""
        if self.terminated or len(self.current_sequence) >= self.alpha_generator.max_length:
            return []

        valid_tokens = []

        # 可以添加特征或常量
        valid_tokens.extend(TOKENS['features'])
        valid_tokens.extend(TOKENS['constants'])

        # 可以添加一元运算符
        if self.stack_depth >= 1:
            valid_tokens.extend(TOKENS['cs_unary_operators'])

        # 可以添加二元运算符
        if self.stack_depth >= 2:
            valid_tokens.extend(TOKENS['cs_binary_operators'])
            valid_tokens.extend(TOKENS['ts_unary_operators'])
            valid_tokens.extend(TOKENS['ts_binary_operators'])

        # 可以添加结束符
        if self.stack_depth == 1 and len(self.current_sequence) > 0:
            valid_tokens.append('END')

        # 禁止运算符连续出现
        if len(self.current_sequence) > 0:
            last_token = self.current_sequence[-1]
            if last_token in self.alpha_generator.operator_arity:
                # 运算符后不能接其他运算符
                valid_tokens = [t for t in valid_tokens
                                if t not in self.alpha_generator.operator_arity]

        # 转换为动作ID
        valid_actions = []
        for token in set(valid_tokens):
            if token in self.alpha_generator.token_to_idx:
                valid_actions.append(self.alpha_generator.token_to_idx[token])

        return valid_actions

    def _update_stack_depth(self, token: str):
        """更新堆栈深度 - 精确处理运算符消耗"""
        if token in TOKENS['features'] + TOKENS['constants']:
            self.stack_depth += 1
        elif token in TOKENS['cs_unary_operators']:
            # 一元运算符消耗一个操作数，产生一个结果
            if self.stack_depth >= 1:
                self.stack_depth -= 1
        elif token in TOKENS['cs_binary_operators']:
            # 二元运算符消耗两个操作数，产生一个结果
            if self.stack_depth >= 2:
                self.stack_depth -= 1
        elif token in TOKENS['ts_unary_operators']:
            # 时间序列一元运算符消耗两个操作数（数据和窗口），产生一个结果
            if self.stack_depth >= 2:
                self.stack_depth -= 1
        elif token in TOKENS['ts_binary_operators']:
            # 时间序列二元运算符消耗三个操作数（两个数据和窗口），产生一个结果
            if self.stack_depth >= 3:
                self.stack_depth -= 2

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """执行一个动作"""
        if self.terminated:
            return self._get_observation(), 0.0, True, False, {'valid_actions': []}

        token = self.alpha_generator.idx_to_token[action]
        self.current_sequence.append(token)
        self.current_step += 1

        # 更新堆栈深度
        self._update_stack_depth(token)

        # 检查是否结束
        terminated = False
        truncated = False
        reward = 0.0

        if token == 'END' or len(self.current_sequence) >= self.alpha_generator.max_length:
            terminated = True
            self.terminated = True

            # 检查表达式是否有效
            if self.stack_depth == 1:
                try:
                    # 移除END标记
                    expr_tokens = self.current_sequence
                    if expr_tokens[-1] == 'END':
                        expr_tokens = expr_tokens[:-1]

                    # 生成alpha值
                    alpha_values = self.alpha_generator.generate_expression(expr_tokens, self.data)

                    # DEBUG: 打印生成的alpha值
                    # print(f"Generated alpha values: {alpha_values[:5]}...")

                    # 计算奖励
                    reward = self._calculate_reward(expr_tokens, alpha_values)
                except Exception as e:
                    print(f"Error in reward calculation: {e}")
                    reward = -1.0
            else:
                # 无效表达式惩罚
                reward = -2.0

        # 更新有效动作
        self.valid_actions = self._get_valid_actions()

        return self._get_observation(), reward, terminated, truncated, {'valid_actions': self.valid_actions}

    def _calculate_reward(self, expr_tokens: List[str], alpha_values: torch.Tensor) -> float:
        """计算奖励（公式2,3）"""
        # RPN有效性检查
        if not self.alpha_generator.is_valid_rpn(expr_tokens):
            return -2.0  # 无效表达式惩罚

        # 检查语义合法性
        if self._is_semantically_invalid(alpha_values, expr_tokens):
            return -1.0

        # 如果生成无效因子，返回负奖励
        if torch.all(alpha_values == 0) or torch.isnan(alpha_values).any() or torch.isinf(alpha_values).any():
            return -1.0

        # 计算新因子的IC
        try:
            target_np = self.target
            new_ic = self.combination_model.calculate_ic(alpha_values, target_np)
            if np.isnan(new_ic):
                new_ic = 0.0
        except Exception as e:
            print(f"Error calculating IC: {e}")
            new_ic = 0.0

        # 添加到现有因子集合
        all_alphas = self.existing_alphas + [expr_tokens]

        # 计算所有因子的值
        X = np.zeros((len(self.data), len(all_alphas)))
        for i, alpha_seq in enumerate(all_alphas):
            try:
                alpha_val = self.alpha_generator.generate_expression(alpha_seq, self.data)
                alpha_val = torch.nan_to_num(alpha_val, nan=0.0, posinf=0.0, neginf=0.0)
                X[:, i] = self.combination_model.normalize(alpha_val)
            except Exception as e:
                print(f"Error generating alpha {i}: {e}")
                X[:, i] = 0.0

        # 训练组合模型并获取IC
        try:
            combined_ic = self.combination_model.fit(X, self.target)
            if np.isnan(combined_ic):
                combined_ic = 0.0
        except Exception as e:
            print(f"Error fitting combination model: {e}")
            combined_ic = 0.0

        # 计算复杂度惩罚
        complexity = len(expr_tokens)
        complexity_penalty = min(0.03 * complexity, 0.3)  # 降低惩罚强度

        # 多样性奖励（表达式结构复杂性）
        # 从表达式中排除特征和常量，只保留运算符
        operator_tokens = set(expr_tokens) - set(TOKENS['features'] + TOKENS['constants'])
        unique_operators = len(operator_tokens)
        diversity_reward = 0.1 * unique_operators

        # 奖励为新因子IC和组合IC的加权和
        base_reward = 0.7 * combined_ic + 0.3 * new_ic

        # 常量因子惩罚
        if all(token in TOKENS['constants'] for token in expr_tokens):
            base_reward *= 0.1  # 常量因子奖励减半

        return base_reward - complexity_penalty + diversity_reward

    def _is_semantically_invalid(self, values: torch.Tensor, tokens: list) -> bool:
        """检查表达式是否语义合法 - 增强检查"""
        # 1. 检查NaN或Inf
        if torch.isnan(values).any() or torch.isinf(values).any():
            return True

        # 2. 检查特定运算符的语义约束
        for i, token in enumerate(tokens):
            # 对数运算符不能应用于非正值
            if token == 'Log':
                if (values < 0).any():
                    return True

            # 除法不能除以零
            if token == '/':
                if i > 0 and tokens[i - 1] in TOKENS['features']:
                    divisor_feature = tokens[i - 1]
                    divisor_values = self.data[divisor_feature].values
                    if np.any(np.abs(divisor_values) < 1e-10):
                        return True
                elif i > 0 and tokens[i - 1] in TOKENS['constants']:
                    divisor_value = float(tokens[i - 1].split('_')[1])
                    if abs(divisor_value) < 1e-10:
                        return True

            # 平方根不能应用于负数
            if token == 'Sqrt':
                if (values < 0).any():
                    return True

        return False


class AlphaGenerationCallback(BaseCallback):
    """Alpha生成回调函数 - 增加日志输出"""

    def __init__(self, env, check_freq: int = 1000, verbose: int = 1):
        super(AlphaGenerationCallback, self).__init__(verbose)
        self.env = env
        self.check_freq = check_freq
        self.best_reward = -np.inf
        self.best_alpha = None
        self.best_ic = -np.inf
        self.best_combined_ic = -np.inf

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            try:
                current_env = self.env.envs[0]

                # 跳过已终止的环境
                if hasattr(current_env, 'terminated') and current_env.terminated:
                    return True

                # 获取当前序列
                current_alpha = current_env.current_sequence
                if 'END' in current_alpha:
                    end_index = current_alpha.index('END')
                    current_alpha = current_alpha[:end_index]
                else:
                    current_alpha = current_alpha.copy()

                # 计算当前奖励
                try:
                    # 生成alpha值
                    alpha_val = current_env.alpha_generator.generate_expression(
                        current_alpha, current_env.data
                    )
                    # 计算奖励
                    current_reward = current_env._calculate_reward(current_alpha, alpha_val)
                except:
                    current_reward = -1.0

                # 计算当前IC
                try:
                    current_ic = current_env.combination_model.calculate_ic(
                        alpha_val, current_env.target
                    )
                except Exception as e:
                    current_ic = -1.0

                # 计算组合IC
                try:
                    all_alphas = current_env.existing_alphas + [current_alpha]
                    X = np.zeros((len(current_env.data), len(all_alphas)))
                    for i, seq in enumerate(all_alphas):
                        try:
                            val = current_env.alpha_generator.generate_expression(seq, current_env.data)
                            X[:, i] = current_env.combination_model.normalize(val)
                        except:
                            X[:, i] = 0.0

                    # 检查目标值是否有效
                    if np.std(current_env.target) < 1e-10:
                        print("Warning: Target values are constant!")
                        combined_ic = 0.0
                    else:
                        combined_ic = current_env.combination_model.fit(X, current_env.target)
                except Exception as e:
                    print(f"Error calculating combined IC: {e}")
                    combined_ic = 0.0

                if current_reward > self.best_reward:
                    self.best_reward = current_reward
                    self.best_alpha = current_alpha
                    self.best_ic = current_ic
                    self.best_combined_ic = combined_ic
                    if self.verbose > 0:
                        print(
                            f"Step {self.n_calls}: New best alpha - {self.best_alpha}, "
                            f"Reward: {self.best_reward:.4f}, IC: {self.best_ic:.4f}, "
                            f"Combined IC: {self.best_combined_ic:.4f}")
            except Exception as e:
                print(f"Error in callback: {e}")

        return True


def compute_rsi(series, period=14):
    """计算相对强弱指数(RSI)"""
    delta = series.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)

    avg_gain = gain.rolling(window=period).mean()
    avg_loss = loss.rolling(window=period).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def prepare_data_from_dict(stock_data, target_code):
    """从load_stock_data返回的数据中准备指定股票的数据"""
    data = stock_data[target_code]

    # 确保所有数组长度一致
    min_length = min(len(data['dates']), len(data['closes']),
                     len(data['highs']), len(data['volumes']))

    if min_length == 0:
        raise ValueError(f"No valid data for stock {target_code}")

    # 创建DataFrame - 只取所有数组都有的部分
    df = pd.DataFrame({
        'Date': data['dates'][:min_length],
        'Close': data['closes'][:min_length],
        'High': data['highs'][:min_length],
        'Volume': data['volumes'][:min_length]
    })

    # 使用昨日收盘价作为今日开盘价
    df['Open'] = df['Close'].shift(1)

    # 简化处理最低价（取当日收盘价和最高价的较小值）
    df['Low'] = df[['Close', 'High']].min(axis=1)

    # 分钟级数据特征增强
    df['VWAP'] = (df['Volume'] * (df['High'] + df['Low'] + df['Close']) / 3).cumsum() / df['Volume'].cumsum()
    df['Spread'] = df['High'] - df['Low']
    df['Return'] = df['Close'].pct_change()

    # 添加技术指标
    df['SMA_10'] = df['Close'].rolling(window=10).mean()
    df['EMA_20'] = df['Close'].ewm(span=20).mean()
    df['RSI'] = compute_rsi(df['Close'])

    # 计算目标值（未来收益）
    df['next_return'] = df['Close'].pct_change().shift(-1)

    # 删除缺失值
    df = df.dropna()

    # 检查目标值是否有效
    if np.std(df['next_return']) < 1e-10:
        print(f"Warning: Target values are constant for {target_code}!")
        # 添加微小噪声避免全零
        df['next_return'] += np.random.normal(0, 1e-5, len(df))

    # 选择特征
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'VWAP', 'Spread', 'Return', 'SMA_10', 'EMA_20', 'RSI']

    # 归一化
    scaler = MinMaxScaler()
    df[features] = scaler.fit_transform(df[features])

    # 获取目标值
    target = df['next_return'].values

    return df[features], target


def load_stock_data(data_dir, target_codes, start_date=None, end_date=None):
    """加载所有目标股票的收盘价数据"""
    # 转换起始日期和结束日期为date对象
    if start_date is not None:
        if isinstance(start_date, str):
            start_date = datetime.datetime.strptime(start_date, '%Y-%m-%d').date()
        elif isinstance(start_date, datetime.datetime):
            start_date = start_date.date()
    if end_date is not None:
        if isinstance(end_date, str):
            end_date = datetime.datetime.strptime(end_date, '%Y-%m-%d').date()
        elif isinstance(end_date, datetime.datetime):
            end_date = end_date.date()

    files = []
    for f in os.listdir(data_dir):
        if f.startswith('hs_quant_base_') and f.endswith('.json'):
            date_str = f.split('_')[3].split('.')[0]
            date = datetime.datetime.strptime(date_str, '%Y%m%d').date()
            files.append((date, os.path.join(data_dir, f)))
    files.sort(key=lambda x: x[0])

    # 根据日期范围过滤文件
    if start_date is not None or end_date is not None:
        files = [
            (date, path) for date, path in files
            if (start_date is None or date >= start_date) and
               (end_date is None or date <= end_date)
        ]

    trading_dates = [date for date, _ in files]  # 提取回测区间内交易日
    stock_data = {code: {'dates': [], 'closes': [], 'volumes': [], 'highs': []} for code in target_codes}

    for date, file_path in files:
        date_str = date.strftime('%Y-%m-%d')
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except:
                    continue
                for code in data.keys():
                    if code in target_codes:
                        stock_info = data[code]
                        if 'd' in stock_info and stock_info['d']:
                            # 计算日级别成交量（所有分钟成交量之和）
                            day_volume = sum(minute_data[5] for minute_data in stock_info['d'])
                            # 获取当日14：40的收盘价
                            last_minute_data = stock_info['d'][-1]
                            if len(stock_info['d']) > 21:
                                last_minute_data = stock_info['d'][-20]
                            close_price = last_minute_data[2]
                            max_price = max(minute_data[3] for minute_data in stock_info['d'])

                            stock_data[code]['dates'].append(date_str)
                            stock_data[code]['closes'].append(close_price)
                            stock_data[code]['highs'].append(max_price)
                            stock_data[code]['volumes'].append(day_volume)

    return stock_data, trading_dates


def train_alpha_generator(data: pd.DataFrame, target: np.ndarray, existing_alphas: List[List[str]] = None):
    """训练Alpha生成器"""
    # 创建环境
    env = AlphaGeneratorEnv(data, target, existing_alphas)
    env = DummyVecEnv([lambda: env])

    # 创建回调
    callback = AlphaGenerationCallback(env)

    # 创建PPO模型（使用MlpPolicy），启用GPU加速
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=1e-4,
        n_steps=4096,  # 增加采样步数以处理更多数据
        batch_size=256,  # 增加批量大小以利用GPU并行能力
        n_epochs=10,  # 减少训练轮数防止过拟合
        gamma=0.95,  # 稍低的折扣因子，更关注近期奖励
        gae_lambda=0.95,  # 调整GAE参数
        clip_range=0.15,  # 减少剪切范围
        ent_coef=0.01,  # 添加熵系数鼓励探索
        max_grad_norm=0.5,  # 梯度裁剪防止梯度爆炸
        device=device,  # 指定使用GPU
        policy_kwargs={
            'net_arch': {'pi': [256, 256],  # 策略网络
                         'vf': [256, 256]  # 值网络
                         }  # 修复警告：使用字典而不是列表
        }
    )

    # 训练模型
    model.learn(
        total_timesteps=1_500_000,
        callback=callback,
        log_interval=10,  # 每10步记录一次
        progress_bar=True  # 进度条
    )

    # 获取最佳alpha
    best_alpha = callback.best_alpha
    if best_alpha and best_alpha[-1] == 'END':
        best_alpha = best_alpha[:-1]

    return model, best_alpha, callback.best_ic


def incremental_combination_optimization(alphas: List[List[str]], data: pd.DataFrame, target: np.ndarray,
                                         min_ic: float = 0.05, max_alphas: int = 20) -> Tuple[
    List[List[str]], np.ndarray]:
    """
    增量组合模型优化（算法1）
    返回：优化后的alpha子集和权重
    """
    combination_model = AlphaCombinationModel()
    selected_alphas = []
    weights = []

    # 计算每个alpha的IC
    alpha_ics = []
    for alpha_seq in alphas:
        try:
            alpha_val = AlphaGenerator().generate_expression(alpha_seq, data)
            ic = combination_model.calculate_ic(alpha_val, target)
            alpha_ics.append(ic)
        except:
            alpha_ics.append(-1.0)

    # 按IC降序排序
    sorted_indices = np.argsort(alpha_ics)[::-1]

    for idx in sorted_indices:
        if len(selected_alphas) >= max_alphas:
            break

        alpha_seq = alphas[idx]
        try:
            alpha_val = AlphaGenerator().generate_expression(alpha_seq, data)
        except:
            continue

        # 添加到当前集合
        candidate_alphas = selected_alphas + [alpha_seq]

        # 计算所有因子的值
        X = np.zeros((len(data), len(candidate_alphas)))
        for i, seq in enumerate(candidate_alphas):
            try:
                val = AlphaGenerator().generate_expression(seq, data)
                X[:, i] = combination_model.normalize(val)
            except:
                X[:, i] = 0.0

        # 训练组合模型
        try:
            ic = combination_model.fit(X, target)
        except:
            ic = 0.0

        # 如果IC达到阈值，则保留
        if ic > min_ic:
            selected_alphas = candidate_alphas
            weights = combination_model.weights

    return selected_alphas, weights


if __name__ == "__main__":
    # 配置参数
    config = {
        'start_date': '2024-05-06',
        'end_date': '2025-07-25',
        'data_dir': 'D:/tool/dataset/quant_data',
        'target_codes': ['000560'],
        'max_epochs': 100,  # 生成alpha因子的轮数
        'max_alphas': 10  # 最终因子数量
    }

    print("Loading stock data...")
    stock_data, trading_dates = load_stock_data(
        config['data_dir'],
        config['target_codes'],
        config['start_date'],
        config['end_date']
    )
    print(f"Loaded data for {len(stock_data)} stocks, {len(trading_dates)} trading days")

    # 存储所有生成的alpha
    all_generated_alphas = []

    # 选择第一个股票作为训练数据
    target_code = config['target_codes'][0]
    print(f"\nUsing stock {target_code} for alpha generation")

    # 准备数据
    try:
        data, target = prepare_data_from_dict(stock_data, target_code)
        print(f"Data shape: {data.shape}, Target shape: {target.shape}")

        # 检查目标值标准差
        target_std = np.std(target)
        print(f"Target standard deviation: {target_std:.6f}")
        if target_std < 1e-5:
            print("Warning: Target values have very low variability!")
            # 添加微小噪声避免全零
            target += np.random.normal(0, 1e-5, len(target))
    except Exception as e:
        print(f"Error preparing data: {e}")
        sys.exit(1)

    # 多轮生成alpha因子
    for epoch in range(config['max_epochs']):
        print(f"\n=== Generating Alpha {epoch + 1} ===")
        try:
            model, best_alpha, best_ic = train_alpha_generator(data, target, all_generated_alphas)
        except Exception as e:
            print(f"Error training alpha generator: {e}")
            continue

        if best_alpha:
            all_generated_alphas.append(best_alpha)
            print(f"Generated Alpha: {best_alpha}, IC: {best_ic:.4f}")

        # 每生成3个alpha进行一次优化
        if len(all_generated_alphas) >= 3:
            try:
                selected_alphas, weights = incremental_combination_optimization(
                    all_generated_alphas, data, target,
                    max_alphas=config['max_alphas']
                )
                print(f"Optimized Alpha Set ({len(selected_alphas)} factors):")
                for i, alpha in enumerate(selected_alphas):
                    print(f"  Alpha {i + 1}: {alpha}, Weight: {weights[i]:.4f}")
            except Exception as e:
                print(f"Error in incremental optimization: {e}")

    # 最终优化
    try:
        selected_alphas, weights = incremental_combination_optimization(
            all_generated_alphas, data, target,
            max_alphas=config['max_alphas']
        )

        print("\n=== Final Optimized Alpha Set ===")
        for i, alpha in enumerate(selected_alphas):
            print(f"Alpha {i + 1}: {alpha}, Weight: {weights[i]:.4f}")

        # 保存最终alpha集合
        with open('optimized_alphas.txt', 'w') as f:
            for i, alpha in enumerate(selected_alphas):
                f.write(f"Alpha {i + 1}: {' '.join(alpha)}, Weight: {weights[i]:.4f}\n")
    except Exception as e:
        print(f"Error in final optimization: {e}")