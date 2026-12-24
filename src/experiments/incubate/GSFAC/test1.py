import os
# os.environ['DISABLE_TENSORBOARD_LOGGING'] = '1'
#
#
# # --- 添加tensorboard兼容性修复 ---
# try:
#     import tensorflow as tf
#
#     # 尝试创建必要的属性
#     if not hasattr(tf, 'io'):
#         try:
#             # 尝试使用兼容层
#             tf.io = tf.compat.v1.io
#         except AttributeError:
#             # 如果兼容层也不存在，创建虚拟属性
#             class DummyTFModule:
#                 def gfile(self, *args, **kwargs):
#                     pass
#             tf.io = DummyTFModule()
# except ImportError:
#     # 如果TensorFlow完全未安装，创建完整的虚拟模块
#     class DummyTF:
#         class compat:
#             class v1:
#                 io = None
#
#         class io:
#             class gfile:
#                 @staticmethod
#                 def join(*args):
#                     return os.path.join(*args)
#
#                 @staticmethod
#                 def exists(path):
#                     return os.path.exists(path)
#
#                 @staticmethod
#                 def open(path, mode):
#                     return open(path, mode)
#
#
#     tf = DummyTF()
#     import sys
#
#     sys.modules['tensorflow'] = tf

# --- 兼容性修复结束 ---


import sys
import gym
import json
import datetime
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch.cuda
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from typing import List, Dict, Tuple, Callable

# 设置根目录
root_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(root_dir)
print(torch.cuda.is_available())
# 定义token类型和操作符
TOKENS = {
    'operators': ['+', '-', '*', '/', '>', '<', '>=', '<=', '==', '!=', 'and', 'or'],
    'unary_operators': ['neg', 'abs', 'log', 'sqrt', 'sign', 'inv'],
    'features': ['Open', 'High', 'Low', 'Close', 'Volume'],
    'constants': ['const_1', 'const_2', 'const_0.5', 'const_0.1', 'const_10'],
    'functions': ['mean', 'std', 'max', 'min', 'corr', 'cov'],
    'terminals': ['END']
}

# 运算符对应的函数实现
OPERATOR_FUNCTIONS = {
    '+': lambda a, b: a + b,
    '-': lambda a, b: a - b,
    '*': lambda a, b: a * b,
    '/': lambda a, b: a / b if b != 0 else 0,
    '>': lambda a, b: float(a > b),
    '<': lambda a, b: float(a < b),
    '>=': lambda a, b: float(a >= b),
    '<=': lambda a, b: float(a <= b),
    '==': lambda a, b: float(a == b),
    '!=': lambda a, b: float(a != b),
    'and': lambda a, b: float(a and b),
    'or': lambda a, b: float(a or b),


    'neg': lambda a: -a,
    'abs': lambda a: abs(a),
    'log': lambda a: np.log(abs(a)) if a != 0 else 0,
    'sqrt': lambda a: np.sqrt(abs(a)),
    'sign': lambda a: np.sign(a) if a != 0 else 0,
    'inv': lambda a: 1 / a if a != 0 else 0,
    'mean': lambda x: np.mean(x),
    'std': lambda x: np.std(x),
    'max': lambda x: np.max(x),
    'min': lambda x: np.min(x),
    'corr': lambda x, y: np.corrcoef(x, y)[0, 1] if len(x) > 1 else 0,
    'cov': lambda x, y: np.cov(x, y)[0, 1] if len(x) > 1 else 0
}


class AlphaGenerator:
    """生成公式化alpha因子"""

    def __init__(self, max_length=20):
        self.max_length = max_length
        self.token_list = self._create_token_list()
        self.token_to_idx = {token: idx for idx, token in enumerate(self.token_list)}
        self.idx_to_token = {idx: token for idx, token in enumerate(self.token_list)}

    def _create_token_list(self) -> List[str]:
        """创建所有可能的token列表"""
        tokens = []
        for category in TOKENS:
            if category != 'terminals':  # 不包括结束符
                tokens.extend(TOKENS[category])
        tokens.append('END')  # 添加结束符
        return tokens

    def generate_expression(self, token_sequence: List[str], data: pd.DataFrame) -> np.ndarray:
        """根据token序列生成alpha因子值"""
        stack = []
        window_size = 5  # 时间序列操作的时间窗口

        for token in token_sequence:
            if token in TOKENS['features']:
                # 特征值
                stack.append(data[token].values)
            elif token in TOKENS['constants']:
                # 常量值
                const_value = float(token.split('_')[1])
                stack.append(np.full(len(data), const_value))
            elif token in TOKENS['unary_operators']:
                # 一元操作符
                if len(stack) < 1:
                    return np.zeros(len(data))
                a = stack.pop()
                result = OPERATOR_FUNCTIONS[token](a)
                stack.append(result)
            elif token in TOKENS['functions']:
                # 时间序列函数
                if len(stack) < 1:
                    return np.zeros(len(data))
                a = stack.pop()

                # 应用时间序列函数
                result = []
                for i in range(len(a)):
                    start_idx = max(0, i - window_size + 1)
                    window = a[start_idx:i + 1]
                    result.append(OPERATOR_FUNCTIONS[token](window))
                stack.append(np.array(result))
            elif token in TOKENS['operators']:
                # 二元操作符
                if len(stack) < 2:
                    return np.zeros(len(data))
                b = stack.pop()
                a = stack.pop()
                result = OPERATOR_FUNCTIONS[token](a, b)
                stack.append(result)
            elif token == 'END':
                break

        if stack:
            return stack.pop()
        return np.zeros(len(data))


class AlphaCombinationModel:
    """Alpha组合模型（线性模型）"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LinearRegression()
        self.weights = None

    def normalize(self, alpha_values: np.ndarray) -> np.ndarray:
        """标准化alpha值（公式4）"""
        # 实现论文中的标准化算子N
        mean_val = np.mean(alpha_values)
        std_val = np.std(alpha_values)
        if std_val > 0:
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

        # 训练线性模型
        self.model.fit(X_normalized, y)
        self.weights = self.model.coef_

        # 计算组合alpha值
        combined_alpha = X_normalized @ self.weights

        # 计算信息系数IC（公式1）
        ic = self.calculate_ic(combined_alpha, y)
        return ic

    def calculate_ic(self, alpha_values: np.ndarray, y: np.ndarray) -> float:
        """计算信息系数IC（公式1）"""
        # 标准化alpha值和目标值
        alpha_norm = self.normalize(alpha_values)
        y_norm = self.normalize(y)

        # 计算Pearson相关系数
        return np.corrcoef(alpha_norm, y_norm)[0, 1]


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
            shape=(self.alpha_generator.max_length,),
            dtype=np.int32
        )

        self.reset()

    def reset(self):
        """重置环境"""
        self.current_step = 0
        self.current_sequence = []
        self.valid_actions = self._get_valid_actions()
        return self._get_observation()

    def _get_observation(self) -> np.ndarray:
        """获取当前状态"""
        # 将token序列转换为索引表示
        obs = np.full(self.alpha_generator.max_length, len(self.alpha_generator.token_list) - 1)  # 用END填充
        for i, token in enumerate(self.current_sequence):
            if i < self.alpha_generator.max_length:
                obs[i] = self.alpha_generator.token_to_idx[token]
        return obs

    def _get_valid_actions(self) -> List[int]:
        """获取有效动作（mask无效动作）"""
        valid_actions = []

        # 如果序列为空，只能选择特征、常量或函数
        if len(self.current_sequence) == 0:
            for token in TOKENS['features'] + TOKENS['constants'] + TOKENS['functions']:
                valid_actions.append(self.alpha_generator.token_to_idx[token])

        # 如果序列不为空
        else:
            last_token = self.current_sequence[-1]

            # 如果上一个token是运算符或函数，下一个必须是特征、常量或函数
            if last_token in TOKENS['operators'] + TOKENS['functions'] + TOKENS['unary_operators']:
                for token in TOKENS['features'] + TOKENS['constants'] + TOKENS['functions']:
                    valid_actions.append(self.alpha_generator.token_to_idx[token])

            # 如果上一个token是特征或常量，下一个必须是运算符或结束符
            elif last_token in TOKENS['features'] + TOKENS['constants']:
                for token in TOKENS['operators'] + ['END']:
                    valid_actions.append(self.alpha_generator.token_to_idx[token])

        # 总是可以结束表达式
        valid_actions.append(self.alpha_generator.token_to_idx['END'])

        return valid_actions

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """执行一个动作"""
        token = self.alpha_generator.idx_to_token[action]
        self.current_sequence.append(token)
        self.current_step += 1

        # 检查是否结束
        done = False
        reward = 0.0

        if token == 'END' or len(self.current_sequence) >= self.alpha_generator.max_length:
            done = True
            reward = self._calculate_reward()

        # 更新有效动作
        self.valid_actions = self._get_valid_actions()

        return self._get_observation(), reward, done, {'valid_actions': self.valid_actions}

    def _calculate_reward(self) -> float:
        """计算奖励（公式2,3）"""
        # 生成新alpha因子
        new_alpha = self.current_sequence[:-1]  # 去掉END
        alpha_values = self.alpha_generator.generate_expression(new_alpha, self.data)

        # 如果生成无效因子，返回负奖励
        if np.all(alpha_values == 0) or np.isnan(alpha_values).any():
            return -1.0

        # 计算新因子的IC
        new_ic = self.combination_model.calculate_ic(alpha_values, self.target)

        # 添加到现有因子集合
        all_alphas = self.existing_alphas + [new_alpha]

        # 计算所有因子的值
        X = np.zeros((len(self.data), len(all_alphas)))
        for i, alpha_seq in enumerate(all_alphas):
            alpha_val = self.alpha_generator.generate_expression(alpha_seq, self.data)
            X[:, i] = self.combination_model.normalize(alpha_val)

        # 训练组合模型并获取IC
        combined_ic = self.combination_model.fit(X, self.target)

        # 奖励为新因子IC和组合IC的加权和
        return 0.7 * combined_ic + 0.3 * new_ic


class AlphaGenerationCallback(BaseCallback):
    """Alpha生成回调函数"""

    def __init__(self, env, check_freq: int = 1000, verbose: int = 1):
        super(AlphaGenerationCallback, self).__init__(verbose)
        self.env = env
        self.check_freq = check_freq
        self.best_reward = -np.inf
        self.best_alpha = None

    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            # 获取当前策略生成的最佳alpha
            current_alpha = self.env.envs[0].current_sequence
            current_reward = self.env.envs[0]._calculate_reward()

            if current_reward > self.best_reward:
                self.best_reward = current_reward
                self.best_alpha = current_alpha.copy()
                if self.verbose > 0:
                    print(f"Step {self.n_calls}: New best alpha - {self.best_alpha}, Reward: {self.best_reward:.4f}")

        return True


def prepare_data(file_path: str, target_col: str = 'next_return') -> Tuple[pd.DataFrame, np.ndarray]:
    """准备数据"""
    data = pd.read_csv(file_path, sep="\t")
    print(f"columns={data.columns}")
    # 重命名列
    columns = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
    data.columns = columns[:len(data.columns)]

    # 计算目标值（未来收益）
    data['next_return'] = data['Close'].pct_change().shift(-1)
    data = data.dropna()

    # 选择特征
    features = ['Open', 'High', 'Low', 'Close', 'Volume']

    # 归一化
    scaler = MinMaxScaler()
    data[features] = scaler.fit_transform(data[features])

    # 获取目标值
    target = data[target_col].values

    return data[features], target


def train_alpha_generator(data: pd.DataFrame, target: np.ndarray, existing_alphas: List[List[str]] = None):
    """训练Alpha生成器"""
    # 创建环境
    env = AlphaGeneratorEnv(data, target, existing_alphas)
    env = DummyVecEnv([lambda: env])

    # 创建回调
    callback = AlphaGenerationCallback(env)

    # 创建PPO模型（使用MlpPolicy）
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        policy_kwargs={
            'net_arch': [dict(pi=[128, 128], vf=[128, 128])]  # 使用更大的网络
        }
    )

    # 训练模型
    model.learn(
        total_timesteps=50000,
        callback=callback,
        log_interval=4
    )

    # 获取最佳alpha
    best_alpha = callback.best_alpha
    if best_alpha and best_alpha[-1] == 'END':
        best_alpha = best_alpha[:-1]

    return model, best_alpha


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
        alpha_val = AlphaGenerator().generate_expression(alpha_seq, data)
        ic = combination_model.calculate_ic(alpha_val, target)
        alpha_ics.append(ic)

    # 按IC降序排序
    sorted_indices = np.argsort(alpha_ics)[::-1]

    for idx in sorted_indices:
        if len(selected_alphas) >= max_alphas:
            break

        alpha_seq = alphas[idx]
        alpha_val = AlphaGenerator().generate_expression(alpha_seq, data)

        # 添加到当前集合
        candidate_alphas = selected_alphas + [alpha_seq]

        # 计算所有因子的值
        X = np.zeros((len(data), len(candidate_alphas)))
        for i, seq in enumerate(candidate_alphas):
            val = AlphaGenerator().generate_expression(seq, data)
            X[:, i] = combination_model.normalize(val)

        # 训练组合模型
        ic = combination_model.fit(X, target)

        # 如果IC达到阈值，则保留
        if ic > min_ic:
            selected_alphas = candidate_alphas
            weights = combination_model.weights

    return selected_alphas, weights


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


def prepare_data_from_dict(stock_data, target_code):
    """从load_stock_data返回的数据中准备指定股票的数据"""
    data = stock_data[target_code]

    # 打印数据长度以进行调试
    print(f"Data for {target_code}:")
    print(f"  Dates: {len(data['dates'])}")
    print(f"  Closes: {len(data['closes'])}")
    print(f"  Highs: {len(data['highs'])}")
    print(f"  Volumes: {len(data['volumes'])}")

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

    # 计算目标值（未来收益）
    df['next_return'] = df['Close'].pct_change().shift(-1)

    # 删除缺失值
    df = df.dropna()

    # 打印处理后的数据框信息
    print(f"Processed DataFrame shape: {df.shape}")
    if df.shape[0] == 0:
        raise ValueError(f"No valid data after processing for stock {target_code}")

    # 选择特征
    features = ['Open', 'High', 'Low', 'Close', 'Volume']

    # 归一化
    scaler = MinMaxScaler()
    df[features] = scaler.fit_transform(df[features])

    # 获取目标值
    target = df['next_return'].values

    return df[features], target

 
if __name__ == "__main__":
    # 配置参数
    config = {
        'start_date': '2024-05-06',
        'end_date': '2025-07-25',
        'data_dir': 'D:/tool/dataset/quant_data',
        'target_codes': ['000560']
    }

    # 加载股票数据
    print("Loading stock data...")
    stock_data, trading_dates = load_stock_data(
        config['data_dir'],
        config['target_codes'],
        config['start_date'],
        config['end_date']
    )
    print(stock_data)
    print(f"Loaded data for {len(stock_data)} stocks, {len(trading_dates)} trading days")

    # 存储所有生成的alpha
    all_generated_alphas = []

    # 选择第一个股票作为训练数据
    target_code = config['target_codes'][0]
    print(f"\nUsing stock {target_code} for alpha generation")

    # 准备数据
    data, target = prepare_data_from_dict(stock_data, target_code)
    print(f"data={data}\n")
    print(f"target={target}")

    # 多轮生成alpha因子
    for epoch in range(5):  # 生成5个alpha因子
        print(f"\n=== Generating Alpha {epoch + 1} ===")
        model, best_alpha = train_alpha_generator(data, target, all_generated_alphas)

        if best_alpha:
            all_generated_alphas.append(best_alpha)
            print(f"Generated Alpha: {best_alpha}")

        # 每生成3个alpha进行一次优化
        if len(all_generated_alphas) >= 3:
            selected_alphas, weights = incremental_combination_optimization(
                all_generated_alphas, data, target
            )
            print(f"Optimized Alpha Set ({len(selected_alphas)} factors):")
            for i, alpha in enumerate(selected_alphas):
                print(f"  Alpha {i + 1}: {alpha}, Weight: {weights[i]:.4f}")

    # 最终优化
    selected_alphas, weights = incremental_combination_optimization(
        all_generated_alphas, data, target
    )

    print("\n=== Final Optimized Alpha Set ===")
    for i, alpha in enumerate(selected_alphas):
        print(f"Alpha {i + 1}: {alpha}, Weight: {weights[i]:.4f}")

    # 保存最终alpha集合
    with open('optimized_alphas.txt', 'w') as f:
        for i, alpha in enumerate(selected_alphas):
            f.write(f"Alpha {i + 1}: {' '.join(alpha)}, Weight: {weights[i]:.4f}\n")