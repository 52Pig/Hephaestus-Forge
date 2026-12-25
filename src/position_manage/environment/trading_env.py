# coding=utf8
"""
交易环境 - 用于强化学习的投资组合管理环境
状态：当前日期，所选N只股票的特征 + 市场特征
动作：N只股票的仓位权重（和为1，允许为0）
奖励：基于下一日收益计算的多目标奖励（含负反馈）
"""
import numpy as np
import torch
from typing import List, Dict, Optional, Tuple
from src.position_manage.environment.reward_calculator import RewardCalculator


class TradingEnv:
    """
    交易环境，模拟每日调仓过程
    """

    def __init__(self,
                 data_loader,  # 数据加载器，能按日期获取股票特征和未来收益
                 stock_pool: List[str],  # 股票池（所有股票代码）
                 N: int = 10,  # 每次选择的股票数量
                 episode_length: int = 20,  # 每个episode的天数
                 transaction_cost: float = 0.001,
                 max_position: float = 0.3,
                 min_position: float = 0.0,
                 reward_weights: Optional[Dict] = None):

        self.data_loader = data_loader
        self.stock_pool = stock_pool
        self.N = N
        self.episode_length = episode_length
        self.transaction_cost = transaction_cost
        self.max_position = max_position
        self.min_position = min_position

        # 奖励计算器
        self.reward_calc = RewardCalculator(reward_weights)

        # 当前episode的状态
        self.current_date_idx = 0  # 在交易日列表中的索引
        self.dates = []  # 当前episode的日期序列
        self.current_stocks = []  # 当前持有的股票代码列表
        self.current_positions = None  # 当前仓位权重 (N,)
        self.prev_positions = None  # 上一时刻仓位
        self.history = []  # 记录历史信息

    def reset(self, dates: List[str], initial_stocks: Optional[List[str]] = None) -> np.ndarray:
        """
        重置环境，开始新episode
        Args:
            dates: 该episode包含的日期列表（按时间顺序）
            initial_stocks: 初始选择的股票，若为None则随机选择N只
        Returns:
            初始状态向量
        """
        self.dates = dates
        self.current_date_idx = 0

        if initial_stocks is None:
            # 从股票池随机选择N只不重复股票
            self.current_stocks = np.random.choice(self.stock_pool, size=self.N, replace=False).tolist()
        else:
            self.current_stocks = initial_stocks

        # 初始仓位等权
        self.current_positions = np.ones(self.N) / self.N
        self.prev_positions = np.zeros(self.N)

        # 获取第一个日期的数据构建状态
        state = self._get_state(self.dates[0])
        return state

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        执行动作，进入下一个日期
        Args:
            actions: 新的仓位权重 (N,)，和为1
        Returns:
            next_state, reward, done, info
        """
        # 约束动作：确保权重在[min,max]之间，且和为1
        actions = np.clip(actions, self.min_position, self.max_position)
        actions = actions / (actions.sum() + 1e-10)

        # 当前日期
        current_date = self.dates[self.current_date_idx]
        next_date = self.dates[self.current_date_idx + 1] if self.current_date_idx + 1 < len(self.dates) else None

        # 获取当前日期的股票数据（用于信息记录）
        current_data = self.data_loader.get_date_data(current_date, self.current_stocks)

        # 计算奖励：基于下一日收益率
        if next_date is not None:
            next_data = self.data_loader.get_date_data(next_date, self.current_stocks)
            # 提取下一日收益率
            returns = np.array([next_data[code]['daily_return'] for code in self.current_stocks])
            # 计算组合收益率
            portfolio_return = np.sum(self.current_positions * returns)  # 注意：这里用的是调仓前的仓位？实际上动作是在当天收盘后执行，下一天收益基于新仓位
            # 但更合理的是：当天收盘时根据新仓位调整，下一天收益基于新仓位。所以我们应该用 actions 作为新仓位，计算下一天收益
            # 调整：当天执行动作后，持仓变为 actions，然后下一天收益基于 actions
            portfolio_return = np.sum(actions * returns)

            # 交易成本
            turnover = np.sum(np.abs(actions - self.current_positions))
            cost = turnover * self.transaction_cost
            net_return = portfolio_return - cost

            # 计算其他奖励成分（夏普、回撤等需要历史净值）
            self.history.append({
                'date': current_date,
                'positions': self.current_positions.copy(),
                'returns': returns,
                'portfolio_return': portfolio_return,
                'net_return': net_return,
                'turnover': turnover
            })

            # 计算累计净值
            navs = [1.0]
            for h in self.history:
                navs.append(navs[-1] * (1 + h['net_return']))

            # 计算最大回撤
            peak = np.maximum.accumulate(navs)
            drawdown = (peak - navs) / peak
            max_drawdown = np.max(drawdown)

            # 计算夏普比率（最近一段）
            if len(self.history) >= 5:
                recent_returns = [h['net_return'] for h in self.history[-5:]]
                sharpe = np.mean(recent_returns) / (np.std(recent_returns) + 1e-8) * np.sqrt(252)
            else:
                sharpe = 0.0

            # 构建奖励
            reward_info = {
                'return': net_return,
                'sharpe': sharpe,
                'drawdown': -max_drawdown,  # 负向惩罚
                'turnover': -turnover,
                'diversity': 1.0 - np.sum(actions ** 2)  # 赫芬达尔指数越小越分散，这里取负，使其希望分散
            }
            reward = self.reward_calc.compute(reward_info)
        else:
            # 最后一天，没有下一日收益，奖励为0，但episode结束
            reward = 0.0

        # 更新仓位
        self.prev_positions = self.current_positions.copy()
        self.current_positions = actions.copy()
        self.current_date_idx += 1

        # 判断是否结束
        done = (self.current_date_idx >= len(self.dates) - 1)  # 最后一个日期后无未来数据，停止

        # 构建下一个状态
        if not done:
            next_state = self._get_state(self.dates[self.current_date_idx])
        else:
            next_state = np.zeros(self._get_state_dim())

        info = {
            'date': current_date,
            'portfolio_return': portfolio_return if next_date else 0,
            'net_return': net_return if next_date else 0,
            'positions': actions,
            'stocks': self.current_stocks
        }

        return next_state, reward, done, info

    def _get_state(self, date: str) -> np.ndarray:
        """
        根据日期和当前持仓股票构建状态向量
        状态组成：[N只股票的各自特征（展平），市场特征（若干）]
        """
        data = self.data_loader.get_date_data(date, self.current_stocks)
        # 提取每只股票的特征（假设data[code]包含特征字典）
        stock_features = []
        for code in self.current_stocks:
            feat_dict = data[code]['features']  # 从数据加载器中应返回特征
            # 按固定顺序提取数值特征（需预定义特征列表）
            # 这里简化，只提取部分关键特征
            feat_vec = [
                feat_dict.get('last_price', 0),
                feat_dict.get('daily_return', 0),
                feat_dict.get('volume', 0),
                # ... 更多特征
            ]
            stock_features.extend(feat_vec)

        # 提取市场特征（从第一只股票中取，因为所有股票的市场特征相同）
        market_feat = [
            data[self.current_stocks[0]]['features'].get('market_up_ratio', 0),
            data[self.current_stocks[0]]['features'].get('market_down_ratio', 0),
            data[self.current_stocks[0]]['features'].get('market_avg_return', 0),
            data[self.current_stocks[0]]['features'].get('market_volatility', 0),
        ]

        state = np.concatenate([stock_features, market_feat])
        return state

    def _get_state_dim(self):
        """计算状态维度（用于初始化网络）"""
        # 需要知道每只股票特征数和市场特征数，简化处理
        # 实际中可从数据加载器获取
        return self.N * 10 + 4  # 假设每只股票10个特征，市场4个


class DataLoaderForEnv:
    """
    为环境提供数据的加载器，封装特征文件和未来收益率
    """

    def __init__(self, feature_dir: str):
        self.feature_dir = feature_dir
        self.cache = {}  # 按日期缓存数据

    def load_date(self, date: str):
        if date in self.cache:
            return self.cache[date]
        file_path = os.path.join(self.feature_dir, f"portfolio_features_{date}.jsonl")
        if not os.path.exists(file_path):
            return {}
        data = {}
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                sample = json.loads(line.strip())
                code = sample['stock_code']
                data[code] = {
                    'features': sample['features'],
                    'future_returns': sample['future_returns']
                }
        self.cache[date] = data
        return data

    def get_date_data(self, date: str, stocks: List[str]):
        """返回指定日期和股票列表的数据字典"""
        day_data = self.load_date(date)
        result = {}
        for code in stocks:
            if code in day_data:
                result[code] = day_data[code]
            else:
                # 如果某只股票在当天不存在，用默认值填充
                result[code] = {
                    'features': {k: 0.0 for k in day_data[next(iter(day_data))]['features'].keys()},
                    'future_returns': {}
                }
        return result
