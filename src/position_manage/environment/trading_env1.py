#coding=utf8


"""
交易环境 - 模拟A股交易环境
D:\tool\pycharm_workspace\Hephaestus-Forge\environment\trading_env.py

"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum
# import gym
# from gym import spaces
try:
    import gymnasium as gym
    from gymnasium import spaces
    GYM_VERSION = 'gymnasium'
except ImportError:
    try:
        import gym
        from gym import spaces
        GYM_VERSION = 'gym'
        print("警告: 使用旧版Gym，建议升级到Gymnasium")
    except ImportError:
        raise ImportError("需要安装gym或gymnasium包")

@dataclass
class Trade:
    """交易记录"""
    date: str
    stock_code: str
    action: str  # 'buy', 'sell', 'hold'
    price: float
    quantity: int
    value: float
    commission: float
    reason: str = ""


@dataclass
class Position:
    """持仓信息"""
    stock_code: str
    quantity: int
    avg_cost: float
    current_price: float
    market_value: float
    pnl: float
    pnl_pct: float


class MarketRegime(Enum):
    """市场环境"""
    BULL = "bull"  # 牛市
    BEAR = "bear"  # 熊市
    VOLATILE = "volatile"  # 高波动
    NORMAL = "normal"  # 正常
    SIDEWAYS = "sideways"  # 震荡


class TradingEnv(gym.Env):
    """A股交易环境"""

    def __init__(self, config, data: Dict[str, Any], initial_capital: float = 1000000.0):
        """
        初始化交易环境

        Args:
            config: 配置
            data: 市场数据
            initial_capital: 初始资金
        """
        super().__init__()

        self.config = config
        self.data = data
        self.initial_capital = initial_capital

        # 重置环境
        self.reset()

        # 定义动作空间和观察空间
        self._define_spaces()

    def _define_spaces(self):
        """定义动作和观察空间"""
        # 动作空间: [买入/卖出信号, 仓位比例] * N只股票
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.config.ppo.top_n * 2,),  # 每只股票有买入/卖出信号和仓位比例
            dtype=np.float32
        )

        # 观察空间: 市场状态 + 持仓状态 + 预测信号
        obs_dim = (
                len(self.data.get('market_features', [])) +  # 市场特征
                self.config.ppo.top_n * 3 +  # 每只股票: 价格、持仓、预测
                5  # 账户状态: 现金、总资产、收益率、回撤、夏普
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )

    def reset(self) -> np.ndarray:
        """重置环境"""
        # 初始化账户
        self.cash = self.initial_capital
        self.positions = {}  # {stock_code: Position}
        self.total_assets = self.cash
        self.portfolio_value = [self.total_assets]

        # 初始化交易记录
        self.trades = []
        self.daily_pnl = []

        # 初始化状态
        self.current_step = 0
        self.current_date = self.data['dates'][0] if 'dates' in self.data else "20200101"

        # 计算初始观察
        observation = self._get_observation()

        return observation

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        """
        执行一步交易

        Args:
            action: 动作

        Returns:
            observation: 新观察
            reward: 奖励
            done: 是否结束
            info: 额外信息
        """
        # 执行交易
        trades_executed = self._execute_trades(action)

        # 更新到下一交易日
        self.current_step += 1

        if self.current_step >= len(self.data.get('dates', [])):
            done = True
            self.current_date = self.data['dates'][-1] if 'dates' in self.data else "20201231"
        else:
            done = False
            self.current_date = self.data['dates'][self.current_step]

        # 更新持仓市值
        self._update_positions()

        # 计算账户价值
        self._calculate_portfolio_value()

        # 获取新观察
        observation = self._get_observation()

        # 计算奖励
        reward = self._calculate_reward()

        # 收集信息
        info = {
            'date': self.current_date,
            'cash': self.cash,
            'total_assets': self.total_assets,
            'positions': len(self.positions),
            'trades_executed': len(trades_executed),
            'daily_return': self.daily_pnl[-1] if self.daily_pnl else 0.0
        }

        return observation, reward, done, info

    def _execute_trades(self, action: np.ndarray) -> List[Trade]:
        """
        执行交易

        Args:
            action: 动作数组

        Returns:
            执行的交易列表
        """
        trades_executed = []

        # 解析动作
        num_stocks = self.config.ppo.top_n

        for i in range(num_stocks):
            # 获取股票代码
            stock_code = self.data['stock_codes'][i] if i < len(self.data['stock_codes']) else f"STOCK_{i}"

            # 解析动作
            signal = action[i * 2]  # 买入/卖出信号 (-1 到 1)
            position_ratio = action[i * 2 + 1]  # 目标仓位比例 (0 到 1)

            # 获取当前价格
            current_price = self._get_current_price(stock_code)
            if current_price is None:
                continue

            # 计算目标市值
            target_value = position_ratio * self.total_assets

            # 获取当前持仓
            current_position = self.positions.get(stock_code)
            current_value = current_position.market_value if current_position else 0.0

            # 计算交易需求
            value_change = target_value - current_value

            if abs(value_change) < 100:  # 忽略小额交易
                continue

            # 执行交易
            if value_change > 0:  # 买入
                # 计算可买数量
                max_buy_value = min(value_change, self.cash)
                quantity = int(max_buy_value / current_price)

                if quantity > 0:
                    # 计算交易成本
                    trade_value = quantity * current_price
                    commission = trade_value * getattr(self.config, "transaction_cost", 0.001)

                    # 执行买入
                    if trade_value + commission <= self.cash:
                        self.cash -= (trade_value + commission)

                        if current_position:
                            # 更新持仓
                            total_quantity = current_position.quantity + quantity
                            total_cost = current_position.avg_cost * current_position.quantity + trade_value
                            new_avg_cost = total_cost / total_quantity

                            self.positions[stock_code] = Position(
                                stock_code=stock_code,
                                quantity=total_quantity,
                                avg_cost=new_avg_cost,
                                current_price=current_price,
                                market_value=total_quantity * current_price,
                                pnl=total_quantity * (current_price - new_avg_cost),
                                pnl_pct=(current_price - new_avg_cost) / new_avg_cost
                            )
                        else:
                            # 新建持仓
                            self.positions[stock_code] = Position(
                                stock_code=stock_code,
                                quantity=quantity,
                                avg_cost=current_price,
                                current_price=current_price,
                                market_value=quantity * current_price,
                                pnl=0.0,
                                pnl_pct=0.0
                            )

                        # 记录交易
                        trade = Trade(
                            date=self.current_date,
                            stock_code=stock_code,
                            action='buy',
                            price=current_price,
                            quantity=quantity,
                            value=trade_value,
                            commission=commission,
                            reason=f"Signal: {signal:.2f}, Target: {position_ratio:.2f}"
                        )
                        trades_executed.append(trade)

            else:  # 卖出
                if current_position:
                    # 计算卖出数量
                    sell_value = -value_change
                    quantity = min(int(sell_value / current_price), current_position.quantity)

                    if quantity > 0:
                        # 计算交易成本
                        trade_value = quantity * current_price
                        commission = trade_value * getattr(self.config, "transaction_cost", 0.001)

                        # 执行卖出
                        self.cash += (trade_value - commission)

                        # 更新持仓
                        remaining_quantity = current_position.quantity - quantity

                        if remaining_quantity > 0:
                            self.positions[stock_code] = Position(
                                stock_code=stock_code,
                                quantity=remaining_quantity,
                                avg_cost=current_position.avg_cost,
                                current_price=current_price,
                                market_value=remaining_quantity * current_price,
                                pnl=remaining_quantity * (current_price - current_position.avg_cost),
                                pnl_pct=(current_price - current_position.avg_cost) / current_position.avg_cost
                            )
                        else:
                            # 清仓
                            del self.positions[stock_code]

                        # 记录交易
                        trade = Trade(
                            date=self.current_date,
                            stock_code=stock_code,
                            action='sell',
                            price=current_price,
                            quantity=quantity,
                            value=trade_value,
                            commission=commission,
                            reason=f"Signal: {signal:.2f}, Target: {position_ratio:.2f}"
                        )
                        trades_executed.append(trade)

        return trades_executed

    def _get_current_price(self, stock_code: str) -> Optional[float]:
        """获取当前价格"""
        if 'prices' in self.data and stock_code in self.data['prices']:
            prices = self.data['prices'][stock_code]
            if self.current_step < len(prices):
                return prices[self.current_step]

        return None

    def _update_positions(self):
        """更新持仓市值"""
        for stock_code, position in self.positions.items():
            current_price = self._get_current_price(stock_code)
            if current_price is not None:
                position.current_price = current_price
                position.market_value = position.quantity * current_price
                position.pnl = position.quantity * (current_price - position.avg_cost)
                if position.avg_cost > 0:
                    position.pnl_pct = (current_price - position.avg_cost) / position.avg_cost

    def _calculate_portfolio_value(self):
        """计算投资组合价值"""
        # 计算持仓总市值
        positions_value = sum(pos.market_value for pos in self.positions.values())

        # 总资产
        new_total_assets = self.cash + positions_value

        # 计算日收益率
        if self.portfolio_value:
            daily_return = (new_total_assets / self.portfolio_value[-1]) - 1
            self.daily_pnl.append(daily_return)

        # 更新
        self.total_assets = new_total_assets
        self.portfolio_value.append(self.total_assets)

    def _get_observation(self) -> np.ndarray:
        """获取观察"""
        observation = []

        # 市场特征
        if 'market_features' in self.data:
            market_features = self.data['market_features'][self.current_step] \
                if self.current_step < len(self.data['market_features']) \
                else np.zeros(len(self.data['market_features'][0]))
            observation.extend(market_features)

        # 股票特征（只考虑top_n只股票）
        num_stocks = self.config.ppo.top_n

        for i in range(num_stocks):
            if i < len(self.data['stock_codes']):
                stock_code = self.data['stock_codes'][i]

                # 价格特征
                price = self._get_current_price(stock_code) or 0.0
                observation.append(price)

                # 持仓特征
                position = self.positions.get(stock_code)
                if position:
                    observation.append(position.quantity)
                    observation.append(position.pnl_pct)
                else:
                    observation.extend([0.0, 0.0])

                # 预测特征
                if 'predictions' in self.data and stock_code in self.data['predictions']:
                    pred = self.data['predictions'][stock_code][self.current_step] \
                        if self.current_step < len(self.data['predictions'][stock_code]) \
                        else np.zeros(6)
                    observation.extend(pred[:3])  # 只取前3个预测
                else:
                    observation.extend([0.0, 0.0, 0.0])
            else:
                observation.extend([0.0] * 6)  # 价格 + 持仓数量 + 持仓收益 + 3个预测

        # 账户状态
        observation.append(self.cash)
        observation.append(self.total_assets)

        # 收益率
        if len(self.portfolio_value) > 1:
            total_return = (self.total_assets / self.initial_capital) - 1
        else:
            total_return = 0.0
        observation.append(total_return)

        # 回撤
        max_drawdown = self._calculate_max_drawdown()
        observation.append(max_drawdown)

        # 夏普比率（简化）
        if len(self.daily_pnl) > 0:
            sharpe = np.mean(self.daily_pnl) / (np.std(self.daily_pnl) + 1e-8) * np.sqrt(252)
        else:
            sharpe = 0.0
        observation.append(sharpe)

        return np.array(observation, dtype=np.float32)

    def _calculate_reward(self) -> float:
        """计算奖励"""
        if len(self.daily_pnl) == 0:
            return 0.0

        # 获取最近收益
        recent_returns = self.daily_pnl[-min(20, len(self.daily_pnl)):]  # 最近20天

        # 计算各项指标
        return_mean = np.mean(recent_returns) if recent_returns else 0.0
        return_std = np.std(recent_returns) if len(recent_returns) > 1 else 0.0

        # 夏普比率
        sharpe = return_mean / (return_std + 1e-8) * np.sqrt(252)

        # 最大回撤
        max_drawdown = self._calculate_max_drawdown()

        # 分散度（持仓数量）
        diversity = len(self.positions) / self.config.ppo.top_n

        # 换手率（简化）
        if len(self.trades) > 0:
            recent_trades = [t for t in self.trades if t.date == self.current_date]
            turnover = sum(t.value for t in recent_trades) / self.total_assets
        else:
            turnover = 0.0

        # 计算奖励
        reward = (
                self.config.ppo.reward_weights['return'] * return_mean * 100 +
                self.config.ppo.reward_weights['sharpe'] * sharpe +
                self.config.ppo.reward_weights['drawdown'] * max_drawdown +
                self.config.ppo.reward_weights['diversity'] * diversity +
                self.config.ppo.reward_weights['turnover'] * (-turnover)
        )

        return reward

    def _calculate_max_drawdown(self) -> float:
        """计算最大回撤"""
        if len(self.portfolio_value) < 2:
            return 0.0

        portfolio_array = np.array(self.portfolio_value)

        # 计算累计最大值
        cumulative_max = np.maximum.accumulate(portfolio_array)

        # 计算回撤
        drawdown = (cumulative_max - portfolio_array) / cumulative_max

        return float(np.max(drawdown))

    def get_market_regime(self) -> MarketRegime:
        """检测市场环境"""
        if len(self.daily_pnl) < 20:
            return MarketRegime.NORMAL

        returns = np.array(self.daily_pnl[-20:])  # 最近20天

        # 计算统计量
        mean_return = np.mean(returns)
        std_return = np.std(returns)

        # 判断市场环境
        if mean_return > 0.001 and std_return < 0.02:  # 正收益且低波动
            return MarketRegime.BULL
        elif mean_return < -0.001 and std_return < 0.02:  # 负收益且低波动
            return MarketRegime.BEAR
        elif std_return > 0.03:  # 高波动
            return MarketRegime.VOLATILE
        elif abs(mean_return) < 0.0005:  # 接近零收益
            return MarketRegime.SIDEWAYS
        else:
            return MarketRegime.NORMAL

    def render(self, mode: str = 'human'):
        """渲染环境"""
        print(f"\n=== Trading Environment ===")
        print(f"Date: {self.current_date}")
        print(f"Step: {self.current_step}")
        print(f"Cash: ¥{self.cash:,.2f}")
        print(f"Total Assets: ¥{self.total_assets:,.2f}")
        print(f"Positions: {len(self.positions)}")

        if self.positions:
            print("\nCurrent Positions:")
            for pos in self.positions.values():
                print(f"  {pos.stock_code}: {pos.quantity} shares, "
                      f"P&L: {pos.pnl_pct:.2%}, Value: ¥{pos.market_value:,.2f}")

        if self.daily_pnl:
            print(f"\nDaily Return: {self.daily_pnl[-1]:.2%}")
            print(f"Total Return: {(self.total_assets / self.initial_capital - 1):.2%}")
            print(f"Max Drawdown: {self._calculate_max_drawdown():.2%}")

        market_regime = self.get_market_regime()
        print(f"Market Regime: {market_regime.value}")

    def close(self):
        """关闭环境"""
        pass

    def get_performance_metrics(self) -> Dict[str, float]:
        """获取性能指标"""
        if len(self.portfolio_value) < 2:
            return {}

        returns = np.array(self.daily_pnl)

        # 计算各项指标
        total_return = (self.total_assets / self.initial_capital) - 1
        annual_return = (1 + total_return) ** (252 / len(returns)) - 1 if returns else 0.0
        annual_volatility = np.std(returns) * np.sqrt(252) if len(returns) > 1 else 0.0
        sharpe_ratio = annual_return / (annual_volatility + 1e-8)
        max_drawdown = self._calculate_max_drawdown()
        win_rate = np.sum(returns > 0) / len(returns) if returns else 0.0
        profit_factor = np.sum(returns[returns > 0]) / abs(np.sum(returns[returns < 0])) \
            if np.sum(returns[returns < 0]) != 0 else 0.0

        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'num_trades': len(self.trades),
            'final_value': self.total_assets
        }
