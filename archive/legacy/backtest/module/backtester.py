#coding=utf8

"""
回测引擎 - 模拟实际交易环境进行策略回测
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import json
from datetime import datetime, timedelta
import os

from config import BacktestConfig
from utils.metrics import TradingMetrics
from environment.trading_env import TradingEnv


class Backtester:
    """回测引擎"""

    def __init__(self, config: BacktestConfig):
        """
        初始化回测引擎

        Args:
            config: 回测配置
        """
        self.config = config
        self.initial_capital = config.initial_capital
        self.commission_rate = config.commission_rate
        self.slippage = config.slippage

        # 回测结果
        self.results = {}
        self.trades = []
        self.positions = {}

    def run_backtest(self, strategy: Any, data: Dict[str, Any],
                     start_date: Optional[str] = None,
                     end_date: Optional[str] = None) -> Dict[str, Any]:
        """
        运行回测

        Args:
            strategy: 交易策略
            data: 市场数据
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            回测结果
        """
        print(f"Starting backtest from {start_date} to {end_date}")
        print(f"Initial capital: ${self.initial_capital:,.2f}")

        # 初始化回测状态
        self._initialize_backtest(data, start_date, end_date)

        # 主回测循环
        for i in range(len(self.dates)):
            current_date = self.dates[i]

            # 获取当前市场数据
            market_data = self._get_market_data(i)

            # 获取策略信号
            signals = strategy.generate_signals(market_data)

            # 执行交易
            self._execute_trades(signals, market_data, current_date)

            # 更新持仓市值
            self._update_positions(market_data, current_date)

            # 计算当前账户价值
            self._calculate_account_value()

            # 记录每日数据
            self._record_daily_data(current_date)

            # 检查风险控制
            if self._check_risk_limits():
                print(f"Risk limit triggered on {current_date}")
                break

        # 计算回测结果
        self._calculate_results()

        print(f"Backtest completed. Final value: ${self.account_value:,.2f}")

        return self.results

    def _initialize_backtest(self, data: Dict[str, Any],
                             start_date: Optional[str], end_date: Optional[str]):
        """初始化回测状态"""
        # 提取数据
        self.dates = data.get('dates', [])
        self.prices = data.get('prices', {})
        self.volumes = data.get('volumes', {})

        # 过滤日期范围
        if start_date:
            start_idx = next((i for i, d in enumerate(self.dates) if d >= start_date), 0)
            self.dates = self.dates[start_idx:]

        if end_date:
            end_idx = next((i for i, d in enumerate(self.dates) if d <= end_date), len(self.dates))
            self.dates = self.dates[:end_idx]

        # 初始化账户状态
        self.cash = self.initial_capital
        self.positions = {}  # {stock_code: {'quantity': int, 'avg_price': float}}
        self.account_value = self.initial_capital

        # 初始化记录
        self.daily_values = []
        self.daily_returns = []
        self.daily_dates = []
        self.trades = []

        # 获取所有股票代码
        self.stock_codes = list(self.prices.keys())

    def _get_market_data(self, idx: int) -> Dict[str, Any]:
        """获取市场数据"""
        market_data = {
            'date': self.dates[idx],
            'prices': {},
            'volumes': {},
            'signals': {}
        }

        for stock_code in self.stock_codes:
            if stock_code in self.prices and idx < len(self.prices[stock_code]):
                market_data['prices'][stock_code] = self.prices[stock_code][idx]

            if stock_code in self.volumes and idx < len(self.volumes[stock_code]):
                market_data['volumes'][stock_code] = self.volumes[stock_code][idx]

        return market_data

    def _execute_trades(self, signals: Dict[str, Any], market_data: Dict[str, Any],
                        current_date: str):
        """执行交易"""
        for stock_code, signal in signals.items():
            if stock_code not in market_data['prices']:
                continue

            current_price = market_data['prices'][stock_code]

            # 应用滑点
            execution_price = current_price * (1 + np.random.uniform(-self.slippage, self.slippage))

            # 获取当前持仓
            position = self.positions.get(stock_code, {'quantity': 0, 'avg_price': 0})

            # 解析信号
            action = signal.get('action', 'hold')  # 'buy', 'sell', 'hold'
            target_weight = signal.get('weight', 0.0)

            if action == 'buy' and target_weight > 0:
                # 计算目标市值
                target_value = target_weight * self.account_value
                current_value = position['quantity'] * execution_price

                # 计算需要买入的市值
                buy_value = target_value - current_value

                if buy_value > 0:
                    # 计算可买数量
                    max_buy_value = min(buy_value, self.cash)
                    quantity = int(max_buy_value / execution_price)

                    if quantity > 0:
                        # 计算交易成本
                        trade_value = quantity * execution_price
                        commission = trade_value * self.commission_rate

                        # 检查资金是否足够
                        if trade_value + commission <= self.cash:
                            # 执行买入
                            self.cash -= (trade_value + commission)

                            if position['quantity'] > 0:
                                # 更新平均成本
                                total_cost = position['quantity'] * position['avg_price'] + trade_value
                                total_quantity = position['quantity'] + quantity
                                new_avg_price = total_cost / total_quantity

                                self.positions[stock_code] = {
                                    'quantity': total_quantity,
                                    'avg_price': new_avg_price
                                }
                            else:
                                # 新建持仓
                                self.positions[stock_code] = {
                                    'quantity': quantity,
                                    'avg_price': execution_price
                                }

                            # 记录交易
                            trade = {
                                'date': current_date,
                                'stock_code': stock_code,
                                'action': 'buy',
                                'price': execution_price,
                                'quantity': quantity,
                                'value': trade_value,
                                'commission': commission,
                                'reason': f'Signal weight: {target_weight:.2%}'
                            }
                            self.trades.append(trade)

            elif action == 'sell' and position['quantity'] > 0:
                # 计算卖出数量
                if target_weight == 0:
                    # 清仓
                    sell_quantity = position['quantity']
                else:
                    # 调整到目标权重
                    target_value = target_weight * self.account_value
                    current_value = position['quantity'] * execution_price
                    sell_value = current_value - target_value

                    if sell_value > 0:
                        sell_quantity = min(int(sell_value / execution_price), position['quantity'])
                    else:
                        sell_quantity = 0

                if sell_quantity > 0:
                    # 计算交易成本
                    trade_value = sell_quantity * execution_price
                    commission = trade_value * self.commission_rate

                    # 执行卖出
                    self.cash += (trade_value - commission)

                    # 更新持仓
                    remaining_quantity = position['quantity'] - sell_quantity

                    if remaining_quantity > 0:
                        self.positions[stock_code] = {
                            'quantity': remaining_quantity,
                            'avg_price': position['avg_price']  # 平均成本不变
                        }
                    else:
                        # 清仓
                        del self.positions[stock_code]

                    # 记录交易
                    trade = {
                        'date': current_date,
                        'stock_code': stock_code,
                        'action': 'sell',
                        'price': execution_price,
                        'quantity': sell_quantity,
                        'value': trade_value,
                        'commission': commission,
                        'reason': f'Signal weight: {target_weight:.2%}'
                    }
                    self.trades.append(trade)

    def _update_positions(self, market_data: Dict[str, Any], current_date: str):
        """更新持仓市值"""
        # 这里可以添加持仓市值的更新逻辑
        # 在实际交易中，持仓市值会随着价格变动而变化
        pass

    def _calculate_account_value(self):
        """计算账户总价值"""
        positions_value = 0

        for stock_code, position in self.positions.items():
            # 获取最新价格（这里简化处理，实际需要从市场数据获取）
            # 在实际实现中，需要根据stock_code获取当前价格
            current_price = 0  # 这里需要从市场数据获取
            positions_value += position['quantity'] * current_price

        self.account_value = self.cash + positions_value

    def _record_daily_data(self, current_date: str):
        """记录每日数据"""
        self.daily_dates.append(current_date)
        self.daily_values.append(self.account_value)

        # 计算日收益率
        if len(self.daily_values) > 1:
            daily_return = (self.daily_values[-1] - self.daily_values[-2]) / self.daily_values[-2]
            self.daily_returns.append(daily_return)
        else:
            self.daily_returns.append(0.0)

    def _check_risk_limits(self) -> bool:
        """检查风险控制限制"""
        # 检查最大回撤
        if len(self.daily_values) >= 20:  # 至少需要一些数据点
            portfolio_array = np.array(self.daily_values)
            cumulative_max = np.maximum.accumulate(portfolio_array)
            drawdown = (cumulative_max - portfolio_array) / cumulative_max
            current_drawdown = drawdown[-1] if len(drawdown) > 0 else 0

            if current_drawdown > self.config.max_drawdown_limit:
                return True

        return False

    def _calculate_results(self):
        """计算回测结果"""
        if len(self.daily_values) < 2:
            print("Insufficient data for backtest results")
            return

        # 转换为numpy数组
        values = np.array(self.daily_values)
        returns = np.array(self.daily_returns)

        # 计算基本指标
        total_return = (values[-1] - values[0]) / values[0]
        annual_return = (1 + total_return) ** (252 / len(values)) - 1
        annual_volatility = np.std(returns) * np.sqrt(252)
        sharpe_ratio = annual_return / (annual_volatility + 1e-8)

        # 计算最大回撤
        max_drawdown, start_idx, end_idx = TradingMetrics.calculate_max_drawdown(values)

        # 计算其他指标
        win_rate = TradingMetrics.calculate_win_rate(returns)
        profit_factor = TradingMetrics.calculate_profit_factor(returns)
        avg_win, avg_loss = TradingMetrics.calculate_average_win_loss(returns)

        # 收集结果
        self.results = {
            'initial_capital': self.initial_capital,
            'final_value': values[-1],
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'max_drawdown_start': self.daily_dates[start_idx] if start_idx < len(self.daily_dates) else None,
            'max_drawdown_end': self.daily_dates[end_idx] if end_idx < len(self.daily_dates) else None,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'num_trades': len(self.trades),
            'num_winning_trades': len([t for t in self.trades if t.get('pnl', 0) > 0]),
            'num_losing_trades': len([t for t in self.trades if t.get('pnl', 0) < 0]),
            'total_commission': sum(t.get('commission', 0) for t in self.trades),
            'daily_values': values.tolist(),
            'daily_returns': returns.tolist(),
            'daily_dates': self.daily_dates,
            'trades': self.trades,
            'positions': self.positions
        }

    def save_results(self, output_dir: str = "./backtest_results"):
        """保存回测结果"""
        os.makedirs(output_dir, exist_ok=True)

        # 保存结果到JSON
        results_file = os.path.join(output_dir, "backtest_results.json")
        with open(results_file, 'w') as f:
            # 转换numpy类型为Python类型
            def convert(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {k: convert(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert(item) for item in obj]
                else:
                    return obj

            json.dump(convert(self.results), f, indent=2)

        print(f"Backtest results saved to {results_file}")

        # 保存交易记录到CSV
        if self.trades:
            trades_df = pd.DataFrame(self.trades)
            trades_file = os.path.join(output_dir, "trades.csv")
            trades_df.to_csv(trades_file, index=False)
            print(f"Trades saved to {trades_file}")

        # 保存每日数据到CSV
        if self.daily_dates:
            daily_df = pd.DataFrame({
                'date': self.daily_dates,
                'portfolio_value': self.daily_values,
                'daily_return': [0.0] + self.daily_returns  # 添加初始0收益率
            })
            daily_file = os.path.join(output_dir, "daily_data.csv")
            daily_df.to_csv(daily_file, index=False)
            print(f"Daily data saved to {daily_file}")

    def print_summary(self):
        """打印回测摘要"""
        if not self.results:
            print("No results to display")
            return

        print("\n" + "=" * 60)
        print("BACKTEST SUMMARY")
        print("=" * 60)

        print(f"\nPerformance Metrics:")
        print(f"  Initial Capital: ${self.results['initial_capital']:,.2f}")
        print(f"  Final Value: ${self.results['final_value']:,.2f}")
        print(f"  Total Return: {self.results['total_return']:.2%}")
        print(f"  Annual Return: {self.results['annual_return']:.2%}")
        print(f"  Annual Volatility: {self.results['annual_volatility']:.2%}")
        print(f"  Sharpe Ratio: {self.results['sharpe_ratio']:.2f}")
        print(f"  Max Drawdown: {self.results['max_drawdown']:.2%}")
        print(f"  Win Rate: {self.results['win_rate']:.2%}")
        print(f"  Profit Factor: {self.results['profit_factor']:.2f}")

        print(f"\nTrade Statistics:")
        print(f"  Total Trades: {self.results['num_trades']}")
        print(f"  Winning Trades: {self.results['num_winning_trades']}")
        print(f"  Losing Trades: {self.results['num_losing_trades']}")
        print(f"  Average Win: {self.results['avg_win']:.2%}")
        print(f"  Average Loss: {self.results['avg_loss']:.2%}")
        print(f"  Total Commission: ${self.results['total_commission']:,.2f}")

        print(f"\nDrawdown Analysis:")
        print(f"  Max Drawdown Start: {self.results['max_drawdown_start']}")
        print(f"  Max Drawdown End: {self.results['max_drawdown_end']}")

        print("\n" + "=" * 60)


class StrategyBacktester(Backtester):
    """策略回测器（扩展基础回测器）"""

    def __init__(self, config: BacktestConfig, strategy: Any):
        """
        初始化策略回测器

        Args:
            config: 回测配置
            strategy: 交易策略
        """
        super().__init__(config)
        self.strategy = strategy

    def run_strategy_backtest(self, data: Dict[str, Any],
                              start_date: Optional[str] = None,
                              end_date: Optional[str] = None) -> Dict[str, Any]:
        """
        运行策略回测

        Args:
            data: 市场数据
            start_date: 开始日期
            end_date: 结束日期

        Returns:
            回测结果
        """
        # 这里可以添加策略特定的回测逻辑
        results = self.run_backtest(self.strategy, data, start_date, end_date)

        # 计算策略特定指标
        self._calculate_strategy_metrics()

        return results

    def _calculate_strategy_metrics(self):
        """计算策略特定指标"""
        # 这里可以添加策略特定的指标计算
        pass

    def compare_with_benchmark(self, benchmark_returns: np.ndarray,
                               benchmark_name: str = "Benchmark") -> Dict[str, Any]:
        """
        与基准比较

        Args:
            benchmark_returns: 基准收益率
            benchmark_name: 基准名称

        Returns:
            比较结果
        """
        if not self.daily_returns:
            return {}

        portfolio_returns = np.array(self.daily_returns)

        # 确保长度一致
        min_len = min(len(portfolio_returns), len(benchmark_returns))
        portfolio_returns = portfolio_returns[:min_len]
        benchmark_returns = benchmark_returns[:min_len]

        # 计算相对指标
        excess_returns = portfolio_returns - benchmark_returns
        tracking_error = np.std(excess_returns) * np.sqrt(252)

        # 计算Beta和Alpha
        beta, alpha = TradingMetrics.calculate_beta_alpha(portfolio_returns, benchmark_returns)

        # 计算信息比率
        information_ratio = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)

        comparison = {
            'benchmark_name': benchmark_name,
            'excess_return': np.mean(excess_returns) * 252,
            'tracking_error': tracking_error,
            'information_ratio': information_ratio,
            'beta': beta,
            'alpha': alpha * 252,  # 年化Alpha
            'correlation': np.corrcoef(portfolio_returns, benchmark_returns)[0, 1]
        }

        return comparison

    def run_walk_forward_analysis(self, data: Dict[str, Any],
                                  train_size: int = 252,  # 1年
                                  test_size: int = 63,  # 3个月
                                  step_size: int = 21):  # 1个月
        """
        运行滚动窗口分析

        Args:
            data: 市场数据
            train_size: 训练窗口大小（天数）
            test_size: 测试窗口大小（天数）
            step_size: 滑动步长（天数）

        Returns:
            滚动窗口分析结果
        """
        walk_forward_results = []

        dates = data.get('dates', [])
        total_days = len(dates)

        if total_days < train_size + test_size:
            print("Insufficient data for walk-forward analysis")
            return []

        # 滚动窗口
        start_idx = 0
        while start_idx + train_size + test_size <= total_days:
            # 定义训练和测试区间
            train_start = start_idx
            train_end = start_idx + train_size
            test_start = train_end
            test_end = test_start + test_size

            # 提取训练数据
            train_data = self._extract_data_subset(data, train_start, train_end)

            # 训练策略
            self.strategy.train(train_data)

            # 提取测试数据
            test_data = self._extract_data_subset(data, test_start, test_end)

            # 运行回测
            test_results = self.run_strategy_backtest(
                test_data,
                start_date=dates[test_start],
                end_date=dates[test_end - 1]
            )

            # 记录结果
            walk_forward_results.append({
                'train_period': f"{dates[train_start]} to {dates[train_end - 1]}",
                'test_period': f"{dates[test_start]} to {dates[test_end - 1]}",
                'results': test_results
            })

            # 移动到下一个窗口
            start_idx += step_size

        return walk_forward_results

    def _extract_data_subset(self, data: Dict[str, Any], start_idx: int, end_idx: int) -> Dict[str, Any]:
        """提取数据子集"""
        subset = {}

        for key, value in data.items():
            if isinstance(value, list):
                subset[key] = value[start_idx:end_idx]
            elif isinstance(value, dict):
                subset[key] = {}
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, list):
                        subset[key][sub_key] = sub_value[start_idx:end_idx]
                    else:
                        subset[key][sub_key] = sub_value
            else:
                subset[key] = value

        return subset