#coding=utf8


"""
绩效分析模块 - 分析回测结果和策略性能
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings

warnings.filterwarnings('ignore')

from utils.metrics import TradingMetrics


class PerformanceAnalyzer:
    """绩效分析器"""

    def __init__(self, results: Dict[str, Any]):
        """
        初始化绩效分析器

        Args:
            results: 回测结果
        """
        self.results = results

        # 提取关键数据
        self.daily_values = np.array(results.get('daily_values', []))
        self.daily_returns = np.array(results.get('daily_returns', []))
        self.daily_dates = results.get('daily_dates', [])
        self.trades = results.get('trades', [])

        # 计算基本指标
        self._calculate_basic_metrics()

    def _calculate_basic_metrics(self):
        """计算基本指标"""
        if len(self.daily_values) < 2:
            self.metrics = {}
            return

        # 使用TradingMetrics计算指标
        self.metrics = TradingMetrics.calculate_all_metrics(
            self.daily_values, self.daily_returns
        )

    def analyze_returns(self) -> Dict[str, Any]:
        """分析收益率特征"""
        if len(self.daily_returns) == 0:
            return {}

        returns = self.daily_returns

        analysis = {
            'mean_return': np.mean(returns),
            'median_return': np.median(returns),
            'std_return': np.std(returns),
            'skewness': stats.skew(returns),
            'kurtosis': stats.kurtosis(returns),
            'shapiro_test': stats.shapiro(returns) if len(returns) < 5000 else None,
            'jarque_bera_test': stats.jarque_bera(returns),
            'positive_ratio': np.sum(returns > 0) / len(returns),
            'negative_ratio': np.sum(returns < 0) / len(returns),
            'zero_ratio': np.sum(returns == 0) / len(returns),
            'max_single_day_gain': np.max(returns),
            'max_single_day_loss': np.min(returns),
            'avg_positive_return': np.mean(returns[returns > 0]),
            'avg_negative_return': np.mean(returns[returns < 0])
        }

        return analysis

    def analyze_drawdowns(self) -> Dict[str, Any]:
        """分析回撤特征"""
        if len(self.daily_values) < 2:
            return {}

        values = self.daily_values

        # 计算所有回撤
        cumulative_max = np.maximum.accumulate(values)
        drawdowns = (cumulative_max - values) / cumulative_max

        # 识别回撤周期
        drawdown_periods = self._identify_drawdown_periods(drawdowns)

        analysis = {
            'num_drawdowns': len(drawdown_periods),
            'avg_drawdown': np.mean([p['drawdown'] for p in drawdown_periods]) if drawdown_periods else 0,
            'max_drawdown': self.metrics.get('max_drawdown', 0),
            'avg_drawdown_duration': np.mean([p['duration'] for p in drawdown_periods]) if drawdown_periods else 0,
            'max_drawdown_duration': max([p['duration'] for p in drawdown_periods]) if drawdown_periods else 0,
            'drawdown_periods': drawdown_periods,
            'time_in_drawdown': np.sum(drawdowns > 0.01) / len(drawdowns)  # 回撤超过1%的时间比例
        }

        return analysis

    def _identify_drawdown_periods(self, drawdowns: np.ndarray) -> List[Dict[str, Any]]:
        """识别回撤周期"""
        periods = []
        in_drawdown = False
        start_idx = 0

        for i in range(len(drawdowns)):
            if drawdowns[i] > 0.01 and not in_drawdown:  # 回撤超过1%
                in_drawdown = True
                start_idx = i
            elif drawdowns[i] <= 0.01 and in_drawdown:  # 回撤结束
                in_drawdown = False
                end_idx = i - 1

                period_drawdown = np.max(drawdowns[start_idx:end_idx + 1])
                periods.append({
                    'start_index': start_idx,
                    'end_index': end_idx,
                    'start_date': self.daily_dates[start_idx] if start_idx < len(self.daily_dates) else None,
                    'end_date': self.daily_dates[end_idx] if end_idx < len(self.daily_dates) else None,
                    'duration': end_idx - start_idx + 1,
                    'drawdown': period_drawdown
                })

        # 处理最后一个回撤周期
        if in_drawdown:
            end_idx = len(drawdowns) - 1
            period_drawdown = np.max(drawdowns[start_idx:end_idx + 1])
            periods.append({
                'start_index': start_idx,
                'end_index': end_idx,
                'start_date': self.daily_dates[start_idx] if start_idx < len(self.daily_dates) else None,
                'end_date': self.daily_dates[end_idx] if end_idx < len(self.daily_dates) else None,
                'duration': end_idx - start_idx + 1,
                'drawdown': period_drawdown
            })

        # 按回撤大小排序
        periods.sort(key=lambda x: x['drawdown'], reverse=True)

        return periods

    def analyze_trades(self) -> Dict[str, Any]:
        """分析交易特征"""
        if not self.trades:
            return {}

        trades_df = pd.DataFrame(self.trades)

        # 计算交易盈亏（如果有）
        if 'pnl' not in trades_df.columns and 'price' in trades_df.columns:
            # 简化计算：假设买入后以相同价格卖出
            trades_df['pnl'] = 0
            for i in range(len(trades_df)):
                if trades_df.loc[i, 'action'] == 'buy':
                    # 查找对应的卖出交易
                    sell_trades = trades_df[(trades_df['stock_code'] == trades_df.loc[i, 'stock_code']) &
                                            (trades_df['action'] == 'sell') &
                                            (trades_df.index > i)]

                    if not sell_trades.empty:
                        sell_price = sell_trades.iloc[0]['price']
                        pnl = (sell_price - trades_df.loc[i, 'price']) * trades_df.loc[i, 'quantity']
                        trades_df.loc[i, 'pnl'] = pnl

        analysis = {
            'total_trades': len(trades_df),
            'buy_trades': len(trades_df[trades_df['action'] == 'buy']),
            'sell_trades': len(trades_df[trades_df['action'] == 'sell']),
            'hold_trades': len(trades_df[trades_df['action'] == 'hold']),

            'avg_trade_size': trades_df['value'].mean() if 'value' in trades_df.columns else 0,
            'median_trade_size': trades_df['value'].median() if 'value' in trades_df.columns else 0,
            'total_trade_volume': trades_df['value'].sum() if 'value' in trades_df.columns else 0,

            'avg_holding_period': self._calculate_avg_holding_period(trades_df),
            'turnover_ratio': self._calculate_turnover_ratio(trades_df),

            'trade_concentration': self._calculate_trade_concentration(trades_df)
        }

        # 如果有盈亏数据，计算交易质量
        if 'pnl' in trades_df.columns:
            winning_trades = trades_df[trades_df['pnl'] > 0]
            losing_trades = trades_df[trades_df['pnl'] < 0]

            analysis.update({
                'winning_trades': len(winning_trades),
                'losing_trades': len(losing_trades),
                'breakeven_trades': len(trades_df[trades_df['pnl'] == 0]),

                'win_rate': len(winning_trades) / len(trades_df) if len(trades_df) > 0 else 0,
                'avg_win': winning_trades['pnl'].mean() if len(winning_trades) > 0 else 0,
                'avg_loss': losing_trades['pnl'].mean() if len(losing_trades) > 0 else 0,
                'largest_win': winning_trades['pnl'].max() if len(winning_trades) > 0 else 0,
                'largest_loss': losing_trades['pnl'].min() if len(losing_trades) > 0 else 0,

                'profit_factor': abs(winning_trades['pnl'].sum() / losing_trades['pnl'].sum())
                if len(losing_trades) > 0 and losing_trades['pnl'].sum() != 0 else 0,

                'expectancy': (analysis['win_rate'] * analysis['avg_win'] +
                               (1 - analysis['win_rate']) * analysis['avg_loss'])
            })

        return analysis

    def _calculate_avg_holding_period(self, trades_df: pd.DataFrame) -> float:
        """计算平均持有期"""
        holdings = {}
        holding_periods = []

        for idx, trade in trades_df.iterrows():
            stock_code = trade['stock_code']
            date = trade['date']

            if trade['action'] == 'buy':
                if stock_code not in holdings:
                    holdings[stock_code] = {'buy_date': date, 'quantity': trade['quantity']}
                else:
                    holdings[stock_code]['quantity'] += trade['quantity']

            elif trade['action'] == 'sell' and stock_code in holdings:
                sell_quantity = trade['quantity']
                buy_quantity = holdings[stock_code]['quantity']

                if sell_quantity <= buy_quantity:
                    # 计算持有天数
                    buy_date = pd.to_datetime(holdings[stock_code]['buy_date'])
                    sell_date = pd.to_datetime(date)
                    holding_days = (sell_date - buy_date).days

                    holding_periods.append(holding_days)

                    # 更新持仓
                    holdings[stock_code]['quantity'] -= sell_quantity
                    if holdings[stock_code]['quantity'] == 0:
                        del holdings[stock_code]

        return np.mean(holding_periods) if holding_periods else 0

    def _calculate_turnover_ratio(self, trades_df: pd.DataFrame) -> float:
        """计算换手率"""
        if 'value' not in trades_df.columns or len(self.daily_values) == 0:
            return 0

        total_trade_value = trades_df['value'].sum()
        avg_portfolio_value = np.mean(self.daily_values)

        if avg_portfolio_value == 0:
            return 0

        # 年化换手率
        trading_days = len(self.daily_values)
        annualization_factor = 252 / trading_days if trading_days > 0 else 1

        turnover = (total_trade_value / avg_portfolio_value) * annualization_factor
        return turnover

    def _calculate_trade_concentration(self, trades_df: pd.DataFrame) -> Dict[str, float]:
        """计算交易集中度"""
        if 'stock_code' not in trades_df.columns:
            return {}

        # 按股票统计交易额
        stock_trades = trades_df.groupby('stock_code')['value'].sum() if 'value' in trades_df.columns else \
            trades_df.groupby('stock_code').size()

        total_trades = stock_trades.sum()

        if total_trades == 0:
            return {}

        # 计算赫芬达尔指数
        proportions = stock_trades / total_trades
        herfindahl_index = np.sum(proportions ** 2)

        # 前N集中度
        top_n = min(5, len(stock_trades))
        top_stocks = stock_trades.nlargest(top_n)
        concentration_ratio = top_stocks.sum() / total_trades

        return {
            'herfindahl_index': herfindahl_index,
            'concentration_ratio_top_5': concentration_ratio,
            'num_stocks_traded': len(stock_trades),
            'top_stocks': top_stocks.index.tolist()[:10]
        }

    def analyze_risk_adjusted_returns(self, risk_free_rate: float = 0.02) -> Dict[str, float]:
        """分析风险调整后收益"""
        if len(self.daily_returns) == 0:
            return {}

        returns = self.daily_returns

        analysis = {}

        # 夏普比率
        analysis['sharpe_ratio'] = TradingMetrics.calculate_sharpe_ratio(
            returns, risk_free_rate
        )

        # Sortino比率
        analysis['sortino_ratio'] = TradingMetrics.calculate_sortino_ratio(
            returns, risk_free_rate
        )

        # Calmar比率
        analysis['calmar_ratio'] = TradingMetrics.calculate_calmar_ratio(
            self.daily_values
        )

        # Omega比率
        analysis['omega_ratio'] = self._calculate_omega_ratio(returns, risk_free_rate)

        # 在险价值 (VaR)
        analysis['var_95'] = TradingMetrics.calculate_var(returns, 0.95)
        analysis['var_99'] = TradingMetrics.calculate_var(returns, 0.99)

        # 条件在险价值 (CVaR)
        analysis['cvar_95'] = TradingMetrics.calculate_cvar(returns, 0.95)
        analysis['cvar_99'] = TradingMetrics.calculate_cvar(returns, 0.99)

        # 最大回撤
        analysis['max_drawdown'] = self.metrics.get('max_drawdown', 0)

        # Ulcer指数
        analysis['ulcer_index'] = self._calculate_ulcer_index()

        # Pain指数
        analysis['pain_index'] = self._calculate_pain_index()

        return analysis

    def _calculate_omega_ratio(self, returns: np.ndarray, threshold: float = 0.0) -> float:
        """计算Omega比率"""
        if len(returns) == 0:
            return 0

        # Omega比率 = 正收益之和 / 负收益之和（相对于阈值）
        excess_returns = returns - threshold / 252  # 日化阈值

        positive_returns = np.sum(excess_returns[excess_returns > 0])
        negative_returns = np.abs(np.sum(excess_returns[excess_returns < 0]))

        if negative_returns == 0:
            return float('inf')

        return positive_returns / negative_returns

    def _calculate_ulcer_index(self) -> float:
        """计算Ulcer指数"""
        if len(self.daily_values) < 2:
            return 0

        # 计算回撤平方的平均值，然后取平方根
        cumulative_max = np.maximum.accumulate(self.daily_values)
        drawdowns = (cumulative_max - self.daily_values) / cumulative_max

        ulcer_index = np.sqrt(np.mean(drawdowns ** 2))
        return ulcer_index

    def _calculate_pain_index(self) -> float:
        """计算Pain指数"""
        if len(self.daily_values) < 2:
            return 0

        # 回撤的平均深度
        cumulative_max = np.maximum.accumulate(self.daily_values)
        drawdowns = (cumulative_max - self.daily_values) / cumulative_max

        pain_index = np.mean(drawdowns[drawdowns > 0]) if np.any(drawdowns > 0) else 0
        return pain_index

    def analyze_benchmark_comparison(self, benchmark_returns: np.ndarray,
                                     benchmark_name: str = "Benchmark") -> Dict[str, Any]:
        """分析与基准的比较"""
        if len(self.daily_returns) == 0 or len(benchmark_returns) == 0:
            return {}

        portfolio_returns = self.daily_returns

        # 确保长度一致
        min_len = min(len(portfolio_returns), len(benchmark_returns))
        portfolio_returns = portfolio_returns[:min_len]
        benchmark_returns = benchmark_returns[:min_len]

        comparison = TradingMetrics.calculate_beta_alpha(portfolio_returns, benchmark_returns)
        beta, alpha = comparison

        analysis = {
            'benchmark_name': benchmark_name,
            'correlation': np.corrcoef(portfolio_returns, benchmark_returns)[0, 1],
            'beta': beta,
            'alpha': alpha * 252,  # 年化Alpha
            'information_ratio': TradingMetrics.calculate_information_ratio(portfolio_returns, benchmark_returns),
            'tracking_error': TradingMetrics.calculate_tracking_error(portfolio_returns, benchmark_returns),
            'treynor_ratio': TradingMetrics.calculate_treynor_ratio(portfolio_returns, benchmark_returns),
            'up_capture': self._calculate_capture_ratio(portfolio_returns, benchmark_returns, 'up'),
            'down_capture': self._calculate_capture_ratio(portfolio_returns, benchmark_returns, 'down'),
            'excess_return': np.mean(portfolio_returns - benchmark_returns) * 252,
            'relative_volatility': np.std(portfolio_returns) / np.std(benchmark_returns)
        }

        return analysis

    def _calculate_capture_ratio(self, portfolio_returns: np.ndarray,
                                 benchmark_returns: np.ndarray,
                                 direction: str = 'up') -> float:
        """计算捕捉比率"""
        if direction == 'up':
            mask = benchmark_returns > 0
        elif direction == 'down':
            mask = benchmark_returns < 0
        else:
            return 0

        if np.sum(mask) == 0:
            return 0

        portfolio_up = portfolio_returns[mask]
        benchmark_up = benchmark_returns[mask]

        if np.mean(benchmark_up) == 0:
            return 0

        capture_ratio = np.mean(portfolio_up) / np.mean(benchmark_up)
        return capture_ratio

    def analyze_consistency(self, window_size: int = 63) -> Dict[str, Any]:
        """分析策略一致性"""
        if len(self.daily_returns) < window_size:
            return {}

        returns = self.daily_returns

        # 滚动窗口分析
        rolling_returns = pd.Series(returns).rolling(window=window_size).mean().dropna()
        rolling_volatility = pd.Series(returns).rolling(window=window_size).std().dropna()
        rolling_sharpe = rolling_returns / (rolling_volatility + 1e-8) * np.sqrt(252)

        analysis = {
            'rolling_window_size': window_size,
            'mean_rolling_return': rolling_returns.mean(),
            'std_rolling_return': rolling_returns.std(),
            'mean_rolling_sharpe': rolling_sharpe.mean(),
            'std_rolling_sharpe': rolling_sharpe.std(),
            'positive_periods_ratio': np.sum(rolling_returns > 0) / len(rolling_returns),
            'consistency_score': 1 - (rolling_returns.std() / abs(rolling_returns.mean()))
            if rolling_returns.mean() != 0 else 0
        }

        return analysis

    def analyze_monthly_performance(self) -> Dict[str, Any]:
        """分析月度表现"""
        if len(self.daily_dates) != len(self.daily_returns):
            return {}

        # 创建日期索引
        dates = pd.to_datetime(self.daily_dates)
        returns = pd.Series(self.daily_returns, index=dates)

        # 月度收益率
        monthly_returns = returns.resample('M').apply(lambda x: (1 + x).prod() - 1)

        analysis = {
            'monthly_returns': monthly_returns.tolist(),
            'monthly_dates': monthly_returns.index.strftime('%Y-%m').tolist(),
            'best_month': monthly_returns.max(),
            'worst_month': monthly_returns.min(),
            'avg_monthly_return': monthly_returns.mean(),
            'positive_months_ratio': np.sum(monthly_returns > 0) / len(monthly_returns),
            'monthly_std': monthly_returns.std()
        }

        # 月度表现矩阵
        monthly_matrix = returns.groupby([returns.index.year, returns.index.month]).apply(
            lambda x: (1 + x).prod() - 1
        ).unstack()

        analysis['monthly_matrix'] = monthly_matrix.to_dict() if not monthly_matrix.empty else {}

        return analysis

    def generate_report(self, output_dir: str = "./reports"):
        """生成绩效分析报告"""
        import os
        import json
        from datetime import datetime

        os.makedirs(output_dir, exist_ok=True)

        # 收集所有分析
        report = {
            'timestamp': datetime.now().isoformat(),
            'basic_metrics': self.metrics,
            'returns_analysis': self.analyze_returns(),
            'drawdown_analysis': self.analyze_drawdowns(),
            'trades_analysis': self.analyze_trades(),
            'risk_adjusted_analysis': self.analyze_risk_adjusted_returns(),
            'consistency_analysis': self.analyze_consistency(),
            'monthly_analysis': self.analyze_monthly_performance()
        }

        # 保存报告
        report_file = os.path.join(output_dir, "performance_report.json")
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        print(f"Performance report saved to {report_file}")

        # 生成文本摘要
        self._generate_text_summary(report, output_dir)

        return report

    def _generate_text_summary(self, report: Dict[str, Any], output_dir: str):
        """生成文本摘要"""
        summary_file = os.path.join(output_dir, "performance_summary.txt")

        with open(summary_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("PERFORMANCE ANALYSIS SUMMARY\n")
            f.write("=" * 80 + "\n\n")

            # 基本指标
            f.write("1. BASIC METRICS\n")
            f.write("-" * 40 + "\n")
            metrics = report.get('basic_metrics', {})
            for key, value in metrics.items():
                if 'return' in key or 'drawdown' in key or 'rate' in key:
                    f.write(f"{key:25}: {value:.2%}\n")
                elif 'ratio' in key:
                    f.write(f"{key:25}: {value:.2f}\n")
                elif isinstance(value, (int, float)):
                    f.write(f"{key:25}: {value:.4f}\n")
            f.write("\n")

            # 收益率分析
            f.write("2. RETURNS ANALYSIS\n")
            f.write("-" * 40 + "\n")
            returns_analysis = report.get('returns_analysis', {})
            for key, value in returns_analysis.items():
                if isinstance(value, tuple):
                    f.write(f"{key:25}: {value[0]:.4f} (p={value[1]:.4f})\n")
                elif isinstance(value, (int, float)):
                    if 'return' in key or 'ratio' in key:
                        f.write(f"{key:25}: {value:.2%}\n")
                    else:
                        f.write(f"{key:25}: {value:.4f}\n")
            f.write("\n")

            # 风险调整后收益
            f.write("3. RISK-ADJUSTED RETURNS\n")
            f.write("-" * 40 + "\n")
            risk_analysis = report.get('risk_adjusted_analysis', {})
            for key, value in risk_analysis.items():
                if isinstance(value, (int, float)):
                    if 'ratio' in key or 'index' in key:
                        f.write(f"{key:25}: {value:.4f}\n")
                    elif 'var' in key or 'cvar' in key:
                        f.write(f"{key:25}: {value:.2%}\n")
            f.write("\n")

            # 交易分析
            f.write("4. TRADES ANALYSIS\n")
            f.write("-" * 40 + "\n")
            trades_analysis = report.get('trades_analysis', {})
            for key, value in trades_analysis.items():
                if isinstance(value, (int, float)):
                    if 'rate' in key:
                        f.write(f"{key:25}: {value:.2%}\n")
                    elif 'win' in key or 'loss' in key:
                        f.write(f"{key:25}: {value:.2f}\n")
                    else:
                        f.write(f"{key:25}: {value}\n")
            f.write("\n")

            # 一致性分析
            f.write("5. CONSISTENCY ANALYSIS\n")
            f.write("-" * 40 + "\n")
            consistency_analysis = report.get('consistency_analysis', {})
            for key, value in consistency_analysis.items():
                if isinstance(value, (int, float)):
                    if 'ratio' in key or 'score' in key:
                        f.write(f"{key:25}: {value:.2%}\n")
                    else:
                        f.write(f"{key:25}: {value:.4f}\n")

            f.write("\n" + "=" * 80 + "\n")
            f.write("END OF REPORT\n")
            f.write("=" * 80 + "\n")

        print(f"Performance summary saved to {summary_file}")