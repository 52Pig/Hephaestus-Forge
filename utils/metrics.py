#coding=utf8

"""
评估指标模块 - 计算各种交易和预测指标
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from scipy import stats
from dataclasses import dataclass


@dataclass
class TradingMetrics:
    """交易指标计算器"""

    @staticmethod
    def calculate_returns(prices: np.ndarray) -> np.ndarray:
        """计算收益率"""
        returns = np.diff(prices) / prices[:-1]
        return returns

    @staticmethod
    def calculate_log_returns(prices: np.ndarray) -> np.ndarray:
        """计算对数收益率"""
        log_prices = np.log(prices)
        log_returns = np.diff(log_prices)
        return log_returns

    @staticmethod
    def calculate_total_return(prices: np.ndarray) -> float:
        """计算总收益率"""
        if len(prices) < 2:
            return 0.0
        return (prices[-1] - prices[0]) / prices[0]

    @staticmethod
    def calculate_annual_return(prices: np.ndarray, trading_days: int = 252) -> float:
        """计算年化收益率"""
        total_return = TradingMetrics.calculate_total_return(prices)
        n_days = len(prices) - 1 if len(prices) > 1 else 1
        annual_return = (1 + total_return) ** (trading_days / n_days) - 1
        return annual_return

    @staticmethod
    def calculate_volatility(returns: np.ndarray, trading_days: int = 252) -> float:
        """计算年化波动率"""
        if len(returns) < 2:
            return 0.0
        daily_vol = np.std(returns)
        annual_vol = daily_vol * np.sqrt(trading_days)
        return annual_vol

    @staticmethod
    def calculate_sharpe_ratio(returns: np.ndarray, risk_free_rate: float = 0.02,
                               trading_days: int = 252) -> float:
        """计算夏普比率"""
        if len(returns) < 2 or np.std(returns) == 0:
            return 0.0

        excess_returns = returns - risk_free_rate / trading_days
        sharpe = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(trading_days)
        return sharpe

    @staticmethod
    def calculate_sortino_ratio(returns: np.ndarray, risk_free_rate: float = 0.02,
                                trading_days: int = 252) -> float:
        """计算Sortino比率"""
        if len(returns) < 2:
            return 0.0

        excess_returns = returns - risk_free_rate / trading_days
        downside_returns = returns[returns < 0]

        if len(downside_returns) == 0:
            return 0.0

        downside_std = np.std(downside_returns)
        if downside_std == 0:
            return 0.0

        sortino = np.mean(excess_returns) / downside_std * np.sqrt(trading_days)
        return sortino

    @staticmethod
    def calculate_max_drawdown(prices: np.ndarray) -> Tuple[float, int, int]:
        """计算最大回撤及其位置"""
        if len(prices) < 2:
            return 0.0, 0, 0

        # 计算累计最大值
        cumulative_max = np.maximum.accumulate(prices)

        # 计算回撤
        drawdown = (cumulative_max - prices) / cumulative_max

        # 找到最大回撤
        max_drawdown = np.max(drawdown)
        max_drawdown_idx = np.argmax(drawdown)

        # 找到回撤开始位置（最高点）
        start_idx = np.argmax(prices[:max_drawdown_idx]) if max_drawdown_idx > 0 else 0

        return max_drawdown, start_idx, max_drawdown_idx

    @staticmethod
    def calculate_calmar_ratio(prices: np.ndarray, trading_days: int = 252) -> float:
        """计算Calmar比率"""
        annual_return = TradingMetrics.calculate_annual_return(prices, trading_days)
        max_drawdown, _, _ = TradingMetrics.calculate_max_drawdown(prices)

        if max_drawdown == 0:
            return 0.0

        return annual_return / max_drawdown

    @staticmethod
    def calculate_win_rate(returns: np.ndarray) -> float:
        """计算胜率"""
        if len(returns) == 0:
            return 0.0
        winning_trades = returns[returns > 0]
        win_rate = len(winning_trades) / len(returns)
        return win_rate

    @staticmethod
    def calculate_profit_factor(returns: np.ndarray) -> float:
        """计算盈亏比"""
        winning_trades = returns[returns > 0]
        losing_trades = returns[returns < 0]

        if len(losing_trades) == 0:
            return 0.0

        gross_profit = np.sum(winning_trades)
        gross_loss = abs(np.sum(losing_trades))

        if gross_loss == 0:
            return 0.0

        return gross_profit / gross_loss

    @staticmethod
    def calculate_average_win_loss(returns: np.ndarray) -> Tuple[float, float]:
        """计算平均盈利/平均亏损"""
        winning_trades = returns[returns > 0]
        losing_trades = returns[returns < 0]

        avg_win = np.mean(winning_trades) if len(winning_trades) > 0 else 0.0
        avg_loss = np.mean(losing_trades) if len(losing_trades) > 0 else 0.0

        return avg_win, abs(avg_loss)

    @staticmethod
    def calculate_beta_alpha(portfolio_returns: np.ndarray,
                             benchmark_returns: np.ndarray,
                             risk_free_rate: float = 0.02) -> Tuple[float, float]:
        """计算Beta和Alpha"""
        if len(portfolio_returns) != len(benchmark_returns) or len(portfolio_returns) < 2:
            return 1.0, 0.0

        # 计算Beta
        cov_matrix = np.cov(portfolio_returns, benchmark_returns)
        beta = cov_matrix[0, 1] / cov_matrix[1, 1]

        # 计算Alpha
        portfolio_mean = np.mean(portfolio_returns)
        benchmark_mean = np.mean(benchmark_returns)
        alpha = (portfolio_mean - risk_free_rate / 252) - beta * (benchmark_mean - risk_free_rate / 252)

        return beta, alpha

    @staticmethod
    def calculate_information_ratio(portfolio_returns: np.ndarray,
                                    benchmark_returns: np.ndarray) -> float:
        """计算信息比率"""
        if len(portfolio_returns) != len(benchmark_returns) or len(portfolio_returns) < 2:
            return 0.0

        active_returns = portfolio_returns - benchmark_returns
        if np.std(active_returns) == 0:
            return 0.0

        ir = np.mean(active_returns) / np.std(active_returns) * np.sqrt(252)
        return ir

    @staticmethod
    def calculate_tracking_error(portfolio_returns: np.ndarray,
                                 benchmark_returns: np.ndarray) -> float:
        """计算跟踪误差"""
        if len(portfolio_returns) != len(benchmark_returns):
            return 0.0

        active_returns = portfolio_returns - benchmark_returns
        tracking_error = np.std(active_returns) * np.sqrt(252)
        return tracking_error

    @staticmethod
    def calculate_var(returns: np.ndarray, confidence_level: float = 0.95) -> float:
        """计算在险价值 (VaR)"""
        if len(returns) == 0:
            return 0.0

        var = np.percentile(returns, (1 - confidence_level) * 100)
        return abs(var)

    @staticmethod
    def calculate_cvar(returns: np.ndarray, confidence_level: float = 0.95) -> float:
        """计算条件在险价值 (CVaR)"""
        if len(returns) == 0:
            return 0.0

        var = TradingMetrics.calculate_var(returns, confidence_level)
        cvar_returns = returns[returns <= -var]

        if len(cvar_returns) == 0:
            return 0.0

        cvar = np.mean(cvar_returns)
        return abs(cvar)

    @staticmethod
    def calculate_skewness_kurtosis(returns: np.ndarray) -> Tuple[float, float]:
        """计算偏度和峰度"""
        if len(returns) < 3:
            return 0.0, 0.0

        skewness = stats.skew(returns)
        kurtosis = stats.kurtosis(returns)

        return skewness, kurtosis

    @staticmethod
    def calculate_jensens_alpha(portfolio_returns: np.ndarray,
                                benchmark_returns: np.ndarray,
                                risk_free_rate: float = 0.02) -> float:
        """计算Jensen's Alpha"""
        beta, alpha = TradingMetrics.calculate_beta_alpha(
            portfolio_returns, benchmark_returns, risk_free_rate
        )
        return alpha

    @staticmethod
    def calculate_treynor_ratio(portfolio_returns: np.ndarray,
                                benchmark_returns: np.ndarray,
                                risk_free_rate: float = 0.02) -> float:
        """计算Treynor比率"""
        beta, _ = TradingMetrics.calculate_beta_alpha(
            portfolio_returns, benchmark_returns, risk_free_rate
        )

        if beta == 0:
            return 0.0

        excess_return = np.mean(portfolio_returns) - risk_free_rate / 252
        treynor = excess_return / beta * 252  # 年化

        return treynor

    @staticmethod
    def calculate_market_timing_ability(portfolio_returns: np.ndarray,
                                        benchmark_returns: np.ndarray) -> float:
        """计算择时能力 (Treynor-Mazuy模型)"""
        if len(portfolio_returns) != len(benchmark_returns) or len(portfolio_returns) < 3:
            return 0.0

        # Treynor-Mazuy模型: Rp - Rf = alpha + beta*(Rm - Rf) + gamma*(Rm - Rf)^2
        # gamma > 0 表示有择时能力
        excess_portfolio = portfolio_returns
        excess_benchmark = benchmark_returns
        squared_excess = excess_benchmark ** 2

        # 多元回归
        X = np.column_stack([excess_benchmark, squared_excess])
        X = np.column_stack([np.ones(len(X)), X])  # 添加截距项

        try:
            beta = np.linalg.lstsq(X, excess_portfolio, rcond=None)[0]
            gamma = beta[2]  # 平方项的系数
            return gamma
        except:
            return 0.0

    @staticmethod
    def calculate_all_metrics(prices: np.ndarray, returns: np.ndarray,
                              benchmark_prices: Optional[np.ndarray] = None,
                              benchmark_returns: Optional[np.ndarray] = None,
                              risk_free_rate: float = 0.02) -> Dict[str, float]:
        """计算所有指标"""
        metrics = {}

        # 基本指标
        metrics['total_return'] = TradingMetrics.calculate_total_return(prices)
        metrics['annual_return'] = TradingMetrics.calculate_annual_return(prices)
        metrics['annual_volatility'] = TradingMetrics.calculate_volatility(returns)
        metrics['sharpe_ratio'] = TradingMetrics.calculate_sharpe_ratio(returns, risk_free_rate)
        metrics['sortino_ratio'] = TradingMetrics.calculate_sortino_ratio(returns, risk_free_rate)

        # 回撤相关
        max_dd, start_idx, end_idx = TradingMetrics.calculate_max_drawdown(prices)
        metrics['max_drawdown'] = max_dd
        metrics['max_drawdown_start'] = start_idx
        metrics['max_drawdown_end'] = end_idx
        metrics['calmar_ratio'] = TradingMetrics.calculate_calmar_ratio(prices)

        # 交易质量
        metrics['win_rate'] = TradingMetrics.calculate_win_rate(returns)
        metrics['profit_factor'] = TradingMetrics.calculate_profit_factor(returns)
        avg_win, avg_loss = TradingMetrics.calculate_average_win_loss(returns)
        metrics['avg_win'] = avg_win
        metrics['avg_loss'] = avg_loss
        metrics['win_loss_ratio'] = avg_win / avg_loss if avg_loss != 0 else 0.0

        # 风险指标
        metrics['var_95'] = TradingMetrics.calculate_var(returns, 0.95)
        metrics['cvar_95'] = TradingMetrics.calculate_cvar(returns, 0.95)

        # 统计指标
        skewness, kurtosis = TradingMetrics.calculate_skewness_kurtosis(returns)
        metrics['skewness'] = skewness
        metrics['kurtosis'] = kurtosis

        # 如果有基准数据，计算相对指标
        if benchmark_prices is not None and benchmark_returns is not None:
            metrics['benchmark_return'] = TradingMetrics.calculate_total_return(benchmark_prices)
            metrics['excess_return'] = metrics['total_return'] - metrics['benchmark_return']

            beta, alpha = TradingMetrics.calculate_beta_alpha(returns, benchmark_returns, risk_free_rate)
            metrics['beta'] = beta
            metrics['alpha'] = alpha
            metrics['jensens_alpha'] = TradingMetrics.calculate_jensens_alpha(returns, benchmark_returns,
                                                                              risk_free_rate)
            metrics['information_ratio'] = TradingMetrics.calculate_information_ratio(returns, benchmark_returns)
            metrics['tracking_error'] = TradingMetrics.calculate_tracking_error(returns, benchmark_returns)
            metrics['treynor_ratio'] = TradingMetrics.calculate_treynor_ratio(returns, benchmark_returns,
                                                                              risk_free_rate)
            metrics['market_timing_ability'] = TradingMetrics.calculate_market_timing_ability(returns,
                                                                                              benchmark_returns)

        return metrics

    @staticmethod
    def format_metrics(metrics: Dict[str, float]) -> str:
        """格式化指标为字符串"""
        formatted = []

        for key, value in metrics.items():
            if isinstance(value, float):
                if 'return' in key or 'drawdown' in key or 'ratio' in key:
                    formatted.append(f"{key}: {value:.2%}")
                elif 'rate' in key:
                    formatted.append(f"{key}: {value:.1%}")
                elif 'beta' in key or 'alpha' in key or 'skewness' in key or 'kurtosis' in key:
                    formatted.append(f"{key}: {value:.4f}")
                else:
                    formatted.append(f"{key}: {value:.4f}")
            else:
                formatted.append(f"{key}: {value}")

        return "\n".join(formatted)


class PredictionMetrics:
    """预测指标计算器"""

    @staticmethod
    def calculate_mse(predictions: np.ndarray, targets: np.ndarray) -> float:
        """计算均方误差"""
        return np.mean((predictions - targets) ** 2)

    @staticmethod
    def calculate_mae(predictions: np.ndarray, targets: np.ndarray) -> float:
        """计算平均绝对误差"""
        return np.mean(np.abs(predictions - targets))

    @staticmethod
    def calculate_rmse(predictions: np.ndarray, targets: np.ndarray) -> float:
        """计算均方根误差"""
        return np.sqrt(PredictionMetrics.calculate_mse(predictions, targets))

    @staticmethod
    def calculate_mape(predictions: np.ndarray, targets: np.ndarray) -> float:
        """计算平均绝对百分比误差"""
        # 避免除以0
        mask = targets != 0
        if np.sum(mask) == 0:
            return 0.0
        return np.mean(np.abs((predictions[mask] - targets[mask]) / targets[mask])) * 100

    @staticmethod
    def calculate_r2(predictions: np.ndarray, targets: np.ndarray) -> float:
        """计算R平方"""
        ss_res = np.sum((targets - predictions) ** 2)
        ss_tot = np.sum((targets - np.mean(targets)) ** 2)

        if ss_tot == 0:
            return 0.0

        return 1 - (ss_res / ss_tot)

    @staticmethod
    def calculate_correlation(predictions: np.ndarray, targets: np.ndarray) -> float:
        """计算相关系数"""
        if len(predictions) < 2 or np.std(predictions) == 0 or np.std(targets) == 0:
            return 0.0

        correlation = np.corrcoef(predictions, targets)[0, 1]
        return correlation

    @staticmethod
    def calculate_accuracy(predictions: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> float:
        """计算准确率（用于分类预测）"""
        pred_binary = (predictions > threshold).astype(int)
        target_binary = (targets > threshold).astype(int)
        accuracy = np.mean(pred_binary == target_binary)
        return accuracy

    @staticmethod
    def calculate_precision_recall_f1(predictions: np.ndarray, targets: np.ndarray,
                                      threshold: float = 0.5) -> Tuple[float, float, float]:
        """计算精确率、召回率和F1分数"""
        pred_binary = (predictions > threshold).astype(int)
        target_binary = (targets > threshold).astype(int)

        # 真阳性、假阳性、假阴性
        tp = np.sum((pred_binary == 1) & (target_binary == 1))
        fp = np.sum((pred_binary == 1) & (target_binary == 0))
        fn = np.sum((pred_binary == 0) & (target_binary == 1))

        # 计算指标
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return precision, recall, f1

    @staticmethod
    def calculate_auc_roc(predictions: np.ndarray, targets: np.ndarray) -> float:
        """计算AUC-ROC"""
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(targets, predictions)
            return auc
        except:
            # 简单实现
            sorted_indices = np.argsort(predictions)[::-1]
            sorted_targets = targets[sorted_indices]

            # 计算真阳性率和假阳性率
            tpr = np.cumsum(sorted_targets) / np.sum(sorted_targets)
            fpr = np.cumsum(1 - sorted_targets) / np.sum(1 - sorted_targets)

            # 计算AUC（梯形法则）
            auc = np.trapz(tpr, fpr)
            return auc

    @staticmethod
    def calculate_all_metrics(predictions: np.ndarray, targets: np.ndarray,
                              is_classification: bool = False) -> Dict[str, float]:
        """计算所有预测指标"""
        metrics = {}

        # 回归指标
        metrics['mse'] = PredictionMetrics.calculate_mse(predictions, targets)
        metrics['mae'] = PredictionMetrics.calculate_mae(predictions, targets)
        metrics['rmse'] = PredictionMetrics.calculate_rmse(predictions, targets)
        metrics['mape'] = PredictionMetrics.calculate_mape(predictions, targets)
        metrics['r2'] = PredictionMetrics.calculate_r2(predictions, targets)
        metrics['correlation'] = PredictionMetrics.calculate_correlation(predictions, targets)

        # 分类指标（如果适用）
        if is_classification:
            metrics['accuracy'] = PredictionMetrics.calculate_accuracy(predictions, targets)
            precision, recall, f1 = PredictionMetrics.calculate_precision_recall_f1(predictions, targets)
            metrics['precision'] = precision
            metrics['recall'] = recall
            metrics['f1_score'] = f1
            metrics['auc_roc'] = PredictionMetrics.calculate_auc_roc(predictions, targets)

        return metrics