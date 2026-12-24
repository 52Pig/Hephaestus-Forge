#coding=utf8

"""
回测脚本 - 用于运行策略回测
"""
import os
import sys
import argparse
import json
from pathlib import Path

# 添加项目根目录到路径
sys.path.append(str(Path(__file__).parent.parent))

from config import Config
from data.data_loader import StockDataLoader
from backtest.backtester import Backtester, StrategyBacktester
from backtest.performance_analyzer import PerformanceAnalyzer
from utils.visualization1 import Visualizer


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='运行A股量化交易策略回测')

    parser.add_argument('--config', type=str, default='config.yaml',
                        help='配置文件路径')

    parser.add_argument('--data_path', type=str, default='./data/processed',
                        help='数据文件路径')

    parser.add_argument('--strategy', type=str, default='momentum',
                        choices=['momentum', 'mean_reversion', 'ml_strategy'],
                        help='交易策略类型')

    parser.add_argument('--start_date', type=str, default='20200101',
                        help='回测开始日期')

    parser.add_argument('--end_date', type=str, default='20201231',
                        help='回测结束日期')

    parser.add_argument('--initial_capital', type=float, default=1000000.0,
                        help='初始资金')

    parser.add_argument('--output_dir', type=str, default='./artifacts/outputs/backtest',
                        help='输出目录')

    return parser.parse_args()


def load_config(args):
    """加载配置"""
    config_path = args.config

    if os.path.exists(config_path):
        try:
            config = Config.load(config_path)
            print(f"已加载配置文件: {config_path}")
        except Exception as e:
            print(f"加载配置文件失败: {e}")
            print("使用默认配置")
            config = Config()
    else:
        print(f"配置文件不存在: {config_path}")
        print("使用默认配置")
        config = Config()

    # 覆盖命令行参数
    config.backtest.initial_capital = args.initial_capital

    return config


def prepare_data(config, data_path):
    """准备数据"""
    print("\n=== 准备数据 ===")

    data_loader = StockDataLoader(config.data)

    if os.path.exists(data_path):
        print(f"从 {data_path} 加载处理后的数据...")
        data_loader.load_processed_data(data_path)
    else:
        raise FileNotFoundError(f"数据目录不存在: {data_path}")

    # 获取测试数据
    test_data = data_loader.datasets['test'].data

    # 转换为回测所需格式
    backtest_data = {
        'dates': [],
        'prices': {},
        'volumes': {}
    }

    # 提取数据
    for stock_data in test_data:
        date = stock_data.date
        stock_code = stock_data.stock_code

        if date not in backtest_data['dates']:
            backtest_data['dates'].append(date)

        # 获取价格（这里使用last_price作为示例）
        price = stock_data.features.get('last_price', 0)

        if stock_code not in backtest_data['prices']:
            backtest_data['prices'][stock_code] = []

        backtest_data['prices'][stock_code].append(price)

    print(f"回测数据准备完成:")
    print(f"  日期范围: {backtest_data['dates'][0]} 到 {backtest_data['dates'][-1]}")
    print(f"  股票数量: {len(backtest_data['prices'])}")
    print(f"  数据点数: {len(backtest_data['dates'])}")

    return backtest_data


class MomentumStrategy:
    """动量策略示例"""

    def __init__(self, lookback_period: int = 20, holding_period: int = 5):
        self.lookback_period = lookback_period
        self.holding_period = holding_period
        self.positions = {}
        self.position_days = {}

    def generate_signals(self, market_data: dict) -> dict:
        """生成交易信号"""
        signals = {}

        for stock_code, prices in market_data['prices'].items():
            if len(prices) < self.lookback_period + 1:
                continue

            # 计算动量
            current_price = prices[-1]
            past_price = prices[-self.lookback_period]
            momentum = (current_price - past_price) / past_price

            # 生成信号
            if momentum > 0.05:  # 正向动量
                signals[stock_code] = {
                    'action': 'buy',
                    'weight': 0.1  # 分配10%仓位
                }
            elif momentum < -0.05:  # 负向动量
                signals[stock_code] = {
                    'action': 'sell',
                    'weight': 0
                }
            else:
                signals[stock_code] = {
                    'action': 'hold',
                    'weight': 0
                }

        return signals


class MeanReversionStrategy:
    """均值回归策略示例"""

    def __init__(self, lookback_period: int = 20, zscore_threshold: float = 2.0):
        self.lookback_period = lookback_period
        self.zscore_threshold = zscore_threshold

    def generate_signals(self, market_data: dict) -> dict:
        """生成交易信号"""
        signals = {}

        for stock_code, prices in market_data['prices'].items():
            if len(prices) < self.lookback_period + 1:
                continue

            # 计算Z分数
            recent_prices = prices[-self.lookback_period:]
            mean_price = np.mean(recent_prices)
            std_price = np.std(recent_prices)

            if std_price == 0:
                continue

            current_price = prices[-1]
            zscore = (current_price - mean_price) / std_price

            # 生成信号
            if zscore < -self.zscore_threshold:  # 价格过低，买入
                signals[stock_code] = {
                    'action': 'buy',
                    'weight': 0.1  # 分配10%仓位
                }
            elif zscore > self.zscore_threshold:  # 价格过高，卖出
                signals[stock_code] = {
                    'action': 'sell',
                    'weight': 0
                }
            else:
                signals[stock_code] = {
                    'action': 'hold',
                    'weight': 0
                }

        return signals


def create_strategy(strategy_type: str, config: Config):
    """创建策略"""
    if strategy_type == 'momentum':
        return MomentumStrategy(
            lookback_period=20,
            holding_period=5
        )

    elif strategy_type == 'mean_reversion':
        return MeanReversionStrategy(
            lookback_period=20,
            zscore_threshold=2.0
        )

    elif strategy_type == 'ml_strategy':
        # 这里可以加载机器学习模型
        # 为了简化，这里返回一个动量策略
        return MomentumStrategy()

    else:
        raise ValueError(f"未知策略类型: {strategy_type}")


def run_backtest(config, strategy, backtest_data, start_date, end_date, output_dir):
    """运行回测"""
    print("\n=== 运行回测 ===")

    # 创建回测器
    backtester = StrategyBacktester(config.backtest, strategy)

    # 运行回测
    results = backtester.run_strategy_backtest(
        backtest_data,
        start_date=start_date,
        end_date=end_date
    )

    # 保存结果
    backtester.save_results(output_dir)

    # 打印摘要
    backtester.print_summary()

    return results, backtester


def analyze_performance(results, output_dir):
    """分析绩效"""
    print("\n=== 分析绩效 ===")

    # 创建绩效分析器
    analyzer = PerformanceAnalyzer(results)

    # 生成报告
    report = analyzer.generate_report(output_dir)

    # 可视化结果
    visualizer = Visualizer(output_dir=output_dir)
    visualizer.plot_backtest_results(results, analyzer.metrics)

    return report


def main():
    """主函数"""
    import numpy as np

    args = parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    try:
        # 加载配置
        config = load_config(args)

        # 准备数据
        backtest_data = prepare_data(config, args.data_path)

        # 创建策略
        strategy = create_strategy(args.strategy, config)

        # 运行回测
        results, backtester = run_backtest(
            config, strategy, backtest_data,
            args.start_date, args.end_date,
            args.output_dir
        )

        # 分析绩效
        report = analyze_performance(results, args.output_dir)

        print(f"\n回测完成!")
        print(f"所有输出文件保存在: {args.output_dir}")

        # 如果有基准数据，可以进行比较
        # benchmark_returns = [...]  # 获取基准收益率
        # comparison = backtester.compare_with_benchmark(benchmark_returns)

    except Exception as e:
        print(f"回测过程中发生错误: {e}")
        raise


if __name__ == "__main__":
    main()