# coding=utf8
#
import os
import json
import glob
import configparser
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict, deque
import logging
from typing import Dict, List, Optional, Any, Tuple, Iterator
import itertools

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('get_train_feature_json.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class LowMemoryFeatureProcessor:
    def __init__(self):
        config = configparser.ConfigParser()
        config.read('../conf/config.ini', encoding="utf8")

        # 配置路径
        self.quant_dir = config.get("get_train_feature_json", "quant_dir",
                                    fallback="D:/tool/dataset/source_data/quant_data")
        self.feature_dir = config.get("get_train_feature_json", "feature_dir",
                                      fallback="D:/tool/dataset/source_data/train_data")

        # 确保输出目录存在
        os.makedirs(self.feature_dir, exist_ok=True)

        # 加载查找表（使用内存映射的方式）
        self.stock_info = self._load_stock_info(config)

        # 初始化统计
        self.stats = defaultdict(int)
        self.current_date = None

        logger.info("初始化完成")

    def _load_stock_info(self, config):
        """加载股票基本信息"""
        stock_info = {}
        stock_info_path = config.get("get_train_feature_json", "stock_info", fallback="")

        if stock_info_path and os.path.exists(stock_info_path):
            with open(stock_info_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        try:
                            data = json.loads(line.strip())
                            for stock_code, stock_data in data.items():
                                stock_info[stock_code] = stock_data
                        except:
                            continue

        logger.info(f"加载股票信息: {len(stock_info)} 条")
        return stock_info

    def sigmoid(self, x):
        """优化的sigmoid函数，避免溢出"""
        if x >= 0:
            return 1.0 / (1.0 + np.exp(-x))
        else:
            return np.exp(x) / (1.0 + np.exp(x))

    def get_file_date(self, file_path):
        """从文件路径提取日期"""
        filename = os.path.basename(file_path)
        date_str = filename.split('_')[-1].split('.')[0]
        return date_str

    def read_stock_data_stream(self, file_path):
        """流式读取股票数据"""
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    yield line.strip()

    def parse_stock_data(self, line):
        """解析单行股票数据"""
        if not line:
            return None, None

        try:
            data = json.loads(line)
            for stock_code, stock_data in data.items():
                return stock_code, stock_data
        except:
            return None, None

        return None, None

    def get_future_file_path(self, current_date, days_offset):
        """获取未来日期的文件路径"""
        current_dt = datetime.strptime(current_date, '%Y%m%d')
        future_dt = current_dt + timedelta(days=days_offset)
        future_date = future_dt.strftime('%Y%m%d')
        year = future_date[:4]

        file_path = os.path.join(self.quant_dir, year, f"hs_quant_base_{future_date}.json")
        return file_path if os.path.exists(file_path) else None

    def load_single_day_prices(self, file_path, stock_codes=None):
        """加载单日价格数据，可选过滤股票"""
        day_prices = {}

        if not os.path.exists(file_path):
            return day_prices

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        data = json.loads(line.strip())
                        for stock_code, stock_data in data.items():
                            if stock_codes is None or stock_code in stock_codes:
                                if 'd' in stock_data and stock_data['d']:
                                    price_data = stock_data['d']
                                    # 提取关键价格信息
                                    opens = [float(x[1]) for x in price_data]
                                    closes = [float(x[2]) for x in price_data]
                                    highs = [float(x[3]) for x in price_data]
                                    lows = [float(x[4]) for x in price_data]

                                    if closes:
                                        day_prices[stock_code] = {
                                            'open': opens[0] if opens else closes[0],
                                            'close': closes[-1],
                                            'high': max(highs) if highs else closes[-1],
                                            'low': min(lows) if lows else closes[-1],
                                            'volume': sum(float(x[5]) for x in price_data)
                                        }
                    except:
                        continue

        return day_prices

    def calculate_intraday_targets(self, stock_data, current_price):
        """计算日内目标"""
        targets = {}

        # 日内买入时机
        if 'd' in stock_data and stock_data['d']:
            price_data = stock_data['d']
            highs = [float(x[3]) for x in price_data]
            lows = [float(x[4]) for x in price_data]

            if highs and lows:
                day_high = max(highs)
                day_low = min(lows)

                if abs(day_high - day_low) > 1e-8:
                    buy_timing = (day_high - current_price) / (day_high - day_low + 1e-8)
                    targets['intraday_buy_timing'] = float(buy_timing)
                else:
                    targets['intraday_buy_timing'] = 0.5

        return targets

    def calculate_future_targets(self, stock_code, current_date, current_price,
                                 future_prices_dict, future_days=[1, 2, 5, 10]):
        """计算未来目标"""
        targets = {}

        # 次日收益率
        if 1 in future_days and 1 in future_prices_dict and stock_code in future_prices_dict[1]:
            next_day = future_prices_dict[1][stock_code]
            next_low = next_day['low']
            next_high = next_day['high']

            safety_margin = max(0, (next_low - current_price) / (current_price + 1e-8))
            profit_potential = (next_high - current_price) / (current_price + 1e-8)

            next_day_return = (0.7 * self.sigmoid(safety_margin) +
                               0.3 * self.sigmoid(profit_potential))
            targets['next_day_return'] = float(next_day_return)

        # 中长期收益率
        mid_long_scores = []
        weights = [0.5, 0.3, 0.2]

        for i, days in enumerate([2, 5, 10]):
            if days in future_prices_dict and stock_code in future_prices_dict[days]:
                future_price = future_prices_dict[days][stock_code]['close']
                future_return = (future_price - current_price) / (current_price + 1e-8)
                decay = 0.9 ** days
                mid_long_scores.append(self.sigmoid(future_return) * weights[i] * decay)

        if mid_long_scores:
            targets['mid_long_return'] = float(np.mean(mid_long_scores))

        # 最大回撤率
        price_series = [current_price]
        for days in range(1, 6):  # 未来5天
            if days in future_prices_dict and stock_code in future_prices_dict[days]:
                price_series.append(future_prices_dict[days][stock_code]['close'])

        if len(price_series) > 1:
            price_array = np.array(price_series)
            peak = np.maximum.accumulate(price_array)
            drawdowns = (peak - price_array) / (peak + 1e-8)
            max_drawdown = np.max(drawdowns) if len(drawdowns) > 0 else 0

            returns = np.diff(price_array) / price_array[:-1]
            volatility = np.std(returns) if len(returns) > 0 else 0

            downside_returns = returns[returns < 0]
            downside_risk = np.std(downside_returns) if len(downside_returns) > 0 else 0

            risk_score = (0.4 * max_drawdown +
                          0.4 * self.sigmoid(volatility) +
                          0.2 * self.sigmoid(downside_risk))
            targets['max_drawdown'] = float(1 - risk_score)

        return targets

    def extract_features(self, stock_code, stock_data):
        """提取特征"""
        features = {}

        # 基本信息
        if stock_code in self.stock_info:
            info = self.stock_info[stock_code]
            features['total_mv'] = float(info.get('total_mv', 0))
            features['circ_mv'] = float(info.get('circ_mv', 0))

        # 价格特征
        if 'd' in stock_data and stock_data['d']:
            price_data = stock_data['d']

            closes = [float(x[2]) for x in price_data]
            volumes = [float(x[5]) for x in price_data]

            if closes:
                features['last_price'] = closes[-1]
                features['price_mean'] = float(np.mean(closes))
                features['volume_total'] = float(sum(volumes))

                if len(closes) > 1:
                    returns = [(closes[i] - closes[i - 1]) / (closes[i - 1] + 1e-8)
                               for i in range(1, len(closes))]
                    features['volatility'] = float(np.std(returns)) if returns else 0.0

        return features

    def process_single_date(self, date_str, input_file):
        """处理单个日期的数据"""
        logger.info(f"开始处理日期: {date_str}")

        # 加载未来数据（分批加载，避免内存爆炸）
        future_prices = {}
        stock_codes_current = set()

        # 第一遍：收集当前日期的所有股票代码
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        data = json.loads(line.strip())
                        for stock_code in data.keys():
                            stock_codes_current.add(stock_code)
                    except:
                        continue

        logger.info(f"日期 {date_str} 共有 {len(stock_codes_current)} 只股票")

        # 为需要计算的未来日期加载价格数据
        future_days_needed = [1, 2, 5, 10]  # 需要的未来天数

        for days in future_days_needed:
            future_file = self.get_future_file_path(date_str, days)
            if future_file:
                # 只加载当前日期股票的数据
                future_prices[days] = self.load_single_day_prices(future_file, stock_codes_current)
                logger.info(f"  加载未来 {days} 天数据: {len(future_prices[days])} 只股票")

        # 创建输出文件
        output_file = os.path.join(self.feature_dir, f"train_targets_{date_str}.json")
        temp_output_file = output_file + '.tmp'

        # 分批处理并写入文件
        batch_size = 100
        batch_count = 0

        with open(input_file, 'r', encoding='utf-8') as infile, \
                open(temp_output_file, 'w', encoding='utf-8') as outfile:

            outfile.write('{')
            first_entry = True

            # 按批次处理
            while True:
                batch_lines = list(itertools.islice(infile, batch_size))
                if not batch_lines:
                    break

                batch_results = {}

                for line in batch_lines:
                    if not line.strip():
                        continue

                    stock_code, stock_data = self.parse_stock_data(line.strip())
                    if not stock_code or not stock_data:
                        continue

                    if 'd' not in stock_data or not stock_data['d']:
                        continue

                    # 获取当前价格
                    price_data = stock_data['d']
                    current_price = float(price_data[-1][2]) if price_data else 0
                    if current_price <= 0:
                        continue

                    # 计算目标
                    targets = {}

                    # 日内目标
                    intraday_targets = self.calculate_intraday_targets(stock_data, current_price)
                    targets.update(intraday_targets)

                    # 未来目标
                    future_targets = self.calculate_future_targets(
                        stock_code, date_str, current_price, future_prices
                    )
                    targets.update(future_targets)

                    # 板块强度（简化版本）
                    targets['sector_strength'] = 0.5

                    # 提取特征
                    features = self.extract_features(stock_code, stock_data)

                    batch_results[stock_code] = {
                        'targets': targets,
                        'features': features
                    }

                # 写入批次结果
                if batch_results:
                    for i, (stock_code, result) in enumerate(batch_results.items()):
                        if not first_entry:
                            outfile.write(',')
                        else:
                            first_entry = False

                        stock_json = json.dumps(
                            {stock_code: result},
                            ensure_ascii=False,
                            separators=(',', ':')
                        )

                        # 移除外层大括号，直接写入内容
                        stock_json_clean = stock_json[1:-1]
                        outfile.write(stock_json_clean)

                batch_count += 1
                self.stats['stocks_processed'] += len(batch_results)

                if batch_count % 10 == 0:
                    logger.info(f"  已处理 {batch_count * batch_size} 行，累计 {self.stats['stocks_processed']} 只股票")

            outfile.write('}')

        # 重命名临时文件
        os.rename(temp_output_file, output_file)

        # 清理未来数据缓存
        future_prices.clear()

        self.stats['dates_processed'] += 1
        logger.info(f"完成日期 {date_str}，输出文件: {output_file}")

        return True

    def calculate_portfolio_metrics(self):
        """计算投资组合级别的指标（后处理阶段）"""
        logger.info("开始计算投资组合指标...")

        # 收集所有日期的输出文件
        output_files = glob.glob(os.path.join(self.feature_dir, "train_targets_*.json"))

        for output_file in sorted(output_files):
            date_str = os.path.basename(output_file).split('_')[-1].split('.')[0]

            # 读取结果文件
            with open(output_file, 'r', encoding='utf-8') as f:
                try:
                    date_data = json.load(f)
                except:
                    logger.warning(f"无法读取文件: {output_file}")
                    continue

            # 计算持仓胜率
            returns = []
            for stock_code, data in date_data.items():
                if 'targets' in data and 'next_day_return' in data['targets']:
                    returns.append(1 if data['targets']['next_day_return'] > 0 else 0)

            if returns:
                win_rate = sum(returns) / len(returns)

                # 更新所有股票的数据
                for stock_code, data in date_data.items():
                    if 'targets' in data:
                        data['targets']['portfolio_win_rate'] = float(win_rate)

            # 保存更新后的数据
            temp_file = output_file + '.tmp'
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(date_data, f, ensure_ascii=False, indent=2)

            os.rename(temp_file, output_file)

            logger.info(f"更新日期 {date_str} 的投资组合指标")

        logger.info("投资组合指标计算完成")

    def run(self):
        """主运行函数"""
        logger.info("开始处理数据...")

        # 收集所有输入文件
        all_files = []
        for year in ['2020', '2021', '2022', '2023', '2024']:
            year_dir = os.path.join(self.quant_dir, year)
            if os.path.isdir(year_dir):
                year_files = glob.glob(os.path.join(year_dir, "hs_quant_base_*.json"))
                all_files.extend(sorted(year_files))

        logger.info(f"找到 {len(all_files)} 个数据文件")

        # 按日期处理每个文件
        for file_idx, input_file in enumerate(all_files):
            date_str = self.get_file_date(input_file)

            logger.info(f"处理文件 [{file_idx + 1}/{len(all_files)}]: {date_str}")

            # 处理单个日期
            success = self.process_single_date(date_str, input_file)

            if not success:
                logger.error(f"处理日期 {date_str} 失败")
                self.stats['errors'] += 1

            # 定期清理内存
            if file_idx % 5 == 0:
                import gc
                gc.collect()

        # 计算投资组合指标
        self.calculate_portfolio_metrics()

        # 输出统计
        logger.info("处理完成!")
        logger.info("=" * 50)
        logger.info(f"统计信息:")
        logger.info(f"  处理日期数: {self.stats['dates_processed']}")
        logger.info(f"  处理股票数: {self.stats['stocks_processed']}")
        logger.info(f"  错误数: {self.stats['errors']}")
        logger.info("=" * 50)

        # 保存统计信息
        stats_file = os.path.join(self.feature_dir, "processing_stats.json")
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(dict(self.stats), f, ensure_ascii=False, indent=2)

        return True


def main():
    """主函数"""
    # 创建配置解析器
    config = configparser.ConfigParser()

    # 读取配置文件
    config_path = '../conf/config.ini'
    if os.path.exists(config_path):
        config.read(config_path, encoding="utf8")
        logger.info(f"读取配置文件: {config_path}")
    else:
        logger.warning(f"配置文件不存在: {config_path}")
        config['get_train_feature_json'] = {}

    # 运行处理器
    processor = LowMemoryFeatureProcessor()
    processor.run()


if __name__ == '__main__':
    main()