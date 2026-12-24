# coding=utf8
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
                                    # 0:date_str

                                    closes = [float(x[2]) for x in price_data]
                                    high = max([float(x[3]) for x in price_data])
                                    low = min([float(x[4]) for x in price_data])
                                    volumes = [float(x[5]) for x in price_data]

                                    if closes:
                                        day_prices[stock_code] = {
                                            'open': float(price_data[0][1]) if price_data else closes[0],
                                            'close': closes[-1],
                                            'volume': sum(volumes),
                                            'high': high,
                                            'low': low
                                        }
                    except Exception as e:
                        continue

        return day_prices

    def calculate_sector_returns(self, date_str, current_prices_dict, future_prices_dict, stock_data_dict):
        """计算每个板块在不同未来天数的收益率"""
        logger.info("计算板块未来收益率...")

        # 第一步：建立板块到股票的映射（多对多）
        sector_to_stocks = defaultdict(list)  # 板块 -> 股票列表
        stock_to_sectors = {}  # 股票 -> 板块列表

        # 收集每个股票的板块信息
        for stock_code, stock_data in stock_data_dict.items():
            sectors = self.extract_sector_info_from_stock_data(stock_data)
            stock_to_sectors[stock_code] = sectors

            for sector in sectors:
                sector_to_stocks[sector].append(stock_code)

        logger.info(f"识别到 {len(sector_to_stocks)} 个不同板块")

        # 第二步：计算每个板块在不同未来天数的收益率
        # sector_returns[sector][days] = 平均收益率
        sector_returns = defaultdict(dict)

        # 计算不同时间窗口的未来收益率
        future_days = [1, 2, 5, 10]

        for sector, stocks in sector_to_stocks.items():
            if len(stocks) < 3:  # 板块内股票太少，跳过
                continue

            for days in future_days:
                if days not in future_prices_dict:
                    continue

                future_prices = future_prices_dict[days]
                returns = []

                for stock_code in stocks:
                    if (stock_code in current_prices_dict and
                            stock_code in future_prices):

                        current_price = current_prices_dict[stock_code]['close']
                        future_price = future_prices[stock_code]['close']

                        if current_price > 0:
                            return_rate = (future_price - current_price) / current_price
                            returns.append(return_rate)

                if returns:
                    sector_returns[sector][days] = np.mean(returns)
                else:
                    sector_returns[sector][days] = 0.0

        # 第三步：计算每个股票所属多板块的最高收益率
        # stock_best_sector_returns[stock_code][days] = 所属板块中该天数的最高收益率
        stock_best_sector_returns = defaultdict(dict)

        for stock_code, sectors in stock_to_sectors.items():
            for days in future_days:
                sector_returns_for_day = []
                for sector in sectors:
                    if sector in sector_returns and days in sector_returns[sector]:
                        sector_returns_for_day.append(sector_returns[sector][days])

                if sector_returns_for_day:
                    # 取所属板块中最高的收益率
                    stock_best_sector_returns[stock_code][days] = max(sector_returns_for_day)
                else:
                    stock_best_sector_returns[stock_code][days] = 0.0

        return stock_best_sector_returns, stock_to_sectors, sector_returns

    def extract_sector_info_from_stock_data(self, stock_data):
        """从股票数据中提取板块信息"""
        sectors = []
        if 'i' in stock_data and stock_data['i'] and 'xt_bk' in stock_data['i']:
            raw_sectors = stock_data['i']['xt_bk']
            if raw_sectors and isinstance(raw_sectors, list):
                # 返回所有板块，不仅仅是第一个
                sectors = [sector for sector in raw_sectors if sector and sector.strip()]
        return sectors if sectors else ['其他']

    def calculate_sector_strengths(self, date_str, current_prices_dict, future_prices_dict, stock_data_dict):
        """计算每个板块的未来强度，并考虑多板块情况"""
        logger.info("计算板块未来强度...")

        # 第一步：建立板块到股票的映射（多对多）
        sector_to_stocks = defaultdict(list)  # 板块 -> 股票列表
        stock_to_sectors = {}  # 股票 -> 板块列表

        # 收集每个股票的板块信息
        for stock_code, stock_data in stock_data_dict.items():
            sectors = self.extract_sector_info_from_stock_data(stock_data)
            stock_to_sectors[stock_code] = sectors

            for sector in sectors:
                sector_to_stocks[sector].append(stock_code)

        logger.info(f"识别到 {len(sector_to_stocks)} 个不同板块")
        logger.info(f"平均每个股票属于 {np.mean([len(s) for s in stock_to_sectors.values()]):.2f} 个板块")

        # 第二步：计算每个板块的未来强度
        sector_strengths = {}

        for sector, stocks in sector_to_stocks.items():
            if len(stocks) < 3:  # 板块内股票太少，跳过
                continue

            try:
                # 收集板块内所有股票的未来收益率
                future_returns = defaultdict(list)

                # 计算不同时间窗口的未来收益率
                for days in [1, 2, 5, 10]:
                    if days in future_prices_dict:
                        future_prices = future_prices_dict[days]

                        for stock_code in stocks:
                            if (stock_code in current_prices_dict and
                                    stock_code in future_prices):

                                current_price = current_prices_dict[stock_code]['close']
                                future_price = future_prices[stock_code]['close']

                                if current_price > 0:
                                    return_rate = (future_price - current_price) / current_price
                                    future_returns[days].append(return_rate)

                # 计算板块强度（基于未来收益率）
                sector_score = 0.0
                weight_sum = 0.0

                for days in [1, 2, 5, 10]:
                    if days in future_returns and future_returns[days]:
                        returns = future_returns[days]
                        # 计算平均收益率和盈利比例
                        avg_return = np.mean(returns)
                        profitable_ratio = sum(1 for r in returns if r > 0) / len(returns)

                        # 不同时间窗口的权重（近期权重更高）
                        weight = 1.0 / (days ** 0.5)  # 时间衰减

                        # 综合评分：平均收益率 + 盈利比例
                        day_score = (0.6 * avg_return * 10 + 0.4 * profitable_ratio)
                        sector_score += day_score * weight
                        weight_sum += weight

                if weight_sum > 0:
                    # 归一化到0-1范围
                    sector_score /= weight_sum
                    # 使用sigmoid确保在0-1范围内
                    sector_strengths[sector] = float(self.sigmoid(sector_score))
                else:
                    sector_strengths[sector] = 0.5  # 默认值

                logger.debug(f"板块 {sector}: {len(stocks)}只股票, 强度={sector_strengths[sector]:.4f}")

            except Exception as e:
                logger.debug(f"计算板块 {sector} 强度时出错: {e}")
                sector_strengths[sector] = 0.5

        # 第三步：归一化板块强度分数
        if sector_strengths:
            values = list(sector_strengths.values())
            min_val = min(values)
            max_val = max(values)

            if max_val > min_val:
                for sector in sector_strengths:
                    # 归一化到0.2-0.8范围
                    normalized = 0.2 + 0.6 * (sector_strengths[sector] - min_val) / (max_val - min_val)
                    sector_strengths[sector] = float(normalized)

        # 第四步：计算每个股票的多板块平均强度
        stock_sector_strengths = {}
        for stock_code, sectors in stock_to_sectors.items():
            sector_scores = []
            for sector in sectors:
                if sector in sector_strengths:
                    sector_scores.append(sector_strengths[sector])

            if sector_scores:
                # 对股票所属的所有板块强度取均值
                stock_sector_strengths[stock_code] = float(np.mean(sector_scores))
            else:
                stock_sector_strengths[stock_code] = 0.5  # 默认值

        logger.info(f"板块强度计算完成，最高强度: {max(sector_strengths.values()):.4f}, "
                    f"最低强度: {min(sector_strengths.values()):.4f}")

        return stock_sector_strengths, stock_to_sectors, sector_strengths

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

    def calculate_excess_return_target(self, stock_code, current_price, future_prices_dict, stock_best_sector_returns):
        """计算个股收益率是否超过对应多板块的最高收益率

        Args:
            stock_code: 股票代码
            current_price: 当前价格
            future_prices_dict: 未来价格字典
            stock_best_sector_returns: 股票所属多板块的最高收益率

        Returns:
            目标值: 0-1之间的概率值，表示个股收益率超过多板块最高收益率的可能性
        """
        if stock_code not in stock_best_sector_returns:
            return 0.5  # 如果没有板块信息，返回中性值

        future_days = [1, 2, 5, 10]
        excess_scores = []
        weights = []

        for days in future_days:
            if (days in future_prices_dict and
                    stock_code in future_prices_dict[days] and
                    days in stock_best_sector_returns[stock_code]):
                # 计算个股在该天数的收益率
                future_price = future_prices_dict[days][stock_code]['close']
                stock_return = (future_price - current_price) / (current_price + 1e-8)

                # 获取所属多板块在该天数的最髙收益率
                best_sector_return = stock_best_sector_returns[stock_code][days]

                # 计算超额收益
                excess_return = stock_return - best_sector_return

                # 使用sigmoid将超额收益转换为0-1的概率值
                # 超额收益越大，概率值越接近1
                excess_prob = self.sigmoid(excess_return * 10)  # 乘以10放大差异

                # 权重：近期权重更高
                weight = 1.0 / (days ** 0.5)

                excess_scores.append(excess_prob)
                weights.append(weight)

        if excess_scores:
            # 加权平均得到综合概率
            weighted_avg = np.average(excess_scores, weights=weights)
            return float(weighted_avg)
        else:
            return 0.5  # 默认值

    def extract_features(self, stock_code, stock_data):
        """提取特征"""
        features = {}

        # 基本信息
        if stock_code in self.stock_info:
            info = self.stock_info[stock_code]
            features['total_mv'] = float(info.get('total_mv', 0))
            features['circ_mv'] = float(info.get('circ_mv', 0))

        # 从股票数据中提取更多信息
        if 'i' in stock_data and stock_data['i']:
            info = stock_data['i']
            features['stock_name'] = info.get('name', '')
            features['adj_factor'] = float(info.get('adj_factor', 0))
            features['latest_adj_factor'] = float(info.get('latest_adj_factor', 0))

            # 提取板块信息作为特征
            if 'xt_bk' in info and info['xt_bk']:
                features['sector_count'] = len(info['xt_bk'])
                # 可以将板块作为分类特征，但需要编码处理
                # 这里只记录板块数量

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

                    # 添加更多价格特征
                    features['price_range'] = max(closes) - min(closes)
                    features['price_range_ratio'] = features['price_range'] / features['price_mean'] if features[
                                                                                                            'price_mean'] > 0 else 0

        return features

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

    def process_single_date(self, date_str, input_file):
        """处理单个日期的数据，输出为JSON Lines格式（每行一个JSON对象）"""
        logger.info(f"开始处理日期: {date_str}")

        # 第一步：收集当前日期的所有股票代码、价格和原始数据
        stock_codes_current = set()
        current_prices_dict = {}
        stock_data_dict = {}  # 存储原始股票数据

        logger.info(f"第一步：收集当前日期股票信息...")
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        data = json.loads(line.strip())
                        for stock_code, stock_data in data.items():
                            stock_codes_current.add(stock_code)
                            stock_data_dict[stock_code] = stock_data

                            # 提取当前价格信息
                            if 'd' in stock_data and stock_data['d']:
                                price_data = stock_data['d']
                                closes = [float(x[2]) for x in price_data]
                                if closes:
                                    current_prices_dict[stock_code] = {
                                        'open': float(price_data[0][1]) if price_data else closes[0],
                                        'close': closes[-1],
                                        'high': max(float(x[3]) for x in price_data) if price_data else closes[-1],
                                        'low': min(float(x[4]) for x in price_data) if price_data else closes[-1],
                                        'volume': sum(float(x[5]) for x in price_data),
                                    }
                    except Exception as e:
                        continue

        logger.info(f"日期 {date_str} 共有 {len(stock_codes_current)} 只股票")

        # 第二步：加载未来数据
        logger.info(f"第二步：加载未来数据...")
        future_prices = {}
        future_days_needed = [1, 2, 5, 10]  # 需要的未来天数

        for days in future_days_needed:
            future_file = self.get_future_file_path(date_str, days)
            if future_file:
                # 只加载当前日期股票的数据
                future_prices[days] = self.load_single_day_prices(future_file, stock_codes_current)
                logger.info(f"  加载未来 {days} 天数据: {len(future_prices[days])} 只股票")

        # 第三步：计算板块未来强度（考虑多板块情况）
        logger.info(f"第三步：计算板块未来强度（多板块平均）...")
        stock_sector_strengths, stock_to_sectors, sector_strengths = self.calculate_sector_strengths(
            date_str, current_prices_dict, future_prices, stock_data_dict
        )

        # 第四步：计算板块收益率（用于超额收益目标）
        logger.info(f"第四步：计算板块收益率（用于超额收益目标）...")
        stock_best_sector_returns, _, sector_returns = self.calculate_sector_returns(
            date_str, current_prices_dict, future_prices, stock_data_dict
        )

        # 第五步：创建输出文件（JSON Lines格式）
        output_file = os.path.join(self.feature_dir, f"train_targets_{date_str}.jsonl")
        temp_output_file = output_file + '.tmp'

        # 分批处理并写入文件（每行一个JSON对象）
        batch_size = 100
        batch_count = 0
        processed_stocks = 0

        logger.info(f"第五步：生成特征和目标...")
        with open(input_file, 'r', encoding='utf-8') as infile, \
                open(temp_output_file, 'w', encoding='utf-8') as outfile:

            # 按批次处理
            while True:
                batch_lines = list(itertools.islice(infile, batch_size))
                if not batch_lines:
                    break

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

                    # 综合板块强度目标（多板块平均）
                    if stock_code in stock_sector_strengths:
                        sector_strength = stock_sector_strengths[stock_code]
                    else:
                        sector_strength = 0.5  # 默认值

                    targets['sector_strength'] = float(sector_strength)

                    # 新增目标：个股收益率是否超过多板块最高收益率
                    excess_return_target = self.calculate_excess_return_target(
                        stock_code, current_price, future_prices, stock_best_sector_returns
                    )
                    targets['excess_return_over_sectors'] = float(excess_return_target)

                    # 提取特征
                    features = self.extract_features(stock_code, stock_data)

                    # 添加板块信息作为特征
                    if stock_code in stock_to_sectors:
                        features['sectors'] = stock_to_sectors[stock_code]  # 所有板块列表
                        features['sector_count'] = len(stock_to_sectors[stock_code])

                    # 创建样本对象
                    sample = {
                        'date': date_str,
                        'stock_code': stock_code,
                        'targets': targets,
                        'features': features
                    }

                    # 写入JSON Lines格式（每行一个JSON对象）
                    outfile.write(json.dumps(sample, ensure_ascii=False) + '\n')
                    processed_stocks += 1

                batch_count += 1
                self.stats['stocks_processed'] += len(batch_lines)

                if batch_count % 10 == 0:
                    logger.info(f"  已处理 {batch_count * batch_size} 行，累计 {processed_stocks} 只股票")

        # 重命名临时文件
        os.rename(temp_output_file, output_file)

        # 清理缓存
        current_prices_dict.clear()
        future_prices.clear()
        stock_data_dict.clear()

        self.stats['dates_processed'] += 1
        logger.info(f"完成日期 {date_str}，输出文件: {output_file} (JSON Lines格式，{processed_stocks} 个样本)")

        # 输出超额收益目标统计
        logger.info(f"超额收益目标统计: 添加了新目标 'excess_return_over_sectors'")
        logger.info(f"  该目标表示个股收益率超过所属多板块最高收益率的概率")

        return True

    def calculate_portfolio_metrics(self):
        """计算投资组合级别的指标（后处理阶段）- 适配JSON Lines格式"""
        logger.info("开始计算投资组合指标...")

        # 收集所有日期的输出文件
        output_files = glob.glob(os.path.join(self.feature_dir, "train_targets_*.jsonl"))

        for output_file in sorted(output_files):
            date_str = os.path.basename(output_file).split('_')[-1].split('.')[0]
            temp_output_file = output_file + '.tmp'

            # 第一遍：读取数据并计算胜率
            all_samples = []
            returns = []

            with open(output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        try:
                            sample = json.loads(line.strip())
                            all_samples.append(sample)

                            # 收集次日收益率用于计算胜率
                            if 'targets' in sample and 'next_day_return' in sample['targets']:
                                returns.append(1 if sample['targets']['next_day_return'] > 0 else 0)
                        except Exception as e:
                            continue

            # 计算胜率
            win_rate = sum(returns) / len(returns) if returns else 0.5

            # 第二遍：更新数据并写入临时文件
            with open(temp_output_file, 'w', encoding='utf-8') as f:
                for sample in all_samples:
                    if 'targets' in sample:
                        sample['targets']['portfolio_win_rate'] = float(win_rate)

                    # 写入更新后的样本
                    f.write(json.dumps(sample, ensure_ascii=False) + '\n')

            # 替换原文件
            os.rename(temp_output_file, output_file)

            logger.info(f"更新日期 {date_str} 的投资组合指标，胜率: {win_rate:.4f}")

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
        logger.info(f"  新增目标: 'excess_return_over_sectors' - 个股收益率是否超过多板块最高收益率")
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