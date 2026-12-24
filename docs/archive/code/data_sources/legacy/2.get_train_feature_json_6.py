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
import math
import random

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

        # 缓存交易日历（用于快速查找下一个交易日）
        self.trading_dates_cache = set()
        self._cache_trading_dates()

        logger.info("初始化完成")

    def _cache_trading_dates(self):
        """缓存所有可用的交易日"""
        logger.info("开始缓存交易日历...")

        # 遍历所有年份目录，收集所有数据文件的日期
        for year in ['2020', '2021', '2022', '2023', '2024']:
            year_dir = os.path.join(self.quant_dir, year)
            if os.path.isdir(year_dir):
                year_files = glob.glob(os.path.join(year_dir, "hs_quant_base_*.json"))
                for file_path in year_files:
                    filename = os.path.basename(file_path)
                    date_str = filename.split('_')[-1].split('.')[0]
                    self.trading_dates_cache.add(date_str)

        logger.info(f"已缓存 {len(self.trading_dates_cache)} 个交易日")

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

    def log_return(self, future_price, current_price):
        """计算对数收益率，增加稳定性处理"""
        if current_price <= 0 or future_price <= 0:
            return 0.0

        ratio = future_price / current_price
        # 添加微小值避免log(0)或负值
        ratio = max(ratio, 1e-8)
        return math.log(ratio)

    def simple_return(self, future_price, current_price):
        """计算简单收益率，保持向后兼容"""
        if current_price <= 0:
            return 0.0
        return (future_price - current_price) / current_price

    def get_file_date(self, file_path):
        """从文件路径提取日期"""
        filename = os.path.basename(file_path)
        date_str = filename.split('_')[-1].split('.')[0]
        return date_str

    def get_next_trading_day(self, current_date, offset=1, max_lookahead=20):
        """
        获取下一个交易日（跳过非交易日）

        Args:
            current_date: 当前日期，格式为'YYYYMMDD'
            offset: 偏移的交易天数（1表示下一个交易日）
            max_lookahead: 最大向前查找天数

        Returns:
            下一个交易日的日期字符串，如果找不到则返回None
        """
        try:
            current_dt = datetime.strptime(current_date, '%Y%m%d')

            # 转换为列表并排序，方便查找
            sorted_dates = sorted(self.trading_dates_cache)

            # 找到当前日期在列表中的位置
            if current_date in sorted_dates:
                idx = sorted_dates.index(current_date)
                next_idx = idx + offset

                if 0 <= next_idx < len(sorted_dates):
                    next_trading_date = sorted_dates[next_idx]
                    logger.debug(f"找到未来第{offset}个交易日: {current_date} -> {next_trading_date}")
                    return next_trading_date

            # 如果缓存中没有当前日期，或者索引超出范围，使用逐天查找
            logger.warning(f"在缓存中找不到日期 {current_date} 或超出范围，使用逐天查找")
            for i in range(1, max_lookahead + 1):
                test_dt = current_dt + timedelta(days=i)
                test_date = test_dt.strftime('%Y%m%d')

                if test_date in self.trading_dates_cache:
                    if offset == 1:
                        logger.debug(f"找到下一个交易日: {current_date} -> {test_date}")
                        return test_date
                    else:
                        # 对于更大的offset，递归查找
                        return self.get_next_trading_day(test_date, offset - 1, max_lookahead)

            logger.warning(f"在 {max_lookahead} 天内未找到未来第{offset}个交易日")
            return None

        except Exception as e:
            logger.error(f"获取下一个交易日时出错: {e}")
            return None

    def get_future_trading_day_file_path(self, current_date, trading_days_offset):
        """
        获取未来第N个交易日的文件路径

        Args:
            current_date: 当前日期，格式为'YYYYMMDD'
            trading_days_offset: 交易日偏移量（1表示下一个交易日）

        Returns:
            文件路径，如果找不到则返回None
        """
        try:
            # 获取下一个交易日日期
            future_date = self.get_next_trading_day(current_date, trading_days_offset)

            if not future_date:
                logger.warning(f"无法找到未来第{trading_days_offset}个交易日")
                return None

            year = future_date[:4]
            file_path = os.path.join(self.quant_dir, year, f"hs_quant_base_{future_date}.json")

            if os.path.exists(file_path):
                logger.debug(f"找到未来第{trading_days_offset}个交易日数据文件: {file_path}")
                return file_path
            else:
                logger.warning(f"未来第{trading_days_offset}个交易日数据文件不存在: {file_path}")
                return None

        except Exception as e:
            logger.error(f"获取未来交易日文件路径时出错: {e}")
            return None

    def load_single_day_prices(self, file_path, stock_codes=None):
        """加载单日价格数据，添加更多调试信息"""
        day_prices = {}

        if not os.path.exists(file_path):
            logger.warning(f"文件不存在: {file_path}")
            return day_prices

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines_processed = 0
                stocks_found = 0

                for line in f:
                    if line.strip():
                        try:
                            data = json.loads(line.strip())
                            lines_processed += 1

                            for stock_code, stock_data in data.items():
                                # 如果指定了股票代码过滤，只处理指定股票
                                if stock_codes is None or stock_code in stock_codes:
                                    if 'd' in stock_data and stock_data['d']:
                                        price_data = stock_data['d']
                                        if price_data and len(price_data) > 0:
                                            try:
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
                                                    stocks_found += 1
                                            except Exception as e:
                                                logger.debug(f"解析股票 {stock_code} 数据时出错: {e}")
                                                continue
                        except Exception as e:
                            continue

            logger.debug(
                f"从文件 {os.path.basename(file_path)} 加载了 {stocks_found} 只股票，共处理 {lines_processed} 行")
            return day_prices

        except Exception as e:
            logger.error(f"加载文件 {file_path} 时出错: {e}")
            return day_prices

    def calculate_sector_returns(self, date_str, current_prices_dict, future_prices_dict, stock_data_dict):
        """计算每个板块在不同未来天数的收益率（使用对数收益率）"""
        logger.info("计算板块未来对数收益率...")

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

        # 第二步：计算每个板块在不同未来天数的对数收益率
        # sector_returns[sector][days] = 平均对数收益率
        sector_returns = defaultdict(dict)

        # 计算不同时间窗口的未来收益率
        future_days = [1, 2, 5, 10]  # 交易日偏移量

        for sector, stocks in sector_to_stocks.items():
            if len(stocks) < 3:  # 板块内股票太少，跳过
                continue

            for trading_days_offset in future_days:
                if trading_days_offset not in future_prices_dict:
                    continue

                future_prices = future_prices_dict[trading_days_offset]
                log_returns = []

                for stock_code in stocks:
                    if (stock_code in current_prices_dict and
                            stock_code in future_prices):

                        current_price = current_prices_dict[stock_code]['close']
                        future_price = future_prices[stock_code]['close']

                        if current_price > 0 and future_price > 0:
                            # 使用对数收益率代替简单收益率
                            log_return = self.log_return(future_price, current_price)
                            log_returns.append(log_return)

                if log_returns:
                    # 计算平均对数收益率
                    sector_returns[sector][trading_days_offset] = np.mean(log_returns)
                else:
                    sector_returns[sector][trading_days_offset] = 0.0

        # 第三步：计算每个股票所属多板块的最高对数收益率
        # stock_best_sector_returns[stock_code][days] = 所属板块中该天数的最髙对数收益率
        stock_best_sector_returns = defaultdict(dict)

        for stock_code, sectors in stock_to_sectors.items():
            for trading_days_offset in future_days:
                sector_returns_for_day = []
                for sector in sectors:
                    if sector in sector_returns and trading_days_offset in sector_returns[sector]:
                        sector_returns_for_day.append(sector_returns[sector][trading_days_offset])

                if sector_returns_for_day:
                    # 取所属板块中最高的对数收益率
                    stock_best_sector_returns[stock_code][trading_days_offset] = max(sector_returns_for_day)
                else:
                    stock_best_sector_returns[stock_code][trading_days_offset] = 0.0

        return stock_best_sector_returns, stock_to_sectors, sector_returns

    def extract_sector_info_from_stock_data(self, stock_data):
        """从股票数据中提取板块信息"""
        sectors = []
        if 'i' in stock_data and stock_data['i'] and 'xt_bk' in stock_data['i']:
            raw_sectors = stock_data['i']['xt_bk']
            if raw_sectors and isinstance(raw_sectors, list):
                sectors = [sector for sector in raw_sectors if sector and sector.strip()]
        return sectors if sectors else ['其他']

    def calculate_sector_strengths(self, date_str, current_prices_dict, future_prices_dict, stock_data_dict):
        """计算每个板块的未来强度，使用对数收益率计算（考虑多板块情况）"""
        logger.info("计算板块未来强度（基于对数收益率）...")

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

        # 第二步：计算每个板块的未来强度（基于对数收益率）
        sector_strengths = {}

        for sector, stocks in sector_to_stocks.items():
            if len(stocks) < 3:  # 板块内股票太少，跳过
                continue

            try:
                # 收集板块内所有股票的对数收益率
                future_log_returns = defaultdict(list)

                # 计算不同时间窗口的对数收益率（交易日偏移量）
                for trading_days_offset in [1, 2, 5, 10]:
                    if trading_days_offset in future_prices_dict:
                        future_prices = future_prices_dict[trading_days_offset]

                        for stock_code in stocks:
                            if (stock_code in current_prices_dict and
                                    stock_code in future_prices):

                                current_price = current_prices_dict[stock_code]['close']
                                future_price = future_prices[stock_code]['close']

                                if current_price > 0 and future_price > 0:
                                    # 使用对数收益率
                                    log_return = self.log_return(future_price, current_price)
                                    future_log_returns[trading_days_offset].append(log_return)

                # 计算板块强度（基于对数收益率）
                sector_score = 0.0
                weight_sum = 0.0

                for trading_days_offset in [1, 2, 5, 10]:
                    if trading_days_offset in future_log_returns and future_log_returns[trading_days_offset]:
                        returns = future_log_returns[trading_days_offset]
                        # 计算平均对数收益率和盈利比例
                        avg_log_return = np.mean(returns)
                        profitable_ratio = sum(1 for r in returns if r > 0) / len(returns)

                        # 不同时间窗口的权重（近期权重更高）
                        weight = 1.0 / (trading_days_offset ** 0.5)

                        # 综合评分：对数收益率 + 盈利比例
                        # 对数收益率通常值较小，需要适当放大
                        day_score = (0.7 * avg_log_return * 100 + 0.3 * profitable_ratio)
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
                                 future_prices_dict, future_trading_days=[1, 2, 5, 10]):
        """计算未来目标，使用对数收益率"""
        targets = {}

        # 次日对数收益率（下一个交易日）
        if 1 in future_trading_days and 1 in future_prices_dict and stock_code in future_prices_dict[1]:
            next_day = future_prices_dict[1][stock_code]
            next_low = next_day['low']
            next_high = next_day['high']

            # 计算对数收益率的上下界
            if current_price > 0 and next_low > 0 and next_high > 0:
                log_return_low = self.log_return(next_low, current_price)
                log_return_high = self.log_return(next_high, current_price)

                # 安全边际（基于最低可能收益）
                safety_margin = max(0, log_return_low)
                # 盈利潜力（基于最高可能收益）
                profit_potential = log_return_high

                # 综合次日收益评分
                next_day_score = (0.7 * self.sigmoid(safety_margin * 50) +
                                  0.3 * self.sigmoid(profit_potential * 50))
                targets['next_day_log_return'] = float(next_day_score)

                # 也保存原始对数收益率值供参考（标准化到0-1范围）
                # targets['next_day_log_return_raw'] = float(next_day_score)   #float(self.sigmoid(log_return_high * 20))

        # 中长期对数收益率（未来第2、5、10个交易日）
        mid_long_scores = []
        mid_long_raw_returns = []  # 保存原始对数收益率
        weights = [0.5, 0.3, 0.2]

        for i, trading_days_offset in enumerate([2, 5, 10]):
            if trading_days_offset in future_prices_dict and stock_code in future_prices_dict[trading_days_offset]:
                future_price = future_prices_dict[trading_days_offset][stock_code]['close']

                if current_price > 0 and future_price > 0:
                    # 使用对数收益率
                    log_return_value = self.log_return(future_price, current_price)
                    decay = 0.9 ** trading_days_offset

                    # 原始对数收益率（标准化）
                    normalized_return = self.sigmoid(log_return_value * 20)
                    mid_long_raw_returns.append(normalized_return)

                    # 加权评分
                    mid_long_scores.append(normalized_return * weights[i] * decay)

        if mid_long_scores:
            targets['mid_long_log_return'] = float(np.mean(mid_long_scores))

        if mid_long_raw_returns:
            targets['mid_long_log_return_raw'] = float(np.mean(mid_long_raw_returns))

        # 最大回撤率（基于对数收益率）
        log_return_series = [0.0]  # 起始收益率为0
        for trading_days_offset in range(1, 6):  # 未来5个交易日
            if trading_days_offset in future_prices_dict and stock_code in future_prices_dict[trading_days_offset]:
                future_price = future_prices_dict[trading_days_offset][stock_code]['close']
                if current_price > 0 and future_price > 0:
                    log_return = self.log_return(future_price, current_price)
                    log_return_series.append(log_return)

        if len(log_return_series) > 1:
            cumulative_returns = np.cumsum(log_return_series)
            peak = np.maximum.accumulate(cumulative_returns)
            drawdowns = peak - cumulative_returns

            max_drawdown = np.max(drawdowns) if len(drawdowns) > 0 else 0

            # 计算波动率（基于对数收益率）
            returns = np.diff(cumulative_returns)
            volatility = np.std(returns) if len(returns) > 0 else 0

            downside_returns = returns[returns < 0]
            downside_risk = np.std(downside_returns) if len(downside_returns) > 0 else 0

            # 风险评分（基于对数收益率）
            risk_score = (0.4 * self.sigmoid(max_drawdown * 50) +
                          0.4 * self.sigmoid(volatility * 50) +
                          0.2 * self.sigmoid(downside_risk * 50))
            targets['max_drawdown'] = float(1 - risk_score)

        return targets

    def calculate_excess_return_target(self, stock_code, current_price, future_prices_dict, stock_best_sector_returns):
        """计算个股对数收益率是否超过对应多板块的最高对数收益率

        Args:
            stock_code: 股票代码
            current_price: 当前价格
            future_prices_dict: 未来价格字典
            stock_best_sector_returns: 股票所属多板块的最高对数收益率

        Returns:
            目标值: 0-1之间的概率值，表示个股对数收益率超过多板块最高对数收益率的可能性
        """
        if stock_code not in stock_best_sector_returns:
            return 0.5  # 如果没有板块信息，返回中性值

        future_trading_days = [1, 2, 5, 10]
        excess_scores = []
        weights = []

        for trading_days_offset in future_trading_days:
            if (trading_days_offset in future_prices_dict and
                    stock_code in future_prices_dict[trading_days_offset] and
                    trading_days_offset in stock_best_sector_returns[stock_code]):

                future_price = future_prices_dict[trading_days_offset][stock_code]['close']

                if current_price > 0 and future_price > 0:
                    # 计算个股在该天数的对数收益率
                    stock_log_return = self.log_return(future_price, current_price)

                    # 获取所属多板块在该天数的最髙对数收益率
                    best_sector_log_return = stock_best_sector_returns[stock_code][trading_days_offset]

                    # 计算对数收益率的超额部分
                    excess_log_return = stock_log_return - best_sector_log_return

                    # 使用sigmoid将对数收益率差异转换为0-1的概率值
                    # 由于对数收益率值较小，放大系数可以更大
                    excess_prob = self.sigmoid(excess_log_return * 50)

                    # 权重：近期权重更高
                    weight = 1.0 / (trading_days_offset ** 0.5)

                    excess_scores.append(excess_prob)
                    weights.append(weight)

        if excess_scores:
            # 加权平均得到综合概率
            weighted_avg = np.average(excess_scores, weights=weights)
            return float(weighted_avg)
        else:
            return 0.5  # 默认值

    def calculate_market_positive_log_return_ratio(self, current_prices_dict, future_prices_dict, trading_days_offset=2,
                                                   current_date=None):
        """
        计算市场情绪指标：第N个交易日收盘时对数收益率>0的股票家数比例
        添加详细日志和调试信息
        """
        if trading_days_offset not in future_prices_dict:
            logger.warning(
                f"未来第{trading_days_offset}个交易日数据不存在，无法计算市场情绪指标 (当前日期: {current_date})")
            return 0.5  # 返回中性值

        future_prices = future_prices_dict[trading_days_offset]

        if not future_prices:
            logger.warning(
                f"未来第{trading_days_offset}个交易日数据为空，无法计算市场情绪指标 (当前日期: {current_date})")
            return 0.5

        positive_count = 0
        total_count = 0
        invalid_price_count = 0
        missing_stock_count = 0

        logger.debug(f"当前日期 {current_date}, 未来第{trading_days_offset}个交易日数据统计:")
        logger.debug(f"  当前价格字典大小: {len(current_prices_dict)}")
        logger.debug(f"  未来价格字典大小: {len(future_prices)}")

        # 尝试几种匹配方式
        matched_stocks = set(current_prices_dict.keys()) & set(future_prices.keys())
        logger.debug(f"  共同存在的股票数量: {len(matched_stocks)}")

        # 随机检查几个股票的数据
        sample_stocks = list(matched_stocks)[:5] if matched_stocks else []
        for stock_code in sample_stocks:
            current_price = current_prices_dict[stock_code]['close']
            future_price = future_prices[stock_code]['close']
            log_return = self.log_return(future_price, current_price)
            logger.debug(
                f"  样本股票 {stock_code}: 当前价={current_price:.2f}, 未来价={future_price:.2f}, 对数收益率={log_return:.6f}")

        for stock_code, future_price_info in future_prices.items():
            if stock_code in current_prices_dict:
                current_price = current_prices_dict[stock_code]['close']
                future_price = future_price_info['close']

                if current_price > 0 and future_price > 0:
                    log_return = self.log_return(future_price, current_price)
                    if log_return > 0:
                        positive_count += 1
                    total_count += 1
                else:
                    invalid_price_count += 1
            else:
                missing_stock_count += 1

        if total_count > 0:
            ratio = positive_count / total_count
            logger.info(f"市场情绪指标 - 日期: {current_date}, 未来第{trading_days_offset}个交易日:")
            logger.info(f"  对数收益率>0的股票比例: {ratio:.4f} ({positive_count}/{total_count})")
            logger.info(f"  无效价格股票数: {invalid_price_count}, 缺失股票数: {missing_stock_count}")

            # 如果比例接近0.5，可能是数据问题
            if abs(ratio - 0.5) < 0.05:
                logger.warning(f"市场情绪指标接近0.5 ({ratio:.4f})，可能是数据异常或市场极度均衡")

            return ratio
        else:
            logger.warning(f"没有找到有效的股票对来计算市场情绪指标 (当前日期: {current_date})")
            logger.warning(f"  总尝试股票: {len(future_prices)}, 有效配对: {total_count}")
            logger.warning(f"  无效价格: {invalid_price_count}, 缺失: {missing_stock_count}")
            return 0.5  # 返回中性值

    def extract_features(self, stock_code, stock_data):
        """提取特征，包括对数收益率特征"""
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

        # 价格特征
        if 'd' in stock_data and stock_data['d']:
            price_data = stock_data['d']

            closes = [float(x[2]) for x in price_data]
            volumes = [float(x[5]) for x in price_data]

            if closes and len(closes) > 1:
                features['last_price'] = closes[-1]
                features['price_mean'] = float(np.mean(closes))
                features['volume_total'] = float(sum(volumes))

                # 计算日内对数收益率特征
                log_returns = []
                for i in range(1, len(closes)):
                    if closes[i - 1] > 0 and closes[i] > 0:
                        log_ret = math.log(closes[i] / closes[i - 1])
                        log_returns.append(log_ret)

                if log_returns:
                    features['log_return_mean'] = float(np.mean(log_returns))
                    features['log_return_std'] = float(np.std(log_returns))
                    features['log_return_skew'] = float(self.safe_skewness(log_returns))
                    features['log_return_kurtosis'] = float(self.safe_kurtosis(log_returns))

                    # 添加日内对数收益率范围
                    features['log_return_range'] = max(log_returns) - min(log_returns) if log_returns else 0

                    # 日内收益的正负比例
                    positive_ratio = sum(1 for r in log_returns if r > 0) / len(log_returns)
                    features['log_return_positive_ratio'] = float(positive_ratio)

                # 传统波动率特征（基于简单收益率）
                returns = [(closes[i] - closes[i - 1]) / (closes[i - 1] + 1e-8)
                           for i in range(1, len(closes))]
                features['volatility'] = float(np.std(returns)) if returns else 0.0

                # 添加更多价格特征
                features['price_range'] = max(closes) - min(closes)
                features['price_range_ratio'] = features['price_range'] / features['price_mean'] if features[
                                                                                                        'price_mean'] > 0 else 0

        return features

    def safe_skewness(self, data):
        """安全计算偏度"""
        if len(data) < 3 or np.std(data) == 0:
            return 0.0
        return float(self.sigmoid(np.mean((data - np.mean(data)) ** 3) / (np.std(data) ** 3 + 1e-8)))

    def safe_kurtosis(self, data):
        """安全计算峰度"""
        if len(data) < 4 or np.std(data) == 0:
            return 0.0
        return float(self.sigmoid(np.mean((data - np.mean(data)) ** 4) / (np.std(data) ** 4 + 1e-8) - 3))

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
        """处理单个日期的数据，修复市场情绪指标计算问题"""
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
                                if price_data and len(price_data) > 0:
                                    try:
                                        closes = [float(x[2]) for x in price_data]
                                        if closes:
                                            current_prices_dict[stock_code] = {
                                                'open': float(price_data[0][1]) if price_data else closes[0],
                                                'close': closes[-1],
                                                'high': max(float(x[3]) for x in price_data) if price_data else closes[
                                                    -1],
                                                'low': min(float(x[4]) for x in price_data) if price_data else closes[
                                                    -1],
                                                'volume': sum(float(x[5]) for x in price_data),
                                            }
                                    except Exception as e:
                                        logger.debug(f"解析当前价格 {stock_code} 时出错: {e}")
                                        continue
                    except Exception as e:
                        continue

        logger.info(
            f"日期 {date_str} 共有 {len(stock_codes_current)} 只股票，成功获取价格 {len(current_prices_dict)} 只")

        # 第二步：加载未来数据，添加更多日志
        logger.info(f"第二步：加载未来数据（按交易日）...")
        future_prices = {}
        trading_days_needed = [1, 2, 5, 10]  # 需要的未来交易日偏移量

        for trading_days_offset in trading_days_needed:
            future_file = self.get_future_trading_day_file_path(date_str, trading_days_offset)
            if future_file:
                # 只加载当前日期股票的数据
                future_prices[trading_days_offset] = self.load_single_day_prices(future_file, stock_codes_current)
                if future_prices[trading_days_offset]:
                    logger.info(
                        f"  成功加载未来第{trading_days_offset}个交易日数据: {len(future_prices[trading_days_offset])} 只股票")

                    # 记录实际日期
                    future_date = os.path.basename(future_file).split('_')[-1].split('.')[0]
                    logger.info(f"    实际日期: {future_date} (距离当前日期 {trading_days_offset} 个交易日)")
                else:
                    logger.warning(f"  未来第{trading_days_offset}个交易日数据加载为空")
            else:
                logger.warning(f"  未来第{trading_days_offset}个交易日数据文件不存在")

        # 检查是否有未来第2个交易日的数据，这是计算市场情绪指标的关键
        if 2 not in future_prices or not future_prices[2]:
            logger.error(f"关键错误: 日期 {date_str} 缺少未来第2个交易日数据，市场情绪指标将使用默认值0.5")
        else:
            logger.info(f"未来第2个交易日数据已加载，包含 {len(future_prices[2])} 只股票")

            # 随机检查几个未来第2个交易日的股票数据
            if future_prices[2]:
                sample_keys = list(future_prices[2].keys())[:3]
                for stock_code in sample_keys:
                    future_data = future_prices[2][stock_code]
                    logger.debug(
                        f"未来第2个交易日样本 {stock_code}: 收盘价={future_data['close']:.2f}, 开盘价={future_data['open']:.2f}")

        # 第三步：计算市场情绪指标（新增） - 第2个交易日收盘时对数收益率>0的股票比例
        logger.info(f"第三步：计算市场情绪指标...")
        market_positive_ratio_2d = self.calculate_market_positive_log_return_ratio(
            current_prices_dict, future_prices, trading_days_offset=2, current_date=date_str
        )

        # 第四步：计算板块未来强度（考虑多板块情况）
        logger.info(f"第四步：计算板块未来强度（多板块平均）...")
        stock_sector_strengths, stock_to_sectors, sector_strengths = self.calculate_sector_strengths(
            date_str, current_prices_dict, future_prices, stock_data_dict
        )

        # 第五步：计算板块对数收益率（用于超额收益目标）
        logger.info(f"第五步：计算板块对数收益率（用于超额收益目标）...")
        stock_best_sector_returns, _, sector_returns = self.calculate_sector_returns(
            date_str, current_prices_dict, future_prices, stock_data_dict
        )

        # 第六步：创建输出文件（JSON Lines格式）
        output_file = os.path.join(self.feature_dir, f"train_targets_{date_str}.jsonl")
        temp_output_file = output_file + '.tmp'

        # 分批处理并写入文件（每行一个JSON对象）
        batch_size = 100
        batch_count = 0
        processed_stocks = 0

        logger.info(f"第六步：生成特征和目标...")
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

                    # 未来目标（使用对数收益率）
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

                    # 新增目标：个股对数收益率是否超过多板块最高对数收益率
                    excess_return_target = self.calculate_excess_return_target(
                        stock_code, current_price, future_prices, stock_best_sector_returns
                    )
                    targets['excess_log_return_over_sectors'] = float(excess_return_target)

                    # 新增目标：市场情绪指标 - 第2个交易日收盘时对数收益率>0的股票比例（所有股票相同）
                    targets['market_positive_log_return_ratio_2d'] = float(market_positive_ratio_2d)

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
        if os.path.exists(temp_output_file):
            os.rename(temp_output_file, output_file)
            logger.info(f"成功创建输出文件: {output_file}")
        else:
            logger.error(f"输出文件创建失败: {temp_output_file} 不存在")

        # 清理缓存
        current_prices_dict.clear()
        future_prices.clear()
        stock_data_dict.clear()

        self.stats['dates_processed'] += 1
        logger.info(f"完成日期 {date_str}，输出文件: {output_file} (JSON Lines格式，{processed_stocks} 个样本)")

        # 输出对数收益率目标统计
        logger.info(f"对数收益率目标统计:")
        logger.info(f"  - market_positive_log_return_ratio_2d: {market_positive_ratio_2d:.4f}")

        # 如果市场情绪指标仍然是0.5，记录详细信息
        if market_positive_ratio_2d == 0.5:
            logger.warning(f"市场情绪指标为默认值0.5，检查未来第2个交易日数据是否存在")

            # 尝试手动查找下一个交易日
            next_trading_day = self.get_next_trading_day(date_str, 1)
            if next_trading_day:
                logger.info(f"当前日期 {date_str} 的下一个交易日是: {next_trading_day}")
                next_next_trading_day = self.get_next_trading_day(next_trading_day, 1)
                if next_next_trading_day:
                    logger.info(f"下下个交易日是: {next_next_trading_day}")
                else:
                    logger.warning(f"无法找到下下个交易日")
            else:
                logger.warning(f"无法找到下一个交易日")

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

                            # 收集次日对数收益率用于计算胜率
                            if 'targets' in sample and 'next_day_log_return' in sample['targets']:
                                # 使用对数收益率的目标值
                                returns.append(1 if sample['targets']['next_day_log_return'] > 0.5 else 0)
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
            if os.path.exists(temp_output_file):
                os.rename(temp_output_file, output_file)
                logger.info(f"更新日期 {date_str} 的投资组合指标，对数收益率胜率: {win_rate:.4f}")
            else:
                logger.error(f"更新投资组合指标失败: {temp_output_file} 不存在")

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
        logger.info("对数收益率目标说明:")
        logger.info("  - next_day_log_return: 次日对数收益率综合评分 (0-1)")
        logger.info("  - next_day_log_return_raw: 次日原始对数收益率 (标准化到0-1)")
        logger.info("  - mid_long_log_return: 中长期对数收益率综合评分 (0-1)")
        logger.info("  - mid_long_log_return_raw: 中长期原始对数收益率 (标准化到0-1)")
        logger.info("  - excess_log_return_over_sectors: 个股对数收益率是否超过多板块最高对数收益率 (0-1)")
        logger.info(
            "  - market_positive_log_return_ratio_2d: 第2个交易日收盘时对数收益率>0的股票比例 (市场情绪指标, 0-1)")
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