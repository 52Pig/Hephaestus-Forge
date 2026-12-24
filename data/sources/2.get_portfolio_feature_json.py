# coding=utf8
"""
生成适用于深度强化学习的训练样本（原始目标值，无归一化）
D:\tool\pycharm_workspace\Hephaestus-Forge\data_source\2.get_portfolio_feature_json.py

cd Hephaestus-Forge
python data_source/2.get_portfolio_feature_json.py
"""
import os
import json
import glob
import configparser
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
import logging
import math
import itertools

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('../artifacts/logs/get_portfolio_feature_json.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class PortfolioFeatureGenerator:
    def __init__(self):
        config = configparser.ConfigParser()
        config.read('../conf/config.ini', encoding="utf8")

        self.quant_dir = config.get("get_portfolio_feature_json", "quant_dir",
                                    fallback="D:/tool/dataset/source_data/quant_data")
        self.feature_dir = config.get("get_portfolio_feature_json", "feature_dir",
                                      fallback="D:/tool/dataset/source_data/portfolio_train_data")

        os.makedirs(self.feature_dir, exist_ok=True)

        self.stock_info = self._load_stock_info(config)

        # 缓存交易日历
        self.trading_dates_cache = set()
        self._cache_trading_dates()

        # 缓存历史价格用于计算连续涨停（可选）
        self.price_history_cache = defaultdict(list)

        # 统计信息（可选）
        self.stats = defaultdict(int)

    def _cache_trading_dates(self):
        for year in ['2017', '2018', '2019', '2020', '2021', '2022', '2023', '2024', '2025']:
            year_dir = os.path.join(self.quant_dir, year)
            if os.path.isdir(year_dir):
                year_files = glob.glob(os.path.join(year_dir, "hs_quant_base_*.json"))
                for file_path in year_files:
                    filename = os.path.basename(file_path)
                    date_str = filename.split('_')[-1].split('.')[0]
                    self.trading_dates_cache.add(date_str)
        logger.info(f"已缓存 {len(self.trading_dates_cache)} 个交易日")

    def _load_stock_info(self, config):
        stock_info = {}
        stock_info_path = config.get("get_portfolio_feature_json", "stock_info", fallback="")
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

    def get_next_trading_day(self, current_date, offset=1, max_lookahead=20):
        try:
            sorted_dates = sorted(self.trading_dates_cache)
            if current_date in sorted_dates:
                idx = sorted_dates.index(current_date)
                next_idx = idx + offset
                if 0 <= next_idx < len(sorted_dates):
                    return sorted_dates[next_idx]
            # fallback: 逐天查找
            current_dt = datetime.strptime(current_date, '%Y%m%d')
            for i in range(1, max_lookahead + 1):
                test_dt = current_dt + timedelta(days=i)
                test_date = test_dt.strftime('%Y%m%d')
                if test_date in self.trading_dates_cache:
                    return test_date
            return None
        except Exception as e:
            logger.error(f"获取下一个交易日出错: {e}")
            return None

    def load_single_day_prices(self, file_path, stock_codes=None):
        """加载单日价格数据，返回字典 {stock_code: {'close':..., 'open':..., 'high':..., 'low':..., 'volume':..., 'amount':...}}"""
        day_prices = {}
        if not os.path.exists(file_path):
            return day_prices
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        try:
                            data = json.loads(line.strip())
                            for stock_code, stock_data in data.items():
                                if stock_codes is None or stock_code in stock_codes:
                                    if 'd' in stock_data and stock_data['d']:
                                        price_data = stock_data['d']
                                        closes, opens, highs, lows, volumes, amounts = [], [], [], [], [], []
                                        for record in price_data:
                                            if len(record) >= 7:
                                                try:
                                                    open_p = float(record[1])
                                                    close_p = float(record[2])
                                                    high_p = float(record[3])
                                                    low_p = float(record[4])
                                                    volume = float(record[5])
                                                    amount = float(record[6])
                                                    opens.append(open_p)
                                                    closes.append(close_p)
                                                    highs.append(high_p)
                                                    lows.append(low_p)
                                                    volumes.append(volume)
                                                    amounts.append(amount)
                                                except:
                                                    continue
                                        if closes:
                                            day_prices[stock_code] = {
                                                'open': opens[0] if opens else closes[0],
                                                'close': closes[-1],
                                                'high': max(highs) if highs else closes[-1],
                                                'low': min(lows) if lows else closes[-1],
                                                'volume': sum(volumes),
                                                'amount': sum(amounts)
                                            }
                        except Exception as e:
                            continue
            return day_prices
        except Exception as e:
            logger.error(f"加载文件 {file_path} 出错: {e}")
            return day_prices

    def log_return(self, future_price, current_price):
        if current_price <= 0 or future_price <= 0:
            return 0.0
        ratio = future_price / current_price
        ratio = max(ratio, 1e-8)
        return math.log(ratio)

    def simple_return(self, future_price, current_price):
        if current_price <= 0:
            return 0.0
        return (future_price - current_price) / current_price

    def check_limit_up_status(self, stock_code, current_price, current_high, current_low):
        """检查涨跌停状态，用于可交易性权重计算"""
        limit_up_price = current_price * 1.1
        limit_down_price = current_price * 0.9
        price_tolerance = current_price * 0.005
        is_limit_up = abs(current_high - limit_up_price) / current_price < price_tolerance
        is_limit_down = abs(current_low - limit_down_price) / current_price < price_tolerance
        near_limit_up = (limit_up_price - current_high) / current_price < 0.03
        amplitude = (current_high - current_low) / current_price if current_price > 0 else 0
        return {
            'is_limit_up': is_limit_up,
            'is_limit_down': is_limit_down,
            'near_limit_up': near_limit_up,
            'amplitude': amplitude,
            'limit_up_price': limit_up_price,
            'limit_down_price': limit_down_price
        }

    def calculate_continuous_limit_up(self, stock_code, date_str, current_price, current_high, current_low,
                                      price_history_cache, days_window=5):
        if stock_code not in price_history_cache:
            return 0
        history = price_history_cache[stock_code]
        sorted_history = sorted(history, key=lambda x: x[0])
        recent_history = sorted_history[-days_window:] if len(sorted_history) > days_window else sorted_history
        continuous_limit_up = 0
        for item in reversed(recent_history):
            hist_date, hist_close, hist_high, hist_low, _ = item
            limit_status = self.check_limit_up_status(stock_code, hist_close, hist_high, hist_low)
            if limit_status['is_limit_up']:
                continuous_limit_up += 1
            else:
                break
        return continuous_limit_up

    def calculate_tradable_weights(self, stock_code, date_str, current_price, current_high, current_low,
                                   future_prices_dict, price_history_cache):
        """计算可交易性权重（与之前一致，返回字典 {trading_days_offset: weight}）"""
        weights = {}
        current_limit_status = self.check_limit_up_status(stock_code, current_price, current_high, current_low)
        continuous_limit_up = self.calculate_continuous_limit_up(
            stock_code, date_str, current_price, current_high, current_low, price_history_cache
        )

        for trading_days_offset in [1, 2, 3, 4, 5, 6, 7, 8, 9]:
            if trading_days_offset in future_prices_dict and stock_code in future_prices_dict[trading_days_offset]:
                future_data = future_prices_dict[trading_days_offset][stock_code]
                future_close = future_data['close']
                future_high = future_data['high']
                future_low = future_data['low']

                tradable_score = 1.0

                if current_limit_status['is_limit_up']:
                    tradable_score *= 0.2
                elif current_limit_status['near_limit_up']:
                    tradable_score *= 0.6

                if continuous_limit_up >= 1:
                    tradable_score *= 0.6
                elif continuous_limit_up >= 2:
                    tradable_score *= 0.3
                elif continuous_limit_up >= 3:
                    tradable_score *= 0.1

                future_limit_status = self.check_limit_up_status(stock_code, future_close, future_high, future_low)
                if future_limit_status['is_limit_up']:
                    tradable_score *= 0.4
                elif future_limit_status['near_limit_up']:
                    tradable_score *= 0.7

                future_amplitude = (future_high - future_low) / future_close if future_close > 0 else 0
                if future_amplitude < 0.01:
                    tradable_score *= 0.7
                elif future_amplitude < 0.02:
                    tradable_score *= 0.8
                elif future_amplitude < 0.03:
                    tradable_score *= 0.9
                elif future_amplitude > 0.08:
                    tradable_score *= 1.3
                elif future_amplitude > 0.05:
                    tradable_score *= 1.1

                if future_close < 5:
                    tradable_score *= 1.2
                elif future_close > 100:
                    tradable_score *= 0.8

                time_decay = 1.0 / (trading_days_offset ** 0.5)
                tradable_score *= time_decay

                weights[trading_days_offset] = max(0.1, min(1.0, tradable_score))
            else:
                weights[trading_days_offset] = 0.5
        return weights

    def extract_features_raw(self, stock_code, stock_data, minute_records):
        """提取原始特征（与之前类似，但不进行归一化）"""
        features = {}

        # 基本信息
        if stock_code in self.stock_info:
            info = self.stock_info[stock_code]
            features['total_mv'] = float(info.get('total_mv', 0))
            features['circ_mv'] = float(info.get('circ_mv', 0))

        if 'i' in stock_data and stock_data['i']:
            info = stock_data['i']
            features['adj_factor'] = float(info.get('adj_factor', 0))
            features['latest_adj_factor'] = float(info.get('latest_adj_factor', 0))
            if 'xt_bk' in info and info['xt_bk']:
                features['sector_count'] = len(info['xt_bk'])

        # 价格特征
        if minute_records:
            closes = [r['close'] for r in minute_records]
            opens = [r['open'] for r in minute_records]
            highs = [r['high'] for r in minute_records]
            lows = [r['low'] for r in minute_records]
            volumes = [r['volume'] for r in minute_records]
            amounts = [r['amount'] for r in minute_records]

            current_price = closes[-1]
            current_open = opens[0] if opens else current_price
            current_high = max(highs) if highs else current_price
            current_low = min(lows) if lows else current_price
            current_volume = sum(volumes)
            current_amount = sum(amounts)

            features['last_price'] = current_price
            features['price_mean'] = float(np.mean(closes))
            features['volume_total'] = float(current_volume)
            features['amount_total'] = float(current_amount)
            features['current_high'] = current_high
            features['current_low'] = current_low
            features['open_price'] = current_open

            if current_open > 0:
                features['daily_return'] = (current_price - current_open) / current_open
            else:
                features['daily_return'] = 0.0

            if current_price > 0:
                features['intraday_range'] = (current_high - current_low) / current_price
            else:
                features['intraday_range'] = 0.0

            limit_status = self.check_limit_up_status(stock_code, current_price, current_high, current_low)
            features['near_limit_up'] = 1.0 if limit_status['near_limit_up'] else 0.0
            features['amplitude'] = limit_status['amplitude']
            features['distance_to_limit_up'] = (limit_status['limit_up_price'] - current_high) / current_price if current_price > 0 else 0
            features['distance_to_limit_down'] = (current_low - limit_status['limit_down_price']) / current_price if current_price > 0 else 0

            # 对数收益率特征（分钟级别）
            minute_log_returns = []
            for i in range(1, len(closes)):
                if closes[i-1] > 0 and closes[i] > 0:
                    log_ret = math.log(closes[i] / closes[i-1])
                    minute_log_returns.append(log_ret)
            if minute_log_returns:
                features['log_return_mean'] = float(np.mean(minute_log_returns))
                features['log_return_std'] = float(np.std(minute_log_returns))
                features['log_return_positive_ratio'] = sum(1 for r in minute_log_returns if r > 0) / len(minute_log_returns)
            else:
                features['log_return_mean'] = 0.0
                features['log_return_std'] = 0.0
                features['log_return_positive_ratio'] = 0.5

            # 成交量/额相关
            features['avg_minute_volume'] = current_volume / len(minute_records) if minute_records else 0.0
            features['avg_minute_amount'] = current_amount / len(minute_records) if minute_records else 0.0
            if current_volume > 0:
                features['avg_trade_price'] = current_amount / current_volume
            else:
                features['avg_trade_price'] = 0.0

        return features

    def calculate_market_features(self, current_prices_dict):
        """计算当日市场特征（原始值）"""
        market = {}
        if not current_prices_dict:
            return market

        returns = []
        up_count = down_count = limit_up_count = limit_down_count = 0
        total_amount = 0.0

        for stock, price in current_prices_dict.items():
            open_p = price.get('open', 0)
            close_p = price.get('close', 0)
            if open_p > 0:
                ret = (close_p - open_p) / open_p
                returns.append(ret)
                if ret > 0:
                    up_count += 1
                elif ret < 0:
                    down_count += 1
                if ret > 0.095:
                    limit_up_count += 1
                elif ret < -0.095:
                    limit_down_count += 1
            total_amount += price.get('amount', 0)

        n = len(current_prices_dict)
        if n > 0:
            market['market_up_ratio'] = up_count / n
            market['market_down_ratio'] = down_count / n
            market['market_limit_up_ratio'] = limit_up_count / n
            market['market_limit_down_ratio'] = limit_down_count / n
        else:
            market['market_up_ratio'] = 0.0
            market['market_down_ratio'] = 0.0
            market['market_limit_up_ratio'] = 0.0
            market['market_limit_down_ratio'] = 0.0

        if returns:
            market['market_avg_return'] = float(np.mean(returns))
            market['market_return_std'] = float(np.std(returns))
            market['market_volatility'] = float(np.std(returns)) * np.sqrt(252)  # 年化波动率
        else:
            market['market_avg_return'] = 0.0
            market['market_return_std'] = 0.0
            market['market_volatility'] = 0.0

        market['market_total_amount'] = total_amount
        return market

    def process_single_date(self, date_str, input_file):
        """处理单个交易日，生成原始样本"""
        logger.info(f"处理日期: {date_str}")

        # 第一步：加载当前日所有股票的价格和原始数据
        current_prices = {}
        stock_data_dict = {}
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        data = json.loads(line.strip())
                        for stock_code, stock_data in data.items():
                            stock_data_dict[stock_code] = stock_data
                            if 'd' in stock_data and stock_data['d']:
                                price_data = stock_data['d']
                                minute_records = []
                                for record in price_data:
                                    if len(record) >= 7:
                                        try:
                                            minute_records.append({
                                                'close': float(record[2]),
                                                'open': float(record[1]),
                                                'high': float(record[3]),
                                                'low': float(record[4]),
                                                'volume': float(record[5]),
                                                'amount': float(record[6])
                                            })
                                        except:
                                            continue
                                if minute_records:
                                    closes = [r['close'] for r in minute_records]
                                    opens = [r['open'] for r in minute_records]
                                    highs = [r['high'] for r in minute_records]
                                    lows = [r['low'] for r in minute_records]
                                    volumes = [r['volume'] for r in minute_records]
                                    amounts = [r['amount'] for r in minute_records]
                                    current_prices[stock_code] = {
                                        'open': opens[0] if opens else closes[0],
                                        'close': closes[-1],
                                        'high': max(highs) if highs else closes[-1],
                                        'low': min(lows) if lows else closes[-1],
                                        'volume': sum(volumes),
                                        'amount': sum(amounts),
                                        'minute_records': minute_records
                                    }
                    except Exception as e:
                        continue

        logger.info(f"当前日有效股票: {len(current_prices)}")

        # 第二步：加载未来交易日数据（1,2,5,10天）
        future_offsets = [1, 2, 5, 10]
        future_prices = {}
        for offset in future_offsets:
            future_date = self.get_next_trading_day(date_str, offset)
            if future_date:
                future_file = os.path.join(self.quant_dir, future_date[:4], f"hs_quant_base_{future_date}.json")
                future_prices[offset] = self.load_single_day_prices(future_file, set(current_prices.keys()))
                logger.info(f"  未来第{offset}个交易日 ({future_date}) 加载 {len(future_prices[offset])} 只股票")
            else:
                future_prices[offset] = {}

        # 计算市场特征（基于当前日）
        market_features = self.calculate_market_features(current_prices)

        # 准备输出文件
        out_file = os.path.join(self.feature_dir, f"portfolio_raw_{date_str}.jsonl")
        temp_out = out_file + '.tmp'

        processed = 0
        with open(temp_out, 'w', encoding='utf-8') as f_out:
            for stock_code, price_info in current_prices.items():
                # 获取该股票当日分钟数据（已保存在price_info中）
                minute_records = price_info.get('minute_records', [])
                stock_data = stock_data_dict.get(stock_code, {})

                # 提取原始特征
                features = self.extract_features_raw(stock_code, stock_data, minute_records)

                # 添加市场特征到features（便于后续使用）
                features.update(market_features)

                # 计算可交易性权重（原始0-1值）
                tradable_weights = self.calculate_tradable_weights(
                    stock_code, date_str, price_info['close'], price_info['high'], price_info['low'],
                    future_prices, self.price_history_cache
                )
                # 取平均权重作为样本的权重（或保留全部）
                avg_tradable = np.mean(list(tradable_weights.values()))

                # 计算未来收益率（原始值）
                targets = {}
                for offset in future_offsets:
                    if offset in future_prices and stock_code in future_prices[offset]:
                        future_close = future_prices[offset][stock_code]['close']
                        log_ret = self.log_return(future_close, price_info['close'])
                        targets[f'next_{offset}d_log_return'] = log_ret
                    else:
                        targets[f'next_{offset}d_log_return'] = 0.0  # 缺失数据

                # 计算未来2-7天最大回撤（原始值）
                # 需要未来2到7天的价格序列
                max_dd = 0.0
                prices_seq = [price_info['close']]  # 当前收盘价
                for offset in range(2, 8):  # 2..7
                    if offset in future_prices and stock_code in future_prices[offset]:
                        prices_seq.append(future_prices[offset][stock_code]['close'])
                    else:
                        break
                if len(prices_seq) >= 3:
                    peak = prices_seq[0]
                    for p in prices_seq[1:]:
                        if p > peak:
                            peak = p
                        dd = (peak - p) / peak if peak > 0 else 0
                        if dd > max_dd:
                            max_dd = dd
                targets['next_2d_7d_max_drawdown'] = max_dd

                # 未来2天收益率（简单，便于计算超额）
                if 2 in future_prices and stock_code in future_prices[2]:
                    ret_2d_simple = (future_prices[2][stock_code]['close'] - price_info['close']) / price_info['close']
                else:
                    ret_2d_simple = 0.0
                targets['next_2d_simple_return'] = ret_2d_simple

                # 未来2天相对于市场的超额收益
                if 'market_avg_return' in market_features:
                    targets['next_2d_excess_return'] = ret_2d_simple - market_features['market_avg_return']
                else:
                    targets['next_2d_excess_return'] = 0.0

                # 构建样本
                sample = {
                    'date': date_str,
                    'stock_code': stock_code,
                    'features': features,
                    'targets': targets,
                    'tradable_weight': avg_tradable
                }
                f_out.write(json.dumps(sample, ensure_ascii=False) + '\n')
                processed += 1

        os.rename(temp_out, out_file)
        logger.info(f"完成日期 {date_str}，输出 {processed} 个样本到 {out_file}")
        self.stats['dates'] += 1
        self.stats['samples'] += processed

        # 更新价格历史缓存（用于连续涨停计算）
        for stock_code, price_info in current_prices.items():
            self.price_history_cache[stock_code].append(
                (date_str, price_info['close'], price_info['high'], price_info['low'], price_info['volume'])
            )
            if len(self.price_history_cache[stock_code]) > 60:
                self.price_history_cache[stock_code] = self.price_history_cache[stock_code][-60:]

        return True

    def run(self):
        logger.info("开始生成强化学习原始样本...")
        all_files = []
        for year in ['2017', '2018', '2019', '2020', '2021', '2022', '2023', '2024', '2025']:
            year_dir = os.path.join(self.quant_dir, year)
            if os.path.isdir(year_dir):
                year_files = glob.glob(os.path.join(year_dir, "hs_quant_base_*.json"))
                all_files.extend(sorted(year_files))
        logger.info(f"找到 {len(all_files)} 个原始数据文件")

        for idx, file_path in enumerate(all_files):
            date_str = os.path.basename(file_path).split('_')[-1].split('.')[0]
            logger.info(f"处理文件 [{idx+1}/{len(all_files)}]: {date_str}")
            self.process_single_date(date_str, file_path)

        logger.info("生成完成！")
        logger.info(f"总处理日期: {self.stats['dates']}, 总样本数: {self.stats['samples']}")


if __name__ == '__main__':
    generator = PortfolioFeatureGenerator()
    generator.run()