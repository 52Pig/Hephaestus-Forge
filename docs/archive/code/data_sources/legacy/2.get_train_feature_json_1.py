# coding=utf8
import os
import json
import glob
import concurrent
import configparser
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import logging
import time
import gc
from typing import Dict, List, Optional, Any, Tuple
from scipy.special import expit as sigmoid
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import entropy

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


class FeatureData(object):
    def __init__(self):
        config = configparser.ConfigParser()
        config.read('../conf/config.ini', encoding="utf8")
        self.config = config

        self.lookup_tables = {}
        # 加载查找表
        self.load_lookup_tables(config)

        # 统计信息
        self.stats = {
            'files_processed': 0,
            'dates_processed': 0,
            'stocks_processed': 0,
            'errors': 0,
            'memory_cleaned': 0
        }

        # 数据缓存
        self.price_data_cache = {}
        self.sector_data_cache = {}

        # 目标计算相关参数
        self.future_days = [1, 2, 3, 5]  # 未来天数
        self.target_names = [
            'intraday_buy_timing',
            'next_day_return',
            'mid_long_return',
            'max_drawdown',
            'sector_strength',
            'portfolio_win_rate',
            'portfolio_diversity'
        ]

    def load_lookup_tables(self, config):
        """加载查找表"""
        lookup_files = {
            'stock_bk_emb': config.get("get_train_feature_json", "stock_bk_emb", fallback=""),
            'stock_name_emb': config.get("get_train_feature_json", "stock_name_emb", fallback=""),
            'stock_info': config.get("get_train_feature_json", "stock_info", fallback="")
        }

        for key, file_path in lookup_files.items():
            if file_path and os.path.exists(file_path):
                with open(file_path, "r", encoding='utf-8') as f:
                    self.lookup_tables[key] = json.load(f)
                logger.info(f"成功加载查找表: {key}, 大小: {len(self.lookup_tables.get(key, {}))}")
            else:
                logger.warning(f"查找表不存在: {file_path}")
                self.lookup_tables[key] = {}

    def load_price_data(self, quant_dir: str, start_date: str, end_date: str) -> Dict:
        """加载价格数据到缓存"""
        date_range = pd.date_range(start=start_date, end=end_date, freq='B')
        price_data = {}

        for date_str in date_range.strftime('%Y%m%d'):
            year = date_str[:4]
            file_path = os.path.join(quant_dir, year, f"hs_quant_base_{date_str}.json")

            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            data = json.loads(line.strip())
                            for stock_code, stock_data in data.items():
                                if stock_code not in price_data:
                                    price_data[stock_code] = {}
                                price_data[stock_code][date_str] = stock_data
                        except json.JSONDecodeError:
                            continue

        return price_data

    def calculate_targets_for_stock(self, stock_code: str, current_date: str,
                                    current_price_data: Dict, price_data: Dict) -> Dict:
        """计算单个股票的目标值"""
        targets = {}

        # 1. 日内买入时机
        if 'd' in current_price_data and len(current_price_data['d']) > 0:
            # 使用最后一个时间点的数据
            last_minute = current_price_data['d'][-1]
            # 解析数据：[时间, 开盘, 收盘, 最高, 最低, ...]
            current_price = float(last_minute[2])  # 收盘价
            day_high = max([float(x[3]) for x in current_price_data['d']])
            day_low = min([float(x[4]) for x in current_price_data['d']])
            targets['intraday_buy_timing'] = self.intraday_buy_timing(current_price, day_high, day_low)

        # 2-4. 需要未来数据的指标（需要跨日数据）
        future_dates = self.get_future_dates(current_date, self.future_days)

        # 检查是否有足够的未来数据
        has_future_data = all(date_str in price_data.get(stock_code, {})
                              for date_str in future_dates if date_str)

        if has_future_data:
            # 2. 次日收益率
            if future_dates[0]:
                next_day_data = price_data[stock_code].get(future_dates[0], {})
                if next_day_data and 'd' in next_day_data and len(next_day_data['d']) > 0:
                    next_day_prices = [float(x[4]) for x in next_day_data['d']]  # 最低价列表
                    next_day_low = min(next_day_prices) if next_day_prices else current_price
                    next_day_high = max([float(x[3]) for x in next_day_data['d']])
                    targets['next_day_return'] = self.next_day_premium(
                        current_price, next_day_low, next_day_high
                    )

            # 3. 中长期收益率
            future_prices = {}
            for i, days in enumerate([2, 5, 10]):
                if i < len(future_dates) and future_dates[i]:
                    future_date = future_dates[i]
                    if future_date in price_data.get(stock_code, {}):
                        future_data = price_data[stock_code][future_date]
                        if 'd' in future_data and len(future_data['d']) > 0:
                            future_close = float(future_data['d'][-1][2])  # 最后收盘价
                            future_prices[days] = future_close

            if future_prices:
                targets['mid_long_return'] = self.multi_day_trend(current_price, future_prices)

            # 4. 最大回撤率
            price_series = self.get_price_series(stock_code, current_date, future_dates, price_data)
            if price_series:
                targets['max_drawdown'] = self.risk_control(price_series)

        # 5. 板块强度（需要板块信息）
        if 'i' in current_price_data:
            xt_bk = current_price_data['i'].get('xt_bk', [])
            if xt_bk:
                # 这里简化处理，实际需要计算板块收益率
                targets['sector_strength'] = 0.5  # 占位符

        # 6-7. 持仓级别的指标需要整个投资组合的数据，这里无法计算
        # 将在后处理阶段计算

        return targets

    def intraday_buy_timing(self, price: float, high: float, low: float) -> float:
        """计算日内买入时机"""
        position = (high - price) / (high - low + 1e-8)
        return float(position)

    def next_day_premium(self, current_price: float, next_day_low: float, next_day_high: float) -> float:
        """计算次日收益率"""
        safety_margin = max(0, (next_day_low - current_price) / current_price)
        profit_potential = (next_day_high - current_price) / current_price
        return 0.7 * sigmoid(safety_margin) + 0.3 * sigmoid(profit_potential)

    def multi_day_trend(self, current_price: float, future_prices: Dict, days=[2, 5, 10]) -> float:
        """计算中长期收益率"""
        weights = [0.5, 0.3, 0.2]
        scores = []

        for i, day in enumerate(days):
            if day in future_prices:
                future_return = (future_prices[day] - current_price) / current_price
                decay = 0.9 ** day
                scores.append(sigmoid(future_return) * weights[i] * decay)

        return float(np.mean(scores)) if scores else 0.0

    def risk_control(self, price_series: List[float], holding_period: int = 5) -> float:
        """计算风险控制指标（反向指标，值越大越好）"""
        if len(price_series) < 2:
            return 0.5  # 默认值

        price_array = np.array(price_series)
        peak = np.maximum.accumulate(price_array)
        drawdown = (peak - price_array) / (peak + 1e-8)
        max_drawdown = np.max(drawdown) if len(drawdown) > 0 else 0

        returns = np.diff(price_array) / price_array[:-1]
        volatility = np.std(returns) if len(returns) > 0 else 0

        downside_returns = returns[returns < 0]
        downside_risk = np.std(downside_returns) if len(downside_returns) > 0 else 0

        risk_score = 0.4 * max_drawdown + 0.4 * sigmoid(volatility) + 0.2 * sigmoid(downside_risk)
        return float(1 - risk_score)

    def get_future_dates(self, current_date: str, days_list: List[int]) -> List[str]:
        """获取未来日期列表"""
        future_dates = []
        current_dt = datetime.strptime(current_date, '%Y%m%d')

        for days in days_list:
            future_dt = current_dt + timedelta(days=days)
            future_date = future_dt.strftime('%Y%m%d')
            future_dates.append(future_date)

        return future_dates

    def get_price_series(self, stock_code: str, current_date: str,
                         future_dates: List[str], price_data: Dict) -> List[float]:
        """获取价格序列"""
        price_series = []

        # 添加当前日期的价格
        if stock_code in price_data and current_date in price_data[stock_code]:
            current_data = price_data[stock_code][current_date]
            if 'd' in current_data and len(current_data['d']) > 0:
                price_series.append(float(current_data['d'][-1][2]))  # 最后收盘价

        # 添加未来日期的价格
        for date_str in future_dates:
            if date_str and stock_code in price_data and date_str in price_data[stock_code]:
                future_data = price_data[stock_code][date_str]
                if 'd' in future_data and len(future_data['d']) > 0:
                    price_series.append(float(future_data['d'][-1][2]))  # 最后收盘价

        return price_series

    def process_single_file(self, file_path: str, quant_dir: str) -> Dict:
        """处理单个文件"""
        file_date = file_path.split('_')[-1].split('.')[0]
        logger.info(f"处理文件: {file_path}, 日期: {file_date}")

        # 加载前后30天的数据（用于计算未来目标）
        start_date = (datetime.strptime(file_date, '%Y%m%d') - timedelta(days=30)).strftime('%Y%m%d')
        end_date = (datetime.strptime(file_date, '%Y%m%d') + timedelta(days=30)).strftime('%Y%m%d')

        price_data = self.load_price_data(quant_dir, start_date, end_date)

        results = {}

        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line.strip())
                    for stock_code, stock_data in data.items():
                        targets = self.calculate_targets_for_stock(
                            stock_code, file_date, stock_data, price_data
                        )

                        if targets:
                            results[stock_code] = {
                                'date': file_date,
                                'targets': targets,
                                'features': self.extract_features(stock_data)
                            }
                except json.JSONDecodeError:
                    continue

        self.stats['files_processed'] += 1
        return results

    def extract_features(self, stock_data: Dict) -> Dict:
        """提取特征"""
        features = {}

        if 'i' in stock_data:
            info = stock_data['i']
            features['total_mv'] = float(info.get('total_mv', 0))
            features['circ_mv'] = float(info.get('circ_mv', 0))
            features['adj_factor'] = float(info.get('adj_factor', 1.0))

        if 'd' in stock_data and len(stock_data['d']) > 0:
            # 计算技术指标
            prices = [float(x[2]) for x in stock_data['d']]  # 收盘价
            volumes = [float(x[5]) for x in stock_data['d']]  # 成交量

            if prices:
                features['last_price'] = prices[-1]
                features['price_mean'] = float(np.mean(prices))
                features['price_std'] = float(np.std(prices)) if len(prices) > 1 else 0
                features['volume_total'] = float(np.sum(volumes))
                features['volume_mean'] = float(np.mean(volumes))

        return features

    def calculate_portfolio_metrics(self, all_results: Dict, date: str) -> Dict:
        """计算投资组合级别的指标"""
        portfolio_stocks = []
        portfolio_returns = []
        stock_embeddings = []

        # 收集当日所有股票数据
        for stock_code, data in all_results.items():
            if data['date'] == date:
                portfolio_stocks.append(stock_code)

                # 收集收益率（如果有）
                if 'next_day_return' in data['targets']:
                    portfolio_returns.append(data['targets']['next_day_return'])

                # 收集股票embedding
                name_emb = self.lookup_tables['stock_name_emb'].get(stock_code)
                bk_emb = self.lookup_tables['stock_bk_emb'].get(stock_code)

                if name_emb and bk_emb:
                    # 简单拼接embedding
                    combined_emb = name_emb + bk_emb
                    stock_embeddings.append(combined_emb)

        portfolio_metrics = {}

        # 6. 持仓胜率
        if portfolio_returns:
            win_rate = np.mean([1 if r > 0 else 0 for r in portfolio_returns])
            portfolio_metrics['portfolio_win_rate'] = float(win_rate)

        # 7. 持仓多样性
        if len(stock_embeddings) > 1:
            embeddings_array = np.array(stock_embeddings)
            similarities = cosine_similarity(embeddings_array)
            mask = 1 - np.eye(len(similarities))
            avg_similarity = np.sum(similarities * mask) / np.sum(mask)
            diversity = 1 - avg_similarity
            optimal_diversity = 0.7
            diversity_score = 1 - abs(diversity - optimal_diversity)
            portfolio_metrics['portfolio_diversity'] = float(diversity_score)

        return portfolio_metrics

    def do(self, source_dir: str, target_dir: str, max_workers: int = 4):
        """主处理函数"""
        logger.info("开始处理数据...")

        # 确保目标目录存在
        os.makedirs(target_dir, exist_ok=True)

        # 获取所有文件
        all_files = []
        for year in ['2020', '2021', '2022', '2023', '2024']:
            year_dir = os.path.join(source_dir, year)
            if os.path.exists(year_dir):
                files = glob.glob(os.path.join(year_dir, "hs_quant_base_*.json"))
                all_files.extend(files)

        logger.info(f"找到 {len(all_files)} 个数据文件")

        # 分批处理文件
        batch_size = 10
        all_results = {}

        for i in range(0, len(all_files), batch_size):
            batch_files = all_files[i:i + batch_size]
            batch_results = {}

            # 并行处理
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                future_to_file = {
                    executor.submit(self.process_single_file, file_path, source_dir): file_path
                    for file_path in batch_files
                }

                for future in concurrent.futures.as_completed(future_to_file):
                    file_path = future_to_file[future]
                    try:
                        result = future.result()
                        batch_results.update(result)
                        logger.info(f"完成处理: {file_path}")
                    except Exception as e:
                        logger.error(f"处理文件 {file_path} 时出错: {e}")
                        self.stats['errors'] += 1

            # 合并结果
            all_results.update(batch_results)

            # 定期保存
            if i % 50 == 0:
                self.save_results(all_results, target_dir)
                gc.collect()

        # 计算投资组合级别指标
        dates = set(data['date'] for data in all_results.values())
        portfolio_metrics_by_date = {}

        for date in dates:
            portfolio_metrics = self.calculate_portfolio_metrics(all_results, date)
            portfolio_metrics_by_date[date] = portfolio_metrics

        # 更新投资组合指标到每个股票
        for stock_code, data in all_results.items():
            date = data['date']
            if date in portfolio_metrics_by_date:
                data['targets'].update(portfolio_metrics_by_date[date])

        # 最终保存
        self.save_results(all_results, target_dir)

        logger.info(f"处理完成。统计信息: {self.stats}")
        return all_results

    def save_results(self, results: Dict, target_dir: str):
        """保存结果"""
        # 按日期分组保存
        results_by_date = defaultdict(dict)

        for stock_code, data in results.items():
            date = data['date']
            results_by_date[date][stock_code] = {
                'targets': data['targets'],
                'features': data['features']
            }

        # 保存每个日期的数据
        for date, date_results in results_by_date.items():
            output_file = os.path.join(target_dir, f"train_targets_{date}.json")

            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(date_results, f, ensure_ascii=False, indent=2)

            logger.info(f"保存结果到: {output_file}, 包含 {len(date_results)} 只股票")

        # 保存统计信息
        stats_file = os.path.join(target_dir, "processing_stats.json")
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(self.stats, f, ensure_ascii=False, indent=2)


def main():
    """主函数"""
    # 创建配置解析器
    config = configparser.ConfigParser()

    # 尝试读取配置文件
    config_path = '../conf/config.ini'
    if os.path.exists(config_path):
        config.read(config_path, encoding="utf8")
        logger.info(f"读取配置文件: {config_path}")
    else:
        logger.warning(f"配置文件不存在: {config_path}")
        config['get_train_feature_json'] = {}

    # 获取配置
    quant_dir = config.get("get_train_feature_json", "quant_dir",
                           fallback="D:/tool/dataset/source_data/quant_data")
    feature_dir = config.get("get_train_feature_json", "feature_dir",
                             fallback="D:/tool/dataset/source_data/train_data")
    max_workers = config.getint("get_train_feature_json", "max_workers", fallback=4)

    # 显示配置信息
    logger.info(f"量化数据目录: {quant_dir}")
    logger.info(f"特征输出目录: {feature_dir}")
    logger.info(f"最大工作进程数: {max_workers}")

    # 检查源目录是否存在
    if not os.path.exists(quant_dir):
        logger.error(f"量化数据目录不存在: {quant_dir}")
        return

    # 处理数据
    feature_data = FeatureData()
    results = feature_data.do(quant_dir, feature_dir, max_workers)

    logger.info("数据处理完成！")


if __name__ == '__main__':
    main()