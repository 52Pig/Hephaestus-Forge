#coding=utf8
import os
import json
import glob
import concurrent
import configparser
import pandas as pd
from datetime import datetime, date, timedelta
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import logging
import time
import gc
from typing import Dict, List, Optional, Any

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class PrepareData(object):
    """准备数据 - 优化内存版本"""

    def __init__(self):
        config = configparser.ConfigParser()
        config.read('../conf/config.ini', encoding="utf8")
        self.config = config

        self.lookup_tables = {}

        # 加载查找表 - 使用内存优化方式
        self.load_lookup_tables(config)

        # 加载复权因子数据 - 使用惰性加载和缓存清理
        self.adj_factor_dir = config.get("parse_source_data", "adj_factor_dir",
                                         fallback="D:/BaiduNetdiskDownload/复权/复权因子-8月24/复权因子")
        self.adj_factors = {}  # 存储复权因子数据 {stock_code: {date_str: adj_factor}}
        self.adj_factor_cache_size = 1000  # 缓存的最大股票数
        self.load_adj_factor_data()

        # 统计信息
        self.stats = {
            'files_processed': 0,
            'dates_processed': 0,
            'stocks_processed': 0,
            'errors': 0,
            'memory_cleaned': 0
        }

        # 使用有界的缓存，而不是无限增长的缓存
        self.max_cache_size = 1000  # 最大缓存股票数
        self.processed_stock_data = {}
        self.processed_dates_cache = {}  # 缓存每个日期的前一日数据

        # 用于跟踪缓存使用情况
        self.cache_access_count = defaultdict(int)

    def load_lookup_tables(self, config):
        """加载查找表 - 优化内存使用"""
        lookup_files = {
            'latest_adj_factor': config.get("parse_source_data", "latest_adj_factor", fallback=""),
            'stock_code': config.get("parse_source_data", "stock_code_map", fallback=""),
            'stock_info': config.get("parse_source_data", "stock_info", fallback="")
        }

        for key, file_path in lookup_files.items():
            if file_path and os.path.exists(file_path):
                try:
                    # 对于大文件，使用分块读取或只加载必要字段
                    if key == 'stock_info' and file_path.endswith('.csv'):
                        # 如果是CSV文件，只加载需要的列
                        df = pd.read_csv(file_path, usecols=['code', 'name', 'circ_mv'])
                        self.lookup_tables[key] = df.set_index('code').to_dict('index')
                    elif file_path.endswith('.json'):
                        with open(file_path, "r", encoding='utf-8') as f:
                            self.lookup_tables[key] = json.load(f)
                    else:
                        self.lookup_tables[key] = {}

                    logger.info(f"成功加载查找表: {key}, 大小: {len(self.lookup_tables.get(key, {}))}")
                except Exception as e:
                    logger.error(f"加载查找表 {key} 时出错: {e}")
                    self.lookup_tables[key] = {}

    def load_adj_factor_data(self):
        """加载复权因子数据 - 使用惰性加载策略"""
        try:
            if not os.path.exists(self.adj_factor_dir):
                logger.warning(f"复权因子目录不存在: {self.adj_factor_dir}")
                return

            # 先只记录文件列表，实际使用时再加载
            self.adj_factor_files = {}
            adj_files = glob.glob(os.path.join(self.adj_factor_dir, "*.csv"))

            for file_path in adj_files:
                filename = os.path.basename(file_path)
                stock_code = filename.replace('.csv', '')
                self.adj_factor_files[stock_code] = file_path

            logger.info(f"找到 {len(self.adj_factor_files)} 个复权因子文件，使用惰性加载")

        except Exception as e:
            logger.error(f"加载复权因子数据时出错: {e}")
            self.adj_factor_files = {}

    def get_adj_factor(self, stock_code: str, date_str: str) -> float:
        """
        获取指定股票和日期的复权因子 - 优化版本
        使用惰性加载和缓存清理策略
        """
        try:
            # 首先检查缓存
            if stock_code in self.adj_factors:
                stock_adj = self.adj_factors[stock_code]
                if date_str in stock_adj:
                    return stock_adj[date_str]

                # 尝试找到最近日期的复权因子
                try:
                    target_date = datetime.strptime(date_str, '%Y%m%d')
                    # 找到所有早于或等于目标日期的日期
                    valid_dates = []
                    for d_str, adj in stock_adj.items():
                        try:
                            d = datetime.strptime(d_str, '%Y%m%d')
                            if d <= target_date:
                                valid_dates.append((d, adj))
                        except:
                            continue

                    if valid_dates:
                        valid_dates.sort(key=lambda x: x[0])
                        return valid_dates[-1][1]
                except Exception as e:
                    logger.debug(f"搜索最近日期复权因子失败: {e}")

            # 如果缓存中没有，惰性加载该股票的复权因子数据
            if stock_code in self.adj_factor_files:
                try:
                    file_path = self.adj_factor_files[stock_code]
                    df = pd.read_csv(file_path)

                    if 'date' not in df.columns or 'adj_factor' not in df.columns:
                        logger.warning(f"复权因子文件 {file_path} 缺少必要的列")
                        return 1.0

                    # 转换数据格式
                    df['date'] = df['date'].astype(str)
                    stock_adj_factors = {}
                    for _, row in df.iterrows():
                        date_str_key = str(row['date'])
                        adj_factor = float(row['adj_factor'])
                        stock_adj_factors[date_str_key] = adj_factor

                    # 存储到缓存
                    self.adj_factors[stock_code] = stock_adj_factors

                    # 清理缓存，如果超过大小限制
                    if len(self.adj_factors) > self.adj_factor_cache_size:
                        self.clean_adj_factor_cache()

                    # 再次查找
                    if date_str in stock_adj_factors:
                        return stock_adj_factors[date_str]

                    # 查找最近日期
                    try:
                        target_date = datetime.strptime(date_str, '%Y%m%d')
                        valid_dates = []
                        for d_str, adj in stock_adj_factors.items():
                            try:
                                d = datetime.strptime(d_str, '%Y%m%d')
                                if d <= target_date:
                                    valid_dates.append((d, adj))
                            except:
                                continue

                        if valid_dates:
                            valid_dates.sort(key=lambda x: x[0])
                            return valid_dates[-1][1]
                    except:
                        pass

                except Exception as e:
                    logger.error(f"加载复权因子文件 {file_path} 时出错: {e}")

            # 如果找不到，返回1.0
            logger.debug(f"未找到复权因子: {stock_code} {date_str}, 使用默认值1.0")
            return 1.0

        except Exception as e:
            logger.error(f"获取复权因子时出错: {stock_code} {date_str}, 错误: {e}")
            return 1.0

    def clean_adj_factor_cache(self):
        """清理复权因子缓存"""
        if len(self.adj_factors) <= self.adj_factor_cache_size:
            return

        # 清理最少使用的缓存项
        cache_items = list(self.adj_factors.items())
        # 简单的LRU策略：清理一半最少使用的项
        to_remove = len(cache_items) - (self.adj_factor_cache_size // 2)

        if to_remove > 0:
            # 这里可以添加更复杂的LRU逻辑
            keys_to_remove = [k for k, _ in cache_items[:to_remove]]
            for key in keys_to_remove:
                del self.adj_factors[key]

            logger.debug(f"清理复权因子缓存: 移除 {to_remove} 项")
            self.stats['memory_cleaned'] += to_remove
            gc.collect()

    def get_previous_day_close(self, stock_code: str, date_str: str) -> Optional[float]:
        """
        获取前一日收盘价 - 优化版本
        使用日期缓存而不是股票缓存
        """
        try:
            # 计算前一日日期
            current_date = datetime.strptime(date_str, '%Y%m%d')
            prev_date = current_date - timedelta(days=1)
            prev_date_str = prev_date.strftime('%Y%m%d')

            # 检查日期缓存
            if prev_date_str in self.processed_dates_cache:
                if stock_code in self.processed_dates_cache[prev_date_str]:
                    prev_day_data = self.processed_dates_cache[prev_date_str][stock_code]
                    if prev_day_data and len(prev_day_data['d']) > 0:
                        # 取前一日最后一分钟的收盘价
                        return float(prev_day_data['d'][-1][2])

            # 如果缓存中没有，尝试从磁盘读取（如果文件存在）
            # 这里可以根据实际情况实现磁盘读取逻辑
            return None

        except Exception as e:
            logger.debug(f"获取前一日收盘价失败: {e}")
            return None

    def add_to_date_cache(self, date_str: str, stock_code: str, stock_data: Dict):
        """添加到日期缓存"""
        if date_str not in self.processed_dates_cache:
            self.processed_dates_cache[date_str] = {}

        self.processed_dates_cache[date_str][stock_code] = {
            'last_close': stock_data['d'][-1][2] if stock_data['d'] else 0
        }

        # 清理旧的缓存
        if len(self.processed_dates_cache) > 10:  # 只缓存最近10天的数据
            oldest_date = min(self.processed_dates_cache.keys())
            del self.processed_dates_cache[oldest_date]

    def process_csv_file(self, csv_file: str) -> tuple:
        """
        处理单个CSV文件 - 流式处理版本

        Returns:
            tuple: (date_data字典, 股票代码, 文件路径)
        """
        date_data = {}

        try:
            stock_code = os.path.basename(csv_file).replace('.csv', '')
            logger.debug(f"开始处理文件: {csv_file}, 股票代码: {stock_code}")

            # 使用迭代器逐块读取大文件
            # 对于分钟级数据，文件通常不大，但为了通用性使用分块读取
            chunksize = 100000  # 每块10万行
            all_chunks = []

            for chunk in pd.read_csv(csv_file, chunksize=chunksize):
                # 确保有必要的列
                required_columns = ['trade_time', 'open', 'high', 'low', 'close', 'vol', 'amount']
                if not all(col in chunk.columns for col in required_columns):
                    # 如果某块缺少列，跳过整个文件
                    logger.warning(f"文件 {csv_file} 缺少必要的列")
                    return {}, stock_code, csv_file

                all_chunks.append(chunk)

            # 合并所有块
            if not all_chunks:
                return {}, stock_code, csv_file

            df = pd.concat(all_chunks, ignore_index=True)
            df['trade_time'] = pd.to_datetime(df['trade_time'])

            # 按日期分组处理
            df_sorted = df.sort_values('trade_time')

            # 按日期处理，处理完立即释放内存
            for date_val, date_group in df_sorted.groupby(df_sorted['trade_time'].dt.date):
                date_str = date_val.strftime('%Y%m%d')

                # 处理单个日期
                stock_data = self.convert_stock_data(stock_code, date_group, date_str)

                if stock_data:
                    if date_str not in date_data:
                        date_data[date_str] = {}
                    date_data[date_str][stock_code] = stock_data

                    # 添加到日期缓存（只存储必要信息）
                    self.add_to_date_cache(date_str, stock_code, stock_data)

            # 显式释放内存
            del df, all_chunks, df_sorted
            gc.collect()

            logger.debug(f"完成处理文件: {csv_file}, 生成 {len(date_data)} 个日期的数据")

        except Exception as e:
            logger.error(f"处理文件 {csv_file} 时出错: {e}")
            self.stats['errors'] += 1

        return date_data, stock_code, csv_file

    def convert_stock_data(self, stock_code: str, df_day: pd.DataFrame, date_str: str) -> Optional[Dict]:
        """转换单只股票的单日数据为目标格式"""
        try:
            # 按时间排序
            df_sorted = df_day.sort_values('trade_time').copy()

            if len(df_sorted) == 0:
                return None

            # 获取流通股本
            circulating_shares = self.get_circulating_shares(stock_code, date_str)

            # 获取前一日收盘价
            prev_day_close = self.get_previous_day_close(stock_code, date_str)

            # 获取当日复权因子
            adj_factor = self.get_adj_factor(stock_code, date_str)
            latest_adj_factor = self.lookup_tables.get("latest_adj_factor", {}).get(stock_code, 0)

            adj_w = (adj_factor / latest_adj_factor) if latest_adj_factor != 0 else 1.0

            # 生成分钟数据
            minute_data = []
            prev_minute_close = None

            # 使用iterrows但限制内存使用
            for _, row in df_sorted.iterrows():
                time_str = row['trade_time'].strftime('%Y%m%d%H%M%S')

                # 获取当前分钟的价格
                raw_open = float(row['open'])
                raw_close = float(row['close'])
                raw_high = float(row['high'])
                raw_low = float(row['low'])
                volume = int(row['vol'])
                amount = float(row['amount'])

                # 使用复权因子调整价格
                open_price = raw_open * adj_w
                close_price = raw_close * adj_w
                high_price = raw_high * adj_w
                low_price = raw_low * adj_w

                # 计算振幅
                amplitude_pct = high_price - low_price

                # 计算涨跌幅
                if prev_minute_close is not None and prev_minute_close > 0:
                    minute_change_rate_pct = ((close_price - prev_minute_close) / prev_minute_close) * 100
                else:
                    minute_change_rate_pct = 0.0

                # 计算涨跌额
                if prev_minute_close is not None:
                    minute_change_amount = close_price - prev_minute_close
                else:
                    minute_change_amount = 0.0

                # 计算换手率
                if circulating_shares and circulating_shares > 0:
                    turnover_rate_pct = (volume / circulating_shares) * 100
                else:
                    turnover_rate_pct = 0.0

                minute_record = [
                    time_str,
                    round(open_price, 4),
                    round(close_price, 4),
                    round(high_price, 4),
                    round(low_price, 4),
                    volume,
                    round(amount, 4),
                    round(amplitude_pct, 4),
                    round(minute_change_rate_pct, 4),
                    round(minute_change_amount, 4),
                    round(turnover_rate_pct, 4)
                ]
                minute_data.append(minute_record)

                # 更新前一分钟收盘价
                prev_minute_close = close_price

            # 计算单日汇总信息
            if minute_data:
                # 获取当日最后一条记录
                last_record = minute_data[-1]

                # 计算当日换手率
                day_volume = sum(record[5] for record in minute_data)
                if circulating_shares and circulating_shares > 0:
                    day_turnover_rate = (day_volume / circulating_shares) * 100
                else:
                    day_turnover_rate = 0.0

                # 计算当日涨跌幅
                if prev_day_close and prev_day_close > 0:
                    day_close_price = last_record[2]
                    day_change_rate = ((day_close_price - prev_day_close) / prev_day_close) * 100
                else:
                    day_change_rate = 0.0
            else:
                day_change_rate = 0.0
                day_turnover_rate = 0.0

            # 获取股票信息
            stock_info = self.lookup_tables.get("stock_info", {}).get(stock_code, {})
            stock_info["adj_factor"] = adj_factor
            stock_info["latest_adj_factor"] = latest_adj_factor

            # 获取股票名称
            stock_name = self.get_stock_name(stock_code)

            # 创建结果字典
            result = {
                "i": stock_info,
                "d": minute_data,
                "code": stock_code,
                "name": stock_name
            }

            # 释放中间变量内存
            del df_sorted, minute_data
            gc.collect()

            return result

        except Exception as e:
            logger.error(f"转换股票 {stock_code} 数据时出错: {e}")
            return None

    def get_stock_name(self, stock_code: str) -> str:
        """获取股票名称"""
        stock_info = self.lookup_tables.get('stock_info', {})
        if stock_code in stock_info:
            return stock_info[stock_code].get('name', stock_code)
        return stock_code

    def get_circulating_shares(self, stock_code: str, date_str: str) -> float:
        """获取流通股本"""
        stock_info = self.lookup_tables.get("stock_info", {}).get(stock_code, {})
        return float(stock_info.get("circ_mv", 0))

    def save_date_data_append(self, target_dir: str, date_str: str, stocks_data: Dict):
        """
        追加保存单日数据到JSON文件 - 使用流式写入
        """
        try:
            output_file = os.path.join(target_dir, f"hs_quant_base_{date_str}.json")

            # 确保目标目录存在
            os.makedirs(os.path.dirname(output_file), exist_ok=True)

            # 以追加模式写入
            with open(output_file, 'a', encoding='utf-8') as f:
                for stock_code, stock_info in stocks_data.items():
                    json_line = json.dumps({
                        stock_code: stock_info
                    }, ensure_ascii=False, separators=(',', ':'))
                    f.write(json_line + '\n')

            logger.debug(f"追加保存日期 {date_str} 的数据，包含 {len(stocks_data)} 只股票")

        except Exception as e:
            logger.error(f"保存日期 {date_str} 数据时出错: {e}")

    def process_source_data_streaming(self, source_dir: str, target_dir: str, max_workers: int = 4,
                                      batch_size: int = 50):
        """
        流式处理源数据 - 减少内存占用
        """
        logger.info(f"开始流式处理源数据，源目录: {source_dir}, 目标目录: {target_dir}")

        # 确保目标目录存在
        os.makedirs(target_dir, exist_ok=True)

        # 收集所有CSV文件
        csv_files = []
        for year_dir in os.listdir(source_dir):
            year_path = os.path.join(source_dir, year_dir)
            if not os.path.isdir(year_path):
                continue

            year_files = glob.glob(os.path.join(year_path, "*.csv"))
            csv_files.extend(year_files)
            logger.info(f"年份 {year_dir}: 找到 {len(year_files)} 个CSV文件")

        total_files = len(csv_files)
        logger.info(f"总共找到 {total_files} 个CSV文件")

        if total_files == 0:
            logger.error("没有找到CSV文件，请检查源目录路径")
            return

        # 分批处理文件，避免内存累积
        batch_count = 0

        for i in range(0, total_files, batch_size):
            batch_files = csv_files[i:i + batch_size]
            batch_count += 1

            logger.info(f"处理批次 {batch_count}: {len(batch_files)} 个文件")

            # 使用进程池处理当前批次
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                # 提交当前批次的任务
                future_to_file = {
                    executor.submit(self.process_csv_file, csv_file): csv_file
                    for csv_file in batch_files
                }

                # 处理完成的任务
                completed_in_batch = 0

                for future in concurrent.futures.as_completed(future_to_file):
                    csv_file = future_to_file[future]
                    try:
                        date_data, stock_code, _ = future.result()

                        # 立即保存数据，避免内存累积
                        for date_str, stocks_data in date_data.items():
                            self.save_date_data_append(target_dir, date_str, stocks_data)

                        completed_in_batch += 1
                        self.stats['files_processed'] += 1
                        self.stats['stocks_processed'] += 1

                        # 定期显示进度
                        if completed_in_batch % 10 == 0:
                            logger.info(f"批次 {batch_count} 进度: {completed_in_batch}/{len(batch_files)} 文件已处理")
                            # 强制垃圾回收
                            gc.collect()

                    except Exception as e:
                        logger.error(f"处理文件 {csv_file} 时出错: {e}")
                        self.stats['errors'] += 1

            logger.info(f"批次 {batch_count} 完成，已处理 {self.stats['files_processed']}/{total_files} 文件")

            # 清理缓存和内存
            self.clean_adj_factor_cache()
            gc.collect()

            # 显示内存统计
            if hasattr(os, 'getpid'):
                try:
                    import psutil
                    process = psutil.Process(os.getpid())
                    memory_mb = process.memory_info().rss / 1024 / 1024
                    logger.info(f"当前内存使用: {memory_mb:.2f} MB")
                except ImportError:
                    pass

        # 显示最终统计
        logger.info(f"处理完成! 共处理 {self.stats['files_processed']}/{total_files} 个文件")
        logger.info(f"统计信息: {self.stats}")

        # 检查输出文件
        self.check_output_files(target_dir)

    def check_output_files(self, target_dir: str):
        """检查输出文件"""
        try:
            if not os.path.exists(target_dir):
                logger.error(f"目标目录不存在: {target_dir}")
                return

            json_files = glob.glob(os.path.join(target_dir, "*.json"))

            if json_files:
                logger.info(f"在目标目录中找到 {len(json_files)} 个JSON文件:")
                # 统计每个文件的大小和行数
                for file_path in json_files[:5]:  # 只显示前5个文件
                    try:
                        file_size = os.path.getsize(file_path)
                        with open(file_path, 'r', encoding='utf-8') as f:
                            line_count = sum(1 for _ in f)
                        logger.info(f"  - {os.path.basename(file_path)} ({file_size} 字节, {line_count} 行)")
                    except:
                        logger.info(f"  - {os.path.basename(file_path)}")

                if len(json_files) > 5:
                    logger.info(f"  ... 还有 {len(json_files) - 5} 个文件")
            else:
                logger.warning(f"在目标目录中没有找到JSON文件")

        except Exception as e:
            logger.error(f"检查输出文件时出错: {e}")

    def do(self, source_dir: str, target_dir: str, max_workers: int = 4):
        """
        主处理函数 - 优化版本
        """
        start_time = time.time()

        try:
            logger.info("=" * 60)
            logger.info("开始数据准备任务 (优化内存版本)")
            logger.info("=" * 60)

            # 使用流式处理
            self.process_source_data_streaming(source_dir, target_dir, max_workers)

        except Exception as e:
            logger.error(f"处理过程中发生错误: {e}")

        finally:
            elapsed_time = time.time() - start_time
            logger.info(f"任务总耗时: {elapsed_time:.2f} 秒")
            logger.info(f"内存清理次数: {self.stats['memory_cleaned']}")
            logger.info("=" * 60)
            logger.info("数据准备任务结束")
            logger.info("=" * 60)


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
        config['parse_source_data'] = {}

    # 获取配置，设置默认值
    source_dir = config.get("parse_source_data", "source_dir",
                            fallback="D:/BaiduNetdiskDownload/source_data")
    target_dir = config.get("parse_source_data", "target_dir",
                            fallback="D:/tool/dataset/source_data/quant_data")
    max_workers = config.getint("parse_source_data", "max_workers", fallback=4)

    # 显示配置信息
    logger.info(f"源目录: {source_dir}")
    logger.info(f"目标目录: {target_dir}")
    logger.info(f"最大工作进程数: {max_workers}")

    # 检查源目录是否存在
    if not os.path.exists(source_dir):
        logger.error(f"源目录不存在: {source_dir}")
        return

    # 处理数据
    pre_data = PrepareData()
    pre_data.do(source_dir, target_dir, max_workers)


if __name__ == '__main__':
    main()