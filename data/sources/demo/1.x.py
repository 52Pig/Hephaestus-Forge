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
# from xtquant import xtdata
# import requests

# import utils

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('../data_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)






class PrepareData(object):
    """准备数据"""

    def __init__(self):
        config = configparser.ConfigParser()
        config.read('../conf/config.ini', encoding="utf8")
        self.config = config

        self.lookup_tables = {}

        # 加载查找表
        lookup_files = {
            'latest_adj_factor': config.get("parse_source_data", "latest_adj_factor", fallback=""),
            'stock_code': config.get("parse_source_data", "stock_code_map", fallback=""),
            'stock_info': config.get("parse_source_data", "stock_info", fallback="")
        }

        for key, file_path in lookup_files.items():
            if file_path and os.path.exists(file_path):
                try:
                    self.lookup_tables[key] = self.load_lookup_table(file_path)
                    logger.info(f"成功加载查找表: {key}, 大小: {len(self.lookup_tables[key])}")
                except Exception as e:
                    logger.error(f"加载查找表 {key} 时出错: {e}")

        # 加载复权因子数据
        self.adj_factor_dir = config.get("parse_source_data", "adj_factor_dir",
                                         fallback="D:/BaiduNetdiskDownload/复权/复权因子-8月24/复权因子")
        self.adj_factors = {}  # 存储复权因子数据 {stock_code: {date_str: adj_factor}}
        self.load_adj_factor_data()

        # 统计信息
        self.stats = {
            'files_processed': 0,
            'dates_processed': 0,
            'stocks_processed': 0,
            'errors': 0
        }

        # 缓存处理过的数据，用于计算前日收盘价
        self.processed_stock_data = defaultdict(dict)

    def load_adj_factor_data(self):
        """加载所有复权因子数据"""
        try:
            if not os.path.exists(self.adj_factor_dir):
                logger.warning(f"复权因子目录不存在: {self.adj_factor_dir}")
                return

            # 获取所有复权因子CSV文件
            adj_files = glob.glob(os.path.join(self.adj_factor_dir, "*.csv"))
            logger.info(f"找到 {len(adj_files)} 个复权因子文件")

            total_records = 0
            for file_path in adj_files:
                try:
                    # 从文件名提取股票代码
                    filename = os.path.basename(file_path)
                    stock_code = filename.replace('.csv', '')

                    # 读取CSV文件
                    df = pd.read_csv(file_path)

                    # 确保有必要的列
                    if 'date' not in df.columns or 'adj_factor' not in df.columns:
                        logger.warning(f"复权因子文件 {file_path} 缺少必要的列")
                        continue

                    # 将日期转换为字符串格式
                    df['date'] = df['date'].astype(str)

                    # 创建股票代码的复权因子字典
                    stock_adj_factors = {}
                    for _, row in df.iterrows():
                        date_str = str(row['date'])
                        adj_factor = float(row['adj_factor'])
                        stock_adj_factors[date_str] = adj_factor

                    self.adj_factors[stock_code] = stock_adj_factors
                    total_records += len(stock_adj_factors)

                    if len(adj_files) <= 10 or stock_code in ['000001.SZ', '000002.SZ']:  # 只记录前几个或示例
                        logger.debug(f"加载复权因子: {stock_code}, 记录数: {len(stock_adj_factors)}")

                except Exception as e:
                    logger.error(f"加载复权因子文件 {file_path} 时出错: {e}")

            logger.info(f"成功加载复权因子数据: {len(self.adj_factors)} 只股票, {total_records} 条记录")

        except Exception as e:
            logger.error(f"加载复权因子数据时出错: {e}")

    def get_adj_factor(self, stock_code, date_str):
        """
        获取指定股票和日期的复权因子
        Args:
            stock_code: 股票代码
            date_str: 日期字符串 (YYYYMMDD格式)
        Returns:
            复权因子，如果找不到则返回1.0
        """
        try:
            # 首先尝试精确匹配
            if stock_code in self.adj_factors:
                stock_adj = self.adj_factors[stock_code]
                if date_str in stock_adj:
                    return stock_adj[date_str]

                # 如果找不到精确匹配，尝试找到最近日期的复权因子
                # 将日期字符串转换为datetime对象以便比较
                try:
                    target_date = datetime.strptime(date_str, '%Y%m%d')
                    # 找到所有早于或等于目标日期的日期
                    valid_dates = []
                    for d_str in stock_adj.keys():
                        try:
                            d = datetime.strptime(d_str, '%Y%m%d')
                            if d <= target_date:
                                valid_dates.append((d, stock_adj[d_str]))
                        except:
                            continue

                    if valid_dates:
                        # 按日期排序，取最近的一个
                        valid_dates.sort(key=lambda x: x[0])
                        return valid_dates[-1][1]
                except:
                    pass

            # 如果找不到，返回1.0（表示不复权）
            logger.debug(f"未找到复权因子: {stock_code} {date_str}, 使用默认值1.0")
            return 1.0

        except Exception as e:
            logger.error(f"获取复权因子时出错: {stock_code} {date_str}, 错误: {e}")
            return 1.0





    def load_lookup_table(self, filename):
        """加载查找表"""
        try:
            with open(filename, "r", encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"读取文件 {filename} 时出错: {e}")
            return {}

    def get_previous_day_close(self, stock_code, date_str):
        """
        获取前一日收盘价（用于日级别涨跌幅计算）

        策略：
        从已处理的数据中查找
        """
        if stock_code in self.processed_stock_data:
            try:
                current_date = datetime.strptime(date_str, '%Y%m%d')
                prev_date = current_date - timedelta(days=1)
                prev_date_str = prev_date.strftime('%Y%m%d')

                if prev_date_str in self.processed_stock_data[stock_code]:
                    prev_day_data = self.processed_stock_data[stock_code][prev_date_str]
                    if prev_day_data and len(prev_day_data['d']) > 0:
                        # 取前一日最后一分钟的收盘价
                        return float(prev_day_data['d'][-1][2])  # 索引2是收盘价
            except Exception as e:
                logger.debug(f"获取前一日收盘价失败: {e}")
        return None

    def get_circulating_shares(self, stock_code, date_str):
        # 获取流通股本（单位：股）
        stock_info = self.lookup_tables["stock_info"].get(stock_code, {})
        float_shares = stock_info.get("circ_mv", 0)
        # instrument_info = xtdata.get_instrument_detail(stock_code)
        # float_shares = 0
        # if instrument_info is not None:
        #     float_shares = instrument_info.get("FloatVolume", 0)
        return float_shares

    def process_csv_file(self, csv_file):
        """
        处理单个CSV文件

        Args:
            csv_file: CSV文件路径

        Returns:
            tuple: (处理结果字典, 股票代码, 文件路径)
        """
        date_data = {}

        try:
            stock_code = os.path.basename(csv_file).replace('.csv', '')
            logger.debug(f"开始处理文件: {csv_file}, 股票代码: {stock_code}")

            # 读取CSV文件
            df = pd.read_csv(csv_file)

            # 确保有必要的列
            required_columns = ['trade_time', 'open', 'high', 'low', 'close', 'vol', 'amount']
            if not all(col in df.columns for col in required_columns):
                logger.warning(f"文件 {csv_file} 缺少必要的列")
                return {}, stock_code, csv_file

            df['trade_time'] = pd.to_datetime(df['trade_time'])

            # 按日期排序，确保正确处理前日收盘价
            df_sorted = df.sort_values('trade_time')

            # 获取所有日期的列表并排序
            date_groups = []
            for date_val, date_group in df_sorted.groupby(df_sorted['trade_time'].dt.date):
                date_str = date_val.strftime('%Y%m%d')
                date_groups.append((date_str, date_group))

            # 按日期排序
            date_groups.sort(key=lambda x: x[0])

            # 处理每个日期
            for date_str, date_group in date_groups:
                # 转换数据格式
                stock_data = self.convert_stock_data(stock_code, date_group, date_str)

                if stock_data:
                    if date_str not in date_data:
                        date_data[date_str] = {}
                    date_data[date_str][stock_code] = stock_data

                    # 缓存处理过的数据，用于后续日期的前日收盘价计算
                    self.processed_stock_data[stock_code][date_str] = stock_data

            logger.debug(f"完成处理文件: {csv_file}, 生成 {len(date_data)} 个日期的数据")

        except Exception as e:
            logger.error(f"处理文件 {csv_file} 时出错: {e}")
            self.stats['errors'] += 1

        return date_data, stock_code, csv_file

    def convert_stock_data(self, stock_code, df_day, date_str):
        """转换单只股票的单日数据为目标格式"""
        try:
            # 按时间排序
            df_sorted = df_day.sort_values('trade_time')

            if len(df_sorted) == 0:
                return None

            # 获取流通股本（用于计算换手率）
            circulating_shares = self.get_circulating_shares(stock_code, date_str)

            # 获取前一日收盘价（用于日级别涨跌幅计算）
            prev_day_close = self.get_previous_day_close(stock_code, date_str)

            # 获取当日复权因子
            adj_factor = self.get_adj_factor(stock_code, date_str)
            # 获取最新复权因子
            latest_adj_factor = self.lookup_tables["latest_adj_factor"].get(stock_code, 0)
            # print(f"stock={stock_code}, date={date_str}, latest_adj_factor:{latest_adj_factor}, adj_factor:{adj_factor}")
            adj_w = (adj_factor / latest_adj_factor) if latest_adj_factor != 0 else 1.0
            # 生成分钟数据
            minute_data = []
            prev_minute_close = None  # 用于存储前一分钟的收盘价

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

                # 计算振幅，这里振幅只要高-低，不要百分比
                amplitude_pct = high_price - low_price

                # 计算涨跌幅（百分比）- 基于前一分钟收盘价
                if prev_minute_close is not None and prev_minute_close > 0:
                    # 分钟级涨跌幅 = (当前收盘价 - 前一分钟收盘价) / 前一分钟收盘价 * 100%
                    minute_change_rate_pct = ((close_price - prev_minute_close) / prev_minute_close) * 100
                else:
                    # 第一分钟或没有前一分钟数据，涨跌幅为0
                    minute_change_rate_pct = 0.0

                # 计算涨跌额 - 基于前一分钟收盘价
                if prev_minute_close is not None:
                    minute_change_amount = close_price - prev_minute_close
                else:
                    # 第一分钟或没有前一分钟数据，涨跌额为0
                    minute_change_amount = 0.0

                # 计算换手率（百分比）
                # 换手率 = 成交量 / 流通股本 * 100%
                if circulating_shares and circulating_shares > 0:
                    turnover_rate_pct = (volume / circulating_shares) * 100
                else:
                    turnover_rate_pct = 0.0

                minute_record = [
                    time_str,  # 0: 时间戳
                    round(open_price, 4),  # 1: 开盘价
                    round(close_price, 4),  # 2: 收盘价
                    round(high_price, 4),  # 3: 最高价
                    round(low_price, 4),  # 4: 最低价
                    volume,  # 5: 成交量
                    round(amount, 4),  # 6: 成交额
                    round(amplitude_pct, 4),  # 7: 振幅
                    round(minute_change_rate_pct, 4),  # 8: 涨跌幅（百分比）- 分钟级
                    round(minute_change_amount, 4),  # 9: 涨跌额 - 分钟级
                    round(turnover_rate_pct, 4)  # 10: 换手率（百分比）
                ]
                # 示例: ["20200102093500", 4.7, 4.69, 4.7, 4.69, 86000, 403439.0, 0.01, 0.0, 0.0, 0.0]
                minute_data.append(minute_record)

                # 更新前一分钟收盘价
                prev_minute_close = close_price

            # 计算单日汇总信息
            if len(minute_data) > 0:
                # 获取当日最后一条记录（收盘）
                last_record = minute_data[-1]

                # 计算当日换手率（基于当日总成交量）
                day_volume = sum(record[5] for record in minute_data)  # 总成交量
                if circulating_shares and circulating_shares > 0:
                    day_turnover_rate = (day_volume / circulating_shares) * 100
                else:
                    day_turnover_rate = 0.0

                # 计算当日涨跌幅 - 基于前一日收盘价
                if prev_day_close and prev_day_close > 0:
                    # 日涨跌幅 = (当日收盘价 - 前一日收盘价) / 前一日收盘价 * 100%
                    day_close_price = last_record[2]  # 当日收盘价
                    day_change_rate = ((day_close_price - prev_day_close) / prev_day_close) * 100
                else:
                    # 首日或无法获取前一日收盘价，日涨跌幅为0
                    day_change_rate = 0.0
            else:
                day_change_rate = 0.0
                day_turnover_rate = 0.0

            # 基本信息（需要从其他数据源获取）
            # 这里可以添加获取市值、行业等信息的逻辑
            code = stock_code.split(".")[0]
            stock_info = self.lookup_tables["stock_info"].get(stock_code, {})
            stock_info["adj_factor"] = adj_factor
            stock_info["latest_adj_factor"] = latest_adj_factor
            # base_info = [
            #     market_dict.get("total_mv", -1),
            #     market_dict.get("circ_mv", -1),
            #     market_dict.get("industry", ""),
            #     market_dict.get("industry_id", ""),
            #     market_dict.get("pe_ttm", -1),
            #     market_dict.get("pb", -1)
            # ]

            # 股票名称
            stock_name = self.get_stock_name(stock_code)

            return {
                "i": stock_info,
                "d": minute_data,
                "code": stock_code,
                "name": stock_name
            }

        except Exception as e:
            logger.error(f"转换股票 {stock_code} 数据时出错: {e}")
            return None

    def get_stock_name(self, stock_code):
        """获取股票名称"""
        if 'stock_info' in self.lookup_tables and stock_code in self.lookup_tables['stock_info']:
            return self.lookup_tables['stock_info'][stock_code].get('name', stock_code)
        return stock_code

    def save_date_data(self, target_dir, date_str, stocks_data):
        """保存单日数据到JSON文件"""
        try:
            output_file = os.path.join(target_dir, f"hs_quant_base_{date_str}.json")

            # 确保目标目录存在
            os.makedirs(os.path.dirname(output_file), exist_ok=True)

            # 检查文件是否已存在
            existing_data = {}
            if os.path.exists(output_file):
                try:
                    with open(output_file, 'r', encoding='utf-8') as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                item = json.loads(line)
                                existing_data.update(item)
                except Exception as e:
                    logger.warning(f"读取现有文件 {output_file} 时出错: {e}")

            # 合并数据
            existing_data.update(stocks_data)

            # 写入文件
            with open(output_file, 'w', encoding='utf-8') as f:
                for stock_code, stock_info in existing_data.items():
                    json_line = json.dumps({
                        stock_code: stock_info
                    }, ensure_ascii=False, separators=(',', ':'))
                    f.write(json_line + '\n')

            logger.info(f"保存日期 {date_str} 的数据到 {output_file}, 包含 {len(stocks_data)} 只股票")

        except Exception as e:
            logger.error(f"保存日期 {date_str} 数据时出错: {e}")

    def process_source_data(self, source_dir, target_dir, max_workers=4):
        """
        处理源数据，使用多进程加速
        """
        logger.info(f"开始处理源数据，源目录: {source_dir}, 目标目录: {target_dir}")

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

        # 用于汇总所有日期的数据
        all_date_data = defaultdict(dict)

        # 使用多进程处理
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_file = {
                executor.submit(self.process_csv_file, csv_file): csv_file
                for csv_file in csv_files
            }

            # 处理完成的任务
            completed = 0
            save_batch_size = 100  # 每处理100个文件保存一次

            for future in concurrent.futures.as_completed(future_to_file):
                csv_file = future_to_file[future]
                try:
                    date_data, stock_code, _ = future.result()

                    # 合并数据
                    for date_str, stocks_data in date_data.items():
                        all_date_data[date_str].update(stocks_data)

                    completed += 1
                    self.stats['files_processed'] += 1
                    self.stats['stocks_processed'] += 1

                    # 定期显示进度并保存数据
                    if completed % save_batch_size == 0:
                        logger.info(f"进度: {completed}/{total_files} 文件已处理")

                        # 保存已完成的日期数据
                        self.save_completed_dates(all_date_data, target_dir)

                        # 显示统计信息
                        logger.info(
                            f"当前统计: 已处理 {len(all_date_data)} 个交易日, {self.stats['stocks_processed']} 只股票")

                    elif completed % 10 == 0:
                        logger.info(f"进度: {completed}/{total_files} 文件已处理")

                except Exception as e:
                    logger.error(f"处理文件 {csv_file} 时出错: {e}")
                    self.stats['errors'] += 1

        # 保存所有剩余的数据
        logger.info("正在保存所有剩余数据...")
        self.save_all_date_data(all_date_data, target_dir)

        # 显示最终统计
        logger.info(f"处理完成! 共处理 {completed}/{total_files} 个文件")
        logger.info(f"统计信息: {self.stats}")

        # 检查目标目录中的文件
        self.check_output_files(target_dir)

    def save_completed_dates(self, all_date_data, target_dir):
        """保存已完成的日期数据"""
        try:
            current_date = date.today()
            dates_to_save = []

            for date_str in list(all_date_data.keys()):
                try:
                    # 只保存过去的日期
                    file_date = datetime.strptime(date_str, '%Y%m%d').date()
                    if file_date < current_date and all_date_data[date_str]:
                        dates_to_save.append(date_str)
                except:
                    continue

            # 保存选定的日期
            for date_str in dates_to_save:
                if date_str in all_date_data:
                    self.save_date_data(target_dir, date_str, all_date_data[date_str])

        except Exception as e:
            logger.error(f"保存完成日期时出错: {e}")

    def save_all_date_data(self, all_date_data, target_dir):
        """保存所有日期数据"""
        try:
            logger.info(f"开始保存所有 {len(all_date_data)} 个交易日的数据")

            for date_str, stocks_data in all_date_data.items():
                if stocks_data:  # 只保存有数据的日期
                    self.save_date_data(target_dir, date_str, stocks_data)

            logger.info(f"完成保存所有数据")

        except Exception as e:
            logger.error(f"保存所有数据时出错: {e}")

    def check_output_files(self, target_dir):
        """检查输出文件"""
        try:
            if not os.path.exists(target_dir):
                logger.error(f"目标目录不存在: {target_dir}")
                return

            json_files = glob.glob(os.path.join(target_dir, "*.json"))

            if json_files:
                logger.info(f"在目标目录中找到 {len(json_files)} 个JSON文件:")
                for file_path in json_files[:10]:  # 只显示前10个文件
                    file_size = os.path.getsize(file_path)
                    logger.info(f"  - {os.path.basename(file_path)} ({file_size} 字节)")

                if len(json_files) > 10:
                    logger.info(f"  ... 还有 {len(json_files) - 10} 个文件")
            else:
                logger.warning(f"在目标目录中没有找到JSON文件")

        except Exception as e:
            logger.error(f"检查输出文件时出错: {e}")

    def do(self, source_dir, target_dir, max_workers=4):
        """
        主处理函数
        """
        start_time = time.time()

        try:
            logger.info("=" * 60)
            logger.info("开始数据准备任务")
            logger.info("=" * 60)

            self.process_source_data(source_dir, target_dir, max_workers)

        except Exception as e:
            logger.error(f"处理过程中发生错误: {e}")

        finally:
            elapsed_time = time.time() - start_time
            logger.info(f"任务总耗时: {elapsed_time:.2f} 秒")
            logger.info("=" * 60)
            logger.info("数据准备任务结束")
            logger.info("=" * 60)


def main():
    """主函数"""
    # 创建配置解析器
    config = configparser.ConfigParser()

    # 尝试读取配置文件
    config_path = '../../conf/config.ini'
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