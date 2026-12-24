# -*- coding: utf-8 -*-
import sys
import datetime
import os
import json
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class BatchDataLoader:
    """分批数据加载器，避免内存溢出"""

    def __init__(self, data_dir, batch_size=20):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.files = self._get_data_files()

    def _get_data_files(self):
        """获取所有数据文件"""
        files = []
        for f in os.listdir(self.data_dir):
            if f.startswith('hs_quant_base_') and f.endswith('.json'):
                date_str = f.split('_')[3].split('.')[0]
                date = datetime.datetime.strptime(date_str, '%Y%m%d').date()
                files.append((date, os.path.join(self.data_dir, f)))
        files.sort(key=lambda x: x[0])
        return files

    def load_batch_data(self, target_codes_batch, start_date=None, end_date=None):
        """加载单个批次的数据"""
        if start_date is not None and isinstance(start_date, str):
            start_date = datetime.datetime.strptime(start_date, '%Y-%m-%d').date()
        if end_date is not None and isinstance(end_date, str):
            end_date = datetime.datetime.strptime(end_date, '%Y-%m-%d').date()

        batch_data = {}
        trading_dates = []

        for date, file_path in self.files:
            # 日期过滤
            if start_date and date < start_date:
                continue
            if end_date and date > end_date:
                continue

            date_str = date.strftime('%Y-%m-%d')
            trading_dates.append(date)

            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except:
                        continue

                    for code in target_codes_batch:
                        if code in data:
                            stock_info = data[code]
                            if 'd' in stock_info and stock_info['d']:
                                if code not in batch_data:
                                    batch_data[code] = {
                                        'datetime': [], 'open': [], 'high': [],
                                        'low': [], 'close': [], 'volume': []
                                    }

                                for minute_data in stock_info['d']:
                                    if len(minute_data) >= 6:
                                        time_str = minute_data[0]
                                        # 处理时间格式：YYYYMMDDHHMMSS -> YYYY-MM-DD HH:MM:SS
                                        if len(time_str) == 14 and time_str.isdigit():
                                            try:
                                                dt = datetime.datetime.strptime(time_str, '%Y%m%d%H%M%S')
                                                datetime_str = dt.strftime('%Y-%m-%d %H:%M:%S')
                                            except:
                                                # 如果解析失败，跳过这个数据点
                                                continue
                                        else:
                                            # 其他格式，尝试直接使用
                                            datetime_str = f"{date_str} {time_str}"

                                        batch_data[code]['datetime'].append(datetime_str)
                                        batch_data[code]['open'].append(minute_data[1])
                                        batch_data[code]['high'].append(minute_data[3])
                                        batch_data[code]['low'].append(minute_data[4])
                                        batch_data[code]['close'].append(minute_data[2])
                                        batch_data[code]['volume'].append(minute_data[5])

        return batch_data, trading_dates


def load_index_data_minute(index_data_dir, start_date=None, end_date=None):
    """加载分钟级上证指数数据"""
    if start_date is not None:
        if isinstance(start_date, str):
            start_date = datetime.datetime.strptime(start_date, '%Y-%m-%d').date()
        elif isinstance(start_date, datetime.datetime):
            start_date = start_date.date()
    if end_date is not None:
        if isinstance(end_date, str):
            end_date = datetime.datetime.strptime(end_date, '%Y-%m-%d').date()
        elif isinstance(end_date, datetime.datetime):
            end_date = end_date.date()

    index_files = []
    for f in os.listdir(index_data_dir):
        if f.startswith('hs_index_base_') and f.endswith('.json'):
            date_str = f.split('_')[3].split('.')[0]
            date = datetime.datetime.strptime(date_str, '%Y%m%d').date()
            index_files.append((date, os.path.join(index_data_dir, f)))
    index_files.sort(key=lambda x: x[0])

    if start_date is not None or end_date is not None:
        index_files = [
            (date, path) for date, path in index_files
            if (start_date is None or date >= start_date) and
               (end_date is None or date <= end_date)
        ]

    index_data = {'datetime': [], 'open': [], 'close': []}
    for date, file_path in index_files:
        date_str = date.strftime('%Y-%m-%d')
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except:
                    continue

                if '000001' in data:
                    index_info = data['000001']
                    if 'd' in index_info and index_info['d']:
                        for minute_data in index_info['d']:
                            if len(minute_data) >= 3:
                                time_str = minute_data[0]
                                # 处理时间格式：YYYYMMDDHHMMSS -> YYYY-MM-DD HH:MM:SS
                                if len(time_str) == 14 and time_str.isdigit():
                                    try:
                                        dt = datetime.datetime.strptime(time_str, '%Y%m%d%H%M%S')
                                        datetime_str = dt.strftime('%Y-%m-%d %H:%M:%S')
                                    except:
                                        # 如果解析失败，跳过这个数据点
                                        continue
                                else:
                                    # 其他格式，尝试直接使用
                                    datetime_str = f"{date_str} {time_str}"

                                index_data['datetime'].append(datetime_str)
                                index_data['open'].append(minute_data[1])
                                index_data['close'].append(minute_data[2])

    df_index = pd.DataFrame(index_data)
    if not df_index.empty:
        # 明确指定日期时间格式
        try:
            df_index['datetime'] = pd.to_datetime(df_index['datetime'], format='%Y-%m-%d %H:%M:%S')
        except:
            # 如果指定格式失败，使用自动推断
            df_index['datetime'] = pd.to_datetime(df_index['datetime'], errors='coerce')

        # 删除无效的日期时间
        df_index = df_index.dropna(subset=['datetime'])
        df_index.set_index('datetime', inplace=True)
        df_index.sort_index(inplace=True)

        # 计算5日移动平均（假设240分钟/天）
        df_index['ma5'] = df_index['close'].rolling(window=5 * 240, min_periods=1).mean()

    return df_index


class TradingCost:
    """交易成本计算类"""

    def __init__(self, commission_rate=0.0003, stamp_duty=0.001, slippage=0.0002):
        self.commission_rate = commission_rate  # 佣金费率
        self.stamp_duty = stamp_duty  # 印花税（卖出时收取）
        self.slippage = slippage  # 滑点成本

    def calculate_buy_cost(self, price, volume):
        """计算买入成本"""
        commission = price * volume * self.commission_rate
        slippage_cost = price * volume * self.slippage
        return price * volume + commission + slippage_cost

    def calculate_sell_cost(self, price, volume):
        """计算卖出成本"""
        commission = price * volume * self.commission_rate
        stamp_duty_cost = price * volume * self.stamp_duty
        slippage_cost = price * volume * self.slippage
        return price * volume - commission - stamp_duty_cost - slippage_cost


class TPlus1Backtester:
    """考虑T+1机制的分钟级回测器"""

    def __init__(self, trading_cost):
        self.trading_cost = trading_cost
        self.portfolio_history = []

    def backtest_stock(self, code, datetime_index, opens, highs, lows, closes, volumes, sh_index_ma5):
        """分钟级回测，考虑T+1机制和交易成本"""
        min_len = min(len(datetime_index), len(opens), len(highs), len(lows), len(closes), len(volumes))
        if min_len == 0:
            return None, None, None, None, None, []

        datetime_index = datetime_index[:min_len]
        opens = opens[:min_len]
        highs = highs[:min_len]
        lows = lows[:min_len]
        closes = closes[:min_len]
        volumes = volumes[:min_len]

        # 处理日期时间格式
        try:
            datetime_index_parsed = pd.to_datetime(datetime_index, format='%Y-%m-%d %H:%M:%S')
        except:
            datetime_index_parsed = pd.to_datetime(datetime_index, errors='coerce')

        df = pd.DataFrame({
            'datetime': datetime_index_parsed,
            'open': opens, 'high': highs, 'low': lows, 'close': closes, 'volume': volumes
        })
        df = df.dropna(subset=['datetime'])
        df.set_index('datetime', inplace=True)
        df.sort_index(inplace=True)

        if df.empty or len(df) < 30:
            return None, None, None, None, None, []

        # 计算技术指标（分钟级）- 修复列名问题
        windows = [5, 10, 20]  # 5日、10日、20日
        minutes_per_day = 240  # 假设每天240分钟

        for w in windows:
            window_minutes = w * minutes_per_day
            col_name = f'ma{w}d'  # 使用更清晰的列名，如 ma5d, ma10d, ma20d
            df[col_name] = df['close'].rolling(window=window_minutes, min_periods=1).mean()

            vol_col_name = f'vol_ma{w}d'
            df[vol_col_name] = df['volume'].rolling(window=window_minutes, min_periods=1).mean()

        # 初始化变量
        position = 0  # 持仓状态
        cost_price = 0  # 持仓成本
        buy_datetime = None  # 买入时间（用于T+1检查）
        cash = 1000000  # 初始资金
        shares = 0  # 持股数量

        signals = []
        portfolio_values = []
        trade_log = []

        for i in range(1, len(df)):
            current_dt = df.index[i]
            current_price = df['close'].iloc[i]
            current_open = df['open'].iloc[i]

            # 更新组合价值
            if position == 1:
                portfolio_value = cash + shares * current_price
            else:
                portfolio_value = cash

            portfolio_values.append(portfolio_value)

            # 获取技术指标 - 修复列名引用
            ma5 = df['ma5d'].iloc[i] if 'ma5d' in df.columns and not pd.isna(df['ma5d'].iloc[i]) else current_price
            ma10 = df['ma10d'].iloc[i] if 'ma10d' in df.columns and not pd.isna(df['ma10d'].iloc[i]) else current_price

            # T+1检查：只有买入后下一个交易日才能卖出
            can_sell = False
            if position == 1 and buy_datetime:
                # 检查是否已经过了一个交易日
                current_date = current_dt.date()
                buy_date = buy_datetime.date()
                if current_date > buy_date:
                    can_sell = True

            # 简单的双均线策略示例
            buy_signal = (ma5 > ma10) and (position == 0)
            sell_signal = (ma5 < ma10) and (position == 1) and can_sell

            # 执行交易
            if buy_signal and position == 0:
                # 买入
                shares_to_buy = cash // (
                            current_price * (1 + self.trading_cost.commission_rate + self.trading_cost.slippage))
                if shares_to_buy > 0:
                    cost = self.trading_cost.calculate_buy_cost(current_price, shares_to_buy)
                    cash -= cost
                    shares = shares_to_buy
                    position = 1
                    cost_price = current_price
                    buy_datetime = current_dt

                    trade_log.append({
                        'datetime': current_dt,
                        'action': 'BUY',
                        'price': current_price,
                        'shares': shares,
                        'cost': cost,
                        'cash_after': cash,
                        'reason': '均线金叉'
                    })

            elif sell_signal and position == 1:
                # 卖出
                proceeds = self.trading_cost.calculate_sell_cost(current_price, shares)
                cash += proceeds
                position = 0
                shares = 0
                buy_datetime = None

                trade_log.append({
                    'datetime': current_dt,
                    'action': 'SELL',
                    'price': current_price,
                    'shares': shares,
                    'proceeds': proceeds,
                    'cash_after': cash,
                    'reason': '均线死叉'
                })

            signals.append(position)

        # 计算收益率
        if len(portfolio_values) > 0:
            portfolio_series = pd.Series(portfolio_values, index=df.index[1:])
            returns = portfolio_series.pct_change().fillna(0)
            cumulative_returns = (1 + returns).cumprod()
            total_return = cumulative_returns.iloc[-1] - 1 if len(cumulative_returns) > 0 else 0

            # 计算最大回撤
            peak = cumulative_returns.expanding().max()
            drawdown = (peak - cumulative_returns) / peak
            max_drawdown = drawdown.max()
        else:
            returns = pd.Series([0], index=df.index[:1])
            cumulative_returns = pd.Series([1], index=df.index[:1])
            total_return = 0
            max_drawdown = 0

        signals_series = pd.Series(signals, index=df.index[1:])

        return signals_series, returns, cumulative_returns, total_return, max_drawdown, trade_log


def save_individual_stock_minute(code, df, signals, returns, cumulative_returns, trade_log, output_dir):
    """保存分钟级回测结果"""
    try:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{code}_minute_{timestamp}.xlsx"
        filepath = os.path.join(output_dir, filename)

        with pd.ExcelWriter(filepath, engine='xlsxwriter') as writer:
            # 行情数据
            df.to_excel(writer, sheet_name='行情数据', index=True, float_format="%.4f")

            # 信号数据
            signal_df = pd.DataFrame({
                '收盘价': df['close'],
                '交易信号': [0] + signals.tolist() if len(signals) > 0 else [0] * len(df)
            })
            signal_df.to_excel(writer, sheet_name='交易信号', index=True)

            # 收益数据
            if len(returns) > 0:
                returns_df = pd.DataFrame({
                    '收益率': returns,
                    '累计收益率': cumulative_returns
                })
                returns_df.to_excel(writer, sheet_name='收益数据', index=True)

            # 交易日志
            if trade_log:
                log_df = pd.DataFrame(trade_log)
                log_df.to_excel(writer, sheet_name='交易日志', index=False)

            # 策略分析
            if len(cumulative_returns) > 0:
                max_dd = (cumulative_returns.expanding().max() - cumulative_returns).max()
            else:
                max_dd = 0

            analysis_data = {
                '指标': ['总收益率', '最大回撤', '交易次数', '胜率'],
                '数值': [
                    cumulative_returns.iloc[-1] - 1 if len(cumulative_returns) > 0 else 0,
                    max_dd,
                    len(trade_log),
                    len([t for t in trade_log if
                         t['action'] == 'SELL' and t.get('proceeds', 0) > t.get('cost', 0)]) / max(1, len([t for t in
                                                                                                           trade_log if
                                                                                                           t[
                                                                                                               'action'] == 'SELL']))
                ]
            }
            analysis_df = pd.DataFrame(analysis_data)
            analysis_df.to_excel(writer, sheet_name='策略分析', index=False)

        return True
    except Exception as e:
        print(f"保存失败 {code}: {str(e)}")
        return False


def process_batch_results(batch_results, all_results, portfolio_returns_all, processed_count):
    """处理批次结果并更新总体统计"""
    for code, result in batch_results.items():
        all_results[code] = result['stats']

        # 更新组合收益
        returns = result['returns']
        if len(portfolio_returns_all) == 0:
            portfolio_returns_all = returns
        else:
            # 对齐索引并计算平均收益
            aligned_returns = returns.reindex(
                portfolio_returns_all.index.union(returns.index)
            ).fillna(0)
            aligned_portfolio = portfolio_returns_all.reindex(
                portfolio_returns_all.index.union(returns.index)
            ).fillna(0)

            portfolio_returns_all = (aligned_portfolio * processed_count + aligned_returns) / (processed_count + 1)

    return all_results, portfolio_returns_all


if __name__ == '__main__':
    start_time = time.time()
    config = {
        'start_date': '2024-05-06',
        'end_date': '2025-09-30',
        'data_dir': 'D:/tool/dataset/quant_data',
        'stock_pool_file': 'D:/tool/dataset/stock_pools.json',
        'output_dir': 'D:/tool/dataset/backtest_results_minute',
        'backtest_summary': 'D:/tool/dataset/backtest_summary_minute',
        'exclude_codes': 'D:/tool/dataset/rma_exclude_pools.txt',
        'index_dir': 'D:/tool/dataset/index_data',
        'batch_size': 500  # 每批处理的股票数量
    }

    os.makedirs(config['output_dir'], exist_ok=True)
    os.makedirs(config['backtest_summary'], exist_ok=True)

    # 初始化组件
    data_loader = BatchDataLoader(config['data_dir'], config['batch_size'])
    trading_cost = TradingCost()
    backtester = TPlus1Backtester(trading_cost)

    # 读取股票池
    stfile = config['stock_pool_file']
    sc_dict = json.load(open(stfile))
    all_target_codes = list(sc_dict.keys())

    # 排除代码
    exclude_codes = []
    try:
        with open(config['exclude_codes'], 'r', encoding='utf-8') as f:
            for line in f:
                code = line.strip()
                if code:
                    exclude_codes.append(code)
    except:
        exclude_codes = []

    # 过滤股票代码
    target_codes = [code for code in all_target_codes if code not in exclude_codes
                    and not code.startswith(('688', '300', '301'))]

    print(f"总股票数量: {len(target_codes)}")
    print(f"分批大小: {config['batch_size']}")
    print(f"总批次数: {(len(target_codes) - 1) // config['batch_size'] + 1}")

    # 加载指数数据（只需一次）
    print("加载分钟级指数数据...")
    index_df = load_index_data_minute(config['index_dir'], config['start_date'], config['end_date'])
    print(f"指数数据加载完成，共 {len(index_df)} 条记录")

    # 分批处理
    all_results = {}
    portfolio_returns_all = pd.Series()
    processed_count = 0
    batch_number = 0

    for i in range(0, len(target_codes), config['batch_size']):
        batch_number += 1
        batch_codes = target_codes[i:i + config['batch_size']]
        print(f"\n处理批次 {batch_number}: 股票 {i + 1}-{i + len(batch_codes)}")

        # 加载当前批次数据
        batch_data, trading_dates = data_loader.load_batch_data(
            batch_codes, config['start_date'], config['end_date']
        )

        if not batch_data:
            print(f"批次 {batch_number} 无数据，跳过")
            continue

        batch_results = {}

        # 处理当前批次中的每只股票
        for code in batch_codes:
            if code not in batch_data or not batch_data[code]['datetime']:
                continue

            print(f"  回测股票 {code}...")

            # 进行分钟级回测
            signals, returns, cumulative_returns, total_return, max_drawdown, trade_log = backtester.backtest_stock(
                code,
                batch_data[code]['datetime'],
                batch_data[code]['open'],
                batch_data[code]['high'],
                batch_data[code]['low'],
                batch_data[code]['close'],
                batch_data[code]['volume'],
                index_df
            )

            if signals is not None:
                # 保存个股结果
                df_stock = pd.DataFrame({
                    'open': batch_data[code]['open'],
                    'high': batch_data[code]['high'],
                    'low': batch_data[code]['low'],
                    'close': batch_data[code]['close'],
                    'volume': batch_data[code]['volume']
                }, index=pd.to_datetime(batch_data[code]['datetime']))

                save_success = save_individual_stock_minute(
                    code, df_stock, signals, returns, cumulative_returns, trade_log, config['output_dir']
                )

                if save_success:
                    batch_results[code] = {
                        'stats': {
                            '收益率': total_return,
                            '最大回撤': max_drawdown,
                            '交易次数': len(trade_log),
                            '年化收益率': (1 + total_return) ** (252 * 240 / len(returns)) - 1 if len(
                                returns) > 0 else 0
                        },
                        'returns': returns
                    }
                    processed_count += 1
                    print(f"    ✓ 成功保存 {code}, 收益率: {total_return:.2%}")

        # 处理当前批次结果
        all_results, portfolio_returns_all = process_batch_results(
            batch_results, all_results, portfolio_returns_all, processed_count - len(batch_results)
        )

        # 释放当前批次内存
        del batch_data
        del batch_results

    # 计算最终组合表现
    if len(portfolio_returns_all) > 0:
        portfolio_cumulative = (1 + portfolio_returns_all).cumprod()
        portfolio_total_return = portfolio_cumulative.iloc[-1] - 1
        portfolio_peak = portfolio_cumulative.expanding().max()
        portfolio_drawdown = (portfolio_peak - portfolio_cumulative) / portfolio_peak
        portfolio_max_drawdown = portfolio_drawdown.max()

        print(f"\n最终组合表现:")
        print(f"总收益率: {portfolio_total_return:.2%}")
        print(f"最大回撤: {portfolio_max_drawdown:.2%}")
        print(f"成功处理股票数量: {processed_count}")
        print(f"总耗时: {time.time() - start_time:.2f}秒")

        # 保存最终结果
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_filename = f'{config["backtest_summary"]}/组合表现_{timestamp}.xlsx'

        with pd.ExcelWriter(summary_filename, engine='xlsxwriter') as writer:
            # 个股表现汇总
            if all_results:
                results_df = pd.DataFrame.from_dict(all_results, orient='index')
                results_df.reset_index(inplace=True)
                results_df.columns = ['股票代码', '收益率', '最大回撤', '交易次数', '年化收益率']
                results_df.to_excel(writer, sheet_name='个股表现', index=False)

            # 组合表现
            portfolio_df = pd.DataFrame({
                '收益率': portfolio_returns_all,
                '累计收益率': portfolio_cumulative
            })
            portfolio_df.to_excel(writer, sheet_name='组合收益', index=True)

            # 组合统计
            if len(portfolio_returns_all) > 0:
                sharpe_ratio = portfolio_returns_all.mean() / portfolio_returns_all.std() * np.sqrt(
                    252 * 240) if portfolio_returns_all.std() > 0 else 0
            else:
                sharpe_ratio = 0

            stats_df = pd.DataFrame({
                '指标': ['总收益率', '最大回撤', '年化收益率', '夏普比率', '处理股票数量'],
                '数值': [
                    portfolio_total_return,
                    portfolio_max_drawdown,
                    (1 + portfolio_total_return) ** (252 * 240 / len(portfolio_returns_all)) - 1 if len(
                        portfolio_returns_all) > 0 else 0,
                    sharpe_ratio,
                    processed_count
                ]
            })
            stats_df.to_excel(writer, sheet_name='组合统计', index=False)

        print(f"\n所有结果已保存到: {summary_filename}")
    else:
        print("没有有效的回测结果")

    print("分钟级回测完成!")