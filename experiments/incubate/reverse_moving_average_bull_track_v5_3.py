# -*- coding: utf-8 -*-
import sys
import datetime
import os
import json
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from utils import utils

"""
此脚本测试昨日ma5超跌，今日反攻
修复内容：
1. 增加大盘多头排列过滤（MA5>MA20）
2. 止损线从-5%收紧至-3%
3. 增加移动止盈（盈利>10%后最高点回撤5%止盈）
4. 最大持仓天数由14天调整为10天
5. 增加当日大盘暴跌保护（上证跌幅<-2%清仓且不开新仓）
"""
def load_stock_data(data_dir, target_codes, start_date=None, end_date=None):
    """加载所有目标股票的收盘价数据"""
    # 转换起始日期和结束日期为date对象
    print(start_date, end_date)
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

    files = []
    for f in os.listdir(data_dir):
        if f.startswith('hs_quant_base_') and f.endswith('.json'):
            date_str = f.split('_')[3].split('.')[0]
            date = datetime.datetime.strptime(date_str, '%Y%m%d').date()
            files.append((date, os.path.join(data_dir, f)))
    files.sort(key=lambda x: x[0])

    # 根据日期范围过滤文件
    if start_date is not None or end_date is not None:
        files = [
            (date, path) for date, path in files
            if (start_date is None or date >= start_date) and
               (end_date is None or date <= end_date)
        ]
    print(f"files={files}")
    trading_dates = [date for date, _ in files]  # 提取回测区间内交易日

    stock_data = {code: {'dates': [], 'closes': [], 'volumes': [], 'highs': [], 'opens':[], 'opens42':[]} for code in target_codes}
    ind = 0
    for date, file_path in files:
        date_str = date.strftime('%Y-%m-%d')
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                ind += 1
                if ind % 50000 == 0:
                    print(f"processed data row_num = {ind}")
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except:
                    continue
                for code in data.keys():
                    if code in target_codes:
                        stock_info = data[code]
                        if code in [603709]:
                            continue
                        if 'd' in stock_info and stock_info['d']:
                            # 计算日级别成交量（所有分钟成交量之和）
                            day_volume = sum(minute_data[5] for minute_data in stock_info['d'][:-10])
                            # 获取当日14：50的收盘价
                            last_minute_data = stock_info['d'][-1]
                            if len(stock_info['d']) > 11:
                                last_minute_data = stock_info['d'][-10]
                            close_price = last_minute_data[2]
                            if close_price > 40:    ## 只做低价
                                continue
                            open_price = stock_info['d'][0][1]
                            if len(stock_info['d']) <= 13:
                                continue  # 分钟线不足，跳过该股当天
                            open42_price = stock_info['d'][13][1]
                            # high_price = last_minute_data[3]
                            max_price = max(minute_data[3] for minute_data in stock_info['d'])

                            stock_data[code]['dates'].append(date_str)
                            stock_data[code]['closes'].append(close_price)
                            stock_data[code]['opens'].append(open_price)
                            stock_data[code]['opens42'].append(open42_price)
                            stock_data[code]['highs'].append(max_price)
                            stock_data[code]['volumes'].append(day_volume)

    return stock_data, trading_dates  # 返回股票数据和交易日列表

def load_index_data(index_data_dir, start_date=None, end_date=None):
    """加载上证指数数据
    date, open, close, high, low, volume, amount, 振幅，涨跌幅，涨跌额，换手率
    """
    # 转换起始日期和结束日期为date对象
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

    # 根据日期范围过滤文件
    if start_date is not None or end_date is not None:
        index_files = [
            (date, path) for date, path in index_files
            if (start_date is None or date >= start_date) and
               (end_date is None or date <= end_date)
        ]

    index_data = {'dates': [], 'opens': []}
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
                # 上证指数代码为'sh000001'
                if '000001' in data:
                    index_info = data['000001']
                    if 'd' in index_info and index_info['d']:
                        # 获取开盘价（第一分钟的开盘价），9:33分的close
                        open_price = index_info['d'][2][2]
                        index_data['dates'].append(date_str)
                        index_data['opens'].append(open_price)

    df_index = pd.DataFrame(index_data)
    df_index['date'] = pd.to_datetime(df_index['dates'])
    df_index.set_index('date', inplace=True)

    # 计算 MA5
    df_index['ma5'] = df_index['opens'].rolling(window=5, min_periods=1).mean()

    # 将 opens 作为近似的收盘价（便于后续计算 MA20 等）
    df_index['close'] = df_index['opens']

    # 计算 MA20
    df_index['ma20'] = df_index['close'].rolling(window=20, min_periods=1).mean()

    # 计算当日涨跌幅（用于日内暴跌保护）
    df_index['daily_change'] = df_index['close'].pct_change()

    return df_index

def backtest_stock(code, dates, closes, volumes, highs, global_trading_dates, sh_index_ma5, opens, opens42, max_holding_days=None):
    """对单个股票进行回测，返回策略信号、收益、累计收益和最大回撤"""
    min_len = min(len(dates), len(closes), len(volumes))
    dates = dates[:min_len]
    closes = closes[:min_len]
    volumes = volumes[:min_len]
    opens = opens[:min_len]
    opens42 = opens42[:min_len]
    df = pd.DataFrame({'date': dates, 'close': closes, 'volume': volumes, 'high': highs, 'open': opens, 'open42': opens42})
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    df.sort_index(inplace=True)

    if df.empty:
        return None, None, None, None
    if len(df) < 30:
        return None, None, None, None
    df = df.reindex(global_trading_dates)

    first_valid_idx = df['close'].first_valid_index()
    if first_valid_idx is not None:
        df.loc[first_valid_idx:, 'close'] = df.loc[first_valid_idx:, 'close'].ffill()
        df.loc[first_valid_idx:, 'high'] = df.loc[first_valid_idx:, 'high'].ffill()
        df.loc[first_valid_idx:, 'open'] = df.loc[first_valid_idx:, 'open'].ffill()
        df.loc[first_valid_idx:, 'open42'] = df.loc[first_valid_idx:, 'open42'].ffill()
    else:
        return None, None, None, None

    # ---------- 准备滞后一天的上证指数数据（避免未来函数）----------
    index_data = sh_index_ma5.copy()
    if 'close' not in index_data.columns:
        if 'opens' in index_data.columns:
            index_data['close'] = index_data['opens']
        else:
            index_data['close'] = np.nan
    if 'ma20' not in index_data.columns:
        if 'close' in index_data.columns:
            index_data['ma20'] = index_data['close'].rolling(window=20, min_periods=1).mean()
        else:
            index_data['ma20'] = np.nan
    if 'ma5' not in index_data.columns:
        if 'close' in index_data.columns:
            index_data['ma5'] = index_data['close'].rolling(window=5, min_periods=1).mean()
        else:
            index_data['ma5'] = np.nan

    # 将所有指数数据向后平移一天（今日取到的是昨日数据）
    index_lag = index_data.shift(1)

    windows = [5, 10, 20, 30]
    for w in windows:
        df[f'ma{w}'] = df['close'].rolling(window=w, min_periods=w).mean()
        df[f'vol_ma{w}'] = df['volume'].rolling(window=w, min_periods=w).mean()

    position = [0] * len(df)
    cost_prices = np.full(len(df), np.nan)
    highest_since_entry = np.full(len(df), np.nan)  # 移动止盈最高价记录
    trade_log = list()

    for i in range(1, len(df)):
        current_date = df.index[i]

        # ---------- 基于昨日大盘数据判断是否允许开仓 ----------
        allow_buy = True
        if current_date in index_lag.index:
            row = index_lag.loc[current_date]
            yest_ma5 = row['ma5']
            yest_ma20 = row['ma20']
            yest_close = row['close']

            # 条件1：昨日收盘价 < MA20
            cond1 = pd.notna(yest_close) and pd.notna(yest_ma20) and (yest_close < yest_ma20)

            # 条件2：昨日 MA5 仍在下降（比前日下降超过 0.8%）
            cond2 = False
            if i >= 2:
                prev_date = df.index[i-1]   # 前一个交易日
                if prev_date in index_data.index:
                    prev_ma5 = index_data.loc[prev_date, 'ma5']
                    if pd.notna(yest_ma5) and pd.notna(prev_ma5) and prev_ma5 != 0:
                        change = (yest_ma5 - prev_ma5) / prev_ma5
                        if change < -0.008:
                            cond2 = True

            # 条件3：连续两日收盘价低于 MA20（强化弱势）
            cond3 = False
            if cond1 and i >= 2:
                prev_date = df.index[i-1]
                if prev_date in index_data.index:
                    prev_close = index_data.loc[prev_date, 'close']
                    prev_ma20 = index_data.loc[prev_date, 'ma20']
                    if pd.notna(prev_close) and pd.notna(prev_ma20) and (prev_close < prev_ma20):
                        cond3 = True

            # 【修复1】新增多头排列条件：要求昨日收盘价 > MA20 且 MA5 > MA20
            bull_align = (pd.notna(yest_close) and pd.notna(yest_ma20) and pd.notna(yest_ma5) and
                          yest_close > yest_ma20 and yest_ma5 > yest_ma20)
            if not bull_align:
                allow_buy = False

            if cond1 or cond2 or cond3:
                allow_buy = False

        # 【修复5】当日大盘暴跌保护（需要前一日指数数据，组合层面会重复判断，但个股层也增加防御）
        if i >= 1 and current_date in index_data.index:
            today_index_change = index_data.loc[current_date, 'daily_change']
            if pd.notna(today_index_change) and today_index_change < -0.02:
                allow_buy = False

        # 检查MA有效性
        valid = all(not pd.isna(df[f'ma{w}'].iloc[i]) and not pd.isna(df[f'ma{w}'].iloc[i - 1]) for w in windows)
        if not valid:
            position[i] = position[i - 1]
            cost_prices[i] = cost_prices[i - 1] if position[i] == 1 else np.nan
            highest_since_entry[i] = highest_since_entry[i - 1] if position[i] == 1 else np.nan
            continue

        last7d_ma = {w: df[f'ma{w}'].iloc[i - 7] for w in windows}
        last6d_ma = {w: df[f'ma{w}'].iloc[i - 6] for w in windows}
        last5d_ma = {w: df[f'ma{w}'].iloc[i - 5] for w in windows}
        last4d_ma = {w: df[f'ma{w}'].iloc[i - 4] for w in windows}
        last3d_ma = {w: df[f'ma{w}'].iloc[i - 3] for w in windows}
        last2d_ma = {w: df[f'ma{w}'].iloc[i - 2] for w in windows}
        prev_ma = {w: df[f'ma{w}'].iloc[i - 1] for w in windows}
        curr_ma = {w: df[f'ma{w}'].iloc[i] for w in windows}

        # ...（原有各变量计算不变，略去重复，但为保持完整性已包含在下文买入条件所需变量中）
        is_last_1d_zf = ( df['close'].iloc[i] - df['close'].iloc[i-1] ) / df['close'].iloc[i-1]
        is_last_2d_zf = ( df['close'].iloc[i-1] - df['close'].iloc[i-2] ) / df['close'].iloc[i-2]
        is_last_3d_zf = ( df['close'].iloc[i-2] - df['close'].iloc[i-3] ) / df['close'].iloc[i-3]
        is_last_4d_zf = ( df['close'].iloc[i-3] - df['close'].iloc[i-4] ) / df['close'].iloc[i-4]
        is_last_5d_zf = ( df['close'].iloc[i-4] - df['close'].iloc[i-5] ) / df['close'].iloc[i-5]
        is_last_6d_zf = (df['close'].iloc[i - 5] - df['close'].iloc[i - 6]) / df['close'].iloc[i - 6]
        is_last_7d_zf = (df['close'].iloc[i - 6] - df['close'].iloc[i - 7]) / df['close'].iloc[i - 7]

        is_last_3d_7d_zf = (df['close'].iloc[i - 2] - df['close'].iloc[i-9]) / df['close'].iloc[i-9]
        last_3d_7d_max_close = df['close'].iloc[i - 9: i - 7].max()
        is_last_3d_7d_zf_opt = (df['close'].iloc[i - 2] - last_3d_7d_max_close) / last_3d_7d_max_close

        last_1d_today_open_zd = df['close'].iloc[i-1] - df['open'].iloc[i-1]
        today_open_zd = df['close'].iloc[i] - df['open'].iloc[i]
        last_3d_open_zf = (df['close'].iloc[i - 2] - df['open'].iloc[i - 2])

        # 原始买入条件 + 大盘过滤 + MA5止跌 + 日内振幅过滤
        buy_cond = (
            is_last_3d_zf < 0.002 and last_3d_open_zf < 0
            and is_last_3d_7d_zf_opt < -0.05
            and 0 <= last_1d_today_open_zd and 0 <= today_open_zd
            and -0.0056 <= is_last_2d_zf < 0.06 and -0.0056 <= is_last_1d_zf < 0.06
            and df['volume'].iloc[i - 2] < df['volume'].iloc[i] < df['volume'].iloc[i - 1]
            and df['close'].iloc[i] > df['open'].iloc[i - 2]
            and allow_buy
            and (curr_ma[5] >= prev_ma[5] or (curr_ma[5] - prev_ma[5]) / prev_ma[5] > -0.005)
            and (df['high'].iloc[i] - df['open'].iloc[i]) / df['open'].iloc[i] < 0.05
        )

        # 卖出相关计算
        stop_loss = False
        is_high = False
        trailing_stop = False  # 【修复3】移动止盈标记

        if position[i-1] == 1 and not np.isnan(cost_prices[i-1]):
            current_price = df['close'].iloc[i]
            # 【修复2】止损改为 -3%
            if current_price <= cost_prices[i - 1] * 0.97:
                stop_loss = True
            if current_price > cost_prices[i - 1] * 1.2:
                is_high = True

            # 【修复3】移动止盈：盈利超过10%后，从最高点回撤5%止盈
            if not np.isnan(highest_since_entry[i-1]):
                highest = max(highest_since_entry[i-1], df['high'].iloc[i])
            else:
                highest = max(cost_prices[i-1], df['high'].iloc[i])
            profit_from_entry = (highest - cost_prices[i-1]) / cost_prices[i-1]
            if profit_from_entry > 0.10:
                if current_price <= highest * 0.95:
                    trailing_stop = True
            highest_since_entry[i] = highest
        else:
            highest_since_entry[i] = np.nan

        price_change = (df['close'].iloc[i] - df['close'].iloc[i-1]) / df['close'].iloc[i-1]
        open42_price_change = (df['open42'].iloc[i] - df['close'].iloc[i-1]) / df['close'].iloc[i-1]

        curr_k = (curr_ma[5] - prev_ma[5]) / prev_ma[5]
        last1d_k = (prev_ma[5] - last2d_ma[5]) / last2d_ma[5]
        ma5_k = (curr_k - last1d_k) / (last1d_k + 0.00001)
        is_high_sell = ma5_k < -0.2

        is_high_to_low = False
        if not np.isnan(cost_prices[i-1]) and (df['close'].iloc[i] - cost_prices[i - 1]) / cost_prices[i - 1] > 0.3 and df['close'].iloc[i] < df['high'].iloc[i] * 0.94:
            is_high_to_low = True

        sell_cond = (
            (df['close'].iloc[i] - df['open'].iloc[i]) / df['open'].iloc[i] < -0.06 or
            (is_high and is_high_sell) or
            (open42_price_change < 0.02) or
            is_high_to_low or
            stop_loss or
            trailing_stop  # 【修复3】加入移动止盈
        )

        # 【修复4】最大持仓天数调整为10
        if max_holding_days is not None and position[i-1] == 1:
            hold_days = 0
            j = i - 1
            while j >= 0 and position[j] == 1:
                hold_days += 1
                j -= 1
            if hold_days >= max_holding_days:
                sell_cond = True

        if position[i - 1] == 0 and buy_cond:
            position[i] = 1
            cost_prices[i] = df['close'].iloc[i]
            highest_since_entry[i] = df['close'].iloc[i]  # 初始化移动止盈最高价
        elif position[i - 1] == 1 and sell_cond:
            position[i] = 0
            cost_prices[i] = np.nan
            highest_since_entry[i] = np.nan
        else:
            position[i] = position[i - 1]
            cost_prices[i] = cost_prices[i - 1] if position[i] == 1 else np.nan
            highest_since_entry[i] = highest_since_entry[i - 1] if position[i] == 1 else np.nan

    df['signal'] = pd.Series(position, index=df.index).astype(bool)
    df['returns'] = df['close'].pct_change()
    df['strategy_returns'] = df['signal'].shift(1) * df['returns']
    df['cumulative_returns'] = (1 + df['strategy_returns'].fillna(0)).cumprod()

    peak = df['cumulative_returns'].expanding().max()
    drawdown = (peak - df['cumulative_returns']) / peak
    df["drawdown"] = drawdown
    max_drawdown = drawdown.max()

    if trade_log:
        try:
            log_dates = [log[0] for log in trade_log]
            log_reasons = [log[5] for log in trade_log]
            log_series = pd.Series(log_reasons, index=pd.to_datetime(log_dates), name='trade_reason')
            df = df.join(log_series)
        except:
            pass

    return df['signal'], df['strategy_returns'], df['cumulative_returns'].iloc[-1] - 1, max_drawdown, df, trade_log

def save_individual_stock(code, df, output_dir):
    """保存单个股票数据到独立Excel文件"""
    try:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{code}_{timestamp}.xlsx"
        filepath = os.path.join(output_dir, filename)

        with pd.ExcelWriter(filepath, engine='xlsxwriter') as writer:
            # 原始数据表
            df.to_excel(
                writer,
                sheet_name='行情数据',
                index=True,
                float_format="%.4f"
            )

            # 信号明细表
            signal_df = pd.DataFrame({
                '日期': df.index,
                '收盘价': df['close'],
                '交易信号': df['signal'].astype(int)
            })
            signal_df.to_excel(
                writer,
                sheet_name='交易信号',
                index=False
            )

            # 添加基础分析
            analysis_df = pd.DataFrame({
                '指标': ['总收益率', '最大回撤', '交易次数'],
                '数值': [
                    df['cumulative_returns'].iloc[-1] - 1,
                    df['drawdown'].max(),
                    df['signal'].diff().abs().sum()
                ]
            })
            analysis_df.to_excel(
                writer,
                sheet_name='策略分析',
                index=False
            )

            # 新增交易日志表
            if 'trade_reason' in df.columns:
                log_df = pd.DataFrame({
                    '日期': df.index,
                    '收盘价': df['close'],
                    '交易信号': df['signal'].astype(int),
                    '交易原因': df['trade_reason']
                })
                log_df.to_excel(writer, sheet_name='交易日志', index=False)

        return True
    except Exception as e:
        print(f"保存失败 {code}: {str(e)}")
        return False


def calculate_strategy_capacity(df_dict, trading_dates):
    """计算策略容量"""
    capacity_results = {
        '股票代码': [],
        '日均成交量(万)': [],
        '建议最大持仓量(万)': [],
        '冲击成本估算(%)': [],
        '持仓占比(%)': []
    }

    # 计算市场总成交量
    market_volume = {}
    for date in trading_dates:
        date_str = date.strftime('%Y-%m-%d')
        market_volume[date_str] = 0
        for code, df in df_dict.items():
            # 确保索引是字符串格式
            df.index = df.index.astype(str)
            if 'volume' in df.columns:
                market_volume[date_str] += df.loc[date_str, 'volume']

    # 计算每只股票的容量指标
    for code, df in df_dict.items():
        if 'volume' not in df.columns or df.empty:
            continue
        # 确保索引是字符串格式
        df.index = df.index.astype(str)
        # 计算日均成交量
        avg_volume = df['volume'].mean()

        # 建议最大持仓量（日均成交量的5%）
        max_position_volume = avg_volume * 0.05

        # 估算冲击成本（简化模型）
        # 经验公式：冲击成本与交易量成反比
        avg_price = df['close'].mean()
        impact_cost = min(0.5, max(0.05, 0.1 * (1 / (avg_volume / 10000) ** 0.5)))  # 经验公式

        # 计算平均持仓占比
        if 'signal' in df.columns:
            holding_ratios = []
            for date in df.index:
                if df.loc[date, 'signal'] and date in market_volume:
                    if market_volume[date] > 0:
                        ratio = df.loc[date, 'volume'] / market_volume[date]
                        holding_ratios.append(ratio)
            avg_holding_ratio = np.mean(holding_ratios) * 100 if holding_ratios else 0
        else:
            avg_holding_ratio = 0

        capacity_results['股票代码'].append(code)
        capacity_results['日均成交量(万)'].append(avg_volume / 10000)
        capacity_results['建议最大持仓量(万)'].append(max_position_volume / 10000)
        capacity_results['冲击成本估算(%)'].append(impact_cost * 100)
        capacity_results['持仓占比(%)'].append(avg_holding_ratio)

    return pd.DataFrame(capacity_results)


if __name__ == '__main__':
    start_time = time.time()
    config = {
        # 'start_date':'2024-05-06',
        # 'end_date':'2026-04-30',

        'start_date': '2017-01-03',
        'end_date': '2024-12-31',
        # 'data_dir': 'D:/tool/dataset/quant_data',
        'data_dir': 'D:/tool/dataset/source_data/all_backtest_data',
        'stock_pool_file': 'D:/tool/dataset/stock_pools.json',
        'output_dir': 'D:/tool/dataset/backtest_results',
        'backtest_summary': 'D:/tool/dataset/backtest_summary',
        'exclude_codes': 'D:/tool/dataset/rma_exclude_pools.txt',
        'index_dir': 'D:/tool/dataset/index_data',
        'max_holding_days': 10,  # 修改为10天
        'max_positions': 10,  # 最大同时持仓股票数量（None为不限制）
    }
    os.makedirs(config['output_dir'], exist_ok=True)
    os.makedirs(config['backtest_summary'], exist_ok=True)
    max_holding_days = config.get('max_holding_days', None)
    max_positions = config.get('max_positions', None)
    ## 加载需要移除的股票
    exclude_codes = list()
    for i, line in enumerate(open(config['exclude_codes'])):
        a = line.rstrip('\r\n')
        if len(a) == 0:
            continue
        exclude_codes.append(a)


    # 读取股票池
    stfile = 'D:/tool/dataset/stock_pools.json'
    sc_dict = json.load(open(stfile, encoding="utf8"))
    target_codes = list(sc_dict.keys())
    # target_codes = ['000926', '688037', '600188', '603229', '001331', '002962']
    # target_codes = ['002600', '002626', '601601', '688365', '002805']

    # 构建流通市值映射（单位：元），缺失或无效值视为极大，排到最后
    market_cap_dict = {}
    for code in target_codes:
        if code in sc_dict and 'FloatVolume' in sc_dict[code]:
            try:
                market_cap_dict[code] = float(sc_dict[code]['FloatVolume'])
            except (ValueError, TypeError):
                market_cap_dict[code] = float('inf')
        else:
            market_cap_dict[code] = float('inf')


    # 加载数据
    # data_dir = '../artifacts/logs/quant_data'
    print("Loading stock data...")
    stock_data, trading_dates = load_stock_data(config['data_dir'], target_codes, config['start_date'], config['end_date'])  # 获取交易日列表
    print(f"Load stock data size={len(stock_data)},trading_dates={trading_dates}")

    # 将交易日转换为DatetimeIndex
    global_trading_dates = pd.to_datetime([d.strftime('%Y-%m-%d') for d in trading_dates])
    print("Loading index data...")
    index_df = load_index_data(config['index_dir'], config['start_date'], config['end_date'])  # 获取交易日列表
    print(f"Load index data size={len(index_df)}")
    if not index_df.empty:
        # 重新索引以匹配全局交易日
        index_df = index_df.reindex(global_trading_dates).ffill()
    else:
        # 创建一个空 DataFrame 避免后续错误
        index_df = pd.DataFrame(columns=['ma5'], index=global_trading_dates)

    # 存储各股票结果
    individual_results = {}
    signals_dict = {}
    returns_dict = {}
    df_dict = {}  # 新增：存储每个股票的DataFrame
    processed_count = 0
    # 跟踪每日持仓数量
    daily_position_count = {date: 0 for date in global_trading_dates}


    print("Backtesting individual stocks...")
    for code in target_codes:
        # if not code.startswith("002127"):
        #     continue
        ## 排除科创板
        if code.startswith("688"):
            continue
        ## 排除创业板
        if code.startswith("300") or code.startswith('301'):
            continue
        ## 排除科创板回测中效果差的内容
        # if code in exclude_codes:
        #     continue

        print(f"Processing {code}...")
        dates = stock_data[code]['dates']
        closes = stock_data[code]['closes']
        volumes = stock_data[code]['volumes']
        highs = stock_data[code]['highs']
        opens = stock_data[code]['opens']
        opens42 = stock_data[code]['opens42']
        if not dates or len(dates) < 30:
            print(f"跳过 {code}，数据不足")
            continue

        # 传入全局交易日数据
        signal, strategy_returns, total_return, max_drawdown, df, trade_log = backtest_stock(code, dates, closes, volumes, highs, global_trading_dates, index_df, opens, opens42, max_holding_days)
        if signal is None:
            continue

        # 保存个股数据
        save_success = save_individual_stock(code, df, config['output_dir'])
        if save_success:
            processed_count += 1

            individual_results[code] = {
                '收益率': total_return,
                '最大回撤': max_drawdown,
                '交易次数': df['signal'].diff().abs().sum(),
                '年化收益率': (1 + total_return) ** (252 / len(df)) - 1 if len(df) > 0 else 0,
                '胜率': (df['strategy_returns'] > 0).mean() if not df.empty else 0
            }

            # 更新每日持仓数量统计
            for date, pos in zip(df.index, df['signal']):
                if pos:
                    if date in daily_position_count:
                        daily_position_count[date] += 1
                    else:
                        daily_position_count[date] = 1

            print(f"→ 成功保存，收益率: {total_return:.2%},processed_count={processed_count},total_size={len(stock_data)}")

        # individual_results[code] = {
        #     'return': total_return,
        #     'max_drawdown': max_drawdown
        # }
        signals_dict[code] = signal
        returns_dict[code] = strategy_returns
        df_dict[code] = df

    if not individual_results:
        print("没有有效股票数据")
        sys.exit()

    # 对齐所有时间序列（使用全局交易日）
    print("Aligning time series...")
    all_dates = global_trading_dates  # 直接使用全局交易日

    # 构建统一数据框
    print("Building unified dataframe...")
    signals_data = {code: s.reindex(all_dates, fill_value=False) for code, s in signals_dict.items()}
    signals_df = pd.concat(signals_data, axis=1)   #原始信号表
    returns_data = {code: s.reindex(all_dates, fill_value=0.0) for code, s in returns_dict.items()}
    returns_df = pd.concat(returns_data, axis=1)

    # 计算组合收益（保持不变）
    print("Calculating portfolio returns...")
    portfolio_returns = pd.Series(0.0, index=all_dates)
    raw_signals_df = pd.concat(signals_data, axis=1)  # 原始信号表

    # 创建执行后的信号表（初始全部为False）
    executed_signals_df = raw_signals_df.copy() * False

    # 每日持仓集合
    current_holdings = set()


    for i, date in enumerate(all_dates):
        # ========== 大盘环境清仓/空仓判断 ==========
        market_risk = False
        if i >= 1:
            prev_date = all_dates[i - 1]
            if prev_date in index_df.index:
                # 条件：昨日收盘价低于 MA20，且 MA5 连续下降
                if (index_df.loc[prev_date, 'close'] < index_df.loc[prev_date, 'ma20']) or \
                        (prev_date in index_df.index and i >= 2 and
                         (index_df.loc[prev_date, 'ma5'] - index_df.loc[all_dates[i - 2], 'ma5']) / index_df.loc[
                             all_dates[i - 2], 'ma5'] < -0.008):
                    market_risk = True

        if market_risk:
            current_holdings.clear()
            raw_signals_df.loc[date, :] = False
        # ========== 大盘风险防御结束 ==========

        if index_df.loc[date, 'close'] < index_df.loc[date, 'ma20'] * 0.98:  # 跌破2%以上视为弱势
                    market_risk = True

        # 【修复5】增加当日大盘暴跌清仓/不开仓
        if date in index_df.index:
            today_change = index_df.loc[date, 'daily_change']
            if pd.notna(today_change) and today_change < -0.02:
                market_risk = True

        if market_risk:
            # 全部清仓
            current_holdings.clear()
            # 当日所有原始买入信号强制设为False（避免开仓）
            raw_signals_df.loc[date, :] = False
        # ========== 大盘风险处理结束 ==========




        # 卖出处理：前一日的持仓中，若当日原始信号为False，则卖出
        to_remove = set()
        for code in current_holdings:
            if not raw_signals_df.loc[date, code]:
                to_remove.add(code)
        current_holdings -= to_remove

        # 买入处理：当日原始信号为True且尚未持仓的股票，作为买入候选
        buy_candidates = []
        for code in raw_signals_df.columns:
            if raw_signals_df.loc[date, code] and code not in current_holdings:
                buy_candidates.append(code)

        # 应用最大持仓限制
        if max_positions is not None and len(current_holdings) < max_positions:
            slots = max_positions - len(current_holdings)
            if len(buy_candidates) > slots:
                # 按流通市值从小到大排序，市值越小越优先买入
                buy_candidates.sort(key=lambda x: market_cap_dict.get(x, float('inf')))
                buy_candidates = buy_candidates[:slots]
            for code in buy_candidates:
                current_holdings.add(code)
        elif max_positions is None:
            # 无限制，全部买入
            for code in buy_candidates:
                current_holdings.add(code)
        # 若已达上限，则忽略所有买入信号

        # 记录当日的实际持仓
        for code in current_holdings:
            executed_signals_df.loc[date, code] = True






    # ---------- 使用执行后的信号计算组合收益 ----------
    daily_position_count = {date: 0 for date in all_dates}
    portfolio_returns = pd.Series(0.0, index=all_dates)
    for i in range(1, len(all_dates)):
        current_date = all_dates[i]
        prev_date = all_dates[i - 1]

        # 使用执行后的信号
        positions = executed_signals_df.loc[prev_date]
        holding_codes = positions[positions].index
        n = len(holding_codes)

        if n == 0:
            continue
        daily_returns = returns_df = pd.concat(returns_dict, axis=1).reindex(all_dates, fill_value=0.0)
        daily_return = daily_returns.loc[current_date, holding_codes].mean()
        portfolio_returns.iloc[i] = daily_return

        # 更新每日持仓统计
        for code in holding_codes:
            daily_position_count[current_date] += 1
        # daily_returns = returns_df.loc[current_date, holding_codes].mean()
        # portfolio_returns.iloc[i] = daily_returns

    # 计算累计收益和最大回撤（保持不变）
    cumulative_returns = (1 + portfolio_returns).cumprod()
    peak = cumulative_returns.expanding().max()
    drawdown = (peak - cumulative_returns) / peak
    max_drawdown = drawdown.max()
    total_return = cumulative_returns.iloc[-1] - 1

    print("\n组合表现:")
    print(f"总收益率: {total_return:.2%}")
    print(f"最大回撤: {max_drawdown:.2%}")
    print(f"耗时: {time.time() - start_time:.2f}秒")

    # 准备每日持仓统计数据
    daily_positions = pd.DataFrame({
        '日期': list(daily_position_count.keys()),
        '持仓数量': list(daily_position_count.values())
    })

    # 计算持仓数量统计指标
    position_stats = {
        '平均持仓数量': daily_positions['持仓数量'].mean(),
        '最大持仓数量': daily_positions['持仓数量'].max(),
        '最小持仓数量': daily_positions['持仓数量'].min(),
        '持仓数量标准差': daily_positions['持仓数量'].std()
    }



    # 输出结果
    # # ========== 新增部分：保存个股表现到Excel ==========
    # print("\n正在保存个股表现到Excel...")
    # # 将字典转换为DataFrame
    # df_results = pd.DataFrame.from_dict(individual_results, orient='index')
    # df_results.reset_index(inplace=True)
    # df_results.columns = ['股票代码', '收益率', '最大回撤']
    #

    print("\n计算策略容量...")
    capacity_df = calculate_strategy_capacity(df_dict, global_trading_dates)

    # 计算总体容量指标
    if not capacity_df.empty:
        # 计算策略整体容量（保守估计）
        min_position = capacity_df['建议最大持仓量(万)'].min()
        total_capacity = min_position * len(capacity_df) * 0.8  # 考虑分散持仓

        # 平均冲击成本
        avg_impact_cost = capacity_df['冲击成本估算(%)'].mean()

        # 添加到组合表现
        portfolio_perf = pd.DataFrame({
            '指标': ['总收益率', '最大回撤', '交易天数', '最大持仓限制', '持仓天数限制', '策略容量(万元)', '平均冲击成本(%)'],
            '值': [total_return, max_drawdown, len(global_trading_dates), max_positions if max_positions else '无', max_holding_days if max_holding_days else '无', total_capacity, avg_impact_cost]
        })
    else:
        portfolio_perf = pd.DataFrame({
            '指标': ['总收益率', '最大回撤', '交易天数'],
            '值': [total_return, max_drawdown, max_positions if max_positions else '无', max_holding_days if max_holding_days else '无', len(global_trading_dates)]
        })

    # # 添加时间戳防止覆盖
    if df_dict:
        # 合并两个保存操作为单个文件
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f'{config["backtest_summary"]}/个股表现_{timestamp}.xlsx'

        # 使用xlsxwriter引擎（需提前安装：pip install xlsxwriter）
        with pd.ExcelWriter(output_filename, engine='xlsxwriter') as writer:
            # 1. 保存汇总统计（优化：禁用索引和标题格式）
            df_results = pd.DataFrame.from_dict(individual_results, orient='index')
            df_results.reset_index(inplace=True)
            df_results.columns = ['股票代码', '收益率', '最大回撤', '交易次数', '年化收益率', '胜率']
            df_results.to_excel(
                writer,
                sheet_name='汇总统计',
                index=False,  # 不保存行索引
                header=True,
                float_format="%.4f"  # 限制小数位数
            )

            # 2. 保存每日持仓数量
            daily_positions.to_excel(
                writer,
                sheet_name='每日持仓数量',
                index=False
            )

            # 3. 保存持仓数量统计
            stats_df = pd.DataFrame(list(position_stats.items()), columns=['指标', '值'])
            stats_df.to_excel(
                writer,
                sheet_name='持仓统计',
                index=False
            )

            # 4. 保存组合表现
            portfolio_perf = pd.DataFrame({
                '指标': ['总收益率', '最大回撤', '交易天数'],
                '值': [total_return, max_drawdown, len(global_trading_dates)]
            })
            portfolio_perf.to_excel(
                writer,
                sheet_name='组合表现',
                index=False
            )

            # 策略容量分析表
            if not capacity_df.empty:
                capacity_df.to_excel(
                    writer,
                    sheet_name='策略容量分析',
                    index=False,
                    float_format="%.2f"
                )

            # 组合表现表（已更新容量指标）
            portfolio_perf.to_excel(
                writer,
                sheet_name='组合表现',
                index=False
            )

            # 容量汇总统计
            if not capacity_df.empty:
                capacity_stats = pd.DataFrame({
                    '指标': ['最小单股容量(万)', '最大单股容量(万)', '平均单股容量(万)', '总策略容量(万)'],
                    '值': [
                        capacity_df['建议最大持仓量(万)'].min(),
                        capacity_df['建议最大持仓量(万)'].max(),
                        capacity_df['建议最大持仓量(万)'].mean(),
                        total_capacity
                    ]
                })
                capacity_stats.to_excel(
                    writer,
                    sheet_name='容量汇总',
                    index=False
                )


        print(f"\n所有数据已保存到 {output_filename} (耗时: {time.time() - start_time:.2f}秒)")
    # df_results.to_excel(filename, index=False, float_format="%.4f")  # 保留4位小数
    # print(f"已保存到文件: {os.path.abspath(filename)}")





    # 可视化
    cumulative_returns.plot(title='Portfolio Cumulative Returns')
    plt.show()