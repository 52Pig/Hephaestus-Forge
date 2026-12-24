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
此脚本测试昨日ma5超跌，今日ma5反攻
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

    stock_data = {code: {'dates': [], 'closes': [], 'volumes': [], 'highs': []} for code in target_codes}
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
                        if 'd' in stock_info and stock_info['d']:
                            # 计算日级别成交量（所有分钟成交量之和）
                            day_volume = sum(minute_data[5] for minute_data in stock_info['d'])
                            # 获取当日14：40的收盘价
                            last_minute_data = stock_info['d'][-1]
                            if len(stock_info['d']) > 21:
                                last_minute_data = stock_info['d'][-20]
                            close_price = last_minute_data[2]
                            # high_price = last_minute_data[3]
                            max_price = max(minute_data[3] for minute_data in stock_info['d'])

                            stock_data[code]['dates'].append(date_str)
                            stock_data[code]['closes'].append(close_price)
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
    # 计算MA5
    df_index = pd.DataFrame(index_data)
    df_index['date'] = pd.to_datetime(df_index['dates'])
    df_index.set_index('date', inplace=True)
    ##
    df_index['ma5'] = df_index['opens'].rolling(window=5, min_periods=1).mean()
    ## 16.9%	30.76%	2628.86
    # df_index['ma5'] = df_index['opens'].rolling(window=7, min_periods=1).mean()
    ##
    # df_index['ma5'] = df_index['opens'].rolling(window=10, min_periods=1).mean()
    ##
    # df_index['ma5'] = df_index['opens'].rolling(window=8, min_periods=1).mean()
    ##
    # df_index['ma5'] = df_index['opens'].rolling(window=6, min_periods=1).mean()

    return df_index

def backtest_stock(code, dates, closes, volumes, highs, global_trading_dates, sh_index_ma5):
    """对单个股票进行回测，返回策略信号、收益、累计收益和最大回撤"""
    # 确保所有数组长度一致
    min_len = min(len(dates), len(closes), len(volumes))
    dates = dates[:min_len]
    closes = closes[:min_len]
    volumes = volumes[:min_len]
    df = pd.DataFrame({'date': dates, 'close': closes, 'volume': volumes, 'high': highs})
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    df.sort_index(inplace=True)

    if df.empty:
        return None, None, None, None
    if len(df) < 30:
        return None, None, None, None
    # 使用全局交易日重新索引并填充
    df = df.reindex(global_trading_dates)
    # 确保上证指数数据与股票数据使用相同的日期索引
    # sh_index_ma5 = sh_index_ma5.reindex(global_trading_dates).ffill()
    # 仅对有效数据区域进行前向填充（从第一个有效日期开始）
    first_valid_idx = df['close'].first_valid_index()
    if first_valid_idx is not None:
        df.loc[first_valid_idx:, 'close'] = df.loc[first_valid_idx:, 'close'].ffill()
        df.loc[first_valid_idx:, 'high'] = df.loc[first_valid_idx:, 'high'].ffill()
    else:
        return None, None, None, None
    #     # 指数数据同样处理
    # valid_idx_idx = sh_index_ma5['ma5'].first_valid_index()
    # if valid_idx_idx:
    #     sh_index_ma5.loc[valid_idx_idx:, 'ma5'] = sh_index_ma5.loc[valid_idx_idx:, 'ma5'].ffill()

    # 计算移动平均时严格要求min_periods=窗口大小
    windows = [5, 10, 20, 30]
    for w in windows:
        df[f'ma{w}'] = df['close'].rolling(window=w, min_periods=w).mean()
        df[f'vol_ma{w}'] = df['volume'].rolling(window=w, min_periods=w).mean()

    # 信号生成时增加有效性检查
    position = [0] * len(df)
    cost_prices = np.full(len(df), np.nan)  # 存储持仓成本价
    trade_log = list()
    for i in range(1, len(df)):
        # 检查上证MA5数据是否有效
        current_date = df.index[i]
        trade_reason = "无操作"
        sh_ma5_current = None
        index_ma5_change = None

        # 检查MA5变化率
        if current_date in sh_index_ma5.index:
            sh_ma5_current = sh_index_ma5.loc[current_date, 'ma5']

            # 获取前一天的 MA5 值
            if i > 0:
                prev_date = df.index[i - 1]
                if prev_date in sh_index_ma5.index:
                    sh_ma5_prev = sh_index_ma5.loc[prev_date, 'ma5']
                else:
                    sh_ma5_prev = None
            # print(f"bt #2 current_date={current_date},cur_ma5={sh_ma5_current},prev_ma5={sh_ma5_prev}")

            if pd.notna(sh_ma5_current) and pd.notna(sh_ma5_prev):
                index_ma5_change = (sh_ma5_current - sh_ma5_prev) / sh_ma5_prev

        # 检查所有MA值是否有效
        valid = all(not pd.isna(df[f'ma{w}'].iloc[i]) and not pd.isna(df[f'ma{w}'].iloc[i - 1]) for w in windows)

        if not valid:
            position[i] = position[i - 1]
            # 同步更新成本价
            cost_prices[i] = cost_prices[i - 1] if position[i] == 1 else np.nan
            continue
        last6d_ma = {w: df[f'ma{w}'].iloc[i - 6] for w in windows}
        last5d_ma = {w: df[f'ma{w}'].iloc[i - 5] for w in windows}
        last4d_ma = {w: df[f'ma{w}'].iloc[i - 4] for w in windows}
        last3d_ma = {w: df[f'ma{w}'].iloc[i - 3] for w in windows}
        last2d_ma = {w: df[f'ma{w}'].iloc[i - 2] for w in windows}
        prev_ma = {w: df[f'ma{w}'].iloc[i - 1] for w in windows}
        curr_ma = {w: df[f'ma{w}'].iloc[i] for w in windows}

        # 买入条件：ma5从最小值转为非最小值
        prev_ma5_is_min = prev_ma[5] == min(prev_ma[5], prev_ma[10], prev_ma[20], prev_ma[30])
        curr_ma5_not_min = curr_ma[5] != min(curr_ma[5], curr_ma[10], curr_ma[20], curr_ma[30])

        ma5_rate =  (curr_ma[5] - prev_ma[5]) / prev_ma[5]
        ma10_rate = (curr_ma[10] - prev_ma[10]) / prev_ma[10]
        ma20_rate = (curr_ma[20] - prev_ma[20]) / prev_ma[20]
        ma30_rate = (curr_ma[30] - prev_ma[30]) / prev_ma[30]
        ## 8, 14
        # increase_status = ma5_rate >= 0.005 and ma10_rate > -0.01 and ma20_rate > -0.006 and ma30_rate > -0.009
        ## 11, 14
        # increase_status = curr_ma[5] > prev_ma[5] and ma10_rate > -0.01 and ma20_rate > -0.006 and ma30_rate > -0.009
        ## 44.7, 25.89
        # increase_status = ma5_rate >= 0.005 and ma10_rate > 0.003 and ma20_rate > 0.001 and ma30_rate > 0.0005
        ## -4.83%，24.1，1507.85
        # increase_status = ma5_rate >= 0.005 and ma10_rate > -0.01 and ma20_rate > 0.001 and ma30_rate > 0.0005

        ## 72.04%，18.67%
        # increase_status = ma5_rate >= 0.005 and ma10_rate > 0.003 and ma20_rate >= 0.001 and ma30_rate >= 0
        increase_status = ma5_rate >= 0.01
        index_increase_status = index_ma5_change > -0.005

        ## 今天成交量>最近5日平均成交量的1.5倍
        break_out_volume = False
        if i >= 5:
            # 获取过去5个交易日的成交量（包括当天）
            last_5d_volumes = df['volume'].iloc[i - 5:i]  # i-4到i（共5天）
            avg_volume_5d = np.mean(last_5d_volumes)
            ## 35.44%，30.18%，
            # break_out_volume = df['volume'].iloc[i] > avg_volume_5d * 1.5
            ## 39.7%，25.32%
            # break_out_volume = df['volume'].iloc[i] > avg_volume_5d * 1.2

        vol_prev_ma = {w: df[f'vol_ma{w}'].iloc[i - 1] for w in windows}
        vol_curr_ma = {w: df[f'vol_ma{w}'].iloc[i] for w in windows}
        vol_ma5_rate =  (vol_curr_ma[5] - vol_prev_ma[5]) / vol_prev_ma[5]
        vol_ma10_rate = (vol_curr_ma[10] - vol_prev_ma[10]) / vol_prev_ma[10]
        vol_ma20_rate = (vol_curr_ma[20] - vol_prev_ma[20]) / vol_prev_ma[20]
        vol_ma30_rate = (vol_curr_ma[30] - vol_prev_ma[30]) / vol_prev_ma[30]
        #
        # is_last_1d_zf = ( df['close'].iloc[i] - df['close'].iloc[i-1] ) / df['close'].iloc[i-1] <= 0.06
        # is_last_2d_zf = ( df['close'].iloc[i-1] - df['close'].iloc[i-2] ) / df['close'].iloc[i-2] <= 0.06
        # is_last_3d_zf = ( df['close'].iloc[i-2] - df['close'].iloc[i-3] ) / df['close'].iloc[i-3] <= 0.096
        # is_last_4d_zf = ( df['close'].iloc[i-3] - df['close'].iloc[i-4] ) / df['close'].iloc[i-4] <= 0.096
        # is_last_5d_zf = ( df['close'].iloc[i-4] - df['close'].iloc[i-5] ) / df['close'].iloc[i-5] <= 0.096


        is_last_1d_zf = ( df['close'].iloc[i] - df['close'].iloc[i-1] ) / df['close'].iloc[i-1] <= 0.03
        is_last_2d_zf = ( df['close'].iloc[i-1] - df['close'].iloc[i-2] ) / df['close'].iloc[i-2] <= 0.03
        is_last_3d_zf = ( df['close'].iloc[i-2] - df['close'].iloc[i-3] ) / df['close'].iloc[i-3] <= 0.03
        is_last_4d_zf = ( df['close'].iloc[i-3] - df['close'].iloc[i-4] ) / df['close'].iloc[i-4] <= 0.03
        is_last_5d_zf = ( df['close'].iloc[i-4] - df['close'].iloc[i-5] ) / df['close'].iloc[i-5] <= 0.09

        last_5d_k = (last5d_ma[5]-last6d_ma[5]) / last6d_ma[5]
        last_4d_k = (last4d_ma[5]-last5d_ma[5] ) / last5d_ma[5]
        last_3d_k = (last3d_ma[5]- last4d_ma[5]) / last4d_ma[5]
        last_2d_k = ( last2d_ma[5] - last3d_ma[5] ) / last3d_ma[5]
        last_1d_k = ( prev_ma[5] - last2d_ma[5] ) / last2d_ma[5]
        cur_k =  ( curr_ma[5] - prev_ma[5]) / curr_ma[5]

        # ma5_threshold = (curr_ma[5] - prev_ma[5]) / prev_ma[5] > 0.05
        # is_not_up_limit and is_up_limit_half_year:

        # ma5非最低
        # is_ma5_not_lowest = ma5 >= ma10 or ma5 >= ma20 or ma5 >= ma30
        # if increase_status and is_ma5_not_lowest:
#        buy_cond = index_ma5_change is not None and index_ma5_change > 0 and prev_ma5_is_min and curr_ma5_not_min and increase_status and break_out_volume and is_last_1d_zf and is_last_2d_zf and is_last_3d_zf and is_last_4d_zf and is_last_5d_zf
#         buy_cond = prev_ma5_is_min and curr_ma5_not_min and increase_status and break_out_volume and is_last_1d_zf and is_last_2d_zf and is_last_3d_zf and is_last_4d_zf and is_last_5d_zf

        # buy_cond = vol_ma5_rate > 0.8 and prev_ma5_is_min and curr_ma5_not_min and increase_status and is_last_1d_zf and is_last_2d_zf and is_last_3d_zf and is_last_4d_zf and is_last_5d_zf
        # buy_cond = increase_status and is_last_1d_zf and is_last_2d_zf and is_last_3d_zf and is_last_4d_zf and is_last_5d_zf
        ## 29.19%,17.52%,22818/2
        # buy_cond = last_1d_k < -0.005 and cur_k > 0.005
        ## 30.02%,17.5%,20134/2
        # buy_cond = last_2d_k < 0 and last_1d_k < -0.005 and cur_k > 0.005
        ##
        # buy_cond = last_3d_k < 0 and last_2d_k < 0 and last_1d_k < -0.005 and cur_k > 0.005
        # buy_cond = last_4d_k < 0 and last_3d_k < 0 and last_2d_k < 0 and last_1d_k < -0.005 and cur_k > 0.005

        #8.37,20.62
        # buy_cond = last_2d_k < -0.03 and last_1d_k < -0.03 and cur_k > 0.005
        #124.69,22.42%
        # buy_cond = last_2d_k < -0.03 and last_1d_k < -0.01 and cur_k > 0.005
        #
        # buy_cond = last_2d_k < -0.03 and last_1d_k < 0.01 and cur_k > 0.005
        buy_cond = last_2d_k < -0.03 and last_1d_k < -0.015 and cur_k > 0.005


        # 计算卖出条件（新增止损逻辑）
        stop_loss = False
        is_high = False
        if position[i-1] == 1 and not np.isnan(cost_prices[i-1]):
            current_price = df['close'].iloc[i]
            # if current_price <= cost_prices[i-1] * 0.97:  # 亏损3%触发
            if current_price <= cost_prices[i - 1] * 0.95:  # 亏损5%触发
                stop_loss = True
            ## 63.4%，22.67，成本价>20%以上，ma5_k < -0.2
            if current_price > cost_prices[i - 1] * 1.2:
                is_high = True
            ## 34.36,22.36,成本价>10%以上，ma5_k < -0.2
            # if current_price > cost_prices[i - 1] * 1.1:
            #     is_high = True
            ## 61.67%，22.67%
            # if current_price > cost_prices[i - 1] * 1.15:
            #     is_high = True
            ## 63.11%,22.67%
            # if current_price > cost_prices[i - 1] * 1.17:
            #     is_high = True
        not_increase_ma5 = (curr_ma[5] <= prev_ma[5])
        not_ma5_rate = (curr_ma[5] - prev_ma[5]) / prev_ma[5]
        price_change = (df['close'].iloc[i] - df['close'].iloc[i-1]) / df['close'].iloc[i-1]

        ## 今天curr_k = (ma5 - 昨日ma5)/昨日ma5
        ## 昨天last1d_k = (昨日ma5 - 前天ma5)/前天ma5
        ## (curr_k - last1d_k ) / last1d_k < -0.005
        curr_k = (curr_ma[5] -  prev_ma[5]) /  prev_ma[5]
        last1d_k = (prev_ma[5] - last2d_ma[5]) / last2d_ma[5]
        # is_high_sell = price_change > 0.08 and (curr_k - last1d_k) / (last1d_k+0.00001) < -0.6
        ## 28.94%,21.79%
        # is_high_sell = (curr_k - last1d_k) / (last1d_k+0.00001) < -0.6
        ma5_k = (curr_k - last1d_k) / (last1d_k + 0.00001)
        # print('[DEBUG]', df.index[i], df['close'].iloc[i], cost_prices[i], ma5_k, curr_k, last1d_k, curr_ma[5], prev_ma[5], last2d_ma[5])
        ## 31.65, 24.79.成本价>8%以上
        # is_high_sell = ma5_k < -0.6
        ## 63.4%，22.67，成本价>20%以上
        is_high_sell = ma5_k < -0.2

        ## 冲高回落
        is_high_to_low = False
        if (df['close'].iloc[i] - cost_prices[i - 1]) / cost_prices[i - 1] > 0.3 and df['close'].iloc[i] < df['high'].iloc[i] * 0.94:
            is_high_to_low = True


        # sell_cond = (stop_loss or not_increase_ma5 or
        #     ( price_change > 0.08 ) or
        #     ( price_change < -0.062))
        # if is_high:
        #     sell_cond = is_high_sell
        # else:
        # sell_cond = (stop_loss or not_increase_ma5 or
        #              (price_change > 0.08 and is_high_sell) or
        #              (price_change < -0.062))

        # sell_cond = (not_increase_ma5 or
        #              (price_change > 0.08) or
        #              (price_change < -0.062))


        ## 74.3%,19.08%,1586.16
        sell_cond = (not_increase_ma5 or
                     (price_change > 0.1) or
                     (is_high and is_high_sell) or
                     (price_change < -0.062))

        # sell_cond = (not_increase_ma5 or
        #              (price_change > 0.1) or
        #              (is_high and is_high_sell) or
        #              (price_change < -0.062) or
        #              is_high_to_low )

        # sell_cond = (not_increase_ma5 or
        #              (price_change > 0.1) or
        #              (is_high and is_high_sell) or
        #              (price_change < -0.062) or
        #              index_ma5_change < -0.03)

        if position[i - 1] == 0 and buy_cond:
            position[i] = 1
            cost_prices[i] = df['close'].iloc[i]
        elif position[i - 1] == 1 and sell_cond:
            position[i] = 0
            cost_prices[i] = np.nan
        else:
            position[i] = position[i - 1]
            cost_prices[i] = cost_prices[i - 1] if position[i] == 1 else np.nan


    df['signal'] = pd.Series(position, index=df.index).astype(bool)

    # 计算收益（保持不变）
    df['returns'] = df['close'].pct_change()
    df['strategy_returns'] = df['signal'].shift(1) * df['returns']
    df['cumulative_returns'] = (1 + df['strategy_returns'].fillna(0)).cumprod()

    # with pd.option_context(
    #         'display.max_rows', None,  # 显示所有行
    #         'display.max_columns', None,  # 显示所有列
    #         'display.width', 1000,  # 控制台宽度
    #         'display.max_colwidth', 20,  # 列内容最大宽度
    #         'display.float_format', '{:.2f}'.format  # 数值格式化
    # ):
    #     print(df)

    # 计算最大回撤（保持不变）
    peak = df['cumulative_returns'].expanding().max()
    drawdown = (peak - df['cumulative_returns']) / peak
    df["drawdown"] = drawdown
    max_drawdown = drawdown.max()

    # 将日志添加到DataFrame
    if trade_log:
        try:
            # 确保所有日志条目都有6个元素
            log_dates = [log[0] for log in trade_log]
            log_reasons = [log[5] for log in trade_log]
            log_series = pd.Series(log_reasons, index=pd.to_datetime(log_dates), name='trade_reason')
            df = df.join(log_series)
        except Exception as e:
            print(f"创建交易原因列时出错: {str(e)}")
            # 打印有问题的日志条目
            for i, log in enumerate(trade_log):
                if len(log) < 6:
                    print(f"日志条目 {i}: 长度={len(log)}, 内容={log}")
            # 只添加日期和原因（简化处理）
            log_dates = [log[0] for log in trade_log if len(log) >= 1]
            log_reasons = [log[5] if len(log) >= 6 else "未知原因" for log in trade_log]
            log_series = pd.Series(log_reasons, index=pd.to_datetime(log_dates), name='trade_reason')
            df = df.join(log_series)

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
        # 'end_date':'2024-12-30',
        'start_date': '2024-05-06',
        # 'end_date':'2025-06-27',
        'end_date':'2025-07-25',
        'data_dir': 'D:/tool/dataset/quant_data',
        'stock_pool_file': 'D:/tool/dataset/stock_pools.json',
        'output_dir': 'D:/tool/dataset/backtest_results',
        'backtest_summary': 'D:/tool/dataset/backtest_summary',
        'exclude_codes': 'D:/tool/dataset/rma_exclude_pools.txt',
        'index_dir': 'D:/tool/dataset/index_data',
    }
    os.makedirs(config['output_dir'], exist_ok=True)
    os.makedirs(config['backtest_summary'], exist_ok=True)

    ## 加载需要移除的股票
    exclude_codes = list()
    for i, line in enumerate(open(config['exclude_codes'])):
        a = line.rstrip('\r\n')
        if len(a) == 0:
            continue
        exclude_codes.append(a)


    # 读取股票池
    stfile = 'D:/tool/dataset/stock_pools.json'
    sc_dict = json.load(open(stfile))
    target_codes = list(sc_dict.keys())
    # target_codes = ['000926', '688037', '600188', '603229', '001331', '002962']
    # target_codes = ['002600', '002626', '601601', '688365', '002805']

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
        # if code != "688661":
        #     continue
        ## 排除科创板
        # if code.startswith("688"):
        #     continue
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
        if not dates or len(dates) < 30:
            print(f"跳过 {code}，数据不足")
            continue

        # 传入全局交易日数据
        signal, strategy_returns, total_return, max_drawdown, df, trade_log = backtest_stock(code, dates, closes, volumes, highs, global_trading_dates, index_df)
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
    signals_df = pd.concat(signals_data, axis=1)
    returns_data = {code: s.reindex(all_dates, fill_value=0.0) for code, s in returns_dict.items()}
    returns_df = pd.concat(returns_data, axis=1)

    # 计算组合收益（保持不变）
    print("Calculating portfolio returns...")
    portfolio_returns = pd.Series(0.0, index=all_dates)

    for i in range(1, len(all_dates)):
        current_date = all_dates[i]
        prev_date = all_dates[i - 1]

        positions = signals_df.loc[prev_date]
        holding_codes = positions[positions].index
        n = len(holding_codes)

        if n == 0:
            continue

        daily_returns = returns_df.loc[current_date, holding_codes].mean()
        portfolio_returns.iloc[i] = daily_returns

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

    # 新增：准备每日持仓统计数据
    daily_positions = pd.DataFrame({
        '日期': list(daily_position_count.keys()),
        '持仓数量': list(daily_position_count.values())
    })

    # 新增：计算持仓数量统计指标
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
            '指标': ['总收益率', '最大回撤', '交易天数', '策略容量(万元)', '平均冲击成本(%)'],
            '值': [total_return, max_drawdown, len(global_trading_dates), total_capacity, avg_impact_cost]
        })
    else:
        portfolio_perf = pd.DataFrame({
            '指标': ['总收益率', '最大回撤', '交易天数'],
            '值': [total_return, max_drawdown, len(global_trading_dates)]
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

            # 2. 新增：保存每日持仓数量
            daily_positions.to_excel(
                writer,
                sheet_name='每日持仓数量',
                index=False
            )

            # 3. 新增：保存持仓数量统计
            stats_df = pd.DataFrame(list(position_stats.items()), columns=['指标', '值'])
            stats_df.to_excel(
                writer,
                sheet_name='持仓统计',
                index=False
            )

            # 4. 新增：保存组合表现
            portfolio_perf = pd.DataFrame({
                '指标': ['总收益率', '最大回撤', '交易天数'],
                '值': [total_return, max_drawdown, len(global_trading_dates)]
            })
            portfolio_perf.to_excel(
                writer,
                sheet_name='组合表现',
                index=False
            )

            # 新增：策略容量分析表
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

            # 新增：容量汇总统计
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