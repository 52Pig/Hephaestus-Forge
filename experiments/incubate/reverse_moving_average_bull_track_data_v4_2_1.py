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

    stock_data = {code: {'dates': [], 'closes': [], 'volumes': []} for code in target_codes}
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
                            close_price = stock_info['d'][-1][2]
                            volume = stock_info['d'][-1][5]
                            stock_data[code]['dates'].append(date_str)
                            stock_data[code]['closes'].append(close_price)
                            stock_data[code]['volumes'].append(volume)
    return stock_data, trading_dates  # 返回股票数据和交易日列表

def backtest_stock(code, dates, closes, volumes, global_trading_dates):
    """对单个股票进行回测，返回策略信号、收益、累计收益和最大回撤"""
    df = pd.DataFrame({'date': dates, 'close': closes, 'volume': volumes})
    df['date'] = pd.to_datetime(df['date'])
    df.set_index('date', inplace=True)
    df.sort_index(inplace=True)

    if df.empty:
        return None, None, None, None
    if len(df) < 30:
        return None, None, None, None
    # 使用全局交易日重新索引并填充
    df = df.reindex(global_trading_dates)
    # 仅对有效数据区域进行前向填充（从第一个有效日期开始）
    first_valid_idx = df['close'].first_valid_index()
    if first_valid_idx is not None:
        df.loc[first_valid_idx:, 'close'] = df.loc[first_valid_idx:, 'close'].ffill()
    else:
        return None, None, None, None

    # 计算移动平均时严格要求min_periods=窗口大小
    windows = [5, 10, 20, 30]
    for w in windows:
        df[f'ma{w}'] = df['close'].rolling(window=w, min_periods=w).mean()  # 关键修改

    # 信号生成时增加有效性检查
    position = [0] * len(df)
    cost_prices = np.full(len(df), np.nan)  # 存储持仓成本价

    for i in range(1, len(df)):
        # 检查所有MA值是否有效
        valid = all(not pd.isna(df[f'ma{w}'].iloc[i]) and not pd.isna(df[f'ma{w}'].iloc[i - 1]) for w in windows)

        if not valid:
            position[i] = position[i - 1]
            # 同步更新成本价
            cost_prices[i] = cost_prices[i - 1] if position[i] == 1 else np.nan
            continue
        prev_ma = {w: df[f'ma{w}'].iloc[i - 1] for w in windows}
        curr_ma = {w: df[f'ma{w}'].iloc[i] for w in windows}

        # 计算成交量条件
        volume_cond = False
        if i >= 3:  # 确保有前3日数据
            prev_3d_avg_volume = df['volume'].iloc[i - 3:i].mean()
            current_volume = df['volume'].iloc[i]
            volume_cond = current_volume > prev_3d_avg_volume


        # 买入条件：ma5从最小值转为非最小值
        prev_ma5_is_min = prev_ma[5] == min(prev_ma[5], prev_ma[10], prev_ma[20], prev_ma[30])
        curr_ma5_not_min = curr_ma[5] != min(curr_ma[5], curr_ma[10], curr_ma[20], curr_ma[30])

        ma5_rate =  (curr_ma[5] - prev_ma[5]) / prev_ma[5]
        ma10_rate = (curr_ma[10] - prev_ma[10]) / prev_ma[10]
        ma20_rate = (curr_ma[20] - prev_ma[20]) / prev_ma[20]
        ma30_rate = (curr_ma[30] - prev_ma[30]) / prev_ma[30]

        # increase_status = ma5_rate >= 0.005 and ma10_rate > -0.01 and ma20_rate > -0.006 and ma30_rate > -0.009
        increase_status = ma5_rate >= 0.005 and ma10_rate > 0.003 and ma20_rate > 0.001 and ma30_rate > 0.0005
        # increase_status = curr_ma[5] > prev_ma[5] and ma10_rate > -0.01 and ma20_rate > -0.006 and ma30_rate > -0.009

        # increase_status = ma5_rate + ma10_rate + ma20_rate + ma30_rate > 0.005

        is_last_1d_zf = ( df['close'].iloc[i] - df['close'].iloc[i-1] ) / df['close'].iloc[i-1] <= 0.06
        is_last_2d_zf = ( df['close'].iloc[i-1] - df['close'].iloc[i-2] ) / df['close'].iloc[i-2] <= 0.06
        is_last_3d_zf = ( df['close'].iloc[i-2] - df['close'].iloc[i-3] ) / df['close'].iloc[i-3] <= 0.096
        is_last_4d_zf = ( df['close'].iloc[i-3] - df['close'].iloc[i-4] ) / df['close'].iloc[i-4] <= 0.096
        is_last_5d_zf = ( df['close'].iloc[i-4] - df['close'].iloc[i-5] ) / df['close'].iloc[i-5] <= 0.096

        # ma5_threshold = (curr_ma[5] - prev_ma[5]) / prev_ma[5] > 0.05
        # is_not_up_limit and is_up_limit_half_year:

        # ma5非最低
        # is_ma5_not_lowest = ma5 >= ma10 or ma5 >= ma20 or ma5 >= ma30
        # if increase_status and is_ma5_not_lowest:
        # buy_cond = prev_ma5_is_min and curr_ma5_not_min and increase_status and is_last_1d_zf and is_last_2d_zf and is_last_3d_zf and is_last_4d_zf and is_last_5d_zf
        buy_cond = prev_ma5_is_min and curr_ma5_not_min and increase_status and is_last_1d_zf and is_last_2d_zf and is_last_3d_zf and is_last_4d_zf and is_last_5d_zf and volume_cond


        # buy_cond = prev_ma5_is_min and curr_ma5_not_min and is_last_1d_zf and is_last_2d_zf and is_last_3d_zf and is_last_4d_zf and is_last_5d_zf


        # 计算卖出条件（新增止损逻辑）
        stop_loss = False
        if position[i-1] == 1 and not np.isnan(cost_prices[i-1]):
            current_price = df['close'].iloc[i]
            if current_price <= cost_prices[i-1] * 0.97:  # 亏损3%触发
                stop_loss = True
        not_increase_ma5 = (curr_ma[5] <= prev_ma[5])
        not_ma5_rate = (curr_ma[5] - prev_ma[5]) / prev_ma[5]
        price_change = (df['close'].iloc[i] - df['close'].iloc[i-1]) / df['close'].iloc[i-1]
        # sell_cond = (stop_loss or not_increase_ma5 or
        #     ( price_change > 0.17 ) or
        #     ( price_change < -0.062))
        sell_cond = (stop_loss or not_increase_ma5 or
                     (price_change > 0.08) or
                     (price_change < -0.062))

        if position[i - 1] == 0 and buy_cond:
            position[i] = 1
        elif position[i - 1] == 1 and sell_cond:
            position[i] = 0
        else:
            position[i] = position[i - 1]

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

    return df['signal'], df['strategy_returns'], df['cumulative_returns'].iloc[-1] - 1, max_drawdown, df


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

        return True
    except Exception as e:
        print(f"保存失败 {code}: {str(e)}")
        return False

if __name__ == '__main__':
    start_time = time.time()
    config = {
        'start_date':'2024-05-06',
        'end_date':'2025-04-30',
        'data_dir': 'F:/tools/dataset/quant_data',
        'stock_pool_file': '../dataset/stock_pools.json',
        'output_dir': 'F:/tools/dataset/backtest_results',
        'backtest_summary': 'F:/tools/dataset/backtest_summary'
    }
    os.makedirs(config['output_dir'], exist_ok=True)
    # 读取股票池
    stfile = '../dataset/stock_pools.json'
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

    # 存储各股票结果
    individual_results = {}
    signals_dict = {}
    returns_dict = {}
    df_dict = {}  # 新增：存储每个股票的DataFrame
    processed_count = 0

    print("Backtesting individual stocks...")
    for code in target_codes:
        print(f"Processing {code}...")
        dates = stock_data[code]['dates']
        closes = stock_data[code]['closes']
        volumes = stock_data[code]['volumes']
        if not dates or len(dates) < 30:
            print(f"跳过 {code}，数据不足")
            continue

        # 传入全局交易日数据
        signal, strategy_returns, total_return, max_drawdown, df = backtest_stock(code, dates, closes, volumes, global_trading_dates)
        if signal is None:
            continue

        # 保存个股数据
        save_success = save_individual_stock(code, df, config['output_dir'])
        if save_success:
            processed_count += 1
            individual_results[code] = {
                '收益率': total_return,
                '最大回撤': max_drawdown,
                '交易次数': df['signal'].diff().abs().sum()
            }
            print(f"→ 成功保存，收益率: {total_return:.2%},processed_count={processed_count},total_size={len(stock_data)}")







        individual_results[code] = {
            'return': total_return,
            'max_drawdown': max_drawdown
        }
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


    # 输出结果
    # # ========== 新增部分：保存个股表现到Excel ==========
    # print("\n正在保存个股表现到Excel...")
    # # 将字典转换为DataFrame
    # df_results = pd.DataFrame.from_dict(individual_results, orient='index')
    # df_results.reset_index(inplace=True)
    # df_results.columns = ['股票代码', '收益率', '最大回撤']
    #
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
            df_results.columns = ['股票代码', '收益率', '最大回撤']
            df_results.to_excel(
                writer,
                sheet_name='汇总统计',
                index=False,  # 不保存行索引
                header=True,
                float_format="%.4f"  # 限制小数位数
            )



    #     print(f"\n所有数据已保存到 {output_filename} (耗时: {time.time() - start_time:.2f}秒)")
    # df_results.to_excel(filename, index=False, float_format="%.4f")  # 保留4位小数
    # print(f"已保存到文件: {os.path.abspath(filename)}")





    # 可视化
    cumulative_returns.plot(title='Portfolio Cumulative Returns')
    plt.show()