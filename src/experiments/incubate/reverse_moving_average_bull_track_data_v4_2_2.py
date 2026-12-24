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
        if f.startswith('hs_quant_base_') and f.endswith('.json') :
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

    stock_data = {code: {'dates': [], 'closes': [], 'highs': [], 'volumes': []} for code in target_codes}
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
                            high_price = stock_info['d'][-1][3]
                            volume_price = stock_info['d'][-1][5]
                            stock_data[code]['dates'].append(date_str)
                            stock_data[code]['closes'].append(close_price)
                            stock_data[code]['highs'].append(high_price)
                            stock_data[code]['volumes'].append(volume_price)
    return stock_data, trading_dates  # 返回股票数据和交易日列表

def backtest_stock(code, dates, closes, highs, volumes, global_trading_dates):
    """对单个股票进行回测，返回策略信号、收益、累计收益和最大回撤"""
    df = pd.DataFrame({'date': dates, 'close': closes, 'high': highs, 'volume': volumes})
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
        cols_to_ffill = ['close', 'high', 'volume']
        df.loc[first_valid_idx:, cols_to_ffill] = df.loc[first_valid_idx:, cols_to_ffill].ffill()
        # df.loc[first_valid_idx:, 'close'] = df.loc[first_valid_idx:, 'close'].ffill()
        # df.loc[first_valid_idx:, 'high'] = df.loc[first_valid_idx:, 'high'].ffill()
        # df.loc[first_valid_idx:, 'volume'] = df.loc[first_valid_idx:, 'volume'].ffill()
    else:
        return None, None, None, None

    # 计算移动平均时严格要求min_periods=窗口大小
    windows = [5, 10, 20, 30]
    for w in windows:
        df[f'ma{w}'] = df['close'].rolling(window=w, min_periods=w).mean()  # 关键修改

    # 信号生成时增加有效性检查
    position = [0] * len(df)
    cost_prices = np.full(len(df), np.nan)  # 存储持仓成本价
    dynamic_highs = np.full(len(df), np.nan)  # 新增最高价跟踪

    for i in range(1, len(df)):
        # 检查所有MA值是否有效
        valid = all(not pd.isna(df[f'ma{w}'].iloc[i]) and not pd.isna(df[f'ma{w}'].iloc[i - 1]) for w in windows)

        if not valid:
            position[i] = position[i - 1]
            dynamic_highs[i] = dynamic_highs[i - 1]
            # 同步更新成本价
            cost_prices[i] = cost_prices[i - 1] if position[i] == 1 else np.nan
            continue
        current_price = df['close'].iloc[i]
        prev_ma = {w: df[f'ma{w}'].iloc[i - 1] for w in windows}
        curr_ma = {w: df[f'ma{w}'].iloc[i] for w in windows}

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
        # buy_cond = prev_ma5_is_min and curr_ma5_not_min and is_last_1d_zf and is_last_2d_zf and is_last_3d_zf and is_last_4d_zf and is_last_5d_zf
        # buy_cond = prev_ma5_is_min and curr_ma5_not_min and increase_status and is_last_1d_zf and is_last_2d_zf and is_last_3d_zf and is_last_4d_zf and is_last_5d_zf

        buy_cond = prev_ma5_is_min and curr_ma5_not_min and increase_status and is_last_1d_zf and is_last_2d_zf and is_last_3d_zf and is_last_4d_zf and is_last_5d_zf

        # ======================卖出条件=================
        # 计算卖出条件（新增止损逻辑）
        stop_loss = False
        if position[i-1] == 1: # and not np.isnan(cost_prices[i-1]):
            # 动态更新最高价
            current_high = max(df['high'].iloc[i], dynamic_highs[i - 1])
            dynamic_highs[i] = current_high

            # 硬止损
            hard_stop = current_price <= cost_prices[i - 1] * 0.98
            trail_stop = current_price <= current_high * 0.97
            stop_loss = hard_stop or trail_stop
        else:
            dynamic_highs[i] = np.nan

            # # 动态追踪止损
            # current_price = df['close'].iloc[i]
            # if current_price <= cost_prices[i-1] * 0.97:  # 亏损3%触发
            #     stop_loss = True
        not_increase_ma5 = (curr_ma[5] <= prev_ma[5])
        not_ma5_rate = (curr_ma[5] - prev_ma[5]) / prev_ma[5]
        price_change = (df['close'].iloc[i] - df['close'].iloc[i-1]) / df['close'].iloc[i-1]
        # sell_cond = (stop_loss or not_increase_ma5 or
        #     ( price_change > 0.17 ) or
        #     ( price_change < -0.062))
        sell_cond = (stop_loss or not_increase_ma5 or
                     (price_change > 0.08) or
                     (price_change < -0.062))
        ## 更新仓位
        if position[i - 1] == 0 and buy_cond:
            position[i] = 1
            cost_prices[i] = current_price
            dynamic_highs[i] = current_price  # 初始化动态最高价
        elif position[i - 1] == 1:
            position[i] = 0 if sell_cond else 1
            cost_prices[i] = np.nan if sell_cond else cost_prices[i-1]
        else:
            position[i] = position[i - 1]

    # 将动态最高价写入DataFrame
    df['dynamic_high'] = dynamic_highs
    df['signal'] = position
    # df['signal'] = pd.Series(position, index=df.index).astype(bool)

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
        highs = stock_data[code]['highs']
        volumes = stock_data[code]['volumes']
        if not dates or len(dates) < 30:
            print(f"跳过 {code}，数据不足")
            continue

        # 传入全局交易日数据
        signal, strategy_returns, total_return, max_drawdown, df = backtest_stock(code, dates, closes, highs, volumes, global_trading_dates)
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
    # signals_data = {code: s.reindex(all_dates, fill_value=False) for code, s in signals_dict.items()}
    signals_data = {code: s.reindex(all_dates, fill_value=0.0) for code, s in signals_dict.items()}
    signals_df = pd.concat(signals_data, axis=1)
    returns_data = {code: s.reindex(all_dates, fill_value=0.0) for code, s in returns_dict.items()}
    returns_df = pd.concat(returns_data, axis=1)

    # 计算组合收益（保持不变）
    print("Calculating portfolio returns...")
    portfolio_returns = pd.Series(0.0, index=all_dates)
    MAX_HOLDINGS = 5
    for i in range(1, len(all_dates)):
        current_date = all_dates[i]
        prev_date = all_dates[i - 1]

        positions = signals_df.loc[prev_date]
        # candidate_codes = positions[positions].index.tolist()
        candidate_codes = positions[positions.astype(bool)].index.tolist()  # 修复布尔过滤

        if candidate_codes:
            # 获取排序指标数据
            sort_metrics = []
            for code in candidate_codes:
                # try:
                df_stock = df_dict[code]
                if prev_date < df_stock.index[0] or prev_date > df_stock.index[-1]:
                    continue
                # 获取最近有效数据
                valid_dates = df_stock.index[df_stock.index <= prev_date]
                if valid_dates.empty:
                    continue
                nearest_date = valid_dates[-1]
                prev_data = df_stock.loc[nearest_date]
                # prev_data = df_stock.loc[prev_date]

                # 安全获取关键数据
                current_price = prev_data.get('close', np.nan)
                dynamic_high = prev_data.get('dynamic_high', np.nan)
                returns = prev_data.get('returns', np.nan)
                if any(pd.isna([current_price, dynamic_high, returns])):
                    continue

                # 计算排序指标
                # 波动率计算
                vol_window = df_stock['close'].loc[:nearest_date]
                volatility = vol_window.pct_change().rolling(20).std().iloc[-1] if len(vol_window) >= 20 else np.nan

                # 止损空间计算
                stop_space = (current_price - dynamic_high * 0.97) / current_price if not pd.isna(
                    dynamic_high) else np.nan

                # Alpha计算
                alpha = returns - 0.0005  # 市场基准假设

                sort_metrics.append({
                    'code': code,
                    'volatility': volatility if not pd.isna(volatility) else 1e6,  # 无效值处理
                    'stop_space': stop_space if not pd.isna(stop_space) else -1e6,
                    'alpha': alpha if not pd.isna(alpha) else -1e6
                })

                # # 执行排序
                # if sort_metrics:
                #     df_sort = pd.DataFrame(sort_metrics)
                #     df_sort['rank'] = (
                #             df_sort['volatility'].rank(ascending=True, pct=True) * 0.4 +
                #             df_sort['stop_space'].rank(ascending=False, pct=True) * 0.3 +
                #             df_




                                # except Exception as e:
                #     print(f"跳过 {code}, 数据异常: {str(e)}")
                #     continue
            # 执行排序
            if sort_metrics:
                # 创建排序DataFrame
                df_sort = pd.DataFrame(sort_metrics)   #.set_index('code')

                # 多因子排序规则：
                # 1. 波动率升序（选择波动小的）
                # 2. 止损空间降序（选择安全边际高的）
                # 3. alpha降序（选择超额收益高的）
                df_sort['rank'] = (
                        df_sort['volatility'].rank(ascending=True, pct=True) * 0.4 +
                        df_sort['stop_space'].rank(ascending=False, pct=True) * 0.3 +
                        df_sort['alpha'].rank(ascending=False, pct=True) * 0.3
                )

                holding_codes = df_sort.nlargest(MAX_HOLDINGS, 'rank')['code'].tolist()
                # sorted_codes = df_sort.sort_values('rank', ascending=False).index.tolist()
                # holding_codes = sorted_codes[:MAX_HOLDINGS]
            else:
                holding_codes = []
                # ======== 排序逻辑结束 ========

            if holding_codes:
                daily_returns = returns_df.loc[current_date, holding_codes].dropna()   #.mean()
                if not daily_returns.empty:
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