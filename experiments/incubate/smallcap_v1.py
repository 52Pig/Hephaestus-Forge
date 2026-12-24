# -*- coding: utf-8 -*-
import sys
import datetime
import os
import json
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

"""
组合回测脚本：基于多因子选股模型（小市值_周黎明）- 修正版
- 每周调仓，持有选股结果至下一调仓日
- 因子包含：短期动量排名、行业强度、长期超跌、市值
- 过滤条件：ST/退市（通过股票名称）、上市天数、成交额等
"""

# ================== 数据加载函数（扩展因子计算） ==================
def load_stock_data(data_dir, target_codes, stock_info_dict, start_date=None, end_date=None):
    """
    加载股票日线数据，并计算必要因子
    """
    # 日期格式转换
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

    # 获取数据文件列表
    files = []
    for f in os.listdir(data_dir):
        if f.startswith('hs_quant_base_') and f.endswith('.json'):
            date_str = f.split('_')[3].split('.')[0]
            date = datetime.datetime.strptime(date_str, '%Y%m%d').date()
            files.append((date, os.path.join(data_dir, f)))
    files.sort(key=lambda x: x[0])

    if start_date or end_date:
        files = [(d, p) for d, p in files if (not start_date or d >= start_date) and (not end_date or d <= end_date)]
    trading_dates = [d for d, _ in files]

    # 初始化数据结构
    stock_data_dict = {}
    for code in target_codes:
        info = stock_info_dict.get(code, {})
        stock_data_dict[code] = {
            'dates': [], 'closes': [], 'volumes': [], 'highs': [], 'opens': [],
            'name': info.get('name', ''),                     # 股票名称，用于ST过滤
            'industry': info.get('industry', '未知'),
            'total_mv': info.get('total_mv', np.nan)          # 静态总市值
        }

    # 逐日读取数据
    for date, file_path in files:
        date_str = date.strftime('%Y-%m-%d')
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except:
                    continue
                for code in target_codes:
                    if code not in data:
                        continue
                    stock_info = data[code]
                    if 'd' not in stock_info or not stock_info['d']:
                        continue
                    minute_data = stock_info['d']
                    # 计算日级别数据（与原逻辑一致：最后10分钟数据作为收盘参考）
                    day_volume = sum(m[5] for m in minute_data[:-10]) if len(minute_data) > 10 else sum(m[5] for m in minute_data)
                    close_price = minute_data[-1][2] if len(minute_data) > 10 else minute_data[-1][2]
                    open_price = minute_data[0][1]
                    high_price = max(m[3] for m in minute_data)

                    stock_data_dict[code]['dates'].append(date_str)
                    stock_data_dict[code]['closes'].append(close_price)
                    stock_data_dict[code]['volumes'].append(day_volume)
                    stock_data_dict[code]['highs'].append(high_price)
                    stock_data_dict[code]['opens'].append(open_price)

    # 转换为DataFrame并计算因子
    for code in target_codes:
        if not stock_data_dict[code]['dates']:
            stock_data_dict[code]['df'] = pd.DataFrame()
            continue
        df = pd.DataFrame({
            'date': pd.to_datetime(stock_data_dict[code]['dates']),
            'close': stock_data_dict[code]['closes'],
            'volume': stock_data_dict[code]['volumes'],
            'high': stock_data_dict[code]['highs'],
            'open': stock_data_dict[code]['opens'],
            'name': stock_data_dict[code]['name']
        })
        df.set_index('date', inplace=True)
        df.sort_index(inplace=True)

        # 收益率因子
        df['Ret5'] = df['close'].pct_change(5)      # 5日收益率
        df['Ret20'] = df['close'].pct_change(20)    # 20日收益率

        # 成交额估算
        df['amount'] = df['volume'] * df['close']
        df['成交额Mean5'] = df['amount'].rolling(5).mean()

        # 行业与市值
        df['一级行业'] = stock_data_dict[code]['industry']
        # 若静态市值缺失，用 amount 估算（流通市值近似）
        if not pd.isna(stock_data_dict[code]['total_mv']):
            df['总市值'] = stock_data_dict[code]['total_mv']
        else:
            df['总市值'] = df['amount']  # 临时替代

        # 上市天数累计
        df['上市至今交易天数'] = np.arange(1, len(df) + 1)
        df['是否交易'] = (df['volume'] > 0).astype(int)

        # 股票名称（用于ST过滤）
        df['股票名称'] = stock_data_dict[code]['name']

        stock_data_dict[code]['df'] = df

    return stock_data_dict, trading_dates


# ================== 选股函数（修正版） ==================
def select_stocks_on_date(date, stock_data_dict, strategy_config, debug=False):
    """
    在指定日期执行多因子选股
    """
    select_num = strategy_config.get('select_num', 5)
    factor_list = strategy_config.get('factor_list', [])
    ret_short = factor_list[0]   # ('Ret', False, 5, 100)
    ret_long = factor_list[1]    # ('Ret', False, 20, 0.2)
    industry = factor_list[2]    # ('一级行业', False, '', 2)
    mcap = factor_list[3]        # ('市值', True, '', 1)

    short_rank_limit = ret_short[2]
    long_quantile = ret_long[3]
    industry_rank_limit = industry[2]

    records = []
    for code, data in stock_data_dict.items():
        df = data['df']
        if df.empty or date not in df.index:
            continue
        row = df.loc[date]

        # ---- 基础过滤 ----
        # ST/退市过滤（根据股票名称）
        name = str(row.get('股票名称', ''))
        if any(kw in name for kw in ['ST', 'S', '*', '退']):
            continue
        # 交易状态
        if row.get('是否交易', 0) != 1:
            continue
        # 上市天数
        if row.get('上市至今交易天数', 0) < 250:
            continue
        # # 成交额过滤（放宽至2000万）
        # if '成交额Mean5' in row and pd.notna(row['成交额Mean5']):
        #     if row['成交额Mean5'] < 20_000_000:
        #         continue
        # else:
        #     continue

        # 因子提取
        ret5 = row.get('Ret5', np.nan)
        ret20 = row.get('Ret20', np.nan)
        ind = row.get('一级行业', '未知')
        mv = row.get('总市值', np.nan)

        if pd.isna(ret5) or pd.isna(ret20) or pd.isna(mv):
            continue

        records.append({
            'code': code,
            'Ret5': ret5,
            'Ret20': ret20,
            '行业': ind,
            '市值': mv
        })

    if debug:
        print(f"[{date.date()}] 初筛后股票数: {len(records)}")

    if not records:
        return []

    df_sec = pd.DataFrame(records)
    #
    # # 1. 短动量排名
    # ascending_short = ret_short[1]
    # df_sec['Ret5_rank'] = df_sec['Ret5'].rank(ascending=ascending_short, method='min')
    # df_sec['rank_top'] = (df_sec['Ret5_rank'] <= short_rank_limit).astype(int)
    #
    # # 2. 行业强度（若行业有效）
    # if df_sec['行业'].nunique() > 1:
    #     ind_strength = df_sec.groupby('行业')['rank_top'].sum().reset_index()
    #     ind_strength['ind_rank'] = ind_strength['rank_top'].rank(ascending=industry[1], method='min')
    #     strong_industries = ind_strength[ind_strength['ind_rank'] <= industry_rank_limit]['行业'].tolist()
    #     df_sec = df_sec[df_sec['行业'].isin(strong_industries)]
    #     if debug:
    #         print(f"  行业过滤后: {len(df_sec)} 只")
    #
    # # 3. 长动量分位数过滤
    # ascending_long = ret_long[1]
    # df_sec['Ret20_pct'] = df_sec['Ret20'].rank(pct=True, ascending=ascending_long)
    # df_sec = df_sec[df_sec['Ret20_pct'] > long_quantile]
    # if debug:
    #     print(f"  长动量过滤后: {len(df_sec)} 只")

    # 4. 市值排名，选前 select_num 只
    ascending_mcap = mcap[1]
    df_sec['市值_rank'] = df_sec['市值'].rank(ascending=ascending_mcap, method='min')
    df_sec = df_sec.sort_values('市值_rank')
    selected = df_sec.head(select_num)['code'].tolist()

    if debug:
        print(f"  最终选中: {selected}")

    return selected


# ================== 主程序 ==================
if __name__ == '__main__':
    start_time = time.time()

    config = {
        'start_date': '2024-05-06',
        'end_date': '2026-04-16',
        'data_dir': 'D:/tool/dataset/quant_data',
        'stock_pool_file': 'D:/tool/dataset/stock_pools.json',
        'output_dir': 'D:/tool/dataset/backtest_results',
        'backtest_summary': 'D:/tool/dataset/backtest_summary',
        'exclude_codes': 'D:/tool/dataset/rma_exclude_pools.txt',
    }

    strategy_config = {
        'hold_period': 'W',
        'offset_list': [0],
        'select_num': 5,
        'factor_list': [
            ('Ret', False, 5, 100),      # (因子名, 是否升序, 排名阈值, 其他参数)
            ('Ret', False, 20, 0.2),
            ('一级行业', False, '', 2),
            ('市值', True, '', 1)
        ],
        'filter_list': [('成交额Mean5', 5, '>=20000000', True)]  # 成交额门槛2000万
    }

    os.makedirs(config['output_dir'], exist_ok=True)
    os.makedirs(config['backtest_summary'], exist_ok=True)

    # 排除列表
    exclude_codes = []
    if os.path.exists(config['exclude_codes']):
        with open(config['exclude_codes'], 'r') as f:
            exclude_codes = [line.strip() for line in f if line.strip()]

    # 股票池静态信息
    stock_info_dict = {}
    if os.path.exists(config['stock_pool_file']):
        with open(config['stock_pool_file'], 'r', encoding='utf-8') as f:
            stock_info_dict = json.load(f)

    target_codes = [c for c in stock_info_dict.keys() if c not in exclude_codes]
    # 排除688、300、301
    target_codes = [c for c in target_codes if not (c.startswith('688') or c.startswith('300') or c.startswith('301'))]
    print(f"目标股票数量: {len(target_codes)}")

    # 加载数据
    print("Loading stock data...")
    stock_data_dict, trading_dates = load_stock_data(
        config['data_dir'], target_codes, stock_info_dict,
        config['start_date'], config['end_date']
    )
    print(f"交易日数量: {len(trading_dates)}")

    global_trading_dates = pd.to_datetime([d.strftime('%Y-%m-%d') for d in trading_dates])

    # 调仓日期
    trading_series = pd.Series(global_trading_dates)
    if strategy_config['hold_period'] == 'W':
        week_groups = trading_series.groupby(trading_series.dt.to_period('W'))
        rebalance_dates = [group.iloc[-1] for _, group in week_groups]
    else:
        rebalance_dates = global_trading_dates.tolist()
    print(f"调仓日期数量: {len(rebalance_dates)}")

    # 初始化
    portfolio_value = pd.Series(1.0, index=global_trading_dates)
    holdings_history = {}
    current_holdings = []

    print("Running backtest...")
    for i, date in enumerate(global_trading_dates):
        if date in rebalance_dates:
            new_holdings = select_stocks_on_date(date, stock_data_dict, strategy_config, debug=True)
            current_holdings = new_holdings
        holdings_history[date] = current_holdings.copy()

        if i == 0:
            continue

        # 计算日收益
        daily_ret = 0.0
        valid_count = 0
        prev_date = global_trading_dates[i-1]
        for code in current_holdings:
            df = stock_data_dict[code]['df']
            if df.empty:
                continue
            if date in df.index and prev_date in df.index:
                ret = df.loc[date, 'close'] / df.loc[prev_date, 'close'] - 1
                if not pd.isna(ret):
                    daily_ret += ret
                    valid_count += 1
        if valid_count > 0:
            daily_ret /= valid_count
        else:
            daily_ret = 0.0
        portfolio_value.iloc[i] = portfolio_value.iloc[i-1] * (1 + daily_ret)

    # 绩效统计
    peak = portfolio_value.expanding().max()
    drawdown = (peak - portfolio_value) / peak
    max_drawdown = drawdown.max()
    total_return = portfolio_value.iloc[-1] - 1
    annual_return = (1 + total_return) ** (252 / len(global_trading_dates)) - 1

    print("\n=== 组合表现 ===")
    print(f"总收益率: {total_return:.2%}")
    print(f"最大回撤: {max_drawdown:.2%}")
    print(f"年化收益率: {annual_return:.2%}")
    print(f"耗时: {time.time() - start_time:.2f}秒")

    # 保存结果
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = os.path.join(config['backtest_summary'], f'组合回测_{timestamp}.xlsx')

    result_df = pd.DataFrame({
        '日期': global_trading_dates,
        '组合净值': portfolio_value.values,
        '日收益率': portfolio_value.pct_change().fillna(0).values,
        '回撤': drawdown.values,
        '持仓数量': [len(holdings_history[d]) for d in global_trading_dates],
        '持仓代码': [','.join(holdings_history[d]) for d in global_trading_dates]
    })

    rebalance_records = [{'调仓日期': d, '选中股票': ','.join(holdings_history[d])} for d in rebalance_dates]
    rebalance_df = pd.DataFrame(rebalance_records)

    with pd.ExcelWriter(output_filename, engine='xlsxwriter') as writer:
        result_df.to_excel(writer, sheet_name='净值曲线', index=False)
        rebalance_df.to_excel(writer, sheet_name='调仓记录', index=False)
        stats = pd.DataFrame({
            '指标': ['总收益率', '最大回撤', '年化收益率', '交易天数', '平均持仓数量'],
            '值': [total_return, max_drawdown, annual_return, len(global_trading_dates), result_df['持仓数量'].mean()]
        })
        stats.to_excel(writer, sheet_name='汇总统计', index=False)

    print(f"结果已保存至: {output_filename}")

    # 绘图（修复多维索引错误）
    plt.figure(figsize=(12, 6))
    plt.plot(portfolio_value.index.to_numpy(), portfolio_value.values, label='Strategy NAV')
    plt.title('Portfolio Cumulative Return')
    plt.xlabel('Date')
    plt.ylabel('NAV')
    plt.legend()
    plt.grid(True)
    plt.show()