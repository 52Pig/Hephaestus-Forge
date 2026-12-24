"""
简化版板块轮动策略 - 买入持有测试
先测试基础逻辑是否正常
"""
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict


def load_sector_mapping(data_root="D:/tool/dataset"):
    """加载板块映射"""
    csv_path = Path(data_root) / "kpl_all_sector_stocks_details.csv"

    for encoding in ['utf-8-sig', 'gbk', 'gb18030']:
        try:
            df = pd.read_csv(csv_path, encoding=encoding)
            break
        except:
            continue

    sector_map = defaultdict(list)
    for _, row in df.iterrows():
        sector = str(row[df.columns[0]]).strip()
        code = str(row[df.columns[3]]).strip()

        if '.' in code:
            code = code.split('.')[0]
        if code != 'nan' and len(code) < 6:
            code = code.zfill(6)
        if code == 'nan':
            continue

        sector_map[sector].append(code)

    return dict(sector_map)


def simple_backtest():
    """简化回测: 买入持有测试"""
    print("="*60)
    print("简化回测: 随机买入10只股票并持有")
    print("="*60)

    csv_dir = Path("D:/tool/dataset/csv_data")

    # 随机选择10只有数据的股票
    all_files = list(csv_dir.glob("*.csv"))[:100]

    selected_stocks = []
    for f in all_files:
        if len(selected_stocks) >= 10:
            break
        code = f.stem
        df = pd.read_csv(f)
        if len(df) > 100:  # 至少有100天数据
            selected_stocks.append((code, df))

    print(f"\n选中股票: {[s[0] for s in selected_stocks]}")

    # 回测参数
    start_date = "2026-01-01"
    end_date = "2026-09-30"
    initial_cash = 1000000

    # 获取日期范围
    sample_df = selected_stocks[0][1]
    sample_df['date'] = pd.to_datetime(sample_df['date'])
    dates = sample_df[(sample_df['date'] >= start_date) &
                      (sample_df['date'] <= end_date)]['date'].tolist()

    print(f"\n回测区间: {start_date} 至 {end_date}")
    print(f"交易日数: {len(dates)}")

    # 第一天买入
    positions = {}
    cash = initial_cash
    position_size = initial_cash / len(selected_stocks)

    first_date = dates[0]
    for code, df in selected_stocks:
        df['date'] = pd.to_datetime(df['date'])
        day_data = df[df['date'] == first_date]

        if day_data.empty:
            continue

        price = day_data.iloc[0]['close']
        shares = int(position_size / price / 100) * 100

        if shares > 0:
            cost = shares * price * 1.0003
            positions[code] = {'shares': shares, 'cost_price': price}
            cash -= cost

    print(f"\n首日买入: {len(positions)} 只股票")
    print(f"剩余现金: {cash:,.0f}")

    # 每日计算市值
    results = []
    for date in dates[::5]:  # 每5天记录一次
        total_value = cash

        for code, df in selected_stocks:
            if code not in positions:
                continue

            df['date'] = pd.to_datetime(df['date'])
            day_data = df[df['date'] == date]

            if day_data.empty:
                continue

            price = day_data.iloc[0]['close']
            shares = positions[code]['shares']
            total_value += shares * price

        ret = (total_value / initial_cash - 1) * 100
        results.append({
            'date': date.strftime('%Y-%m-%d'),
            'value': total_value,
            'return': ret
        })

        print(f"{date.strftime('%Y-%m-%d')}: {total_value:,.0f} ({ret:+.2f}%)")

    # 最终统计
    df_result = pd.DataFrame(results)
    final_return = df_result.iloc[-1]['return']

    print(f"\n" + "="*60)
    print(f"最终收益率: {final_return:.2f}%")
    print(f"="*60)

    df_result.to_csv("simple_backtest_result.csv", index=False)
    print("\n[OK] 结果已保存: simple_backtest_result.csv")


if __name__ == "__main__":
    simple_backtest()
