"""
板块轮动分析和策略回测
基于CSV日频行情数据
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List
import json
from datetime import datetime, timedelta
from collections import defaultdict


class SectorRotationStrategy:
    """板块轮动策略"""

    def __init__(self, data_root: str = "D:/tool/dataset"):
        self.data_root = Path(data_root)
        self.csv_dir = self.data_root / "csv_data"
        self.sector_map = {}
        self.stock_data_cache = {}

    def load_sector_mapping(self):
        """加载板块-股票映射"""
        csv_path = self.data_root / "kpl_all_sector_stocks_details.csv"

        for encoding in ['utf-8-sig', 'gbk', 'gb18030']:
            try:
                df = pd.read_csv(csv_path, encoding=encoding)
                break
            except:
                continue

        print(f"[OK] 加载板块数据: {len(df)} 条")

        # 构建板块映射
        sector_col = df.columns[0]
        code_col = df.columns[3]

        for _, row in df.iterrows():
            sector = str(row[sector_col]).strip()
            code = str(row[code_col]).strip()

            # 统一股票代码格式 (去掉.0后缀)
            if '.' in code:
                code = code.split('.')[0]

            # 补齐6位代码
            if code != 'nan' and len(code) < 6:
                code = code.zfill(6)

            if code == 'nan':
                continue

            if sector not in self.sector_map:
                self.sector_map[sector] = []
            self.sector_map[sector].append(code)

        print(f"[OK] 板块数量: {len(self.sector_map)}")
        return self.sector_map

    def load_stock_data(self, stock_code: str) -> pd.DataFrame:
        """加载单个股票的历史数据"""
        if stock_code in self.stock_data_cache:
            return self.stock_data_cache[stock_code]

        csv_file = self.csv_dir / f"{stock_code}.csv"
        if not csv_file.exists():
            return pd.DataFrame()

        try:
            df = pd.read_csv(csv_file)
            df['date'] = pd.to_datetime(df['date'])
            df = df.sort_values('date')

            # 计算涨跌幅
            df['pct_change'] = df['close'].pct_change() * 100

            self.stock_data_cache[stock_code] = df
            return df
        except:
            return pd.DataFrame()

    def calculate_sector_daily_metrics(self, date: str) -> pd.DataFrame:
        """计算指定日期所有板块的指标"""
        target_date = pd.to_datetime(date)
        sector_metrics = []

        print(f"\n计算 {date} 板块指标...")

        for i, (sector, codes) in enumerate(self.sector_map.items()):
            if i % 50 == 0:
                print(f"  进度: {i}/{len(self.sector_map)}")

            sector_data = []

            for code in codes:
                df = self.load_stock_data(code)
                if df.empty:
                    continue

                # 获取该日期的数据
                day_data = df[df['date'] == target_date]
                if not day_data.empty:
                    sector_data.append(day_data.iloc[0])

            if len(sector_data) < 3:  # 至少3只股票
                continue

            # 计算板块指标
            changes = []
            volumes = []

            for s in sector_data:
                try:
                    if not pd.isna(s['pct_change']):
                        changes.append(float(s['pct_change']))
                    if not pd.isna(s['volume']):
                        vol = float(s['volume'])
                        volumes.append(vol)
                except (ValueError, TypeError):
                    continue

            if not changes:
                continue

            metrics = {
                'date': date,
                'sector': sector,
                'n_stocks': len(sector_data),
                'avg_change': np.mean(changes),
                'median_change': np.median(changes),
                'max_change': np.max(changes),
                'min_change': np.min(changes),
                'std_change': np.std(changes),
                'up_count': sum(1 for c in changes if c > 0),
                'down_count': sum(1 for c in changes if c < 0),
                'strong_count': sum(1 for c in changes if c > 5),  # 涨幅>5%
                'total_volume': np.sum(volumes) if volumes else 0.0,
            }

            metrics['up_ratio'] = metrics['up_count'] / len(changes)
            metrics['strong_ratio'] = metrics['strong_count'] / len(changes)

            sector_metrics.append(metrics)

        df = pd.DataFrame(sector_metrics)
        df = df.sort_values('avg_change', ascending=False)

        print(f"[OK] 计算完成: {len(df)} 个板块\n")
        return df

    def backtest(self, start_date: str, end_date: str, top_n: int = 5):
        """回测板块轮动策略"""
        print(f"\n{'='*60}")
        print(f"板块轮动策略回测")
        print(f"{'='*60}")
        print(f"回测区间: {start_date} 至 {end_date}")
        print(f"选取板块数: Top-{top_n}")

        # 获取交易日历
        sample_stock = self.load_stock_data('000001')
        if sample_stock.empty:
            print("[ERROR] 无法加载交易日历")
            return

        dates = sample_stock['date'].dt.strftime('%Y-%m-%d').tolist()
        dates = [d for d in dates if start_date <= d <= end_date]

        print(f"交易日数: {len(dates)}")

        # 初始化
        initial_cash = 1000000
        cash = initial_cash
        positions = {}  # {stock_code: shares}
        portfolio_value = []

        for i, date in enumerate(dates):
            print(f"\n[{i+1}/{len(dates)}] {date}")

            # 计算当日板块指标
            sector_df = self.calculate_sector_daily_metrics(date)

            if sector_df.empty:
                print("  无板块数据,跳过")
                continue

            # 选择Top-N热门板块(过滤异常值)
            top_sectors = sector_df[
                (sector_df['avg_change'] > -10) &  # 过滤异常下跌
                (sector_df['avg_change'] < 20) &   # 过滤异常上涨
                (sector_df['n_stocks'] >= 5)       # 至少5只股票
            ].head(top_n)

            print(f"  Top-{top_n} 热门板块:")
            for _, row in top_sectors.iterrows():
                print(f"    {row['sector']}: {row['avg_change']:.2f}% "
                      f"(上涨率{row['up_ratio']:.1%}, {row['n_stocks']}只)")

            # 简单策略: 等权买入Top板块的龙头股
            selected_stocks = []
            for _, row in top_sectors.iterrows():
                sector = row['sector']
                codes = self.sector_map[sector][:3]  # 每板块选3只
                selected_stocks.extend(codes)

            # 持仓调整(每5日换仓,而非每日)
            if i % 5 == 0 or i == 0:  # 第1天和每5天换仓
                positions.clear()

                if selected_stocks:
                    position_size = cash / len(selected_stocks) * 0.90  # 保留10%现金

                    bought_count = 0
                    for code in selected_stocks:
                        df = self.load_stock_data(code)
                        if df.empty:
                            continue

                        day_data = df[df['date'] == pd.to_datetime(date)]
                        if day_data.empty:
                            continue

                        price = day_data.iloc[0]['close']

                        # 过滤异常价格
                        if price <= 0 or price > 1000:
                            continue

                        shares = int(position_size / price / 100) * 100  # 手数

                        if shares > 0:
                            cost = shares * price * 1.0003  # 买入费用0.03%
                            if cost <= cash:
                                positions[code] = shares
                                cash -= cost
                                bought_count += 1

                    print(f"  买入 {bought_count} 只股票")

            # 计算组合市值
            total_value = cash
            for code, shares in positions.items():
                df = self.load_stock_data(code)
                if df.empty:
                    continue
                day_data = df[df['date'] == pd.to_datetime(date)]
                if not day_data.empty:
                    total_value += shares * day_data.iloc[0]['close']

            portfolio_value.append({
                'date': date,
                'value': total_value,
                'return': (total_value / initial_cash - 1) * 100
            })

            print(f"  组合市值: {total_value:,.0f} (收益率 {portfolio_value[-1]['return']:.2f}%)")

        # 生成回测报告
        self.generate_report(portfolio_value, initial_cash)

    def generate_report(self, portfolio_values: List[Dict], initial_cash: float):
        """生成回测报告"""
        df = pd.DataFrame(portfolio_values)

        final_value = df.iloc[-1]['value']
        total_return = (final_value / initial_cash - 1) * 100

        # 计算最大回撤
        df['cummax'] = df['value'].cummax()
        df['drawdown'] = (df['value'] - df['cummax']) / df['cummax'] * 100
        max_drawdown = df['drawdown'].min()

        # 计算年化收益
        days = len(df)
        annual_return = (1 + total_return / 100) ** (252 / days) - 1
        annual_return *= 100

        # 计算夏普比率(简化)
        returns = df['return'].pct_change().dropna()
        sharpe = returns.mean() / returns.std() * np.sqrt(252) if len(returns) > 1 else 0

        print(f"\n{'='*60}")
        print(f"回测报告")
        print(f"{'='*60}")
        print(f"初始资金: {initial_cash:,.0f}")
        print(f"最终市值: {final_value:,.0f}")
        print(f"累计收益: {total_return:.2f}%")
        print(f"年化收益: {annual_return:.2f}%")
        print(f"最大回撤: {max_drawdown:.2f}%")
        print(f"夏普比率: {sharpe:.2f}")
        print(f"交易日数: {days}")
        print(f"{'='*60}\n")

        # 保存结果
        output_file = Path("backtest_sector_rotation_result.csv")
        df.to_csv(output_file, index=False)
        print(f"[OK] 详细结果已保存: {output_file}")


if __name__ == "__main__":
    strategy = SectorRotationStrategy()

    # 1. 加载板块映射
    strategy.load_sector_mapping()

    # 2. 运行回测
    strategy.backtest(
        start_date="2026-01-01",
        end_date="2026-09-30",
        top_n=5
    )
