#!/usr/bin/env python3
"""
预测结果查询与展示程序
支持从推理输出的CSV文件中查询指定股票和日期的预测目标及综合评分
使用rich库实现科技感终端UI
"""

import argparse
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout
from rich.live import Live
from rich.text import Text
from rich.columns import Columns
from rich import box
from rich.prompt import Prompt
from datetime import datetime
import sys

# 初始化rich控制台
console = Console()

# 目标列名映射（友好名称）
TARGET_MAP = {
    'pred_next_1d_buy_timing': '次日买入时机',
    'pred_next_2d_7d_log_return': '未来2-7天对数收益',
    'pred_next_2d_rank_score': '未来2天排名得分',
    'pred_next_2d_sector_strength': '未来2天板块强度',
    'pred_next_2d_log_return_over_sectors': '未来2天超额收益',
    'pred_next_2d_market_positive_log_return': '未来2天市场正收益',
    'pred_next_2d_7d_max_drawdown': '未来2-7天最大回撤',
    'composite_score': '综合评分'
}

# 目标颜色映射（根据数值高低）
def get_target_color(value, target_name):
    """根据目标类型和数值返回颜色样式"""
    if target_name == 'pred_next_1d_buy_timing':
        # 买入时机，0-1，越高越好
        if value > 0.7:
            return 'bright_green'
        elif value > 0.5:
            return 'green'
        elif value > 0.3:
            return 'yellow'
        else:
            return 'red'
    elif target_name == 'pred_next_2d_7d_max_drawdown':
        # 最大回撤，越低越好（注意这里可能是正值表示回撤大小）
        if value < 0.1:
            return 'bright_green'
        elif value < 0.2:
            return 'green'
        elif value < 0.3:
            return 'yellow'
        else:
            return 'red'
    elif target_name == 'composite_score':
        # 综合评分，0-100或0-1
        if value > 80 or value > 0.8:
            return 'bright_green'
        elif value > 60 or value > 0.6:
            return 'green'
        elif value > 40 or value > 0.4:
            return 'yellow'
        else:
            return 'red'
    else:
        # 其他目标，一般越高越好
        if value > 0:
            return 'green'
        elif value < 0:
            return 'red'
        else:
            return 'white'

def load_data(csv_path):
    """加载CSV数据，并进行预处理"""
    try:
        df = pd.read_csv(csv_path)
        # 确保日期列为字符串
        df['date'] = df['date'].astype(str)
        # 确保股票代码为字符串
        df['stock_code'] = df['stock_code'].astype(str)
        console.print(f"[bold green]✓ 数据加载成功！共 {len(df)} 条记录[/bold green]")
        return df
    except Exception as e:
        console.print(f"[bold red]✗ 数据加载失败: {e}[/bold red]")
        sys.exit(1)

def display_record(record):
    """显示单条记录的所有预测值"""
    # 构建表格展示各目标
    table = Table(show_header=True, header_style="bold cyan", box=box.ROUNDED)
    table.add_column("目标", style="dim", width=25)
    table.add_column("数值", justify="right", width=15)
    table.add_column("评估", justify="center", width=10)

    for col, label in TARGET_MAP.items():
        if col in record.index:
            value = record[col]
            # 格式化数值
            if isinstance(value, float):
                if col == 'pred_next_1d_buy_timing':
                    formatted = f"{value:.3f}"
                elif col == 'composite_score' and record['composite_score'].max() > 1:
                    # 假设综合评分是0-100
                    formatted = f"{value:.1f}"
                else:
                    formatted = f"{value:.4f}"
            else:
                formatted = str(value)

            # 根据数值获取颜色
            color = get_target_color(value, col)
            # 添加行
            table.add_row(
                label,
                formatted,
                Text("●", style=color)  # 用圆点表示好坏
            )

    # 创建顶部信息面板
    info_panel = Panel(
        f"[bold]股票代码:[/] [bright_yellow]{record['stock_code']}[/bright_yellow]    "
        f"[bold]日期:[/] [bright_yellow]{record['date']}[/bright_yellow]",
        title="🔍 查询结果",
        title_align="left",
        border_style="bright_blue"
    )

    # 组合显示
    console.print(info_panel)
    console.print(table)

    # 额外显示排名信息（如果有）
    if 'rank' in record.index and pd.notna(record['rank']):
        rank_text = Text(f"当前排名: {int(record['rank'])}", style="bold magenta")
        console.print(rank_text)

def interactive_query(df):
    """交互式查询循环"""
    console.print("\n[bold cyan]⚡ 智能预测查询终端 v1.0 ⚡[/bold cyan]")
    console.print("输入 [bold]exit[/bold] 或 [bold]quit[/bold] 退出程序\n")

    while True:
        # 输入股票代码
        stock = Prompt.ask("[bold yellow]股票代码[/bold yellow]").strip()
        if stock.lower() in ('exit', 'quit'):
            console.print("[bold red]退出程序[/bold red]")
            break
        if not stock:
            continue

        # 输入日期
        date = Prompt.ask("[bold yellow]日期 (YYYY-MM-DD 或 YYYYMMDD)[/bold yellow]").strip()
        if date.lower() in ('exit', 'quit'):
            console.print("[bold red]退出程序[/bold red]")
            break

        # 统一日期格式
        if len(date) == 8 and date.isdigit():
            # 转换 YYYYMMDD 为 YYYY-MM-DD 以匹配数据中的格式
            date_formatted = f"{date[:4]}-{date[4:6]}-{date[6:8]}"
        else:
            date_formatted = date

        # 查询
        mask = (df['stock_code'] == stock) & (df['date'] == date_formatted)
        result = df.loc[mask]

        if len(result) == 0:
            console.print("[bold red]✗ 未找到匹配记录，请检查股票代码和日期[/bold red]")
            # 提示可能的股票代码
            possible_stocks = df['stock_code'].unique()[:5]
            console.print(f"示例股票代码: {', '.join(possible_stocks)}")
            continue
        elif len(result) > 1:
            console.print(f"[yellow]⚠ 找到 {len(result)} 条重复记录，显示第一条[/yellow]")

        # 显示第一条记录
        record = result.iloc[0]
        display_record(record)

        # 可选：显示该日期下所有股票的排名（按综合评分）
        show_rank = Prompt.ask(
            "[bold]是否查看该日期下所有股票排名? (y/n)[/bold]",
            choices=["y", "n"],
            default="n"
        )
        if show_rank == 'y':
            date_df = df[df['date'] == date_formatted].copy()
            if len(date_df) > 0:
                # 按综合评分排序
                date_df = date_df.sort_values('composite_score', ascending=False)
                top10 = date_df.head(10)
                rank_table = Table(title=f"📊 {date_formatted} 综合评分 Top 10", box=box.MINIMAL_HEAVY_HEAD)
                rank_table.add_column("排名", style="cyan")
                rank_table.add_column("股票代码", style="bright_yellow")
                rank_table.add_column("综合评分", justify="right", style="green")

                for i, (_, row) in enumerate(top10.iterrows()):
                    score = row['composite_score']
                    if score > 80:
                        score_style = "bright_green"
                    elif score > 60:
                        score_style = "green"
                    elif score > 40:
                        score_style = "yellow"
                    else:
                        score_style = "red"
                    rank_table.add_row(
                        f"{i+1}",
                        row['stock_code'],
                        f"[{score_style}]{score:.1f}[/{score_style}]"
                    )
                console.print(rank_table)
            else:
                console.print("[red]该日期无数据[/red]")

def main():
    parser = argparse.ArgumentParser(description='预测结果查询展示程序')
    parser.add_argument('--csv', type=str, default='./artifacts/inference_results/backtest.csv',
                        help='推理输出的CSV文件路径 (默认: ./artifacts/inference_results/backtest.csv)')
    args = parser.parse_args()

    # 加载数据
    df = load_data(args.csv)

    # 启动交互式查询
    try:
        interactive_query(df)
    except KeyboardInterrupt:
        console.print("\n[bold red]用户中断，退出程序[/bold red]")
        sys.exit(0)

if __name__ == '__main__':
    main()