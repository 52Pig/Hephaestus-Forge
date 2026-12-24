import akshare as ak


stock_zh_a_hist_min_em_df = ak.stock_zh_a_hist_min_em(
    symbol="000001",
    period="daily",
    start_date="20240101",
    end_date="20240115",
    adjust=""
)

# stock_sse_deal_daily_df = ak.stock_sse_deal_daily(date="20220916")
# print(stock_sse_deal_daily_df)


# 获取A股每日涨跌统计（包括涨跌停家数）
# stock_zh_a_tick_tx_df = ak.stock_zh_a_tick_tx(date="20220916")
# print(stock_zh_a_tick_tx_df)