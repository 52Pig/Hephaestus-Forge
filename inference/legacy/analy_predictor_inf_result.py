import pandas as pd

dt = 20260210

# 极简版本
input_file = 'D:/tool/pycharm_workspace/Hephaestus-Forge/output/model_backtest'
# input_file = 'D:/tool/pycharm_workspace/Hephaestus-Forge/output/model_backtest_20260221_22_28.csv'
output_file = 'D:/tool/pycharm_workspace/Hephaestus-Forge/output/analy_result_' + str(dt) + '.csv'

df = pd.read_csv(input_file)

# 筛选买入时机>0.5的股票
# df_filtered = df[df['pred_next_2d_rank_score'] > 0]
# df_filtered = df[(df['pred_next_1d_buy_timing'] > 0) & (df['date'] == 20251222)]
# df_filtered = df[(df['pred_next_2d_7d_log_return'] > 0.5) &
#                  (df['pred_next_2d_rank_score'] > 0.5) &
#                  (df['pred_next_2d_sector_strength'] > 0.5) &
#                  (df['pred_next_2d_log_return_over_sectors'] > 0.5) &
#                  (df['pred_next_2d_7d_max_drawdown'] > 0.5)]
# #
# 'pred_next_1d_buy_timing': float,
# 'pred_next_2d_7d_log_return': float,
# 'pred_next_2d_rank_score': float,
# 'pred_next_2d_sector_strength': float,
# 'pred_next_2d_log_return_over_sectors': float,
# 'pred_next_2d_market_positive_log_return': float,
# 'pred_next_2d_7d_max_drawdown': float

df_filtered = df[(df['date'] == dt)]

# 按日期分组，每个日期内按排序分数倒序取前10
def get_top_10(group):
    # return group.sort_values('pred_next_2d_rank_score', ascending=False).head(10)
    return group.sort_values('composite_score', ascending=False).head(10)

# result = df_filtered.groupby('date').apply(get_top_10).reset_index(drop=True)
result = df_filtered
# 保存结果
result.to_csv(output_file, index=False)

print(f"处理完成! 共{len(result)}条记录，涉及{result['date'].nunique()}天")
print(f"结果已保存到 analy_result.csv")

