# coding=utf8
from xtquant import xtdata

# 下载板块分类信息
# xtdata.download_sector_data()

# 获取所有板块
sector_list = xtdata.get_sector_list()
print("sector_size:", len(sector_list))

# 先收集需要的信息，减少重复调用
target_stock = '601059.SH'
sector_info_list = []

# 如果API支持批量获取，可以一次性获取所有板块的股票列表
# 假设API支持批量获取（需要查看xtquant文档确认）
# 如果不支持，考虑下面的优化方案

for i, sector_name in enumerate(sector_list):
    sector_stock_list = xtdata.get_stock_list_in_sector(sector_name)
    contains_target = target_stock in sector_stock_list

    if contains_target:
        sector_info_list.append((i, sector_name, len(sector_stock_list), True))
    else:
        # 如果不需要打印不包含目标股票的信息，可以去掉这个else
        sector_info_list.append((i, sector_name, len(sector_stock_list), False))

# 一次性打印结果
for i, sector_name, stock_size, contains_target in sector_info_list:
    if contains_target:
        print("* " * 60)
        print(f"sector_info:", i, sector_name, "sector_stock_size:", stock_size)
    # 如果需要打印所有板块信息
    # else:
    #     print(f"sector_info:", i, sector_name, "sector_stock_size:", stock_size)