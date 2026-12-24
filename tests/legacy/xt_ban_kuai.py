#coding=utf8
from xtquant import xtdata

## 历史板块分类信息
# xtdata.download_history_contracts()




## 下载板块分类信息
xtdata.download_sector_data()

## 获取板块分类信息, 包含过期板块
sector_list = xtdata.get_sector_list()
print("sector_size:", len(sector_list))
for i in range(len(sector_list)):
    print("* "*60)
    sector_name = sector_list[i]
    sector_stock_list = xtdata.get_stock_list_in_sector(sector_name)
    # if sector_stock_list & ['601059.SH'] > 0:
    print(f"sector_info:", i, sector_list[i], "sector_stock_size:", len(sector_stock_list))
