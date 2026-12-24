import requests
import json

def get_sector_strength(date):
    '''
    Day：日期
    [list]:
        [0]: 板块代码
        [1]: 板块名称
        [2]: 板块强度
        [3]: 板块涨幅
        [4]: 板块涨速(%)
        [5]: 成交额
        [6]: 主力净额
        [7]: 主买
        [8]: 主卖
        [9]: 量比
        [10]: 流通值
        [11]: 未知
        [12]: 300W大单净额  
    '''
    # headers = {'Users-Agent':'lhb/5.13.3 (com.kaipanla.www; build:0; iOS 16.3.1) Alamofire/5.13.3'}
    headers = {'User-Agent':'Dalvik/2.1.0 (Linux; U; Android 7.1.2; SM-G9810 Build/QP1A.190711.020)'}
    url = "https://apphis.longhuvip.com/w1/api/index.php"
    # 实例化session，维持会话
    session = requests.Session()
    
    data = {
        'Order':1,
        'a':'RealRankingInfo',
        'c':'ZhiShuRanking',
        'st':30,
        'Date':date,
        'Index':0,
        'PhoneOSNew':1,
        'apiv':'w40',
        'Type':1,
        'ZSType':7,
    } 
    
    sector_strength = json.loads(session.post(url=url, headers=headers, data=data).text)['list']
    return sector_strength

def get_setor_codes(date):
    sector_info = get_sector_strength(date)
    sector_codes = [sublist[0] for sublist in sector_info]
    return sector_codes

def get_stocks_in_sector(date):
    sector_codes = get_setor_codes(date)

    headers = {'User-Agent':'Dalvik/2.1.0 (Linux; U; Android 7.1.2; SM-G9810 Build/QP1A.190711.020)'}
    url = "https://apphis.longhuvip.com/w1/api/index.php"
    # 实例化session，维持会话
    session = requests.Session()
    
    stock_pool = {}
    for plateid in sector_codes:
        data = {
            'TSZB_Type':0,
            'TSZB':0,
            'Order':1,
            'UserID':'XXXXXX',
            'IsZZ':0,
            'IsKZZType':0,
            'filterType':0,
            'PlateID':plateid,
            'a':'ZhiShuStockList_W8',
            'c':'ZhiShuRanking',
            'st':30,
            'Date':date,
            'Index':0,
            'PhoneOSNew':1,
            'apiv':'w40',
            'Type':6,
        }
        
        stock_info = json.loads(session.post(url=url, headers=headers, data=data).text)['list']
        stock_codes = [sublist[0] for sublist in stock_info]
        stock_pool[plateid] = stock_codes
    return stock_pool
    
date = '2026-04-03'
# sector_info = get_sector_strength(date)
# print(sector_info)
print(get_stocks_in_sector(date))


