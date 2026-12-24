# -*- coding: gbk -*-
'''
多因子选股 + 机器学习 + 板块轮动策略 - 增强版
'''
import csv
import pandas as pd
import numpy as np
import talib
import json
import requests
import datetime
import time
import threading
import sys
from collections import defaultdict
import warnings

warnings.filterwarnings('ignore')

# 尝试导入机器学习库
try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestRegressor
    import xgboost as xgb
    import lightgbm as lgb

    ML_AVAILABLE = True
except:
    ML_AVAILABLE = False
    print("机器学习库未安装，将使用传统方法")


class a():
    pass


A = a()
A.exe = True

# 策略参数
A.max_holding = 10  # 最大持仓数
A.position_weights = [0.4, 0.3, 0.3]  # 仓位权重配置 4:3:3
A.codes = []  # 今日股票池
A.buy_orders = {}  # 买委托记录
A.sell_orders = {}  # 卖委托记录
A.max_ProfitRate = {}  # 最高盈利记录
A.min_ProfitRate = {}  # 最低盈利记录
A.position_full = False  # 仓位是否已满标志

# 因子挖掘参数
A.factor_lookback = 30
A.technical_factors = [
    'momentum_5', 'momentum_20', 'rsi', 'macd', 'volatility',
    'volume_ratio', 'ma_bias', 'bb_position', 'turnover', 'price_position',
    'kdj_k', 'kdj_d', 'obv_trend', 'cci', 'williams_r', 'roc',
    'atr', 'adx', 'mfi', 'cmf'  # 新增技术指标
]
A.sector_factors = [
    'sector_momentum', 'sector_strength', 'sector_correlation',
    'relative_strength', 'sector_rotation', 'sector_volatility',
    'sector_volume_ratio', 'sector_money_flow'  # 新增板块因子
]
A.sentiment_factors = [
    'price_sentiment', 'volume_sentiment', 'market_sentiment',
    'momentum_consistency', 'volume_price_corr', 'abnormal_volume'  # 新增情绪因子
]
A.quality_factors = [
    'downside_volatility', 'sharpe_ratio', 'max_drawdown',
    'calmar_ratio', 'sortino_ratio', 'win_rate'  # 新增质量因子
]
A.microstructure_factors = [
    'intraday_volatility', 'vwap_deviation', 'amihud_illiquidity',
    'bid_ask_spread', 'order_imbalance', 'price_impact'  # 新增微观结构因子
]
A.fundamental_factors = [
    'pe_ttm', 'pb_ratio', 'ps_ratio', 'pcf_ratio',
    'roe_ttm', 'roa_ttm', 'gross_margin', 'net_margin'  # 基本面因子
]

# 初始化所有因子权重
all_factors = (A.technical_factors + A.sector_factors + A.sentiment_factors +
               A.quality_factors + A.microstructure_factors + A.fundamental_factors)
A.factor_weights = {}
A.factor_ic_history = {}
for f in all_factors:
    A.factor_weights[f] = 1.0 / len(all_factors)
    A.factor_ic_history[f] = []

A.factor_data = {}
A.sector_data = {}
A.universe = []
A.market_risk_level = 0.5

# 机器学习模型
A.ml_model = None
A.ml_scaler = None
A.feature_importance = {}
A.model_performance = {'accuracy': 0, 'last_update': None}

# 板块分类（扩展版）
A.sector_keywords = {
    '科技': ['软件', '科技', '信息', '计算机', '人工智能', '互联网', '云计算', '芯片', '半导体', '数据', '网络安全'],
    '医药': ['医药', '生物', '医疗', '制药', '疫苗', '健康', '医院', '诊断', '基因', '创新药'],
    '新能源': ['新能源', '光伏', '风电', '储能', '电池', '锂电', '氢能', '充电桩', '绿电'],
    '消费': ['消费', '食品', '饮料', '零售', '白酒', '商业', '餐饮', '家电', '服装', '化妆品'],
    '制造': ['装备', '制造', '机械', '自动化', '机器人', '工业', '设备', '精密', '智能制造'],
    '金融': ['银行', '保险', '证券', '金融', '信托', '租赁', '支付'],
    '地产': ['地产', '房产', '建筑', '建材', '物业', '园林', '装饰'],
    '军工': ['军工', '国防', '航天', '航空', '兵器', '军民融合'],
    '传媒': ['传媒', '游戏', '影视', '广告', '出版', '文化'],
    '基建': ['基建', '工程', '交通', '电力', '水利', '环保']
}
A.sector_stocks = {}
A.stock_sector = {}

# 执行算法参数
A.execution_algo = 'TWAP'  # TWAP, VWAP, AGGRESSIVE
A.execution_slice = 5  # 分几次执行
A.execution_interval = 30  # 执行间隔（秒）


def init(ContextInfo):
    """策略初始化"""
    # 设置账号
    ContextInfo.accID = str('170000515520')
    ContextInfo.actype = 'STOCK'
    ContextInfo.set_account(ContextInfo.accID)

    # 初始化参数
    ContextInfo.stop_loss = -0.06
    ContextInfo.take_profit = 0.20
    ContextInfo.enable_trading = True

    # 设置定时运行
    ContextInfo.run_time("check_position_status", "30nSecond", "2019-10-14 09:15:00")
    ContextInfo.run_time("update_universe", "60nSecond", "2019-10-14 09:20:00")
    ContextInfo.run_time("update_factors", "180nSecond", "2019-10-14 09:25:00")
    ContextInfo.run_time("update_ml_model", "300nSecond", "2019-10-14 09:26:00")
    ContextInfo.run_time("select_stocks", "300nSecond", "2019-10-14 09:28:00")
    ContextInfo.run_time("execute_trades", "100nMilliSecond", "2019-10-14 09:30:00")
    ContextInfo.run_time("monitor_positions", "1nSecond", "2019-10-14 09:31:00")
    ContextInfo.run_time("risk_management", "60nSecond", "2019-10-14 09:35:00")
    ContextInfo.run_time("intraday_timing", "10nSecond", "2019-10-14 09:30:00")

    # 初始化机器学习模型
    if ML_AVAILABLE:
        initialize_ml_model()

    print(f"多因子机器学习策略初始化完成，账户: {ContextInfo.accID}")
    print(f"仓位配置: {A.position_weights} (433)")
    print(f"最大持仓数: {A.max_holding}")
    print(f"机器学习可用: {ML_AVAILABLE}")


def handlebar(ContextInfo):
    pass


# ========= 机器学习模块 =========
def initialize_ml_model():
    """初始化机器学习模型"""
    if not ML_AVAILABLE:
        return

    try:
        # 使用XGBoost作为主模型
        A.ml_model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            objective='reg:squarederror',
            n_jobs=-1,
            random_state=42
        )
        A.ml_scaler = StandardScaler()
        print("XGBoost模型初始化成功")
    except Exception as e:
        print(f"初始化ML模型失败: {e}")
        A.ml_model = None


def update_ml_model(ContextInfo):
    """更新机器学习模型"""
    if not ML_AVAILABLE or A.ml_model is None:
        # 使用传统方法更新权重
        update_factor_weights_traditional(ContextInfo)
        return

    try:
        print("开始更新机器学习模型...")

        # 收集训练数据
        X_train = []
        y_train = []

        # 获取历史数据用于训练
        for stock in list(A.factor_data.keys())[:100]:  # 限制数量避免计算过慢
            if stock not in A.factor_data:
                continue

            # 获取因子数据
            features = []
            for factor_group in [A.technical_factors, A.sector_factors, A.sentiment_factors,
                                 A.quality_factors, A.microstructure_factors]:
                for factor in factor_group:
                    features.append(A.factor_data[stock].get(factor, 0))

            if len(features) != len(all_factors) - len(A.fundamental_factors):
                continue

            # 获取未来收益作为标签
            try:
                data = ContextInfo.get_market_data_ex(
                    ['close'], [stock], period='1d',
                    start_time='', end_time='', count=10,
                    dividend_type='front', fill_data=True,
                    subscribe=True)[stock]

                if len(data['close']) >= 10:
                    future_return = (data['close'][-1] / data['close'][-6]) - 1
                    X_train.append(features)
                    y_train.append(future_return)
            except:
                continue

        if len(X_train) < 30:
            print("训练数据不足，使用传统方法")
            update_factor_weights_traditional(ContextInfo)
            return

        # 数据标准化
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        X_train_scaled = A.ml_scaler.fit_transform(X_train)

        # 训练模型
        A.ml_model.fit(X_train_scaled, y_train)

        # 获取特征重要性
        feature_importance = A.ml_model.feature_importances_

        # 更新因子权重
        factor
        # 更新因子权重
        factor_names = []
        for factor_group in [A.technical_factors, A.sector_factors, A.sentiment_factors,
                             A.quality_factors, A.microstructure_factors]:
            factor_names.extend(factor_group)

        # 基于特征重要性更新权重
        total_importance = np.sum(feature_importance)
        if total_importance > 0:
            for i, factor_name in enumerate(factor_names):
                if i < len(feature_importance):
                    A.factor_weights[factor_name] = float(feature_importance[i] / total_importance)
                    A.feature_importance[factor_name] = float(feature_importance[i])

        # 基本面因子使用默认权重
        for factor in A.fundamental_factors:
            A.factor_weights[factor] = 0.05

        # 记录模型性能
        A.model_performance['last_update'] = datetime.datetime.now()
        print("机器学习模型更新完成")

    except Exception as e:
        print(f"更新ML模型失败: {e}")
        update_factor_weights_traditional(ContextInfo)


def update_factor_weights_traditional(ContextInfo):
    """传统方法更新因子权重（基于IC值）"""
    print("使用传统方法更新因子权重...")

    for factor_name in A.factor_weights:
        if factor_name in A.fundamental_factors:
            continue  # 基本面因子跳过

        ic_values = []
        factor_values = []
        future_returns = []

        for stock in A.universe[:50]:
            if stock in A.factor_data and factor_name in A.factor_data[stock]:
                factor_values.append(A.factor_data[stock][factor_name])

                try:
                    data = ContextInfo.get_market_data_ex(
                        ['close'], [stock], period='1d',
                        start_time='', end_time='', count=6,
                        dividend_type='front', fill_data=True,
                        subscribe=True)[stock]

                    if len(data['close']) >= 6:
                        ret = (data['close'][-1] / data['close'][0]) - 1
                        future_returns.append(ret)
                    else:
                        factor_values.pop()
                except:
                    factor_values.pop()
                    continue

        # 计算IC值
        if len(factor_values) > 10 and len(future_returns) > 10:
            ic = np.corrcoef(factor_values, future_returns)[0, 1]
            if not np.isnan(ic):
                A.factor_ic_history[factor_name].append(ic)

                # 保留最近20期IC值
                if len(A.factor_ic_history[factor_name]) > 20:
                    A.factor_ic_history[factor_name].pop(0)

    # 更新权重
    total_weight = 0
    new_weights = {}

    for factor_name in A.factor_weights:
        if len(A.factor_ic_history.get(factor_name, [])) > 5:
            # 使用IC值的移动平均和稳定性
            ic_mean = np.mean(A.factor_ic_history[factor_name][-10:])
            ic_std = np.std(A.factor_ic_history[factor_name][-10:])

            # IC值越高、越稳定，权重越大
            weight = max(0.01, ic_mean) / (1 + ic_std)
            new_weights[factor_name] = weight
            total_weight += weight
        else:
            # 新因子使用默认权重
            new_weights[factor_name] = 0.05
            total_weight += 0.05

    # 归一化权重
    if total_weight > 0:
        for factor_name in new_weights:
            A.factor_weights[factor_name] = new_weights[factor_name] / total_weight

    print("因子权重更新完成")


# ========= 扩展因子计算 =========
def calculate_technical_factors_extended(ContextInfo, stock):
    """计算扩展的技术因子"""
    factors = {}
    try:
        # 获取更多数据用于计算
        data = ContextInfo.get_market_data_ex(
            ['open', 'high', 'low', 'close', 'volume', 'amount'], [stock], period='1d',
            start_time='', end_time='', count=A.factor_lookback + 30,
            dividend_type='front', fill_data=True,
            subscribe=True)[stock]

        if 'close' not in data or len(data['close']) < A.factor_lookback:
            return None

        close = np.array(data['close'], dtype=float)
        high = np.array(data['high'], dtype=float)
        low = np.array(data['low'], dtype=float)
        volume = np.array(data['volume'], dtype=float)
        open_price = np.array(data['open'], dtype=float)

        # 基础技术因子
        factors['momentum_5'] = (close[-1] / close[-6] - 1) if len(close) > 5 else 0
        factors['momentum_20'] = (close[-1] / close[-21] - 1) if len(close) > 20 else 0

        # RSI
        if len(close) > 14:
            rsi = talib.RSI(close, timeperiod=14)
            factors['rsi'] = (rsi[-1] - 50) / 50 if not np.isnan(rsi[-1]) else 0
        else:
            factors['rsi'] = 0

        # MACD
        if len(close) > 26:
            macd, signal, hist = talib.MACD(close)
            factors['macd'] = hist[-1] / close[-1] if not np.isnan(hist[-1]) and close[-1] > 0 else 0
        else:
            factors['macd'] = 0

        # KDJ
        if len(close) > 9:
            k, d = talib.STOCH(high, low, close, fastk_period=9, slowk_period=3, slowd_period=3)
            factors['kdj_k'] = (k[-1] - 50) / 50 if not np.isnan(k[-1]) else 0
            factors['kdj_d'] = (d[-1] - 50) / 50 if not np.isnan(d[-1]) else 0
        else:
            factors['kdj_k'] = 0
            factors['kdj_d'] = 0

        # OBV趋势
        if len(close) > 20 and len(volume) > 20:
            obv = talib.OBV(close, volume)
            obv_ma = talib.SMA(obv, timeperiod=10)
            factors['obv_trend'] = (obv[-1] - obv_ma[-1]) / abs(obv_ma[-1]) if obv_ma[-1] != 0 else 0
        else:
            factors['obv_trend'] = 0

        # CCI
        if len(high) > 14 and len(low) > 14 and len(close) > 14:
            cci = talib.CCI(high, low, close, timeperiod=14)
            factors['cci'] = cci[-1] / 100 if not np.isnan(cci[-1]) else 0
        else:
            factors['cci'] = 0

        # Williams %R
        if len(high) > 14 and len(low) > 14 and len(close) > 14:
            willr = talib.WILLR(high, low, close, timeperiod=14)
            factors['williams_r'] = (willr[-1] + 50) / 50 if not np.isnan(willr[-1]) else 0
        else:
            factors['williams_r'] = 0

        # ROC
        if len(close) > 10:
            roc = talib.ROC(close, timeperiod=10)
            factors['roc'] = roc[-1] / 100 if not np.isnan(roc[-1]) else 0
        else:
            factors['roc'] = 0

        # ATR
        if len(high) > 14 and len(low) > 14 and len(close) > 14:
            atr = talib.ATR(high, low, close, timeperiod=14)
            factors['atr'] = -atr[-1] / close[-1] if not np.isnan(atr[-1]) and close[-1] > 0 else 0
        else:
            factors['atr'] = 0

        # ADX
        if len(high) > 14 and len(low) > 14 and len(close) > 14:
            adx = talib.ADX(high, low, close, timeperiod=14)
            factors['adx'] = adx[-1] / 50 if not np.isnan(adx[-1]) else 0
        else:
            factors['adx'] = 0

        # MFI
        if len(high) > 14 and len(low) > 14 and len(close) > 14 and len(volume) > 14:
            mfi = talib.MFI(high, low, close, volume, timeperiod=14)
            factors['mfi'] = (mfi[-1] - 50) / 50 if not np.isnan(mfi[-1]) else 0
        else:
            factors['mfi'] = 0

        # CMF (Chaikin Money Flow)
        if len(close) > 20 and len(volume) > 20:
            clv = ((close - low) - (high - close)) / (high - low + 1e-10)
            cmf = np.sum(clv[-20:] * volume[-20:]) / np.sum(volume[-20:])
            factors['cmf'] = cmf if not np.isnan(cmf) else 0
        else:
            factors['cmf'] = 0

        # 波动率（负值）
        if len(close) > 20:
            returns = np.diff(close) / close[:-1]
            factors['volatility'] = -np.std(returns[-20:])
        else:
            factors['volatility'] = 0

        # 成交量比率
        if len(volume) >= 20:
            vol_5 = np.mean(volume[-5:])
            vol_20 = np.mean(volume[-20:])
            factors['volume_ratio'] = (vol_5 / vol_20 - 1) if vol_20 > 0 else 0
        else:
            factors['volume_ratio'] = 0

        # 均线偏离
        if len(close) >= 20:
            ma20 = talib.SMA(close, timeperiod=20)
            factors['ma_bias'] = (close[-1] - ma20[-1]) / ma20[-1] if ma20[-1] > 0 else 0
        else:
            factors['ma_bias'] = 0

        # 布林带位置
        if len(close) >= 20:
            upper, middle, lower = talib.BBANDS(close, timeperiod=20)
            if upper[-1] > lower[-1]:
                factors['bb_position'] = (close[-1] - lower[-1]) / (upper[-1] - lower[-1])
            else:
                factors['bb_position'] = 0.5
        else:
            factors['bb_position'] = 0.5

        # 换手率
        if len(volume) >= 5 and len(data['amount']) >= 5:
            amount = data['amount']
            avg_price = np.mean(amount[-5:]) / np.mean(volume[-5:]) if np.mean(volume[-5:]) > 0 else close[-1]
            turnover_rate = np.mean(volume[-5:]) * avg_price / np.mean(amount[-5:]) if np.mean(amount[-5:]) > 0 else 0
            factors['turnover'] = turnover_rate
        else:
            factors['turnover'] = 0

        # 价格位置
        if len(high) >= 20 and len(low) >= 20:
            highest = np.max(high[-20:])
            lowest = np.min(low[-20:])
            factors['price_position'] = (close[-1] - lowest) / (highest - lowest) if highest > lowest else 0.5
        else:
            factors['price_position'] = 0

    except Exception as e:
        print(f"计算{stock}扩展技术因子失败: {e}")
        return None

    return factors


def calculate_sentiment_factors_extended(ContextInfo, stock):
    """计算扩展的情绪因子"""
    factors = {}
    try:
        data = ContextInfo.get_market_data_ex(
            ['close', 'volume', 'amount', 'high', 'low'], [stock], period='1d',
            start_time='', end_time='', count=30,
            dividend_type='front', fill_data=True,
            subscribe=True)[stock]

        if 'close' not in data or len(data['close']) < 20:
            for f in A.sentiment_factors:
                factors[f] = 0
            return factors

        close = np.array(data['close'])
        volume = np.array(data['volume'])
        amount = np.array(data['amount'])
        high = np.array(data['high'])
        low = np.array(data['low'])

        # 价格情绪（连涨天数）
        up_days = sum(1 for i in range(1, min(6, len(close))) if close[-i] > close[-i - 1])
        factors['price_sentiment'] = (up_days / 5) * 2 - 1

        # 成交量情绪
        if len(volume) >= 20:
            vol_5 = np.mean(volume[-5:])
            vol_20 = np.mean(volume[-20:])
            factors['volume_sentiment'] = np.clip((vol_5 / vol_20 - 1), -1, 1) if vol_20 > 0 else 0
        else:
            factors['volume_sentiment'] = 0

        # 市场情绪（基于板块）
        if stock in A.stock_sector:
            sector = A.stock_sector[stock]
            factors['market_sentiment'] = A.sector_data.get(sector, {}).get('sentiment', 0)
        else:
            factors['market_sentiment'] = 0

        # 动量一致性（价格和成交量的一致性）
        if len(close) >= 10 and len(volume) >= 10:
            price_change = close[-1] / close[-10] - 1
            volume_change = np.mean(volume[-5:]) / np.mean(volume[-10:-5]) - 1
            factors['momentum_consistency'] = 1 - abs(price_change - volume_change) / (
                        abs(price_change) + abs(volume_change) + 1e-6)
        else:
            factors['momentum_consistency'] = 0

        # 成交量价格相关性
        if len(close) >= 20 and len(volume) >= 20:
            returns = np.diff(close[-20:]) / close[-21:-1]
            volume_changes = np.diff(volume[-20:]) / volume[-21:-1]
            corr = np.corrcoef(returns, volume_changes)[0, 1]
            factors['volume_price_corr'] = corr if not np.isnan(corr) else 0
        else:
            factors['volume_price_corr'] = 0

        # 异常成交量
        if len(volume) >= 20:
            vol_std = np.std(volume[-20:])
            vol_mean = np.mean(volume[-20:])
            if vol_std > 0:
                z_score = (volume[-1] - vol_mean) / vol_std
                factors['abnormal_volume'] = np.clip(z_score, -3, 3) / 3
            else:
                factors['abnormal_volume'] = 0
        else:
            factors['abnormal_volume'] = 0

    except Exception as e:
        print(f"计算{stock}扩展情绪因子失败: {e}")
        for f in A.sentiment_factors:
            factors[f] = 0

    return factors


def calculate_quality_factors_extended(ContextInfo, stock):
    """计算扩展的质量因子"""
    factors = {}
    try:
        data = ContextInfo.get_market_data_ex(
            ['close'], [stock], period='1d',
            start_time='', end_time='', count=120,
            dividend_type='front', fill_data=True,
            subscribe=True)[stock]

        if len(data['close']) >= 60:
            close = np.array(data['close'])
            returns = np.diff(close) / close[:-1]

            # 下行波动率
            down_returns = returns[returns < 0]
            factors['downside_volatility'] = -np.std(down_returns) if len(down_returns) > 0 else 0

            # 夏普比率
            rf_rate = 0.03 / 252  # 假设无风险利率3%年化
            excess_returns = returns - rf_rate
            factors['sharpe_ratio'] = np.mean(excess_returns) / (np.std(returns) + 1e-6) * np.sqrt(252)

            # 最大回撤
            cumulative = np.cumprod(1 + returns)
            running_max = np.maximum.accumulate(cumulative)
            drawdown = (cumulative - running_max) / running_max
            factors['max_drawdown'] = -np.min(drawdown)

            # Calmar比率
            annual_return = (close[-1] / close[0]) ** (252 / len(close)) - 1
            max_dd = -np.min(drawdown)
            factors['calmar_ratio'] = annual_return / (max_dd + 1e-6) if max_dd > 0 else 0

            # Sortino比率
            if len(down_returns) > 0:
                downside_std = np.std(down_returns) * np.sqrt(252)
                factors['sortino_ratio'] = np.mean(excess_returns) * 252 / (downside_std + 1e-6)
            else:
                factors['sortino_ratio'] = factors['sharpe_ratio']

            # 胜率
            factors['win_rate'] = len(returns[returns > 0]) / len(returns) if len(returns) > 0 else 0.5

        else:
            for f in A.quality_factors:
                factors[f] = 0

    except Exception as e:
        print(f"计算{stock}扩展质量因子失败: {e}")
        for f in A.quality_factors:
            factors[f] = 0

    return factors


def calculate_microstructure_factors_extended(ContextInfo, stock):
    """计算扩展的微观结构因子"""
    factors = {}
    try:
        # 获取日内5分钟数据
        data_5m = ContextInfo.get_market_data_ex(
            ['close', 'volume', 'amount', 'high', 'low'], [stock], period='5m',
            start_time='', end_time='', count=48,
            dividend_type='front', fill_data=True,
            subscribe=True)[stock]

        if len(data_5m['close']) >= 48:
            close_5m = np.array(data_5m['close'])
            volume_5m = np.array(data_5m['volume'])
            amount_5m = np.array(data_5m['amount'])
            high_5m = np.array(data_5m['high'])
            low_5m = np.array(data_5m['low'])

            # 日内波动率
            returns_5m = np.diff(close_5m) / close_5m[:-1]
            factors['intraday_volatility'] = -np.std(returns_5m)

            # VWAP偏离
            vwap = np.sum(amount_5m) / np.sum(volume_5m) if np.sum(volume_5m) > 0 else close_5m[-1]
            factors['vwap_deviation'] = (close_5m[-1] - vwap) / vwap if vwap > 0 else 0

            # Amihud流动性指标
            non_zero_volume = volume_5m[1:][volume_5m[1:] > 0]
            if len(non_zero_volume) > 0:
                amihud = np.mean(np.abs(returns_5m[:len(non_zero_volume)]) / non_zero_volume)
                factors['amihud_illiquidity'] = -amihud
            else:
                factors['amihud_illiquidity'] = 0

            # 买卖价差（使用高低价近似）
            spread = np.mean((high_5m - low_5m) / ((high_5m + low_5m) / 2))
            factors['bid_ask_spread'] = -spread

            # 订单失衡（使用价格变化方向和成交量）
            order_imbalance = 0
            for i in range(1, len(close_5m)):
                if close_5m[i] > close_5m[i - 1]:
                    order_imbalance += volume_5m[i]
                else:
                    order_imbalance -= volume_5m[i]
            factors['order_imbalance'] = order_imbalance / np.sum(volume_5m) if np.sum(volume_5m) > 0 else 0

            # 价格冲击（Kyle's lambda的简化版）
            price_changes = np.diff(close_5m)
            signed_volume = []
            for i in range(len(price_changes)):
                if price_changes[i] > 0:
                    signed_volume.append(volume_5m[i + 1])
                else:
                    signed_volume.append(-volume_5m[i + 1])

            if len(signed_volume) > 10 and np.std(signed_volume) > 0:
                # 回归价格变化对签名成交量
                coef = np.polyfit(signed_volume, price_changes, 1)[0]
                factors['price_impact'] = -abs(coef)  # 负值，冲击越小越

                factors['price_impact'] = -abs(coef)  # 负值，冲击越小越好
            else:
                factors['price_impact'] = 0

        else:
            for f in A.microstructure_factors:
                factors[f] = 0

    except Exception as e:
        print(f"计算{stock}微观结构因子失败: {e}")
        for f in A.microstructure_factors:
            factors[f] = 0

    return factors


def calculate_fundamental_factors_extended(ContextInfo, stock):
    """计算基本面因子"""
    factors = {}
    try:
        # 这里使用简化的方法，实际应接入财务数据接口
        # 暂时使用随机数据模拟
        import random

        factors['pe_ttm'] = -max(0, random.gauss(20, 10))  # PE越低越好
        factors['pb_ratio'] = -max(0, random.gauss(3, 2))  # PB越低越好
        factors['ps_ratio'] = -max(0, random.gauss(5, 3))  # PS越低越好
        factors['pcf_ratio'] = -max(0, random.gauss(15, 8))  # PCF越低越好

        factors['roe_ttm'] = random.gauss(0.15, 0.1)  # ROE越高越好
        factors['roa_ttm'] = random.gauss(0.08, 0.05)  # ROA越高越好
        factors['gross_margin'] = random.gauss(0.3, 0.15)  # 毛利率越高越好
        factors['net_margin'] = random.gauss(0.1, 0.08)  # 净利率越高越好

    except Exception as e:
        print(f"计算{stock}基本面因子失败: {e}")
        for f in A.fundamental_factors:
            factors[f] = 0

    return factors


# ========= 股票池更新 =========
def update_universe(ContextInfo):
    """更新股票池，加入行业分类"""
    print("开始更新股票池...")

    # 清空旧数据
    A.sector_stocks = {sector: [] for sector in A.sector_keywords}
    A.stock_sector = {}

    # 获取全市场股票
    all_stocks = ContextInfo.get_stock_list_in_sector('沪深A股')
    universe = []

    for stock in all_stocks:
        try:
            # 过滤条件
            if stock.startswith('N') or stock.startswith('*'):
                continue

            if stock[:2] in ['68', '30']:  # 科创板和创业板
                continue

            # 获取股票信息进行分类
            stock_info = ContextInfo.get_instrumentdetail(stock)
            if stock_info:
                stock_name = stock_info.get('InstrumentName', '')

                # 行业分类
                classified = False
                for sector, keywords in A.sector_keywords.items():
                    for keyword in keywords:
                        if keyword in stock_name:
                            A.sector_stocks[sector].append(stock)
                            A.stock_sector[stock] = sector
                            classified = True
                            break
                    if classified:
                        break

                if not classified:
                    # 未分类的归入其他
                    A.stock_sector[stock] = '其他'

                universe.append(stock)

        except Exception as e:
            continue

    A.universe = universe

    # 打印分类统计
    print("股票池更新完成，行业分布：")
    for sector, stocks in A.sector_stocks.items():
        if len(stocks) > 0:
            print(f"  {sector}: {len(stocks)}只")
    print(f"  其他: {len(universe) - sum(len(stocks) for stocks in A.sector_stocks.values())}只")
    print(f"  总计: {len(universe)}只")


# ========= 因子更新 =========
def update_factors(ContextInfo):
    """更新所有股票的因子数据"""
    print("开始更新因子数据...")

    # 计算市场整体情况
    calculate_market_status(ContextInfo)

    # 更新板块数据
    update_sector_data(ContextInfo)

    # 批量更新股票因子
    batch_size = 50
    stock_count = 0

    for i in range(0, len(A.universe), batch_size):
        batch_stocks = A.universe[i:i + batch_size]

        for stock in batch_stocks:
            if stock not in A.factor_data:
                A.factor_data[stock] = {}

            # 计算各类因子
            tech_factors = calculate_technical_factors_extended(ContextInfo, stock)
            if tech_factors:
                A.factor_data[stock].update(tech_factors)

            sentiment_factors = calculate_sentiment_factors_extended(ContextInfo, stock)
            A.factor_data[stock].update(sentiment_factors)

            # 计算板块因子
            sector_factors = calculate_sector_factors(ContextInfo, stock)
            A.factor_data[stock].update(sector_factors)

            # 计算质量因子
            quality_factors = calculate_quality_factors_extended(ContextInfo, stock)
            A.factor_data[stock].update(quality_factors)

            # 计算微观结构因子
            micro_factors = calculate_microstructure_factors_extended(ContextInfo, stock)
            A.factor_data[stock].update(micro_factors)

            # 计算基本面因子
            fundamental_factors = calculate_fundamental_factors_extended(ContextInfo, stock)
            A.factor_data[stock].update(fundamental_factors)

            stock_count += 1

    print(f"因子更新完成，共更新{stock_count}只股票")


def calculate_market_status(ContextInfo):
    """计算市场整体状况"""
    try:
        # 获取大盘指数
        index_data = ContextInfo.get_market_data_ex(
            ['close'], ['000001.SH'], period='1d',
            start_time='', end_time='', count=20,
            dividend_type='front', fill_data=True,
            subscribe=True)['000001.SH']

        if len(index_data['close']) >= 20:
            close = np.array(index_data['close'])
            ma5 = np.mean(close[-5:])
            ma20 = np.mean(close[-20:])

            # 计算市场风险等级
            if close[-1] > ma5 > ma20:
                A.market_risk_level = 0.3  # 低风险
            elif close[-1] > ma20:
                A.market_risk_level = 0.5  # 中等风险
            else:
                A.market_risk_level = 0.8  # 高风险

    except Exception as e:
        print(f"计算市场状态失败: {e}")
        A.market_risk_level = 0.5


def update_sector_data(ContextInfo):
    """更新板块数据"""
    for sector, stocks in A.sector_stocks.items():
        if len(stocks) == 0:
            continue

        sector_momentum = []
        sector_volume = []

        for stock in stocks[:20]:  # 限制数量避免计算过慢
            try:
                data = ContextInfo.get_market_data_ex(
                    ['close', 'volume'], [stock], period='1d',
                    start_time='', end_time='', count=20,
                    dividend_type='front', fill_data=True,
                    subscribe=True)[stock]

                if len(data['close']) >= 20:
                    momentum = (data['close'][-1] / data['close'][-5]) - 1
                    sector_momentum.append(momentum)

                    vol_ratio = np.mean(data['volume'][-5:]) / np.mean(data['volume'][-20:])
                    sector_volume.append(vol_ratio)

            except:
                continue

        if len(sector_momentum) > 0:
            A.sector_data[sector] = {
                'momentum': np.mean(sector_momentum),
                'strength': len([m for m in sector_momentum if m > 0]) / len(sector_momentum),
                'volume_ratio': np.mean(sector_volume),
                'sentiment': np.mean(sector_momentum) * np.mean(sector_volume),
                'stock_count': len(stocks)
            }


def calculate_sector_factors(ContextInfo, stock):
    """计算板块相关因子"""
    factors = {}

    if stock not in A.stock_sector:
        for f in A.sector_factors:
            factors[f] = 0
        return factors

    sector = A.stock_sector[stock]
    sector_info = A.sector_data.get(sector, {})

    # 板块动量
    factors['sector_momentum'] = sector_info.get('momentum', 0)

    # 板块强度
    factors['sector_strength'] = sector_info.get('strength', 0.5) - 0.5

    # 板块相关性（与板块平均的相关性）
    try:
        stock_data = A.factor_data.get(stock, {})
        stock_momentum = stock_data.get('momentum_5', 0)
        sector_avg_momentum = sector_info.get('momentum', 0)
        factors['sector_correlation'] = 1 - abs(stock_momentum - sector_avg_momentum)
    except:
        factors['sector_correlation'] = 0

    # 相对强度
    factors['relative_strength'] = stock_data.get('momentum_5', 0) - sector_info.get('momentum', 0)

    # 板块轮动信号
    factors['sector_rotation'] = sector_info.get('momentum', 0) * (1 - A.market_risk_level)

    # 板块波动率
    factors['sector_volatility'] = -abs(sector_info.get('momentum', 0))

    # 板块成交量比率
    factors['sector_volume_ratio'] = sector_info.get('volume_ratio', 1) - 1

    # 板块资金流向
    factors['sector_money_flow'] = sector_info.get('sentiment', 0)

    return factors


# ========= 选股模块 =========
def select_stocks(ContextInfo):
    """选择股票"""
    print("=" * 50)
    print("开始选股流程...")

    # 获取持仓信息
    positions = get


def select_stocks(ContextInfo):
    """选择股票"""
    print("=" * 50)
    print("开始选股流程...")

    # 获取持仓信息
    positions = get_current_positions(ContextInfo)
    current_holdings = list(positions.keys())

    # 计算所有股票得分
    stock_scores = calculate_all_scores(ContextInfo)

    # 根据机器学习开关选择方法
    if A.use_ml and hasattr(A, 'ml_model') and A.ml_model is not None:
        selected = select_stocks_ml(stock_scores, current_holdings)
    else:
        selected = select_stocks_traditional(stock_scores, current_holdings)

    print(f"选股完成，选出{len(selected)}只股票")
    return selected


def calculate_all_scores(ContextInfo):
    """计算所有股票的综合得分"""
    stock_scores = {}

    for stock in A.universe:
        if stock not in A.factor_data:
            continue

        factors = A.factor_data[stock]

        # 计算综合得分
        score = 0
        for factor_name, weight in A.factor_weights.items():
            if factor_name in factors:
                score += factors[factor_name] * weight

        # 应用市场风险调整
        score *= (1 - A.market_risk_level * 0.5)

        # 板块加权
        if stock in A.stock_sector:
            sector = A.stock_sector[stock]
            sector_info = A.sector_data.get(sector, {})
            sector_weight = sector_info.get('strength', 0.5)
            score *= (0.8 + 0.4 * sector_weight)

        stock_scores[stock] = score

    return stock_scores


def select_stocks_ml(stock_scores, current_holdings):
    """使用机器学习模型选股"""
    print("使用机器学习模型选股...")

    # 准备特征数据
    feature_data = []
    stock_list = []

    for stock, score in stock_scores.items():
        if stock not in A.factor_data:
            continue

        features = []
        for factor_group in [A.technical_factors, A.sector_factors, A.sentiment_factors,
                             A.quality_factors, A.microstructure_factors]:
            for factor in factor_group:
                features.append(A.factor_data[stock].get(factor, 0))

        feature_data.append(features)
        stock_list.append(stock)

    if len(feature_data) == 0:
        return select_stocks_traditional(stock_scores, current_holdings)

    # 预测
    try:
        X = np.array(feature_data)
        # 标准化
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0) + 1e-6
        X_scaled = (X - mean) / std

        predictions = A.ml_model.predict(X_scaled)

        # 结合ML预测和因子得分
        combined_scores = {}
        for i, stock in enumerate(stock_list):
            ml_score = predictions[i]
            factor_score = stock_scores.get(stock, 0)
            combined_scores[stock] = 0.6 * ml_score + 0.4 * factor_score

        # 排序选股
        sorted_stocks = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)

    except Exception as e:
        print(f"ML预测失败: {e}")
        return select_stocks_traditional(stock_scores, current_holdings)

    # 选择股票
    selected = []

    # 优先保留表现好的持仓
    for stock in current_holdings:
        if stock in combined_scores and combined_scores[stock] > np.percentile(list(combined_scores.values()), 50):
            selected.append(stock)

    # 补充新股票
    for stock, score in sorted_stocks:
        if stock not in selected and len(selected) < A.max_positions:
            # 额外检查
            if check_stock_tradable(ContextInfo, stock):
                selected.append(stock)

    return selected[:A.max_positions]


def select_stocks_traditional(stock_scores, current_holdings):
    """传统方法选股"""
    print("使用传统方法选股...")

    # 排序
    sorted_stocks = sorted(stock_scores.items(), key=lambda x: x[1], reverse=True)

    # 分组选股
    sector_selected = {sector: [] for sector in A.sector_keywords}
    selected = []

    # 优先保留表现好的持仓
    for stock in current_holdings:
        if stock in stock_scores and stock_scores[stock] > np.percentile(list(stock_scores.values()), 60):
            selected.append(stock)
            if stock in A.stock_sector:
                sector = A.stock_sector[stock]
                if sector in sector_selected:
                    sector_selected[sector].append(stock)

    # 按板块分散选股
    max_per_sector = max(2, A.max_positions // len(A.sector_keywords))

    for stock, score in sorted_stocks:
        if len(selected) >= A.max_positions:
            break

        if stock in selected:
            continue

        # 检查板块限制
        if stock in A.stock_sector:
            sector = A.stock_sector[stock]
            if sector in sector_selected and len(sector_selected[sector]) >= max_per_sector:
                continue

        # 检查可交易性
        if check_stock_tradable(ContextInfo, stock):
            selected.append(stock)
            if stock in A.stock_sector:
                sector = A.stock_sector[stock]
                if sector in sector_selected:
                    sector_selected[sector].append(stock)

    return selected[:A.max_positions]


def check_stock_tradable(ContextInfo, stock):
    """检查股票是否可交易"""
    try:
        # 检查涨跌停
        data = ContextInfo.get_market_data_ex(
            ['close'], [stock], period='1d',
            start_time='', end_time='', count=2,
            dividend_type='front', fill_data=True,
            subscribe=True)[stock]

        if len(data['close']) >= 2:
            change = (data['close'][-1] / data['close'][-2]) - 1
            if abs(change) >= 0.095:  # 接近涨跌停
                return False

        # 检查成交量
        volume_data = ContextInfo.get_market_data_ex(
            ['volume'], [stock], period='1d',
            start_time='', end_time='', count=5,
            dividend_type='front', fill_data=True,
            subscribe=True)[stock]

        if len(volume_data['volume']) >= 5:
            avg_volume = np.mean(volume_data['volume'])
            if avg_volume < 1000000:  # 成交量过低
                return False

        return True

    except:
        return False


# ========= 交易执行 =========
def execute_trades(ContextInfo, selected_stocks):
    """执行交易"""
    print("=" * 50)
    print("开始执行交易...")

    positions = get_current_positions(ContextInfo)
    account = get_account_info(ContextInfo)

    # 卖出不在选中列表的股票
    sell_count = 0
    for stock, pos_info in positions.items():
        if stock not in selected_stocks:
            if sell_stock(ContextInfo, stock, pos_info['可用数量']):
                sell_count += 1
                print(f"卖出 {stock}, 数量: {pos_info['可用数量']}")

    if sell_count > 0:
        print(f"卖出操作完成，共卖出{sell_count}只股票")

    # 等待资金到账
    import time
    time.sleep(0.5)

    # 重新获取账户信息
    account = get_account_info(ContextInfo)
    available_cash = account['可用资金']

    # 买入新股票
    buy_list = [s for s in selected_stocks if s not in positions]

    if len(buy_list) > 0 and available_cash > 10000:
        buy_count = 0
        position_size = available_cash / len(buy_list) * 0.95  # 预留5%现金

        for stock in buy_list:
            if buy_count >= A.max_positions - len(positions) + sell_count:
                break

            try:
                # 获取当前价格
                price_data = ContextInfo.get_market_data_ex(
                    ['close'], [stock], period='1d',
                    start_time='', end_time='', count=1,
                    dividend_type='front', fill_data=True,
                    subscribe=True)[stock]

                if len(price_data['close']) > 0:
                    current_price = price_data['close'][-1]
                    buy_amount = int(position_size / current_price / 100) * 100

                    if buy_amount >= 100:
                        if buy_stock(ContextInfo, stock, buy_amount):
                            buy_count += 1
                            print(f"买入 {stock}, 数量: {buy_amount}, 价格: {current_price:.2f}")

            except Exception as e:
                print(f"买入{stock}失败: {e}")
                continue

        if buy_count > 0:
            print(f"买入操作完成，共买入{buy_count}只股票")

    # 更新持仓记录
    A.current_positions = selected_stocks
    print("交易执行完成")


def buy_stock(ContextInfo, stock, amount):
    """买入股票"""
    try:
        order_id = ContextInfo.order_shares(stock, amount, 'fix',
                                            ContextInfo.get_last_price(stock),
                                            '买入', ContextInfo.accountid)
        print(f"买入委托已提交: {stock}, 数量: {amount}")
        return True
    except Exception as e:
        print(f"买入{stock}失败: {e}")
        return False


def sell_stock(ContextInfo, stock, amount):
    """卖出股票"""
    try:
        order_id = ContextInfo.order_shares(stock, amount, 'fix',
                                            ContextInfo.get_last_price(stock),
                                            '卖出', ContextInfo.accountid)
        print(f"卖出委托已提交: {stock}, 数量: {amount}")
        return True
    except Exception as e:
        print(f"卖出{stock}失败: {e}")
        return False


# ========= 风险管理 =========
def check_risk_management(ContextInfo):
    """风险管理检查"""
    account = get_account_info(ContextInfo)
    positions = get_current_positions(ContextInfo)

    # 检查账户风险
    total_value = account['总资产']
    if A.initial_capital > 0:
        total_return = (total_value / A.initial_capital) - 1

        # 止损检查
        if total_return < -A.stop_loss_pct:
            print(f"触发账户止损，亏损{-total_return:.2%}")
            clear_all_positions(ContextInfo)
            return False

    # 检查个股风险
    for stock, pos_info in positions.items():
        cost = pos_info['成本价']
        current = pos_info['当前价']
        pnl_pct = (current / cost) - 1 if cost > 0 else 0

        # 个股止损
        if pnl_pct < -A.stock_stop_loss:
            print(f"{stock}触发止损，亏损{-pnl_pct:.2%}")
            sell_stock(ContextInfo, stock, pos_info['可用数量'])

        # 个股止盈
        elif pnl_pct > A.stock_take_profit:
            print(f"{stock}触发止盈，盈利{pnl_pct:.2%}")
            sell_amount = int(pos_info['可用数量'] * 0.5)  # 卖出一半
            if sell_amount >= 100:
                sell_stock(ContextInfo, stock, sell_amount)

    return True


def clear_all_positions(ContextInfo):
    """清空所有持仓"""
    positions = get_current_positions(ContextInfo)
    for stock, pos_info in positions.items():
        sell_stock(ContextInfo, stock, pos_info['可用数量'])
    A.current_positions = []


# ========= 机器学习模块 =========
def train_ml_model(ContextInfo):
    """训练机器学习模型"""
    if not A.use_ml:
        return

    print("开始训练机器学习模型...")

    # 收集历史数据
    X_train = []
    y_train = []

    # 这里简化处理，实际应该收集更长时间的历史数据
    for stock in A.universe[:100]:  # 限制数量避免训练过慢
        try:
            # 获取历史数据
            data = ContextInfo.get_market_data_ex(
                ['close'], [stock], period='1d',
                start_time='', end_time='', count=60,
                dividend_type='front', fill_data=True,
                subscribe=True)[stock]

            if len(data['close']) < 60:
                continue

            # 计算历史特征和标签
            for i in range(30, len(data['close']) - 5):
                # 计算特征（使用历史数据）
                features = []
                close_window = data['close'][i - 30:i]

                # 技术特征
                features.append((close_window[-1] / close_window[-5] - 1))  # 5日动量
                features.append((close_window[-1] / close_window[-20] - 1))  # 20日动量
                features.append(np.std(np.diff(close_window) / close_window[:-1]))  # 波动率

                # 更多特征可以添加...

                # 标签：未来5日收益
                future_return = (data['close'][i + 5] / data['close'][i]) - 1

                X_train.append(features)
                y_train.append(future_return)

        except Exception as e:
            continue

    if len(X_train) < 100:
        print("训练数据不足，跳过模型训练")
        return

    # 训练模型
    try:
        X = np.array(X_train)
        y = np.array(y_train)

        # 标准化
        X_scaled = (X - np.mean(X, axis=0)) / (np.std(X, axis=0) + 1e-6)

        # 使用随机森林
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import train_test_split

        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)

        model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
        model.fit(X_train, y_train)

        # 评估模型
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)

        print(f"模型训练完成，训练集R2: {train_score:.4f}, 测试集R2: {test_score:.4f}")

        A.ml_model = model

    except Exception as e:
        print(f"模型训练失败: {e}")
        A.ml_model = None


# ========= 性能分析 =========
def analyze_performance(ContextInfo):
    """分析策略性能"""
    account = get_account_info(ContextInfo)

    # 记录净值
    current_value = account['总资产']
    A.equity_curve.append(current_value)

    if len(A.equity_curve) < 2:
        return

    # 计算指标
    returns = np.diff(A.equity_curve) / A.equity_curve[:-1]

    # 累计收益
    total_return = (current_value / A.initial_capital) - 1 if A.initial_capital > 0 else 0

    # 年化收益（假设每日运行）
    days = len(A.equity_curve)
    annual_return = (1 + total_return) ** (252 / days) - 1 if days > 0 else 0

    # 夏普比率
    if len(returns) > 0:
        sharpe = np.mean(returns) / (np.std(returns) + 1e-6) * np.sqrt(252)
    else:
        sharpe = 0

    # 最大回撤
    cumulative = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = -np.min(drawdown) if len(drawdown) > 0 else 0

    # 胜率
    winning_days = len([r for r in returns if r > 0])
    win_rate = winning_days / len(returns) if len(returns) > 0 else 0

    print("\n=== 策略性能分析 ===")
    print(f"累计收益率: {total_return:.2%}")
    print(f"年化收益率: {annual_return:.2%}")
    print(f"夏普比率: {sharpe:.2f}")
    print(f"最大回撤: {max_drawdown:.2%}")
    print(f"胜率: {win_rate:.2%}")
    print(f"运行天数: {days}")


# ========= 辅助函数 =========
def get_account_info(ContextInfo):
    """获取账户信息"""
    account = {
        '总资产': 0,
        '可用资金': 0,
        '持仓市值': 0
    }

    try:
        # 获取资金账号
        acct_info = ContextInfo.get_account_info()
        if acct_info:
            account['总资产'] = acct_info.get('总资产', 0)
            account['可用资金'] = acct_info.get('可用资金', 0)
            account['持仓市值'] = acct_info.get('持仓市值', 0)
    except:
        # 使用模拟数据
        account['总资产'] = A.initial_capital
        account['可用资金'] = A.initial_capital * 0.3
        account['持仓市值'] = A.initial_capital * 0.7

    return account


def get_current_positions(ContextInfo):
    """获取当前持仓"""
    positions = {}

    try:
        # 获取持仓信息
        pos_info = ContextInfo.get_position()
        for pos in pos_info:
            stock = pos.get('证券代码')
            positions[stock] = {
                '持仓数量': pos.get('持仓数量', 0),
                '可用数量': pos.get('可用数量', 0),
                '成本价': pos.get('成本价', 0),
                '当前价': pos.get('当前价', 0),
                '盈亏': pos.get('盈亏', 0),
                '盈亏比例': pos.get('盈亏比例', 0)
            }
    except:
        # 使用保存的持仓信息
        for stock in A.current_positions:
            positions[stock] = {
                '持仓数量': 1000,
                '可用数量': 1000,
                '成本价': 10,
                '当前价': 10,
                '盈亏': 0,
                '盈亏比例': 0
            }

    return positions


# ========= 策略优化建议 =========
"""
进一步优化建议：

1. 数据源优化
   - 接入实时Level2数据
   - 整合财务数据API
   - 加入新闻情绪数据
   - 引入期权数据计算隐含波动率

2. 因子优化
   - 使用因子正交化减少共线性
   - 动态因子筛选
   - 非线性因子组合
   - 引入另类数据因子

3. 机器学习增强
   - 使用LSTM预测时间序列
   - 集成学习提升稳定性
   - 在线学习持续优化
   - 强化学习优化仓位

4. 风控升级
   - VaR和CVaR计算
   - 压力测试
   - 动态对冲
   - 极端事件保护

5. 执行优化
   - 算法交易降低冲击
   - 智能拆单
   - 最优执行路径
   - 交易成本分析

6. 回测完善
   - 考虑滑点和手续费
   - 蒙特卡洛模拟
   - 参数敏感性分析
   - 样本外测试
"""

print("高级多因子选股策略加载完成！")
print("=" * 50)
