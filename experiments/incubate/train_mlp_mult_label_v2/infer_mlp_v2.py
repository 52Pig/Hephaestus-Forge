# -*- coding: utf-8 -*-
import sys
import datetime
import os
import json
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from utils import utils
from train_mlp_v1 import MultiClassStockModel, RollingNormalizer

fw_debug = open('D:/tool/dataset/backtest_summary/backtest_debug.infer_mlp_v2.txt', 'w')


class StockModelPredictor:
    def __init__(self, model_path):
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()
        # 打印设备信息
        if self.device.type == "cuda":
            print(f"使用GPU进行推理: {torch.cuda.get_device_name(0)}")
        else:
            print("使用CPU进行推理")

    def _load_model(self):
        # 加载模型检查点
        checkpoint = torch.load(self.model_path, map_location=torch.device('cpu'))

        # 关键修复：正确加载滚动归一化器
        rolling_normalizer = None
        if 'rolling_normalizer_path' in checkpoint:
            # 确保RollingNormalizer类已导入
            rolling_normalizer = RollingNormalizer.load(checkpoint['rolling_normalizer_path'])
        else:
            raise ValueError("检查点中缺少rolling_normalizer_path信息")

        # 从检查点获取配置
        config = checkpoint['config']

        # 创建模型实例 - 传递有效的rolling_normalizer
        model = MultiClassStockModel(
            num_classes=config['num_classes'],
            rolling_normalizer=rolling_normalizer  # 传递加载的归一化器
        )

        # 加载模型权重
        state_dict = checkpoint['model_state_dict']
        #state_dict.pop('combined_fc.9.weight', None)
        #state_dict.pop('combined_fc.9.bias', None)
        # model.load_state_dict(state_dict, strict=False)
        model.load_state_dict(state_dict)
        return model

    def preprocess_input(self, raw_data):
        """将原始输入转换为模型需要的张量格式"""
        features = {}

        # 整数特征
        int_features = ['code', 'year', 'month', 'day', 'hour', 'minute', 'day_of_week']
        for key in int_features:
            if key in raw_data:
                features[key] = torch.tensor([raw_data[key]], dtype=torch.long).to(self.device)

        # 浮点数特征
        float_features = ['open', 'close', 'high', 'low', 'volume',
                          'minute_sin', 'minute_cos', 'hour_sin', 'hour_cos',
                          'day_sin', 'day_cos', 'month_sin', 'month_cos']
        for key in float_features:
            if key in raw_data:
                features[key] = torch.tensor([raw_data[key]], dtype=torch.float32).to(self.device)

        return features

    def predict(self, features):
        """使用模型进行预测"""
        # 准备输入数据
        device_features = {k: v.to(self.device) for k, v in features.items()}

        with torch.no_grad():
            logits = self.model(device_features)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

        return preds.cpu().numpy(), probs.cpu().numpy()






class ModelBacktester:
    def __init__(self, config):
        self.code2index = dict()
        self.config = config
        self.predictor = StockModelPredictor("./saved_models/stock_model_finalv2.pth")  # 初始化模型预测器
        self.model_cache = {}  # 缓存模型预测结果
        self._load_code_index()
        print(self.code2index)

    def _load_code_index(self):
        """加载股票代码到索引的映射"""
        lookup_file = self.config.get('lookup_code_file', "D:/tool/dataset/lookup_stock_code.json")
        if os.path.exists(lookup_file):
            with open(lookup_file, 'r', encoding='utf-8') as f:
                vv = json.load(f)
                for k, v in vv.items():
                    kk = k.split('.')[0]
                    self.code2index[kk] = v

            print(f"Loaded stock code index mapping, size: {len(self.code2index)}")
        else:
            print(f"Warning: Stock code lookup file not found: {lookup_file}")



    def load_stock_data(self, data_dir, target_codes, start_date=None, end_date=None):
        """加载所有目标股票的收盘价数据"""
        # 转换起始日期和结束日期为date对象
        print(start_date, end_date)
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

        files = []
        for f in os.listdir(data_dir):
            if f.startswith('hs_quant_base_') and f.endswith('.json'):
                date_str = f.split('_')[3].split('.')[0]
                date = datetime.datetime.strptime(date_str, '%Y%m%d').date()
                files.append((date, os.path.join(data_dir, f)))
        files.sort(key=lambda x: x[0])

        # 根据日期范围过滤文件
        if start_date is not None or end_date is not None:
            files = [
                (date, path) for date, path in files
                if (start_date is None or date >= start_date) and
                   (end_date is None or date <= end_date)
            ]
        print(f"files={files}")
        trading_dates = [date for date, _ in files]  # 提取回测区间内交易日

        stock_data = {code: {'dates': [], 'ops':[], 'closes': [], 'volumes': [], 'highs': [], 'lows':[]} for code in target_codes}
        ind = 0
        for date, file_path in files:
            date_str = date.strftime('%Y-%m-%d')
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    ind += 1
                    if ind % 50000 == 0:
                        print(f"processed data row_num = {ind}")
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except:
                        continue
                    for code in data.keys():
                        if code in target_codes:
                            stock_info = data[code]
                            if 'd' in stock_info and stock_info['d']:
                                # 计算日级别成交量（所有分钟成交量之和）
                                # day_volume = sum(minute_data[5] for minute_data in stock_info['d'])
                                # 获取当日14：40的收盘价
                                day_volume = 0
                                last_minute_data = stock_info['d'][-1]
                                max_price = 0
                                low_price = 0
                                if len(stock_info['d']) > 21:
                                    last_minute_data = stock_info['d'][-20]
                                    day_volume = sum(minute_data[5] for minute_data in stock_info['d'][:-20])
                                    max_price = max(minute_data[3] for minute_data in stock_info['d'][:-20])
                                    low_price = min(minute_data[4] for minute_data in stock_info['d'][:-20])
                                    open_price = last_minute_data[1]

                                    # day_volume = last_minute_data[5]
                                    close_price = last_minute_data[2]
                                # high_price = last_minute_data[3]
                                # max_price = max(minute_data[3] for minute_data in stock_info['d'])
                                # low_price = max(minute_data[4] for minute_data in stock_info['d'])
                                #     volume只用2:40:组合表现:
                                #     总收益率: 70.75 %
                                #     最大回撤: 23.88 %
                                #     夏普比率: 1.7357
                                #     耗时: 3477.23
                                #     秒

                                    stock_data[code]['dates'].append(date_str)
                                    # stock_data[code]['ops'].append(close_price)
                                    stock_data[code]['ops'].append(open_price)

                                    stock_data[code]['closes'].append(close_price)
                                    stock_data[code]['highs'].append(max_price)
                                    stock_data[code]['lows'].append(low_price)
                                    stock_data[code]['volumes'].append(day_volume)


        return stock_data, trading_dates  # 返回股票数据和交易日列表

    def load_index_data(self, index_data_dir, start_date=None, end_date=None):
        """加载上证指数数据
        date, open, close, high, low, volume, amount, 振幅，涨跌幅，涨跌额，换手率
        """
        # 转换起始日期和结束日期为date对象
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

        index_files = []
        for f in os.listdir(index_data_dir):
            if f.startswith('hs_index_base_') and f.endswith('.json'):
                date_str = f.split('_')[3].split('.')[0]
                date = datetime.datetime.strptime(date_str, '%Y%m%d').date()
                index_files.append((date, os.path.join(index_data_dir, f)))
        index_files.sort(key=lambda x: x[0])

        # 根据日期范围过滤文件
        if start_date is not None or end_date is not None:
            index_files = [
                (date, path) for date, path in index_files
                if (start_date is None or date >= start_date) and
                   (end_date is None or date <= end_date)
            ]

        index_data = {'dates': [], 'opens': []}
        for date, file_path in index_files:
            date_str = date.strftime('%Y-%m-%d')
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except:
                        continue
                    # 上证指数代码为'sh000001'
                    if '000001' in data:
                        index_info = data['000001']
                        if 'd' in index_info and index_info['d']:
                            # 获取开盘价（第一分钟的开盘价），9:33分的close
                            open_price = index_info['d'][2][2]
                            index_data['dates'].append(date_str)
                            index_data['opens'].append(open_price)
        # 计算MA5
        df_index = pd.DataFrame(index_data)
        df_index['date'] = pd.to_datetime(df_index['dates'])
        df_index.set_index('date', inplace=True)
        df_index['ma5'] = df_index['opens'].rolling(window=5, min_periods=1).mean()
        return df_index

    def get_model_prediction(self, code, date, features):
        """获取模型预测结果（带缓存）"""
        code_index = self.code2index.get(code.split('.')[0], -1)
        if code_index == -1:
            print(f"Warning: No index found for stock code {code}")

        # 准备模型输入特征
        raw_input = {
            'open': features['open'],
            'close': features['close'],
            'high': features['high'],
            'low': features['low'],
            'volume': features['volume'],
            'code': int(code_index),
            'year': date.year,
            'month': date.month,
            'day': date.day,
            'hour': 14,  # 假设下午2点交易
            'minute': 30,  # 假设下午2:30
            'day_of_week': date.weekday(),
            # 添加周期特征（示例值）
            'minute_sin': np.sin(2 * np.pi * 30 / 60),
            'minute_cos': np.cos(2 * np.pi * 30 / 60),
            'hour_sin': np.sin(2 * np.pi * 14 / 24),
            'hour_cos': np.cos(2 * np.pi * 14 / 24),
            'day_sin': np.sin(2 * np.pi * date.day / 31),
            'day_cos': np.cos(2 * np.pi * date.day / 31),
            'month_sin': np.sin(2 * np.pi * date.month / 12),
            'month_cos': np.cos(2 * np.pi * date.month / 12)
        }

        # 使用模型进行预测
        processed_input = self.predictor.preprocess_input(raw_input)
        _, probs = self.predictor.predict(processed_input)

        # 提取预测概率
        probabilities = probs[0]  # 形状为 (num_classes,)
        sorted_indices = np.argsort(probabilities)[::-1]  # 从大到小排序

        # 保存预测结果
        prediction = {
            'probabilities': probabilities,
            'top_class': sorted_indices[0],
            'top_prob': probabilities[sorted_indices[0]]
        }
        top_class = prediction['top_class']
        top_prob = prediction['top_prob']

        dd = dict()
        # 转换 NumPy 类型为 Python 原生类型
        if isinstance(top_class, np.integer):
            top_class = int(top_class)
        if isinstance(top_prob, (np.floating, np.integer)):
            top_prob = float(top_prob)  # 如果概率是浮点数

        dd['code'] = code
        dd['top_class'] = top_class
        dd['top_prob'] = top_prob
        fw_debug.write(str(date) + ":" + json.dumps(dd, ensure_ascii=False) + "\n")
        return prediction

    def backtest_stock(self, code, dates, ops, closes, highs, lows, volumes, global_trading_dates, sh_index_ma5):
        """对单个股票进行回测，返回策略信号、收益、累计收益和最大回撤"""
        # 确保所有数组长度一致
        min_len = min(len(dates), len(ops), len(closes), len(volumes), len(lows))
        dates = dates[:min_len]
        closes = closes[:min_len]
        volumes = volumes[:min_len]
        highs = highs[:min_len]
        lows = lows[:min_len]
        df = pd.DataFrame({'date': dates, 'open': ops, 'close': closes, 'low': lows, 'volume': volumes, 'high': highs})
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)
        df.sort_index(inplace=True)

        if df.empty:
            return None, None, None, None
        if len(df) < 30:
            return None, None, None, None
        # 使用全局交易日重新索引并填充
        df = df.reindex(global_trading_dates)
        # 确保上证指数数据与股票数据使用相同的日期索引
        # sh_index_ma5 = sh_index_ma5.reindex(global_trading_dates).ffill()
        # 仅对有效数据区域进行前向填充（从第一个有效日期开始）
        first_valid_idx = df['close'].first_valid_index()
        if first_valid_idx is not None:
            df.loc[first_valid_idx:, 'open'] = df.loc[first_valid_idx:, 'open'].ffill()
            df.loc[first_valid_idx:, 'close'] = df.loc[first_valid_idx:, 'close'].ffill()
            df.loc[first_valid_idx:, 'high'] = df.loc[first_valid_idx:, 'high'].ffill()
            df.loc[first_valid_idx:, 'low'] = df.loc[first_valid_idx:, 'low'].ffill()
        else:
            return None, None, None, None
        #     # 指数数据同样处理
        # valid_idx_idx = sh_index_ma5['ma5'].first_valid_index()
        # if valid_idx_idx:
        #     sh_index_ma5.loc[valid_idx_idx:, 'ma5'] = sh_index_ma5.loc[valid_idx_idx:, 'ma5'].ffill()

        # 计算移动平均时严格要求min_periods=窗口大小
        windows = [5, 10, 20, 30]
        for w in windows:
            df[f'ma{w}'] = df['close'].rolling(window=w, min_periods=w).mean()
            df[f'vol_ma{w}'] = df['volume'].rolling(window=w, min_periods=w).mean()

        # 信号生成时增加有效性检查
        position = [0] * len(df)
        cost_prices = np.full(len(df), np.nan)  # 存储持仓成本价
        trade_log = list()
        for i in range(1, len(df)):
            current_date = df.index[i]

            # 获取前一天的K线数据
            prev_data = df.iloc[i - 1]
            features = {
                'open': prev_data['open'],
                'close': prev_data['close'],
                'high': prev_data['high'],
                'low': prev_data['low'],
                'volume': prev_data['volume']
            }

            # 获取模型预测
            prediction = self.get_model_prediction(code, current_date, features)

            # 1. 买入条件：模型预测上涨概率高
            # buy_cond = prediction['top_prob'] > 0.3  # 阈值可调整
            # print(f"predict={prediction['probabilities']}")
            # sorted_indices = np.argsort(probabilities)[::-1]

            buy_cond = int(prediction['top_class']) >= 11

            # 2. 卖出条件：止损或止盈
            stop_loss = False
            is_high = False
            if position[i - 1] == 1 and not np.isnan(cost_prices[i - 1]):
                current_price = df['close'].iloc[i]
                # 止损：亏损5%触发
                if current_price <= cost_prices[i - 1] * 0.95:
                    stop_loss = True
                # 止盈：盈利20%以上
                if current_price > cost_prices[i - 1] * 1.2:
                    is_high = True

            # 模型预测下跌
            # sell_cond = (prediction['top_prob'] > 0.1 and int(prediction['top_class'] <= 10)) or stop_loss or is_high
            sell_cond = (int(prediction['top_class'] <= 10))

            # 交易逻辑
            if position[i - 1] == 0 and buy_cond:
                position[i] = 1
                cost_prices[i] = df['close'].iloc[i]
                # print(current_date, 'BUY', df['close'].iloc[i], f"Model predicted: class={prediction['top_class']}, prob={prediction['top_prob']:.2f}")
                trade_log.append((current_date, 'BUY', df['close'].iloc[i],
                                  f"Model predicted: class={prediction['top_class']}, prob={prediction['top_prob']:.2f}"))
            elif position[i - 1] == 1 and sell_cond:
                position[i] = 0
                cost_prices[i] = np.nan
                reason = "Sell signal"
                if stop_loss:
                    reason = "Stop loss"
                elif is_high:
                    reason = "Take profit"
                trade_log.append((current_date, 'SELL', df['close'].iloc[i],
                                  f"{reason}, Model: class={prediction['top_class']}, prob={prediction['top_prob']:.2f}"))
            else:
                position[i] = position[i - 1]
                cost_prices[i] = cost_prices[i - 1] if position[i] == 1 else np.nan

        df['signal'] = pd.Series(position, index=df.index).astype(bool)

        # 计算收益
        df['returns'] = df['close'].pct_change()
        df['strategy_returns'] = df['signal'].shift(1) * df['returns']
        df['cumulative_returns'] = (1 + df['strategy_returns'].fillna(0)).cumprod()

        # 计算最大回撤
        peak = df['cumulative_returns'].expanding().max()
        drawdown = (peak - df['cumulative_returns']) / peak
        df["drawdown"] = drawdown
        max_drawdown = drawdown.max()

        # 添加预测信息到DataFrame
        df['pred_class'] = np.nan
        df['pred_prob'] = np.nan

        for i in range(1, len(df)):
            current_date = df.index[i]
            prediction = self.get_model_prediction(code, current_date, df.iloc[i - 1].to_dict())
            df.loc[current_date, 'pred_class'] = prediction['top_class']
            df.loc[current_date, 'pred_prob'] = prediction['top_prob']

        return df['signal'], df['strategy_returns'], df['cumulative_returns'].iloc[-1] - 1, max_drawdown, df, trade_log

def save_individual_stock(code, df, output_dir):
    """保存单个股票数据到独立Excel文件"""
    try:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{code}_{timestamp}.xlsx"
        filepath = os.path.join(output_dir, filename)

        with pd.ExcelWriter(filepath, engine='xlsxwriter') as writer:
            # 原始数据表
            df.to_excel(
                writer,
                sheet_name='行情数据',
                index=True,
                float_format="%.4f"
            )

            # 信号明细表
            signal_df = pd.DataFrame({
                '日期': df.index,
                '收盘价': df['close'],
                '交易信号': df['signal'].astype(int)
            })
            signal_df.to_excel(
                writer,
                sheet_name='交易信号',
                index=False
            )

            # 添加基础分析
            analysis_df = pd.DataFrame({
                '指标': ['总收益率', '最大回撤', '交易次数'],
                '数值': [
                    df['cumulative_returns'].iloc[-1] - 1,
                    df['drawdown'].max(),
                    df['signal'].diff().abs().sum()
                ]
            })
            analysis_df.to_excel(
                writer,
                sheet_name='策略分析',
                index=False
            )

            # 新增交易日志表
            if 'trade_reason' in df.columns:
                log_df = pd.DataFrame({
                    '日期': df.index,
                    '收盘价': df['close'],
                    '交易信号': df['signal'].astype(int),
                    '交易原因': df['trade_reason']
                })
                log_df.to_excel(writer, sheet_name='交易日志', index=False)

        return True
    except Exception as e:
        print(f"保存失败 {code}: {str(e)}")
        return False


def calculate_strategy_capacity(df_dict, trading_dates):
    """计算策略容量"""
    capacity_results = {
        '股票代码': [],
        '日均成交量(万)': [],
        '建议最大持仓量(万)': [],
        '冲击成本估算(%)': [],
        '持仓占比(%)': []
    }

    # 计算市场总成交量
    market_volume = {}
    for date in trading_dates:
        date_str = date.strftime('%Y-%m-%d')
        market_volume[date_str] = 0
        for code, df in df_dict.items():
            # 确保索引是字符串格式
            df.index = df.index.astype(str)
            if 'volume' in df.columns:
                market_volume[date_str] += df.loc[date_str, 'volume']

    # 计算每只股票的容量指标
    for code, df in df_dict.items():
        if 'volume' not in df.columns or df.empty:
            continue
        # 确保索引是字符串格式
        df.index = df.index.astype(str)
        # 计算日均成交量
        avg_volume = df['volume'].mean()

        # 建议最大持仓量（日均成交量的5%）
        max_position_volume = avg_volume * 0.05

        # 估算冲击成本（简化模型）
        # 经验公式：冲击成本与交易量成反比
        avg_price = df['close'].mean()
        impact_cost = min(0.5, max(0.05, 0.1 * (1 / (avg_volume / 10000) ** 0.5)))  # 经验公式

        # 计算平均持仓占比
        if 'signal' in df.columns:
            holding_ratios = []
            for date in df.index:
                if df.loc[date, 'signal'] and date in market_volume:
                    if market_volume[date] > 0:
                        ratio = df.loc[date, 'volume'] / market_volume[date]
                        holding_ratios.append(ratio)
            avg_holding_ratio = np.mean(holding_ratios) * 100 if holding_ratios else 0
        else:
            avg_holding_ratio = 0

        capacity_results['股票代码'].append(code)
        capacity_results['日均成交量(万)'].append(avg_volume / 10000)
        capacity_results['建议最大持仓量(万)'].append(max_position_volume / 10000)
        capacity_results['冲击成本估算(%)'].append(impact_cost * 100)
        capacity_results['持仓占比(%)'].append(avg_holding_ratio)

    return pd.DataFrame(capacity_results)


def calculate_sharpe_ratio(returns, risk_free_rate=0.02, trading_days=252):
    """
    计算夏普比率
    returns: 日收益率序列
    risk_free_rate: 无风险利率（年化），默认为2%
    trading_days: 年化交易天数，默认为252天
    """
    if len(returns) == 0:
        return 0

    # 计算年化收益率
    annualized_return = (1 + returns).prod() ** (trading_days / len(returns)) - 1

    # 计算年化波动率
    annualized_volatility = returns.std() * np.sqrt(trading_days)

    # 计算夏普比率
    if annualized_volatility == 0:
        return 0
    sharpe_ratio = (annualized_return - risk_free_rate) / annualized_volatility

    return sharpe_ratio


if __name__ == '__main__':
    start_time = time.time()
    config = {
        # 'start_date':'2024-05-06',
        # 'end_date':'2024-12-30',
        'start_date': '2024-05-06',
        #'end_date':'2024-12-31',
        'end_date':'2025-08-15',
        'data_dir': 'D:/tool/dataset/quant_data',
        'stock_pool_file': 'D:/tool/dataset/stock_pools.json',
        'output_dir': 'D:/tool/dataset/backtest_results',
        'backtest_summary': 'D:/tool/dataset/backtest_summary',
        'exclude_codes': 'D:/tool/dataset/rma_exclude_pools.txt',
        'index_dir': 'D:/tool/dataset/index_data',
        'lookup_code_file': "D:/tool/dataset/lookup_stock_code.json"
    }
    os.makedirs(config['output_dir'], exist_ok=True)
    os.makedirs(config['backtest_summary'], exist_ok=True)
    backtester = ModelBacktester(config)

    ## 加载需要移除的股票
    exclude_codes = list()
    for i, line in enumerate(open(config['exclude_codes'])):
        a = line.rstrip('\r\n')
        if len(a) == 0:
            continue
        exclude_codes.append(a)


    # 读取股票池
    stfile = 'D:/tool/dataset/stock_pools.json'
    sc_dict = json.load(open(stfile))
    target_codes = list(sc_dict.keys())
    # target_codes = ['000926', '688037', '600188', '603229', '001331', '002962']
    # target_codes = ['002600', '002626', '601601', '688365', '002805']
    # 移除不在查找文件中的代码
    lookup_dict = backtester.code2index  # 直接从回测器获取查找字典
    target_codes = [code for code in target_codes if code in lookup_dict]

    # 加载数据
    # data_dir = '../artifacts/logs/quant_data'
    print("Loading stock data...")
    stock_data, trading_dates = backtester.load_stock_data(
              config['data_dir'], target_codes, config['start_date'], config['end_date'])
    print(f"Load stock data size={len(stock_data)},trading_dates={trading_dates}")

    # 将交易日转换为DatetimeIndex
    global_trading_dates = pd.to_datetime([d.strftime('%Y-%m-%d') for d in trading_dates])
    print("Loading index data...")
    index_df = backtester.load_index_data(config['index_dir'], config['start_date'], config['end_date'])  # 获取交易日列表
    print(f"Load index data size={len(index_df)}")
    if not index_df.empty:
        # 重新索引以匹配全局交易日
        index_df = index_df.reindex(global_trading_dates).ffill()
    else:
        # 创建一个空 DataFrame 避免后续错误
        index_df = pd.DataFrame(columns=['ma5'], index=global_trading_dates)

    # 存储各股票结果
    individual_results = {}
    signals_dict = {}
    returns_dict = {}
    df_dict = {}  # 新增：存储每个股票的DataFrame
    processed_count = 0
    # 跟踪每日持仓数量
    daily_position_count = {date: 0 for date in global_trading_dates}


    print("Backtesting individual stocks...")
    for code in target_codes:
        # if code != "688661":
        #     continue
        ## 排除科创板
        # if code.startswith("688"):
        #     continue
        ## 排除创业板
        if code.startswith("300") or code.startswith('301'):
            continue
        ## 排除科创板回测中效果差的内容
        # if code in exclude_codes:
        #     continue

        print(f"Processing {code}...")
        dates = stock_data[code]['dates']
        ops = stock_data[code]['ops']
        closes = stock_data[code]['closes']
        highs = stock_data[code]['highs']
        lows = stock_data[code]['lows']
        volumes = stock_data[code]['volumes']
        if not dates or len(dates) < 30:
            print(f"跳过 {code}，数据不足")
            continue

        # 传入全局交易日数据
        signal, strategy_returns, total_return, max_drawdown, df, trade_log = backtester.backtest_stock(code, dates, ops, closes, highs, lows, volumes, global_trading_dates, index_df)
        if signal is None:
            continue

        # 保存个股数据
        save_success = save_individual_stock(code, df, config['output_dir'])
        if save_success:
            processed_count += 1

            individual_results[code] = {
                '收益率': total_return,
                '最大回撤': max_drawdown,
                '交易次数': df['signal'].diff().abs().sum(),
                '年化收益率': (1 + total_return) ** (252 / len(df)) - 1 if len(df) > 0 else 0,
                '胜率': (df['strategy_returns'] > 0).mean() if not df.empty else 0,
                '夏普比率': calculate_sharpe_ratio(df['strategy_returns'])
            }

            # 更新每日持仓数量统计
            for date, pos in zip(df.index, df['signal']):
                if pos:
                    if date in daily_position_count:
                        daily_position_count[date] += 1
                    else:
                        daily_position_count[date] = 1

            print(f"→ 成功保存，收益率: {total_return:.2%},processed_count={processed_count},total_size={len(stock_data)}")

        # individual_results[code] = {
        #     'return': total_return,
        #     'max_drawdown': max_drawdown
        # }
        signals_dict[code] = signal
        returns_dict[code] = strategy_returns
        df_dict[code] = df

    if not individual_results:
        print("没有有效股票数据")
        sys.exit()

    # 对齐所有时间序列（使用全局交易日）
    print("Aligning time series...")
    all_dates = global_trading_dates  # 直接使用全局交易日

    # 构建统一数据框
    print("Building unified dataframe...")
    signals_data = {code: s.reindex(all_dates, fill_value=False) for code, s in signals_dict.items()}
    signals_df = pd.concat(signals_data, axis=1)
    returns_data = {code: s.reindex(all_dates, fill_value=0.0) for code, s in returns_dict.items()}
    returns_df = pd.concat(returns_data, axis=1)

    # 计算组合收益（保持不变）
    print("Calculating portfolio returns...")
    portfolio_returns = pd.Series(0.0, index=all_dates)

    for i in range(1, len(all_dates)):
        current_date = all_dates[i]
        prev_date = all_dates[i - 1]

        positions = signals_df.loc[prev_date]
        holding_codes = positions[positions].index
        n = len(holding_codes)

        if n == 0:
            continue

        daily_returns = returns_df.loc[current_date, holding_codes].mean()
        portfolio_returns.iloc[i] = daily_returns

    # 计算累计收益和最大回撤（保持不变）
    cumulative_returns = (1 + portfolio_returns).cumprod()
    peak = cumulative_returns.expanding().max()
    drawdown = (peak - cumulative_returns) / peak
    max_drawdown = drawdown.max()
    total_return = cumulative_returns.iloc[-1] - 1
    # 计算夏普比率
    sharpe_ratio = calculate_sharpe_ratio(portfolio_returns)

    print("\n组合表现:")
    print(f"总收益率: {total_return:.2%}")
    print(f"最大回撤: {max_drawdown:.2%}")
    print(f"夏普比率: {sharpe_ratio:.4f}")
    print(f"耗时: {time.time() - start_time:.2f}秒")

    # 新增：准备每日持仓统计数据
    daily_positions = pd.DataFrame({
        '日期': list(daily_position_count.keys()),
        '持仓数量': list(daily_position_count.values())
    })

    # 新增：计算持仓数量统计指标
    position_stats = {
        '平均持仓数量': daily_positions['持仓数量'].mean(),
        '最大持仓数量': daily_positions['持仓数量'].max(),
        '最小持仓数量': daily_positions['持仓数量'].min(),
        '持仓数量标准差': daily_positions['持仓数量'].std()
    }



    # 输出结果
    # # ========== 新增部分：保存个股表现到Excel ==========
    # print("\n正在保存个股表现到Excel...")
    # # 将字典转换为DataFrame
    # df_results = pd.DataFrame.from_dict(individual_results, orient='index')
    # df_results.reset_index(inplace=True)
    # df_results.columns = ['股票代码', '收益率', '最大回撤']
    #

    print("\n计算策略容量...")
    capacity_df = calculate_strategy_capacity(df_dict, global_trading_dates)

    portfolio_perf = pd.DataFrame({
            '指标': ['总收益率', '最大回撤', '夏普比率', '交易天数'],
            '值': [total_return, max_drawdown, sharpe_ratio, len(global_trading_dates)]
        })

    # 计算总体容量指标
    if not capacity_df.empty:
        # 计算策略整体容量（保守估计）
        min_position = capacity_df['建议最大持仓量(万)'].min()
        total_capacity = min_position * len(capacity_df) * 0.8  # 考虑分散持仓

        # 平均冲击成本
        avg_impact_cost = capacity_df['冲击成本估算(%)'].mean()

        # # 添加到组合表现
        # portfolio_perf = pd.DataFrame({
        #     '指标': ['总收益率', '最大回撤', '夏普比率', '交易天数', '策略容量(万元)', '平均冲击成本(%)'],
        #     '值': [total_return, max_drawdown, sharpe_ratio, len(global_trading_dates), total_capacity, avg_impact_cost]
        # })
        # 扩展portfolio_perf
        portfolio_perf = pd.concat([
            portfolio_perf,
            pd.DataFrame({
                '指标': ['策略容量(万元)', '平均冲击成本(%)'],
                '值': [total_capacity, avg_impact_cost]
            })
        ], ignore_index=True)


    # # 添加时间戳防止覆盖
    if df_dict:
        # 合并两个保存操作为单个文件
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f'{config["backtest_summary"]}/个股表现_{timestamp}.xlsx'

        # 使用xlsxwriter引擎（需提前安装：pip install xlsxwriter）
        with pd.ExcelWriter(output_filename, engine='xlsxwriter') as writer:
            # 1. 保存汇总统计（优化：禁用索引和标题格式）
            df_results = pd.DataFrame.from_dict(individual_results, orient='index')
            df_results.reset_index(inplace=True)
            df_results.columns = ['股票代码', '收益率', '最大回撤','夏普比率', '交易次数', '年化收益率', '胜率']
            df_results.to_excel(
                writer,
                sheet_name='汇总统计',
                index=False,  # 不保存行索引
                header=True,
                float_format="%.4f"  # 限制小数位数
            )

            # 2. 新增：保存每日持仓数量
            daily_positions.to_excel(
                writer,
                sheet_name='每日持仓数量',
                index=False
            )

            # 3. 新增：保存持仓数量统计
            stats_df = pd.DataFrame(list(position_stats.items()), columns=['指标', '值'])
            stats_df.to_excel(
                writer,
                sheet_name='持仓统计',
                index=False
            )

            # 4. 新增：保存组合表现
            # portfolio_perf = pd.DataFrame({
            #     '指标': ['总收益率', '最大回撤', '交易天数'],
            #     '值': [total_return, max_drawdown, len(global_trading_dates)]
            # })
            portfolio_perf.to_excel(
                writer,
                sheet_name='组合表现',
                index=False
            )

            # 新增：策略容量分析表
            if not capacity_df.empty:
                capacity_df.to_excel(
                    writer,
                    sheet_name='策略容量分析',
                    index=False,
                    float_format="%.2f"
                )

            # 组合表现表（已更新容量指标）
            portfolio_perf.to_excel(
                writer,
                sheet_name='组合表现',
                index=False
            )

            # 新增：容量汇总统计
            if not capacity_df.empty:
                capacity_stats = pd.DataFrame({
                    '指标': ['最小单股容量(万)', '最大单股容量(万)', '平均单股容量(万)', '总策略容量(万)'],
                    '值': [
                        capacity_df['建议最大持仓量(万)'].min(),
                        capacity_df['建议最大持仓量(万)'].max(),
                        capacity_df['建议最大持仓量(万)'].mean(),
                        total_capacity
                    ]
                })
                capacity_stats.to_excel(
                    writer,
                    sheet_name='容量汇总',
                    index=False
                )


        print(f"\n所有数据已保存到 {output_filename} (耗时: {time.time() - start_time:.2f}秒)")
    # df_results.to_excel(filename, index=False, float_format="%.4f")  # 保留4位小数
    # print(f"已保存到文件: {os.path.abspath(filename)}")


    # 可视化
    cumulative_returns.plot(title='Portfolio Cumulative Returns')
    plt.show()