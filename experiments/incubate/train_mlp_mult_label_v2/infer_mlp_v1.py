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
from train_mlp_v1 import MultiClassStockModel, RollingNormalizer

fw_debug = open('backtest_debug.txt', 'w')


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
        self.predictor = StockModelPredictor("saved_models/stock_model_finalv2.pth")  # 初始化模型预测器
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
                                day_volume = sum(minute_data[5] for minute_data in stock_info['d'])
                                # 获取当日14：40的收盘价
                                last_minute_data = stock_info['d'][-1]
                                if len(stock_info['d']) > 21:
                                    last_minute_data = stock_info['d'][-20]
                                close_price = last_minute_data[2]
                                # high_price = last_minute_data[3]
                                max_price = max(minute_data[3] for minute_data in stock_info['d'])
                                low_price = max(minute_data[4] for minute_data in stock_info['d'])

                                stock_data[code]['dates'].append(date_str)

                                stock_data[code]['ops'].append(close_price)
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
        ##
        df_index['ma5'] = df_index['opens'].rolling(window=5, min_periods=1).mean()
        return df_index

    def get_model_prediction(self, code, date, features):
        """获取模型预测结果（带缓存）"""
        cache_key = f"{code}_{date}"

        # if cache_key in self.model_cache:
        #     return self.model_cache[cache_key]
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
            'code': code,
            'probabilities': probabilities,
            'top_class': sorted_indices[0],
            'top_prob': probabilities[sorted_indices[0]]
        }
        top_class = prediction['top_class']
        top_prob = prediction['top_prob']

        # print(f"[DEBUG]code={code},top_class={top_class},top_prob={top_prob}")
        dd = dict()
        # 转换 NumPy 类型为 Python 原生类型
        if isinstance(top_class, np.integer):
            top_class = int(top_class)
        if isinstance(top_prob, (np.floating, np.integer)):
            top_prob = float(top_prob)  # 如果概率是浮点数

        dd['code'] = code
        dd['top_class'] = top_class
        dd['top_prob'] = top_prob
        fw_debug.write(str(date) + ":" + json.dumps(dd, ensure_ascii=False)+"\n")
        self.model_cache[cache_key] = prediction
        return prediction

    def portfolio_backtest(self, stock_data, trading_dates, top_n=5):
        """对整个股票组合进行回测，使用全局排名策略"""
        # 将交易日转换为DatetimeIndex
        global_trading_dates = pd.to_datetime([d.strftime('%Y-%m-%d') for d in trading_dates])

        # 创建数据结构存储所有股票数据
        all_stocks = {}
        for code, data in stock_data.items():
            df = pd.DataFrame({
                'date': data['dates'],
                'open': data['ops'],
                'close': data['closes'],
                'high': data['highs'],
                'low': data['lows'],
                'volume': data['volumes']
            })
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
            df.sort_index(inplace=True)

            # 重新索引以匹配全局交易日
            df = df.reindex(global_trading_dates)

            # 填充缺失值
            first_valid_idx = df['close'].first_valid_index()
            if first_valid_idx is not None:
                df.loc[first_valid_idx:, 'open'] = df.loc[first_valid_idx:, 'open'].ffill()
                df.loc[first_valid_idx:, 'close'] = df.loc[first_valid_idx:, 'close'].ffill()
                df.loc[first_valid_idx:, 'high'] = df.loc[first_valid_idx:, 'high'].ffill()
                df.loc[first_valid_idx:, 'low'] = df.loc[first_valid_idx:, 'low'].ffill()
                df.loc[first_valid_idx:, 'volume'] = df.loc[first_valid_idx:, 'volume'].ffill()

            # 计算技术指标
            windows = [5, 10, 20, 30]
            for w in windows:
                df[f'ma{w}'] = df['close'].rolling(window=w, min_periods=w).mean()
                df[f'vol_ma{w}'] = df['volume'].rolling(window=w, min_periods=w).mean()

            all_stocks[code] = df

        # 初始化账户
        cash = 1e6  # 初始资金100万
        portfolio_value = [cash]  # 每日组合价值
        holdings = {}  # 持仓：{code: {'shares': 数量, 'buy_price': 买入价格}}
        trade_log = []  # 交易日志
        daily_positions = []  # 每日持仓数量
        daily_returns = [0.0]  # 每日收益率

        # 按交易日循环
        for i in range(1, len(global_trading_dates)):
            date = global_trading_dates[i]
            prev_date = global_trading_dates[i - 1]
            print(f"Processing {date.strftime('%Y-%m-%d')}...")

            # 1. 生成所有股票的预测并排序
            candidate_stocks = []
            for code, df in all_stocks.items():
                if prev_date not in df.index:
                    continue

                # 获取前一天的数据
                prev_data = df.loc[prev_date]

                # 获取模型预测
                prediction = self.get_model_prediction(code, date, prev_data.to_dict())
                prob = prediction['probabilities']

                # 计算买入得分：概率值 + 类别加成（高类别有优势）
                buy_score = prob[0]  # 使用最高概率值作为得分

                candidate_stocks.append({
                    'code': code,
                    'score': buy_score,
                    'top_class': prediction['top_class'],
                    'top_prob': prediction['top_prob'],
                    'prev_data': prev_data
                })

            # 按得分降序排序
            # candidate_stocks.sort(key=lambda x: x['score'], reverse=True)
            candidate_stocks.sort(key=lambda x: x['top_prob'], reverse=True)

            # 2. 生成买入信号：只选择排名前top_n且满足条件的股票
            buy_list = []
            for stock in candidate_stocks[:top_n]:
                if stock['top_class'] >= 12 and stock['top_prob'] >0.2:  # 只考虑预测类别>=12的股票
                    buy_list.append(stock)

            # 3. 生成卖出信号
            sell_list = []
            for code, holding_info in list(holdings.items()):
                if date not in all_stocks[code].index:
                    continue

                current_price = all_stocks[code].loc[date, 'close']
                buy_price = holding_info['buy_price']

                # 卖出条件：模型预测下跌或止损止盈
                prediction = self.get_model_prediction(code, date, all_stocks[code].loc[prev_date].to_dict())
                if prediction['top_class'] <= 10:  # 模型预测下跌
                    sell_list.append((code, "Model sell signal"))
                elif current_price <= buy_price * 0.95:  # 止损
                    sell_list.append((code, "Stop loss"))
                elif current_price >= buy_price * 1.20:  # 止盈
                    sell_list.append((code, "Take profit"))

            # 4. 执行卖出
            for code, reason in sell_list:
                if code in holdings:
                    holding_info = holdings[code]
                    shares = holding_info['shares']
                    current_price = all_stocks[code].loc[date, 'close']

                    # 计算卖出价值
                    sell_value = shares * current_price
                    cash += sell_value

                    # 记录交易
                    trade_log.append({
                        'date': date,
                        'code': code,
                        'action': 'SELL',
                        'price': current_price,
                        'shares': shares,
                        'value': sell_value,
                        'reason': reason
                    })

                    # 移除持仓
                    del holdings[code]

            # 5. 执行买入（使用可用现金）
            if buy_list and cash > 0:
                # 计算每只股票分配的资金
                capital_per_stock = cash / len(buy_list)

                for stock in buy_list:
                    code = stock['code']
                    current_price = all_stocks[code].loc[date, 'close']

                    # 计算可买数量
                    shares = capital_per_stock / current_price

                    # 记录交易
                    trade_log.append({
                        'date': date,
                        'code': code,
                        'action': 'BUY',
                        'price': current_price,
                        'shares': shares,
                        'value': capital_per_stock,
                        'reason': f"Model buy: class={stock['top_class']}, prob={stock['top_prob']:.4f}"
                    })

                    # 更新持仓
                    holdings[code] = {
                        'shares': shares,
                        'buy_price': current_price
                    }

                # 清空现金
                cash = 0

            # 6. 计算当日组合价值
            total_value = cash
            for code, holding_info in holdings.items():
                if date in all_stocks[code].index:
                    current_price = all_stocks[code].loc[date, 'close']
                    total_value += holding_info['shares'] * current_price
                else:
                    # 使用最近价格
                    total_value += holding_info['shares'] * holding_info['buy_price']

            # 计算当日收益率
            prev_value = portfolio_value[-1]
            daily_return = (total_value - prev_value) / prev_value if prev_value > 0 else 0

            # 保存每日数据
            portfolio_value.append(total_value)
            daily_returns.append(daily_return)
            daily_positions.append(len(holdings))

        # 计算累计收益
        cumulative_returns = (1 + pd.Series(daily_returns)).cumprod()

        # 计算最大回撤
        peak = cumulative_returns.expanding().max()
        drawdown = (peak - cumulative_returns) / peak
        max_drawdown = drawdown.max()

        # 创建结果DataFrame
        result_df = pd.DataFrame({
            'date': global_trading_dates[:len(portfolio_value)],
            'portfolio_value': portfolio_value,
            'daily_return': daily_returns,
            'cumulative_return': cumulative_returns,
            'drawdown': drawdown,
            'positions': [0] + daily_positions  # 第一天的持仓为0
        })
        result_df.set_index('date', inplace=True)

        return result_df, trade_log, max_drawdown, all_stocks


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

if __name__ == '__main__':
    start_time = time.time()
    config = {
        'start_date': '2024-05-06',
        'end_date': '2025-08-15',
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

    # 加载排除股票列表
    exclude_codes = []
    if os.path.exists(config['exclude_codes']):
        with open(config['exclude_codes'], 'r') as f:
            for line in f:
                code = line.strip()
                if code:
                    exclude_codes.append(code)

    # 读取股票池
    stfile = config['stock_pool_file']
    sc_dict = json.load(open(stfile))
    target_codes = list(sc_dict.keys())

    # 移除不在查找文件中的代码
    lookup_dict = backtester.code2index
    target_codes = [code for code in target_codes if code in lookup_dict]

    # 排除特定股票
    target_codes = [code for code in target_codes if code not in exclude_codes]

    # 加载数据
    print("Loading stock data...")
    stock_data, trading_dates = backtester.load_stock_data(
        config['data_dir'], target_codes, config['start_date'], config['end_date'])
    print(f"Loaded {len(stock_data)} stocks, trading days: {len(trading_dates)}")

    # 运行组合回测
    print("Running portfolio backtest...")
    portfolio_df, trade_log, max_drawdown, all_stocks = backtester.portfolio_backtest(
        stock_data, trading_dates, top_n=3)  # 取排名前10的股票

    # 保存组合结果
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f'{config["backtest_summary"]}/portfolio_backtest_{timestamp}.xlsx'

    with pd.ExcelWriter(output_filename, engine='xlsxwriter') as writer:
        # 组合表现
        portfolio_df.to_excel(writer, sheet_name='组合表现')

        # 交易日志
        trade_log_df = pd.DataFrame(trade_log)
        if not trade_log_df.empty:
            trade_log_df.to_excel(writer, sheet_name='交易日志', index=False)

        # 策略分析
        analysis_df = pd.DataFrame({
            '指标': ['初始资金', '最终资金', '总收益率', '最大回撤', '交易次数', '平均持仓数量'],
            '值': [
                1e6,
                portfolio_df['portfolio_value'].iloc[-1],
                portfolio_df['cumulative_return'].iloc[-1] - 1,
                max_drawdown,
                len(trade_log),
                portfolio_df['positions'].mean()
            ]
        })
        analysis_df.to_excel(writer, sheet_name='策略分析', index=False)

    print(f"组合回测结果已保存至: {output_filename}")
    print(f"总耗时: {time.time() - start_time:.2f}秒")

    # 修复可视化部分
    plt.figure(figsize=(12, 6))

    # 使用 to_numpy() 方法将索引和值转换为 NumPy 数组
    dates = portfolio_df.index.to_numpy()
    cumulative_returns = portfolio_df['cumulative_return'].to_numpy()
    portfolio_values = portfolio_df['portfolio_value'].to_numpy() / 1e6  # 转换为百万单位

    plt.plot(dates, cumulative_returns, label='累计收益')
    plt.plot(dates, portfolio_values, label='组合价值(百万)')

    plt.title('Portfolio Performance')
    plt.xlabel('Date')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)

    # 保存图像
    plt.savefig(f'{config["backtest_summary"]}/portfolio_performance_{timestamp}.png')

    # 显示图像
    plt.show()