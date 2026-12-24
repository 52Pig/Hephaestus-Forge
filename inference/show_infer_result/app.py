# Hephaestus-Forge/inference/show_infer_result/app.py
import os
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# 尝试定位预测结果CSV文件
def locate_csv():
    possible_paths = [
        os.path.join(os.path.dirname(__file__), '..', '..', 'output', 'model_backtest.csv'),
        os.path.join(os.path.dirname(__file__), '..', '..', 'inference_results', 'backtest.csv'),
        './artifacts/outputs/model_backtest.csv',
        './artifacts/inference_results/backtest.csv'
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return path
    return None

CSV_PATH = locate_csv()
if CSV_PATH is None:
    raise FileNotFoundError("未找到预测结果CSV文件，请检查路径: ./artifacts/outputs/model_backtest.csv")

print(f"加载预测结果文件: {CSV_PATH}")
dtype_dict = {
    'composite_score': float,

    'pred_next_1d_buy_timing': float,
    'pred_next_2d_7d_log_return': float,
    'pred_next_2d_rank_score': float,
    'pred_next_2d_sector_strength': float,
    'pred_next_2d_log_return_over_sectors': float,
    'pred_next_2d_market_positive_log_return': float,
    'pred_next_2d_7d_max_drawdown': float
}
# 'next_1d_buy_timing',
# 'next_2d_7d_log_return',
# 'next_2d_rank_score',
# 'next_2d_sector_strength',
# 'next_2d_log_return_over_sectors',
# 'next_2d_market_positive_log_return',
# 'next_2d_7d_max_drawdown'

df = pd.read_csv(CSV_PATH, dtype=dtype_dict)

# 处理日期列为8位数字字符串
df['date'] = df['date'].astype(str).str.replace('-', '').str.extract(r'(\d{8})')[0]
df = df.dropna(subset=['date'])
df['date'] = df['date'].astype(str)

# 提取所有可用的股票代码和日期（用于前端建议）
stocks = sorted(df['stock_code'].unique().tolist())
dates_display = sorted(df['date'].apply(lambda x: f"{x[:4]}-{x[4:6]}-{x[6:8]}").unique().tolist())

# 目标列映射
target_columns = [
    'next_1d_buy_timing',
    'next_2d_7d_log_return',
    'next_2d_rank_score',
    'next_2d_sector_strength',
    'next_2d_log_return_over_sectors',
    'next_2d_market_positive_log_return',
    'next_2d_7d_max_drawdown'
]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/stocks')
def get_stocks():
    return jsonify(stocks)

@app.route('/api/dates')
def get_dates():
    return jsonify(dates_display)

@app.route('/api/query', methods=['GET'])
def query():
    """查询单只股票"""
    date_str = request.args.get('date')
    stock = request.args.get('stock')
    if not date_str or not stock:
        return jsonify({'error': '请提供日期和股票代码'}), 400

    date_raw = ''.join(filter(str.isdigit, date_str))
    if len(date_raw) != 8:
        return jsonify({'error': '日期格式无效，请使用 YYYY-MM-DD 或 YYYYMMDD'}), 400

    mask = (df['date'] == date_raw) & (df['stock_code'].str.strip() == stock.strip())
    result_df = df[mask]

    if len(result_df) == 0:
        return jsonify({'error': f'未找到 {date_str} 股票 {stock} 的记录'}), 404

    row = result_df.iloc[0]
    display_date = f"{date_raw[:4]}-{date_raw[4:6]}-{date_raw[6:8]}"
    data = {
        'stock_code': row['stock_code'],
        'date': display_date,
        'composite_score': float(row['composite_score']) if 'composite_score' in row else None,
        'rank': float(row['rank']) if 'rank' in row else None,  # 改为 float 以保留小数
        'predictions': {}
    }

    for col in target_columns:
        pred_col = f'pred_{col}'
        if pred_col in row:
            data['predictions'][col] = float(row[pred_col])
        else:
            data['predictions'][col] = None

    return jsonify(data)

@app.route('/api/daily_picks', methods=['GET'])
def daily_picks():
    """每日精选：满足条件的前10只股票"""
    date_str = request.args.get('date')
    if not date_str:
        return jsonify({'error': '请提供日期'}), 400

    date_raw = ''.join(filter(str.isdigit, date_str))
    if len(date_raw) != 8:
        return jsonify({'error': '日期格式无效'}), 400

    day_df = df[df['date'] == date_raw].copy()
    if len(day_df) == 0:
        return jsonify({'error': f'未找到 {date_str} 的数据'}), 404

    # 检查必要列是否存在
    required_cols = ['composite_score', 'pred_next_2d_7d_log_return', 'pred_next_2d_rank_score']
    missing = [col for col in required_cols if col not in day_df.columns]
    if missing:
        return jsonify({'error': f'缺少必要列: {missing}'}), 500

    # 应用条件过滤
    # filtered = day_df[
    #     (day_df['pred_next_2d_7d_log_return'] > 0.5) &
    #     (day_df['pred_next_2d_rank_score'] > 0.5) &
    #     (day_df['pred_next_2d_log_return_over_sectors'] > 0.5) &
    #     (day_df['pred_next_2d_7d_max_drawdown'] > 0.6) &
    #     (day_df['pred_next_2d_sector_strength'] > 0.56)
    #     ]

    filtered = day_df[
        (day_df['pred_next_2d_rank_score'] > 0.5) &
        (day_df['pred_next_2d_7d_max_drawdown'] > 0.8) &
        (day_df['pred_next_2d_sector_strength'] > 0.5)
        ]
    # filtered = day_df  # 先不过滤

    # 'next_1d_buy_timing',
    # 'next_2d_7d_log_return',
    # 'next_2d_rank_score',
    # 'next_2d_sector_strength',
    # 'next_2d_log_return_over_sectors',
    # 'next_2d_market_positive_log_return',
    # 'next_2d_7d_max_drawdown'




    if len(filtered) == 0:
        return jsonify([])

    # 取前10，按 composite_score 降序
    top10 = filtered.nlargest(10, 'composite_score')[['stock_code', 'composite_score', 'pred_next_2d_7d_log_return', 'pred_next_2d_rank_score']]
    # top10 = filtered.sort_values('composite_score', ascending=False).head(10)[...]

    result = top10.to_dict(orient='records')
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
