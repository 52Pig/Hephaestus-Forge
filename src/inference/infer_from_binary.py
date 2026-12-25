# coding=utf-8
"""
推理脚本 - 从二进制推理数据加载样本并预测
用法:
python infer_from_binary.py \
    --model_path ../artifacts/checkpoints/best_predictor_model.pth \
    --data_dir ../data/infer_binary_cache \
    --meta_file ../data/train_binary_cache/meta.pkl \
    --config ../config.yaml \
    --output_dir ../artifacts/inference_results \
    --batch_size 128
"""
import os
import sys, json, math
import argparse
import pickle
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from typing import List, Optional, Set, Dict
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config import Config
from src.recall.models.multi_target.multi_target_predictor import MultiTargetPredictor

def _identify_log_transform_features(feature_names: List[str]) -> Set[str]:
    """识别需要 log1p 变换的特征（与 preprocessing 一致）"""
    include_keywords = ['volume', 'amount', 'price', 'trade', 'vwap', 'ma', 'ema', 'bb', 'atr']
    exclude_keywords = [
        'ratio', 'zscore', 'std', 'skew', 'kurtosis', 'autocorr', 'corr', 'cv', 'iqr',
        'percentile', 'position', 'efficiency', 'trend', 'strength', 'consistency',
        'acceleration', 'reversal', 'elasticity', 'spread', 'impact', 'depth',
        'concentration', 'stability', 'mean', 'return', 'volatility', 'range',
        'amplitude', 'distance', 'momentum'
    ]
    log_set = set()
    for feat in feature_names:
        low = feat.lower()
        if any(ex in low for ex in exclude_keywords):
            continue
        if any(inc in low for inc in include_keywords):
            log_set.add(feat)
    return log_set


def _compute_global_stats_from_daily(date_stats: Dict) -> Dict:
    """从训练时保存的每日统计量 (date_stats) 中计算全局标准化参数"""
    n_dates = len(date_stats)
    if n_dates == 0:
        return None
    sample_mean = next(iter(date_stats.values()))['mean']
    feat_dim = len(sample_mean)
    global_mean = np.zeros(feat_dim, dtype=np.float64)
    global_std = np.zeros(feat_dim, dtype=np.float64)
    for stats in date_stats.values():
        global_mean += stats['mean']
        global_std += stats['std']
    global_mean /= n_dates
    global_std /= n_dates
    global_std = np.maximum(global_std, 1e-8)  # 防止除零
    return {'mean': global_mean, 'std': global_std}


def pred_buy_timing_to_low_price(pred: float, current_price: float) -> float:
    """
    将预测的 next_1d_buy_timing 分数反推为 T+1 日最低价。

    训练目标公式:
        log_return = ln(next_day_low / current_price)
        pred       = sigmoid(-log_return * 20)
    """
    pred = max(1e-12, min(pred, 1 - 1e-12))
    x = -math.log(1.0 / pred - 1.0)           # x = -log_return * 20
    log_return = -x / 20.0
    return current_price * math.exp(log_return)

def load_inference_data(data_dir: str, meta_path: str):
    """
    加载二进制推理数据。
    参数:
        data_dir: 包含 index.pkl 和各股票 npy 文件的目录
        meta_path: meta.pkl 文件路径
    返回: samples (list of dict), meta (dict)
    """
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"meta.pkl 未找到: {meta_path}")

    index_path = os.path.join(data_dir, 'index.pkl')
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"index.pkl 未找到: {index_path}")

    with open(index_path, 'rb') as f:
        index = pickle.load(f)
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)

    seq_len = meta['seq_len']
    feature_dim = meta['feature_dim']
    max_sectors = meta['max_sectors_per_stock']

    # 收集所有股票代码
    all_stocks = set(item['stock'] for item in index)

    # 加载每支股票的 npy 文件
    stock_data = {}
    for stock in all_stocks:
        feat_path = os.path.join(data_dir, f"{stock}_features.npy")
        sector_path = os.path.join(data_dir, f"{stock}_sectors.npy")
        weight_path = os.path.join(data_dir, f"{stock}_weights.npy")
        limit_path = os.path.join(data_dir, f"{stock}_limit.npy")
        if not all(os.path.exists(p) for p in [feat_path, sector_path, weight_path, limit_path]):
            print(f"警告: 股票 {stock} 缺少文件，跳过")
            continue
        stock_data[stock] = {
            'features': np.load(feat_path),
            'sectors': np.load(sector_path),
            'weights': np.load(weight_path),
            'is_limit': np.load(limit_path)
        }

    # 加载全局特征
    gf_path = os.path.join(data_dir, 'global_features.pkl')
    daily_global_features = {}
    if os.path.exists(gf_path):
        with open(gf_path, 'rb') as f:
            daily_global_features = pickle.load(f)
    else:
        print("警告: 未找到 global_features.pkl，全局特征将用零填充")

    # 全局特征名称列表
    global_feat_names = meta.get('global_features', [])

    # 构建样本列表
    samples = []
    for item in index:
        stock = item['stock']
        t = item['date_idx']
        start = item['start_idx']
        date = item['date']
        if stock not in stock_data:
            continue
        data = stock_data[stock]
        if t >= len(data['features']):
            print(f"警告: 股票 {stock} 索引 {t} 超出范围，跳过")
            continue
        curr_features = data['features'][t]          # (feat_dim,)
        hist_features = data['features'][start:t]    # (seq_len, feat_dim)
        # 如果历史长度不足 seq_len，用零填充
        if len(hist_features) < seq_len:
            pad_len = seq_len - len(hist_features)
            hist_features = np.vstack([np.zeros((pad_len, feature_dim), dtype=np.float32), hist_features])
        curr_sectors = data['sectors'][t]
        weight = data['weights'][t]
        is_limit = data['is_limit'][t]

        # 获取全局特征
        gf_default = np.zeros(len(global_feat_names), dtype=np.float32)
        global_feats = daily_global_features.get(date, gf_default)

        samples.append({
            'features': curr_features,
            'historical_features': hist_features,
            'global_features': global_feats,
            'sectors': curr_sectors,
            'weight': weight,
            'is_limit': is_limit,
            'stock_code': stock,
            'date': date
        })
    return samples, meta


def run_inference(model, samples, device, batch_size=128, zero_out_feature_names: List[str] = None,
    all_feature_names: List[str] = None):
    """执行推理，返回预测字典和股票信息列表
     执行推理，支持临时剔除指定的特征列。
    参数:
        exclude_feature_names: 要从输入中移除的特征名称列表（通常为 part6 + part7）
        all_feature_names: 完整的数值特征名称列表（来自 meta），用于确定剔除列的索引
返回:
        predictions, stock_codes, dates, weights, is_limits
    """
    model.eval()
    predictions = {k: [] for k in model.target_columns}
    stock_codes = []
    dates = []
    weights = []
    is_limits = []
    # ---------- 确定要保留的特征索引 ----------
    if zero_out_feature_names is not None and all_feature_names is not None:
        zero_idx = [i for i, name in enumerate(all_feature_names)
                    if name in set(zero_out_feature_names)]
        print(f"特征置零: 将对 {len(zero_idx)} 个特征置零")
        print(f"被置零的特征(前10): {zero_out_feature_names[:10]}{'...' if len(zero_out_feature_names)>10 else ''}")
    else:
        zero_idx = None


    num_samples = len(samples)
    for i in tqdm(range(0, num_samples, batch_size), desc="推理"):
        batch_samples = samples[i:i + batch_size]

        # 使用 np.stack 代替列表创建张量，消除警告
        curr_feat = np.stack([s['features'] for s in batch_samples])        # (batch, feat_dim)
        hist_feat = np.stack([s['historical_features'] for s in batch_samples])  # (batch, seq_len, feat_dim)
        # 置零操作
        if zero_idx is not None:
            curr_feat[:, zero_idx] = 0.0
            hist_feat[:, :, zero_idx] = 0.0

        # # 构建原始特征张量（全特征）
        # raw_features = np.array([s['features'] for s in batch_samples], dtype=np.float32)
        # # 如果需要剔除，则按索引切片
        # if keep_idx is not None:
        #     raw_features = raw_features[:, keep_idx]
        batch_features = torch.FloatTensor(curr_feat).to(device)
        batch_historical = torch.FloatTensor(hist_feat).to(device)
        batch_sectors = torch.LongTensor(np.stack([s['sectors'] for s in batch_samples])).to(device)
        # batch_features = torch.FloatTensor([s['features'] for s in batch_samples]).to(device)

        # batch_historical = torch.FloatTensor([s['historical_features'] for s in batch_samples]).to(device)
        # batch_sectors = torch.LongTensor([s['sectors'] for s in batch_samples]).to(device)
        # 如果全局特征维度为0，则不传
        global_dim = batch_samples[0]['global_features'].shape[0] if len(batch_samples[0]['global_features']) > 0 else 0
        # batch_global = torch.FloatTensor([s['global_features'] for s in batch_samples]).to(device) if global_dim > 0 else None
        batch_global = None  # 完全屏蔽全局特征分支
        batch_dates = [s['date'] for s in batch_samples]

        with torch.no_grad():
            preds = model(
                batch_features, batch_sectors,
                global_features=batch_global,
                historical_data=batch_historical,
                dates=batch_dates
            )

        for k, v in preds.items():
            predictions[k].append(v.cpu().numpy())

        stock_codes.extend([s['stock_code'] for s in batch_samples])
        dates.extend([s['date'] for s in batch_samples])
        weights.extend([s['weight'] for s in batch_samples])
        is_limits.extend([s['is_limit'] for s in batch_samples])

    # 拼接所有预测
    for k in predictions:
        if predictions[k]:
            predictions[k] = np.concatenate(predictions[k], axis=0).flatten()
        else:
            predictions[k] = np.array([])

    return predictions, stock_codes, dates, np.array(weights), np.array(is_limits)


def compute_composite_scores(predictions, weights=None, scale_targets=False):
    """计算综合评分，默认使用预定义的权重"""
    if weights is None:
        weights = {
            'next_2d_market_positive_log_return': 1.5,
            'next_2d_rank_score': 0.84,
            'next_2d_7d_max_drawdown': 2.0,
            'next_2d_7d_log_return': 1.8,
            'next_1d_buy_timing': 1.3,
            'next_2d_log_return_over_sectors': 2.6,
            'next_2d_sector_strength': 1.5,
            'has_limit_in_next_3d': 1.5
        }

    available = {k: v for k, v in weights.items() if k in predictions}
    if not available:
        return None

    num = len(next(iter(predictions.values())))
    scores = np.zeros(num)
    total_weight = 0.0
    for target, w in available.items():
        scores += w * predictions[target]
        total_weight += abs(w)

    if total_weight > 0:
        scores = (scores / total_weight) * 100  # 归一化到 0-100
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='训练好的模型.pth文件')
    parser.add_argument('--data_dir', type=str, required=True, help='推理二进制数据目录 (包含 *_features.npy 等)')
    parser.add_argument('--meta_file', type=str, required=True, help='训练时生成的 meta.pkl 文件路径')
    parser.add_argument('--config', type=str, required=True, help='训练时的配置文件 (yaml)')
    parser.add_argument('--output_dir', type=str, default='./artifacts/inference_results', help='输出目录')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--top_k', type=int, default=20, help='输出综合评分前K的股票')

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 加载配置
    config = Config.load(args.config)
    device = torch.device(args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu')
    print(f"使用设备: {device}")

    # 加载模型
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    model_config = checkpoint['config'].model
    num_numerical = checkpoint['num_numerical_features']
    num_sectors = checkpoint['num_sectors']
    num_global = len(config.data.global_features)
    model = MultiTargetPredictor(model_config, num_numerical, num_sectors, num_global).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"模型加载成功，目标: {model.target_columns}")

    # 加载推理数据（传入 meta_file）
    print(f"加载推理数据: {args.data_dir}")
    samples, meta = load_inference_data(args.data_dir, args.meta_file)
    print(f"共 {len(samples)} 个样本")

    # ---------- 新增：构造剔除特征列表 ----------
    # 从配置中读取 part6 和 part7 的特征名称（它们与 global_features 有大量重叠）
    zero_names = []
    if hasattr(config.data, 'numerical_features_part6'):
        zero_names.extend(config.data.numerical_features_part6)
    if hasattr(config.data, 'numerical_features_part7'):
        zero_names.extend(config.data.numerical_features_part7)
    print(f"准备置零 {len(zero_names)} 个共享特征（part6 + part7）")

    # 从 meta 中获取完整的数值特征名称列表
    all_feature_names = meta.get('numerical_features', [])
    # -------------------------------------------------

    # 推理
    predictions, stock_codes, dates, weights, is_limits = run_inference(model, samples, device, args.batch_size,
            zero_out_feature_names=zero_names,
            all_feature_names=all_feature_names)
    # 择时：计算逆推股价
    # ========== 正确逆推收盘价和最低价 ==========
    low_prices = None
    if 'last_price' in all_feature_names and 'next_1d_buy_timing' in predictions:
        # 1. 计算 log 变换特征集合
        log_transform_set = _identify_log_transform_features(all_feature_names)
        last_price_log_transformed = 'last_price' in log_transform_set
        print(f"last_price 是否经过 log1p 变换: {last_price_log_transformed}")

        # 2. 从 meta 中提取 date_stats，计算全局标准化参数
        date_stats = meta.get('date_stats', {})
        global_stats = _compute_global_stats_from_daily(date_stats)
        if global_stats is None:
            raise RuntimeError("meta 中无 date_stats，无法反标准化")

        last_price_idx = all_feature_names.index('last_price')
        last_price_mean = global_stats['mean'][last_price_idx]
        last_price_std = global_stats['std'][last_price_idx]

        # 3. 提取所有样本的 last_price 标准化值
        norm_values = np.array([float(s['features'][last_price_idx]) for s in samples])

        # 4. 反标准化得到 log1p(price) 或 原始price
        raw_prices_transformed = norm_values * last_price_std + last_price_mean

        # 5. 如果做了 log1p 变换，再 expm1
        if last_price_log_transformed:
            current_prices = np.expm1(raw_prices_transformed)
        else:
            current_prices = raw_prices_transformed

        # 6. 反推最低价
        buy_timing = predictions['next_1d_buy_timing']
        low_prices = np.array([pred_buy_timing_to_low_price(p, cp)
                               for p, cp in zip(buy_timing, current_prices)])
        print(f"当前收盘价样例: {current_prices[:5].round(2)}")
        print(f"预计 T+1 最低价样例: {low_prices[:5].round(2)}")
    else:
        print("缺少 last_price 或 next_1d_buy_timing，跳过逆推")
    # ===============================================




    # 计算综合评分
    composite_scores = compute_composite_scores(predictions)
    if composite_scores is not None:
        sorted_idx = np.argsort(composite_scores)[::-1]
    else:
        sorted_idx = np.arange(len(stock_codes))

    # 保存结果
    df = pd.DataFrame({
        'stock_code': stock_codes,
        'date': dates,
        'composite_score': composite_scores if composite_scores is not None else 0.0,
        'weight': weights,
        'is_near_limit_up': is_limits
    })
    for target_name, pred_arr in predictions.items():
        df[f'pred_{target_name}'] = pred_arr
    # 加入预期最低价
    if low_prices is not None:
        df['pred_next_1d_low_price'] = low_prices

    df = df.sort_values('composite_score', ascending=False, na_position='last').reset_index(drop=True)

    csv_path = os.path.join(args.output_dir, 'predictions.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"预测结果已保存至: {csv_path}")

    if args.top_k > 0:
        topk_df = df.head(args.top_k)
        print(f"\n综合评分前 {args.top_k} 的股票:")
        for _, row in topk_df.iterrows():
            print(f"  {row['stock_code']} (日期: {row['date']}) 评分: {row['composite_score']:.2f}")

    json_path = os.path.join(args.output_dir, 'predictions.json')
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'stock_codes': stock_codes,
            'dates': dates,
            'composite_scores': composite_scores.tolist() if composite_scores is not None else None,
            'predictions': {k: v.tolist() for k, v in predictions.items()}
        }, f, ensure_ascii=False, indent=2)
    print(f"JSON 结果已保存至: {json_path}")


if __name__ == '__main__':
    main()
