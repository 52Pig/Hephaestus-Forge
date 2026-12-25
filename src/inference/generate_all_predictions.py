# coding=utf-8
"""
生成最近10年所有交易日的模型预测结果（composite_score 及各个目标），
保存为单张 CSV 文件，供回测直接使用。

用法：
    python generate_all_predictions.py `
        --data_dir D:/tool/dataset/quant_data `
        --feature_dir D:/tool/dataset/feature_data `
        --model_path D:/tool/pycharm_workspace/Hephaestus-Forge/checkpoints/best_predictor_model.pth `
        --meta_file D:/tool/dataset/source_data/train_data_binary_cache/meta.pkl `
        --config_file ../conf/config.ini `
        --scaler_file feature_scalers.json `
        --output all_predictions.csv `
        --start_date 2016-01-01 `
        --end_date 2026-04-27 `
        --seq_len 20 `
        --device cuda

要求：
- 已训练好的模型文件 model_path
- 训练时保存的 meta.pkl
- 原始 quant 数据目录 data_dir（hs_quant_base_YYYYMMDD.json）
- 历史 JSONL 统一存放在 feature_dir（生成后自动保存）
- 需要 config.ini 内指定 sector_map_path 等路径
"""

import os
import sys
import glob
import json
import logging
import argparse
import pickle
import configparser
import importlib.util
import numpy as np
import pandas as pd
import torch
import math
from datetime import datetime
from collections import defaultdict

# ==================== 路径设置 ====================
PROJECT_ROOT = r'D:\tool\pycharm_workspace\Hephaestus-Forge'
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if os.path.join(PROJECT_ROOT, 'data', 'sources') not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'data', 'sources'))
if os.path.join(PROJECT_ROOT, 'models') not in sys.path:
    sys.path.insert(0, os.path.join(PROJECT_ROOT, 'models'))

# ==================== 动态导入 LowMemoryFeatureProcessor ====================
feature_module_path = os.path.join(PROJECT_ROOT, 'data', 'sources', '2.online_get_train_feature_json.py')
spec = importlib.util.spec_from_file_location('online_feature_processor', feature_module_path)
feature_module = importlib.util.module_from_spec(spec)
sys.modules['online_feature_processor'] = feature_module
spec.loader.exec_module(feature_module)
LowMemoryFeatureProcessor = feature_module.LowMemoryFeatureProcessor

# ==================== 工具函数 ====================
def _extract_numerical_features(features_dict, feature_names, log_transform_set):
    """提取数值特征 — 训练时应用 log1p 变换 (对齐 data_loader._identify_log_transform_features)。"""
    arr = np.zeros(len(feature_names), dtype=np.float32)
    for i, name in enumerate(feature_names):
        if name in features_dict:
            val = features_dict[name]
            if isinstance(val, (list, np.ndarray)):
                val = float(val[0]) if len(val) > 0 else 0.0
            else:
                val = float(val)
            if name in log_transform_set:
                val = np.log1p(max(val, 0.0))
            arr[i] = val
    return arr

def _identify_log_transform_features(feature_names):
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

def _compute_global_stats_from_daily(date_stats):
    if not date_stats:
        return None
    sample_mean = next(iter(date_stats.values()))['mean']
    feat_dim = len(sample_mean)
    global_mean = np.zeros(feat_dim, dtype=np.float64)
    global_std = np.zeros(feat_dim, dtype=np.float64)
    for stats in date_stats.values():
        global_mean += stats['mean']
        global_std += stats['std']
    n = len(date_stats)
    global_mean /= n
    global_std /= n
    global_std = np.maximum(global_std, 1e-8)
    return {'mean': global_mean, 'std': global_std}

def _encode_sectors(sectors, sector_to_idx):
    return [sector_to_idx.get(s, 0) for s in sectors]

def compute_composite_scores(predictions, weights=None):
    """Compute composite_score using cross-sectional z-score normalization
    and Information Coefficient (IC) based weights.

    Each target is z-scored within the current date's cross-section to remove
    model bias (e.g. 'all returns are negative'), then weighted by its IC.
    Weights come from backtest-verified IC analysis (2026-01 to 2026-05).

    Targets:
      - next_2d_return_over_5pct: IC=-0.0224 → NEGATIVE weight (high prob → low return)
      - next_2d_simple_return:    IC=+0.0273 → positive weight
      - next_2d_rank_score:       IC=+0.0246 → positive weight (most discriminating)
      - next_2d_7d_max_drawdown:  IC=+0.0258 → POSITIVE weight (risk premium!)
      - has_limit_in_next_2d_4d:  dropped (std=0, model output saturated)
    """
    if weights is None:
        weights = {
            'next_2d_return_over_5pct': -0.0224,
            'next_2d_simple_return':     0.0273,
            'next_2d_rank_score':        0.0246,
            'next_2d_7d_max_drawdown':   0.0258,
            # has_limit_in_next_2d_4d: intentionally excluded
        }
    available = {k: v for k, v in weights.items() if k in predictions}
    if not available:
        return None
    num = len(next(iter(predictions.values())))
    scores = np.zeros(num, dtype=np.float32)

    for target, w in available.items():
        vals = np.asarray(predictions[target], dtype=np.float32)
        mean = vals.mean()
        std = vals.std()
        if std < 1e-10:
            continue  # skip near-constant targets
        z = (vals - mean) / std
        z = np.clip(z, -3.0, 3.0)  # prevent outlier explosion
        scores += w * z

    scores = scores * 100  # same scale as original
    return scores

def run_inference_on_dicts(samples, model, device, batch_size=128,
                           zero_out_feature_names=None, all_feature_names=None):
    predictions = {k: [] for k in model.target_columns}
    logits_outputs = {k: [] for k in model.target_columns}
    zero_idx = None
    zero_groups = None
    if zero_out_feature_names is not None and all_feature_names is not None:
        zero_idx = [i for i, name in enumerate(all_feature_names)
                    if name in set(zero_out_feature_names)]
    # 确定需要置零的组（market + time 特征在推理时置零）
    if hasattr(model, 'group_indices') and zero_out_feature_names is not None:
        zero_name_set = set(zero_out_feature_names)
        zero_groups = set()
        for g, indices in model.group_indices.items():
            if model.feature_names:
                group_names = {model.feature_names[i] for i in indices if i < len(model.feature_names)}
                if group_names.issubset(zero_name_set):
                    zero_groups.add(g)
        if not zero_groups:
            zero_groups = None

    for i in range(0, len(samples), batch_size):
        batch = samples[i:i+batch_size]
        curr_feat = np.stack([s['features'] for s in batch])
        hist_feat = np.stack([s['historical_features'] for s in batch])
        if zero_idx is not None:
            curr_feat[:, zero_idx] = 0.0
            hist_feat[:, :, zero_idx] = 0.0

        batch_features = torch.FloatTensor(curr_feat).to(device)
        batch_historical = torch.FloatTensor(hist_feat).to(device)
        batch_sectors = torch.LongTensor(np.stack([s['sectors'] for s in batch])).to(device)
        batch_global = None
        batch_dates = [s['date'] for s in batch]

        # 构建 text_indices batch
        batch_text_indices = None
        if 'text_indices' in batch[0] and batch[0]['text_indices']:
            batch_text_indices = {}
            for key in ['stock_name', 'qmt_sector', 'sw_sector', 'csrc_sector',
                         'kpl_theme', 'level1']:
                vals = [s.get('text_indices', {}).get(key, 0) for s in batch]
                if isinstance(vals[0], list):
                    # 多值 → pad 到相同长度
                    max_len = max(len(v) for v in vals)
                    padded = np.zeros((len(vals), max_len), dtype=np.int64)
                    for j, v in enumerate(vals):
                        padded[j, :len(v)] = v[:max_len]
                    batch_text_indices[key] = torch.LongTensor(padded).to(device)
                else:
                    batch_text_indices[key] = torch.LongTensor(vals).to(device)

        with torch.no_grad():
            preds, logits_dict = model(batch_features, batch_sectors,
                          global_features=batch_global,
                          historical_data=batch_historical,
                          dates=batch_dates,
                          return_logits=True,
                          zero_out_groups=zero_groups,
                          text_indices=batch_text_indices)
        for k, v in preds.items():
            v_np = v.cpu().numpy()
            if v_np.ndim == 0:
                v_np = np.array([v_np])
            predictions[k].append(v_np)
        for k, v in logits_dict.items():
            if v is not None:
                v_np = v.cpu().numpy()
                if v_np.ndim == 0:
                    v_np = np.array([v_np])
                logits_outputs[k].append(v_np)

    for k in predictions:
        if predictions[k]:
            predictions[k] = np.concatenate(predictions[k], axis=0).flatten()
        else:
            predictions[k] = np.array([])
    for k in logits_outputs:
        if logits_outputs[k]:
            logits_outputs[k] = np.concatenate(logits_outputs[k], axis=0).flatten()
        else:
            logits_outputs[k] = np.array([])

    # Replace sigmoid-compressed rank_score with raw logits for proper discrimination
    if 'next_2d_rank_score' in logits_outputs and len(logits_outputs['next_2d_rank_score']) > 0:
        predictions['next_2d_rank_score'] = logits_outputs['next_2d_rank_score']

    return predictions

# ==================== 构建推理样本 ====================
def build_samples_from_jsonl(date_str, feature_dir, meta, seq_len):
    numerical_features = meta['numerical_features']
    target_columns = meta['target_columns']
    sector_to_idx = meta['sector_to_idx']
    max_sectors = meta['max_sectors_per_stock']
    date_stats = meta.get('date_stats', {})

    log_transform_set = _identify_log_transform_features(numerical_features)
    global_stats = _compute_global_stats_from_daily(date_stats)
    use_norm = global_stats is not None

    # 获取历史日期列表
    all_hist_dates = []
    for f in glob.glob(os.path.join(feature_dir, "train_targets_*.jsonl")):
        d = os.path.basename(f).split('_')[-1].split('.')[0]
        if d < date_str:
            all_hist_dates.append(d)
    all_hist_dates.sort(reverse=True)
    needed_hist = all_hist_dates[:seq_len-1]
    needed_hist = sorted(needed_hist)

    stock_history = defaultdict(dict)
    for d in needed_hist:
        fpath = os.path.join(feature_dir, f"train_targets_{d}.jsonl")
        if not os.path.exists(fpath):
            continue
        with open(fpath, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    item = json.loads(line)
                    stock = item['stock_code']
                    stock_history[stock][d] = item
                except:
                    continue

    current_file = os.path.join(feature_dir, f"train_targets_{date_str}.jsonl")
    if not os.path.exists(current_file):
        return []
    current_samples = []
    with open(current_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                item = json.loads(line)
                current_samples.append(item)
            except:
                continue

    samples = []
    for item in current_samples:
        stock = item['stock_code']
        seq_items = []
        for d in needed_hist:
            hist_item = stock_history.get(stock, {}).get(d)
            if hist_item:
                seq_items.append(hist_item)
        seq_items.append(item)

        if len(seq_items) < seq_len:
            pad_len = seq_len - len(seq_items)
            zero_feat = np.zeros(len(numerical_features), dtype=np.float32)
            for _ in range(pad_len):
                seq_items.insert(0, {
                    'features': dict(zip(numerical_features, zero_feat)),
                    'targets': dict(zip(target_columns, np.zeros(len(target_columns)))),
                    'label_weights': {'tradable_weight_avg': 0.5},
                })
        else:
            seq_items = seq_items[-seq_len:]

        feat_list = []
        sector_list = []
        for item_seq in seq_items:
            if 'features' in item_seq:
                feats = _extract_numerical_features(item_seq['features'], numerical_features, log_transform_set)
                secs = _encode_sectors(item_seq['features'].get('sectors', []), sector_to_idx)
            else:
                feats = np.zeros(len(numerical_features), dtype=np.float32)
                secs = []
            feat_list.append(feats)
            sector_list.append(secs)

        features_seq = np.array(feat_list, dtype=np.float32)
        sectors_padded = np.zeros((seq_len, max_sectors), dtype=np.int32)
        for t, secs in enumerate(sector_list):
            if secs:
                sectors_padded[t, :len(secs)] = secs[:max_sectors]

        if use_norm:
            features_seq = (features_seq - global_stats['mean']) / global_stats['std']

        # 提取文本索引（供可训练 Embedding 层）
        text_indices = item.get('text_indices', {})

        samples.append({
            'features': features_seq[-1],
            'historical_features': features_seq,
            'sectors': sectors_padded[-1],
            'date': date_str,
            'stock_code': stock,
            'text_indices': text_indices,
        })
    return samples

# ==================== 单日处理 ====================
_proc = None  # 全局复用处理器

def process_date(date_str, cfg_dict):
    global _proc
    jsonl_file = os.path.join(cfg_dict['feature_dir'], f"train_targets_{date_str}.jsonl")
    if not os.path.exists(jsonl_file):
        if _proc is None:
            _proc = LowMemoryFeatureProcessor()
        _proc.run(target_date=date_str)
        if not os.path.exists(jsonl_file):
            logging.error(f"生成 {jsonl_file} 失败")
            return None

    with open(cfg_dict['meta_file'], 'rb') as f:
        meta = pickle.load(f)

    # 清除缓存(处理器可能被重建，特征可能不同)
    if not hasattr(process_date, "samples_cache"):
        process_date.samples_cache = {}
    # 每10个日期清理一次缓存，避免内存膨胀
    if len(process_date.samples_cache) > 10:
        process_date.samples_cache.clear()
    if date_str not in process_date.samples_cache:
        samples = build_samples_from_jsonl(
            date_str, cfg_dict['feature_dir'], meta, cfg_dict['seq_len']
        )
        process_date.samples_cache[date_str] = samples
    else:
        samples = process_date.samples_cache[date_str]

    if not samples:
        return None

    model = process_date.model
    device = cfg_dict['device']
    all_feature_names = meta['numerical_features']
    zero_names = process_date.zero_out_feature_names if hasattr(process_date, 'zero_out_feature_names') else []

    preds = run_inference_on_dicts(
        samples, model, device, batch_size=128,
        zero_out_feature_names=zero_names,
        all_feature_names=all_feature_names
    )

    composite = compute_composite_scores(preds)
    stock_codes = [s['stock_code'] for s in samples]
    df = pd.DataFrame({'stock_code': stock_codes, 'date': date_str, 'composite_score': composite})
    for tname in preds:
        df[f'pred_{tname}'] = preds[tname]

    # Apply sector-neutral selection to fix STAR board bias (96.4% → 20%)
    from src.inference.sector_neutral_selection import apply_sector_neutral
    df = apply_sector_neutral(df, max_star_ratio=0.2)

    return df

# ==================== 主函数 ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', required=True)
    parser.add_argument('--feature_dir', required=True)
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--meta_file', required=True)
    parser.add_argument('--config_file', required=True)
    parser.add_argument('--scaler_file', default='feature_scalers.json')
    parser.add_argument('--output', default='all_predictions.csv')
    parser.add_argument('--start_date', required=True)
    parser.add_argument('--end_date', required=True)
    parser.add_argument('--seq_len', type=int, default=20)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    config = configparser.ConfigParser()
    config.read(args.config_file, encoding='utf8')

    zero_names = [
        'market_up_ratio', 'market_down_ratio', 'market_limit_up_ratio',
        'market_limit_down_ratio', 'market_strength_ratio', 'market_weakness_ratio',
        'market_avg_return', 'market_return_std', 'market_volatility',
        'market_volatility_20', 'market_up_amount_ratio', 'market_down_amount_ratio',
        'market_amount_concentration', 'month', 'month_sin', 'month_cos',
        'quarter', 'season', 'season_sin', 'season_cos', 'weekday',
        'is_monday', 'is_friday', 'is_before_weekend', 'month_position',
        'month_phase', 'is_quarter_end', 'is_month_begin', 'is_year_end',
        'is_half_year_end', 'day_of_year', 'day_of_year_norm',
        'is_month_first_trading_day', 'winter_effect', 'spring_effect',
        'summer_effect', 'autumn_effect', 'monday_effect', 'friday_effect',
        'month_begin_effect', 'month_end_effect', 'quarter_end_effect',
        'quarter_begin_effect', 'pre_holiday_effect', 'year_end_effect',
        'year_begin_effect', 'day_of_year_sin', 'day_of_year_cos',
        'weekday_sin', 'weekday_cos', 'month_sin_detailed', 'month_cos_detailed',
        'trading_day_of_month', 'major_holiday_effect', 'earnings_season'
    ]

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    with open(args.meta_file, 'rb') as f:
        meta = pickle.load(f)

    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    model_config = checkpoint['config'].model
    num_numerical = checkpoint['num_numerical_features']
    num_sectors = checkpoint['num_sectors']
    num_global = len(meta.get('global_features', []))
    feature_names = meta.get('numerical_features', None)

    # 文本嵌入元数据
    text_vocab_sizes = checkpoint.get('text_vocab_sizes', meta.get('text_vocab_sizes', {}))
    text_bert_weights = checkpoint.get('text_bert_weights', meta.get('text_bert_weights', {}))

    from src.recall.models.multi_target.multi_target_predictor import MultiTargetPredictor
    model = MultiTargetPredictor(
        model_config, num_numerical, num_sectors, num_global,
        feature_names=feature_names,
        text_vocab_sizes=text_vocab_sizes,
        text_bert_weights=text_bert_weights,
    ).to(device)

    state_key = 'model_state_dict' if 'model_state_dict' in checkpoint else 'predictor_state_dict'
    model.load_state_dict(checkpoint[state_key], strict=False)
    model.eval()
    logging.info("模型加载成功")

    process_date.model = model
    process_date.zero_out_feature_names = zero_names

    start = datetime.strptime(args.start_date, '%Y-%m-%d')
    end = datetime.strptime(args.end_date, '%Y-%m-%d')

    all_dfs = []
    total_days = 0
    pattern = os.path.join(args.data_dir, "hs_quant_base_*.json")
    files = sorted(glob.glob(pattern))
    for f in files:
        date_str = os.path.basename(f).split('_')[-1].split('.')[0]
        dt = datetime.strptime(date_str, '%Y%m%d')
        if dt < start or dt > end:
            continue
        total_days += 1
        logging.info(f"处理日期 {date_str} ({total_days})")
        df_day = process_date(date_str, {
            'feature_dir': args.feature_dir,
            'meta_file': args.meta_file,
            'device': device,
            'seq_len': args.seq_len,
        })
        if df_day is not None:
            all_dfs.append(df_day)
        else:
            logging.warning(f"{date_str} 无有效数据")

    if all_dfs:
        full_df = pd.concat(all_dfs, ignore_index=True)
        full_df.to_csv(args.output, index=False, encoding='utf-8-sig')
        logging.info(f"预测结果已保存到 {args.output}，共 {len(full_df)} 条记录")

        # Auto-deploy to live strategy locations
        _deploy_predictions(args.output)
    else:
        logging.error("没有任何预测数据生成！")


def _deploy_predictions(source_path):
    """Deploy predictions CSV to live trading locations with backup."""
    import shutil
    from datetime import datetime

    live_paths = [
        r"D:\tool\pycharm_workspace\Hephaestus-Forge\inference_results\all_predictions.csv",
        r"D:\software\atropos\all_predictions.csv",
    ]

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    for dest in live_paths:
        if os.path.abspath(source_path) == os.path.abspath(dest):
            continue  # source is already at this location

        # Backup existing
        if os.path.exists(dest):
            backup = dest.replace(".csv", f"_{ts}.csv")
            shutil.copy2(dest, backup)
            logging.info(f"已备份: {backup}")

        # Merge with existing (NEVER overwrite history)
        new = pd.read_csv(source_path)
        if os.path.exists(dest):
            old = pd.read_csv(dest)
            overlap = set(old.date.unique()) & set(new.date.unique())
            if overlap:
                old = old[~old.date.isin(overlap)]
            combined = pd.concat([old, new], ignore_index=True)
            combined = combined.sort_values(['date', 'stock_code'])
        else:
            combined = new
        combined.to_csv(dest, index=False, encoding='utf-8-sig')
        logging.info(f"已合并到实盘路径: {dest} ({len(combined)}行, {combined.date.nunique()}天)")

if __name__ == '__main__':
    main()
