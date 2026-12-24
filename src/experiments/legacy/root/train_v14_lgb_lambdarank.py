#!/usr/bin/env python3
"""
v14: LightGBM LambdaRank排序模型

快速实验：用GBDT替代NN，看是否能获得更好的排序能力
预期：Spearman > 0.10, Capture > 15%
"""
import numpy as np
import pandas as pd
import pickle
import lightgbm as lgb
from pathlib import Path
from collections import defaultdict
import json

print("=" * 70)
print("v14: LightGBM LambdaRank Experiment")
print("=" * 70)

# 1. 加载v12的预处理数据
print("\n[1/5] Loading preprocessed data...")

cache_dir = Path("recall/top10_exploration/data/binary_cache_train_v9")
val_cache_dir = Path("recall/top10_exploration/data/binary_cache_val_v9")

if not cache_dir.exists():
    print(f"ERROR: {cache_dir} not found")
    exit(1)

# 加载一个样本文件看特征维度
sample_file = list(cache_dir.glob("*.npz"))[0]
sample = np.load(sample_file)
feature_dim = sample['features'].shape[-1]
print(f"Feature dimension: {feature_dim}")

# 2. 构建LightGBM训练数据
print("\n[2/5] Building LightGBM dataset...")

def load_dates_from_cache(cache_path):
    """按日期加载数据，保持分组结构"""
    dates_data = defaultdict(lambda: {'X': [], 'y': [], 'stock_codes': []})

    files = sorted(cache_path.glob("*.npz"))
    print(f"  Found {len(files)} cache files")

    for i, f in enumerate(files):
        if i % 100 == 0:
            print(f"  Loading {i}/{len(files)}...")

        data = np.load(f)
        date = f.stem

        # 只用当前时刻特征（不用历史序列，GBDT不需要）
        features = data['features']  # (n_samples, feature_dim)
        labels = data['labels']      # (n_samples,)

        if 'stock_codes' in data:
            stock_codes = data['stock_codes']
        else:
            stock_codes = [f"{date}_{i}" for i in range(len(features))]

        dates_data[date]['X'].append(features)
        dates_data[date]['y'].append(labels)
        dates_data[date]['stock_codes'].extend(stock_codes)

    # 合并每天的数据
    for date in dates_data:
        dates_data[date]['X'] = np.vstack(dates_data[date]['X'])
        dates_data[date]['y'] = np.concatenate(dates_data[date]['y'])

    return dates_data

# 加载训练数据
print("\nLoading training data...")
train_dates = load_dates_from_cache(cache_dir)
train_dates_list = sorted(train_dates.keys())

print(f"Training dates: {len(train_dates_list)}")
print(f"Date range: {train_dates_list[0]} - {train_dates_list[-1]}")

# 构建训练数据（按日期分组）
X_train_list = []
y_train_list = []
group_train = []

for date in train_dates_list:
    X_train_list.append(train_dates[date]['X'])
    y_train_list.append(train_dates[date]['y'])
    group_train.append(len(train_dates[date]['y']))

X_train = np.vstack(X_train_list)
y_train = np.concatenate(y_train_list)

print(f"\nTraining data shape: {X_train.shape}")
print(f"Training labels shape: {y_train.shape}")
print(f"Number of groups (dates): {len(group_train)}")
print(f"Group sizes: min={min(group_train)}, max={max(group_train)}, mean={np.mean(group_train):.0f}")

# 加载验证数据
print("\nLoading validation data...")
val_dates = load_dates_from_cache(val_cache_dir)
val_dates_list = sorted(val_dates.keys())

print(f"Validation dates: {len(val_dates_list)}")
print(f"Date range: {val_dates_list[0]} - {val_dates_list[-1]}")

X_val_list = []
y_val_list = []
group_val = []

for date in val_dates_list:
    X_val_list.append(val_dates[date]['X'])
    y_val_list.append(val_dates[date]['y'])
    group_val.append(len(val_dates[date]['y']))

X_val = np.vstack(X_val_list)
y_val = np.concatenate(y_val_list)

print(f"\nValidation data shape: {X_val.shape}")
print(f"Validation labels shape: {y_val.shape}")
print(f"Number of groups (dates): {len(group_val)}")

# 3. 训练LightGBM LambdaRank模型
print("\n[3/5] Training LightGBM LambdaRank...")

params = {
    'objective': 'lambdarank',
    'metric': 'ndcg',
    'ndcg_eval_at': [5, 10, 20],
    'num_leaves': 127,
    'learning_rate': 0.05,
    'feature_fraction': 0.8,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': 1,
    'seed': 42,
}

train_data = lgb.Dataset(
    X_train, label=y_train, group=group_train,
    free_raw_data=False
)

val_data = lgb.Dataset(
    X_val, label=y_val, group=group_val,
    reference=train_data,
    free_raw_data=False
)

print("\nTraining LightGBM with early stopping...")
print(f"Params: {params}")

model = lgb.train(
    params,
    train_data,
    num_boost_round=500,
    valid_sets=[train_data, val_data],
    valid_names=['train', 'val'],
    callbacks=[
        lgb.early_stopping(stopping_rounds=20),
        lgb.log_evaluation(period=10)
    ]
)

print(f"\nBest iteration: {model.best_iteration}")
print(f"Best score: {model.best_score}")

# 4. 评估
print("\n[4/5] Evaluating on validation set...")

# 按日期评估
def evaluate_ranking_by_date(model, dates_data, dates_list):
    """按日期评估排序质量"""
    from scipy.stats import spearmanr

    results = []

    for date in dates_list:
        X = dates_data[date]['X']
        y_true = dates_data[date]['y']

        # 预测分数
        y_pred = model.predict(X)

        # 计算Spearman相关系数
        if len(np.unique(y_true)) > 1:
            corr, _ = spearmanr(y_pred, y_true)
        else:
            corr = 0.0

        # 计算Top-10 Capture
        top10_indices = np.argsort(y_pred)[-10:]
        top10_returns = y_true[top10_indices]
        capture = np.mean(top10_returns) * 100  # 转为百分比

        results.append({
            'date': date,
            'spearman': corr,
            'capture': capture,
            'n_stocks': len(y_true)
        })

    return pd.DataFrame(results)

results_df = evaluate_ranking_by_date(model, val_dates, val_dates_list)

print(f"\nValidation results ({len(results_df)} days):")
print(f"  Avg Spearman: {results_df['spearman'].mean():.4f}")
print(f"  Avg Capture: {results_df['capture'].mean():.2f}%")
print(f"  Median Spearman: {results_df['spearman'].median():.4f}")
print(f"  Spearman > 0: {(results_df['spearman'] > 0).sum()}/{len(results_df)} days")

# 保存结果
results_df.to_csv("v14_lgb_validation_results.csv", index=False)
print(f"\nDetailed results saved to: v14_lgb_validation_results.csv")

# 5. 对比v12
print("\n[5/5] Comparison with v12 baseline...")

v12_results = {
    'avg_spearman': 0.0583,
    'overall_spearman': 0.0661,
    'avg_capture': 13.11,
}

v14_results = {
    'avg_spearman': results_df['spearman'].mean(),
    'avg_capture': results_df['capture'].mean(),
}

print("\n" + "=" * 70)
print("COMPARISON: v12 MSE vs v14 LightGBM")
print("=" * 70)

print(f"\nv12 (TwoTowerRanker + MSE):")
print(f"  Avg Spearman: {v12_results['avg_spearman']:.4f}")
print(f"  Overall Spearman: {v12_results['overall_spearman']:.4f}")
print(f"  Avg Capture: {v12_results['avg_capture']:.2f}%")

print(f"\nv14 (LightGBM LambdaRank):")
print(f"  Avg Spearman: {v14_results['avg_spearman']:.4f}")
print(f"  Avg Capture: {v14_results['avg_capture']:.2f}%")

print(f"\nImprovement:")
spearman_improvement = (v14_results['avg_spearman'] - v12_results['avg_spearman']) / v12_results['avg_spearman'] * 100
capture_improvement = v14_results['avg_capture'] - v12_results['avg_capture']

print(f"  Spearman: {v14_results['avg_spearman']:.4f} vs {v12_results['avg_spearman']:.4f} ({spearman_improvement:+.1f}%)")
print(f"  Capture: {v14_results['avg_capture']:.2f}% vs {v12_results['avg_capture']:.2f}% ({capture_improvement:+.2f}pp)")

if v14_results['avg_spearman'] > v12_results['avg_spearman']:
    print("\n✓ SUCCESS: LightGBM beats v12 on Spearman!")
else:
    print("\n✗ LightGBM did not beat v12")

# 保存模型
model.save_model("artifacts/checkpoints/v14_lgb_lambdarank.txt")
print(f"\nModel saved to: checkpoints/v14_lgb_lambdarank.txt")

print("\n" + "=" * 70)
print("Experiment complete!")
print("=" * 70)
