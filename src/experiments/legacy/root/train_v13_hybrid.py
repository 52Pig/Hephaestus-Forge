#!/usr/bin/env python3
"""
v13: 混合策略 - v12模型 + 传统因子
核心思路: v12负责"有把握"的股票，传统因子做保底
"""
import sys
import torch
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent / "recall/top10_exploration"))

from src.recall.top10_exploration.config.config_loader import load_config
from src.recall.top10_exploration.data.dataset_v8 import BinaryDatasetV8
from src.recall.top10_exploration.models.two_tower_ranker_v7 import TwoTowerRankerV7


def compute_momentum(features, momentum_window=20):
    """
    从特征中计算动量因子
    假设features包含价格信息（需要确认feature index）
    简化版：使用feature的前20个值作为价格代理
    """
    # 这里需要根据实际特征工程确定
    # 暂时用一个简单的代理
    if len(features) < momentum_window:
        return 0.0
    price_proxy = features[:momentum_window]
    if price_proxy[0] == 0:
        return 0.0
    return (price_proxy[-1] - price_proxy[0]) / abs(price_proxy[0])


def compute_reversal(features, reversal_window=5):
    """短期反转因子"""
    if len(features) < reversal_window:
        return 0.0
    price_proxy = features[:reversal_window]
    if price_proxy[0] == 0:
        return 0.0
    return -(price_proxy[-1] - price_proxy[0]) / abs(price_proxy[0])


def hybrid_score(v12_score, features, confidence_threshold=0.03):
    """
    混合打分策略

    Args:
        v12_score: v12模型预测分数
        features: 股票特征
        confidence_threshold: 置信度阈值

    Returns:
        final_score: 最终分数
        strategy: 使用的策略 ('v12' or 'traditional')
    """
    confidence = abs(v12_score)

    if confidence > confidence_threshold:
        # v12有把握，直接用
        return v12_score, 'v12'
    else:
        # v12不确定，用传统因子
        mom = compute_momentum(features)
        rev = compute_reversal(features)
        traditional_score = 0.7 * mom + 0.3 * rev
        return traditional_score, 'traditional'


def evaluate_hybrid_strategy(cfg, model, device, confidence_threshold=0.03):
    """评估混合策略"""
    val_ds = BinaryDatasetV8(
        cfg.paths.binary_cache_val_dir,
        cfg.paths.label_dir,
        cfg.model,
    )

    print(f"验证集: {len(val_ds)} 天")

    all_preds = []
    all_targets = []
    strategy_counts = {'v12': 0, 'traditional': 0}

    with torch.no_grad():
        for day_idx in tqdm(range(len(val_ds)), desc="Evaluating"):
            batch = val_ds[day_idx]

            left_feats = batch["left_features"].to(device)
            targets = batch["targets"].cpu().numpy()

            # v12预测
            v12_scores = model.score_left(left_feats).cpu().numpy()

            # 混合打分
            features_np = left_feats.cpu().numpy()
            hybrid_scores = []

            for i in range(len(v12_scores)):
                score, strategy = hybrid_score(
                    v12_scores[i],
                    features_np[i],
                    confidence_threshold
                )
                hybrid_scores.append(score)
                strategy_counts[strategy] += 1

            all_preds.extend(hybrid_scores)
            all_targets.extend(targets)

    # 计算指标
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # Spearman相关系数
    overall_spearman, _ = spearmanr(all_preds, all_targets)

    # 简单的Capture估算（按天计算Top-10平均收益）
    print("\n" + "=" * 60)
    print(f"混合策略评估 (confidence_threshold={confidence_threshold})")
    print("=" * 60)
    print(f"Overall Spearman: {overall_spearman:.4f}")
    print(f"策略使用统计:")
    print(f"  v12策略: {strategy_counts['v12']} 次 ({strategy_counts['v12']/sum(strategy_counts.values())*100:.1f}%)")
    print(f"  传统策略: {strategy_counts['traditional']} 次 ({strategy_counts['traditional']/sum(strategy_counts.values())*100:.1f}%)")

    return overall_spearman, strategy_counts


def sweep_confidence_threshold(cfg, model, device):
    """
    扫描不同的置信度阈值，找到最优值
    """
    print("\n" + "=" * 60)
    print("扫描置信度阈值")
    print("=" * 60)

    thresholds = [0.01, 0.02, 0.03, 0.04, 0.05, 0.10]
    results = []

    for th in thresholds:
        spearman, counts = evaluate_hybrid_strategy(cfg, model, device, th)
        results.append({
            'threshold': th,
            'spearman': spearman,
            'v12_ratio': counts['v12'] / sum(counts.values())
        })
        print()

    # 找最优阈值
    best = max(results, key=lambda x: x['spearman'])

    print("\n" + "=" * 60)
    print("扫描结果汇总")
    print("=" * 60)
    print(f"{'Threshold':<12} {'Spearman':<12} {'v12使用率':<12}")
    print("-" * 36)
    for r in results:
        marker = " ← 最优" if r == best else ""
        print(f"{r['threshold']:<12.3f} {r['spearman']:<12.4f} {r['v12_ratio']:<12.1%}{marker}")

    return best


def main():
    print("=" * 60)
    print("v13: 混合策略（v12 + 传统因子）")
    print("=" * 60)

    # 加载配置和模型
    cfg = load_config("config/business/recall/config_2025.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n加载v12模型...")
    model = TwoTowerRankerV7(cfg)
    ckpt_path = Path("artifacts/checkpoints/mse_baseline_v12_full/final_model.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    print(f"✓ 模型加载完成 (设备: {device})")

    # 扫描最优阈值
    best_config = sweep_confidence_threshold(cfg, model, device)

    print("\n" + "=" * 60)
    print("结论")
    print("=" * 60)
    print(f"最优置信度阈值: {best_config['threshold']:.3f}")
    print(f"对应Spearman: {best_config['spearman']:.4f}")
    print(f"v12使用率: {best_config['v12_ratio']:.1%}")

    # 对比v12原始结果
    print("\n对比v12原始结果:")
    print(f"  v12 Overall Spearman: 0.0661")
    print(f"  混合策略 Spearman: {best_config['spearman']:.4f}")

    if best_config['spearman'] > 0.0661:
        improvement = (best_config['spearman'] - 0.0661) / 0.0661 * 100
        print(f"  ✓ 提升 {improvement:.1f}%")
    else:
        print(f"  ✗ 混合策略没有改善")
        print("\n可能原因:")
        print("  1. 特征提取不准确（momentum/reversal计算有误）")
        print("  2. 置信度度量不合理（abs(score)不是好的置信度指标）")
        print("  3. 传统因子权重需要调整")

    print("\n下一步:")
    print("  如果有效 → 实现Dropout ensemble获得更好的置信度")
    print("  如果无效 → 尝试其他方向（GBDT融合、分市场建模等）")


if __name__ == "__main__":
    main()
