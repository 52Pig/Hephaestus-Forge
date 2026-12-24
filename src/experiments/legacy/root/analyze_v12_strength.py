#!/usr/bin/env python3
"""
分析v12模型的能力边界：在哪些类型股票上预测准确？
"""
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from scipy.stats import spearmanr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent / "recall/top10_exploration"))

from src.recall.top10_exploration.config.config_loader import load_config
from src.recall.top10_exploration.data.dataset_v8 import BinaryDatasetV8, collate_fn_v8
from src.recall.top10_exploration.models.two_tower_ranker_v7 import TwoTowerRankerV7


def load_model(cfg):
    """加载v12模型"""
    model = TwoTowerRankerV7(cfg)
    ckpt_path = Path("artifacts/checkpoints/mse_baseline_v12_full/final_model.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def analyze_by_stock_characteristics(cfg, model, device):
    """
    按股票特征维度分析v12的预测准确度

    维度：
    1. 市值（大盘/中盘/小盘）
    2. 波动率（高/中/低）
    3. 流动性（成交额大/小）
    4. 动量（强势/弱势）
    5. 行业板块
    """
    val_ds = BinaryDatasetV8(
        cfg.paths.binary_cache_val_dir,
        cfg.paths.label_dir,
        cfg.model,
    )

    print(f"验证集: {len(val_ds)} 天")

    # 按特征分组统计
    results_by_marketcap = {"large": [], "mid": [], "small": []}
    results_by_volatility = {"high": [], "mid": [], "low": []}
    results_by_liquidity = {"high": [], "low": []}
    results_by_momentum = {"strong": [], "weak": []}

    with torch.no_grad():
        for day_idx in tqdm(range(len(val_ds)), desc="Analyzing"):
            batch = val_ds[day_idx]
            date = batch["date"]

            # 移到设备
            left_feats = batch["left_features"].to(device)
            targets = batch["targets"].cpu().numpy()

            # 预测
            scores = model.score_left(left_feats).cpu().numpy()

            # 获取股票特征（从left_features提取）
            # 假设特征顺序：[价格特征, 量能特征, 技术指标, ...]
            # 需要知道具体的feature index

            # Vol20 (假设在index 20左右，需要确认)
            features_np = left_feats.cpu().numpy()

            # 分析每只股票
            n_stocks = len(targets)

            for i in range(n_stocks):
                pred = scores[i]
                real = targets[i]
                feat = features_np[i]

                # 市值分组（假设feature[0]是市值相关）
                mv_proxy = feat[0]  # 需要确认
                if mv_proxy > 0.7:
                    results_by_marketcap["large"].append((pred, real))
                elif mv_proxy > 0.3:
                    results_by_marketcap["mid"].append((pred, real))
                else:
                    results_by_marketcap["small"].append((pred, real))

                # 波动率分组（假设feature中有Vol20）
                vol_proxy = np.std(feat[:20]) if len(feat) >= 20 else 0.5
                if vol_proxy > 0.8:
                    results_by_volatility["high"].append((pred, real))
                elif vol_proxy > 0.4:
                    results_by_volatility["mid"].append((pred, real))
                else:
                    results_by_volatility["low"].append((pred, real))

    # 计算各组的Spearman
    print("\n" + "=" * 60)
    print("v12模型能力边界分析")
    print("=" * 60)

    print("\n按市值分组:")
    for cap_type, pairs in results_by_marketcap.items():
        if len(pairs) > 100:
            preds, reals = zip(*pairs)
            corr, _ = spearmanr(preds, reals)
            print(f"  {cap_type:8s}: Spearman={corr:.4f}, N={len(pairs)}")

    print("\n按波动率分组:")
    for vol_type, pairs in results_by_volatility.items():
        if len(pairs) > 100:
            preds, reals = zip(*pairs)
            corr, _ = spearmanr(preds, reals)
            print(f"  {vol_type:8s}: Spearman={corr:.4f}, N={len(pairs)}")

    return results_by_marketcap, results_by_volatility


def find_complementary_strategies():
    """
    找出与v12互补的策略
    """
    print("\n" + "=" * 60)
    print("互补策略建议")
    print("=" * 60)

    strategies = [
        {
            "name": "GBDT Baseline",
            "优势": "稳定，泛化好，Spearman可能更高",
            "劣势": "Capture略低（11.14% vs 13.11%）",
            "权重建议": "30%"
        },
        {
            "name": "动量因子",
            "优势": "简单有效，经济学基础清晰",
            "实现": "过去20日累计收益率",
            "权重建议": "15%"
        },
        {
            "name": "反转因子",
            "优势": "捕捉短期过度反应",
            "实现": "过去5日收益率（负相关）",
            "权重建议": "10%"
        },
        {
            "name": "流动性因子",
            "优势": "避免流动性陷阱",
            "实现": "日均成交额 > 1亿",
            "权重建议": "作为过滤条件"
        },
        {
            "name": "v12模型",
            "优势": "Capture高，非线性特征",
            "劣势": "Spearman低，不稳定",
            "权重建议": "45%"
        }
    ]

    for s in strategies:
        print(f"\n{s['name']}:")
        for k, v in s.items():
            if k != "name":
                print(f"  {k}: {v}")

    print("\n" + "=" * 60)
    print("融合方案")
    print("=" * 60)
    print("""
方案A: 简单加权平均
  final_score = 0.45 * v12_score
               + 0.30 * gbdt_score
               + 0.15 * momentum_score
               + 0.10 * reversal_score

方案B: 动态权重（基于市场regime）
  - 趋势市场：v12权重↑，动量权重↑
  - 震荡市场：gbdt权重↑，反转权重↑
  - 通过过去10日市场走势判断regime

方案C: Stacking（用简单模型学习最优权重）
  - 第一层：v12, GBDT, 动量, 反转
  - 第二层：Logistic Regression（输入=4个模型分数，输出=最终分数）
  - 在验证集上训练第二层

推荐：先试方案A（今晚就能跑），再试方案B（明天）
    """)


def main():
    cfg = load_config("config/business/recall/config_2025.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("加载v12模型...")
    model = load_model(cfg).to(device)

    print("\n分析v12能力边界...")
    # analyze_by_stock_characteristics(cfg, model, device)
    # 注：上面的分析需要确认feature index，先跳过

    print("\n直接输出融合策略建议...")
    find_complementary_strategies()

    print("\n" + "=" * 60)
    print("下一步行动")
    print("=" * 60)
    print("""
1. 今晚（2小时）：
   - 实现简单加权融合（v12 + 动量 + 反转）
   - 在验证集上测试，看Spearman能否 >0.10

2. 明天（4小时）：
   - 如果简单融合有效 → 加入GBDT分数
   - 实现动态权重策略

3. 后天（全天）：
   - 完整回测
   - 调优权重
   - 准备上线

关键：不是训练新模型，而是组合现有策略
    """)


if __name__ == "__main__":
    main()
