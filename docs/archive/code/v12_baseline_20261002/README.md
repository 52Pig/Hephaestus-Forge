# MSE Baseline v12 存档

**存档日期**: 2026-10-02  
**模型版本**: v12 (MSE Baseline)  
**最佳Checkpoint**: epoch_10.pt

## 📊 核心性能指标

**验证集表现（379天，2025-01-02 到 2025-07-28）**
- **Avg Capture**: 13.11%
- **Avg Daily Spearman**: 0.0583
- **Overall Spearman**: 0.0661
- **Sharpe Ratio**: 0.323
- **Max Drawdown**: -17.26%
- **Win Rate**: 53.17%
- **年化收益**: 8.54%
- **年化波动**: 17.14%

## 📁 存档内容

```
archive/v12_baseline_20261002/
├── README.md                              # 本文件
├── mse_baseline_v12_full/                 # 完整checkpoints
│   ├── epoch_1.pt ~ epoch_10.pt          # 所有训练checkpoint
│   └── final_model.pt                     # 最佳模型（等同epoch_10）
├── train_mse_baseline_v12_full.py         # 训练脚本
├── train_mse_v12_extended.py              # 扩展训练脚本（失败）
├── config_2025.yaml                       # 训练配置
├── train_mse_baseline_v12.log             # 完整训练日志
├── V12_MODEL_REVIEW.md                    # 模型复盘报告
├── CLEANUP_SUMMARY.md                     # 目录清理总结
├── v12_backtest_tradingview_style.png     # 回测可视化
├── project_progress_summary.md            # 项目进展总结
└── extended_training_analysis.md          # 扩展训练失败分析
```

## 🏗️ 模型架构

**TwoTowerRankerV7**
- Stock Tower: 3层Transformer Encoder (256d, 4头)
- Market Tower: 3层Transformer Encoder (256d, 4头)
- 总参数量: 549,796
- Loss: MSE (Mean Squared Error)
- Optimizer: AdamW (lr=1e-4, weight_decay=0.01)

## 📈 训练数据

- **训练集**: 1943天（2017-01-03 到 2024-12-31），6,570,000样本
- **验证集**: 379天（2025-01-02 到 2025-07-28），959,748样本
- **训练时长**: 203.7分钟（10 epochs）
- **最优epoch**: epoch 10

## ✅ 主要成就

1. **首次超越GBDT baseline**: 13.11% vs 11.14%（提升18%）
2. **MSE Loss有效性验证**: 简单回归目标优于GRPO强化学习
3. **Early Stopping重要性**: epoch 10最优，继续训练导致过拟合
4. **双塔架构验证**: TwoTowerRankerV7架构证明有效

## ❌ 已知问题

1. **排序能力偏弱**: Overall Spearman仅0.0661
2. **时间gap**: 训练数据止于2024年底，生产环境已2026年10月
3. **特征工程不足**: 缺乏基本面、资金流、情绪指标
4. **模型容量小**: 仅54.9万参数
5. **评估指标单一**: 主要看Capture和Spearman

## 🔬 实验记录

### 成功实验
- ✅ MSE Loss直接回归未来收益（当前v12）
- ✅ Early Stopping at epoch 10

### 失败实验
- ❌ GRPO强化学习（v8/v9）: 排序逆转，Spearman负相关
- ❌ 扩展训练到epoch 30: 严重过拟合，Capture从13.11%跌至0.07%
- ❌ Vol20中性化（v9_volneutral）: 未解决GRPO根本问题

## 📝 如何使用此存档

### 加载最佳模型
```python
import torch
from training.models import TwoTowerRankerV7

# 加载配置
from omegaconf import OmegaConf
cfg = OmegaConf.load('config_2025.yaml')

# 初始化模型
model = TwoTowerRankerV7(cfg)

# 加载checkpoint
checkpoint = torch.load(
    'mse_baseline_v12_full/epoch_10.pt',
    map_location='cpu',
    weights_only=False
)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"Loaded v12 model:")
print(f"  Capture: {checkpoint['avg_capture']:.4f}")
print(f"  Spearman: {checkpoint['overall_spearman']:.4f}")
```

### 查看训练曲线
```bash
# 从训练日志中提取loss
grep "Epoch" train_mse_baseline_v12.log | grep "MSE Loss"

# 从训练日志中提取验证指标
grep "Validation" train_mse_baseline_v12.log
```

## 🎯 后续改进方向

参见 `V12_MODEL_REVIEW.md` 中的详细改进计划：
1. 数据层改进（新特征、多时间尺度标签）
2. 模型架构优化（增大容量、Ranking Loss）
3. 训练策略升级（更多epochs、ensemble）
4. 评估体系完善（分板块、分市值分析）

## 📧 技术细节

**依赖版本**
- PyTorch: 2.0+
- Transformers: 4.30+
- Python: 3.9+

**硬件要求**
- GPU: NVIDIA RTX 3090/4090 或更高
- VRAM: 至少12GB
- 训练时间: ~20分钟/epoch（取决于硬件）

**重要路径**
- 训练数据缓存: `top10_ranker/data/binary_cache_train_v9/`
- 验证数据缓存: `top10_ranker/data/binary_cache_val_v9/`
- 原始特征: 由 `feature_builder_v2.py` 生成

---
**存档状态**: ✅ 完整  
**可复现性**: ✅ 完全可复现  
**下一版本**: v13 (计划中)
