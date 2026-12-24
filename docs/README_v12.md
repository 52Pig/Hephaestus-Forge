# Top-10 Ranker v12 - Quick Start

> MSE Baseline v12: 生产就绪的股票选股模型

## 🚀 Quick Start

```bash
# 运行每日选股
python -m recall.top10_exploration.export.run_v12_daily_picks --date 20260930

# 查看结果
cat recall/top10_exploration/export/v12_picks_20260930.json
```

## 📊 性能

- **Capture**: 13.11%（超GBDT baseline 18%）
- **Spearman**: 0.0583
- **验证集**: 379天，96万样本

## 📂 模型位置

```
checkpoints/mse_baseline_v12_full/final_model.pt
```

## 📖 文档

- [部署指南](DEPLOYMENT_GUIDE.md) - 完整的生产部署说明
- [项目状态](PROJECT_STATUS.md) - 当前进展和下一步
- [项目总结](logs/project_final_report.md) - 详细分析报告

## ⚠️ 重要提示

✅ **使用**: epoch 10 模型（`final_model.pt`）  
❌ **不要使用**: epoch 15-30 的 extended checkpoints（过拟合）

## 🎯 关键发现

1. **MSE回归 > GRPO**: 简单有效
2. **Early Stopping重要**: epoch 10是最佳点
3. **高波动是陷阱**: GRPO失败的根本原因

---

**状态**: ✅ 生产就绪  
**最后更新**: 2026-10-02
