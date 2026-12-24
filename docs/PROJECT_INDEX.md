# Hephaestus-Forge 项目文档索引

> 一站式导航 - 所有重要文档的快速入口

## 🚀 快速开始

**我想立即使用v12模型**:
→ [README_v12.md](README_v12.md) - 3分钟快速开始

**我要部署到生产**:
→ [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) - 完整部署手册
→ [PRODUCTION_CHECKLIST.md](PRODUCTION_CHECKLIST.md) - 部署前检查清单

---

## 📚 核心文档

- [跨项目职责边界](PROJECT_BOUNDARIES.md)：quant_etl、Hephaestus-Forge 和 Atropos 的数据、训练、推理职责与交接契约

### 项目状态
- [PROJECT_STATUS.md](PROJECT_STATUS.md) - 当前进展和完成情况
- [PROJECT_COMPLETION_REPORT.md](PROJECT_COMPLETION_REPORT.md) - 项目完成报告
- [NEXT_STEPS.md](NEXT_STEPS.md) - 下一步工作计划

### 技术文档
- [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) - 生产部署指南（系统要求、部署步骤、故障排除）
- [PRODUCTION_CHECKLIST.md](PRODUCTION_CHECKLIST.md) - 生产环境检查清单
- [CLEANUP_EXTENDED_CHECKPOINTS.md](CLEANUP_EXTENDED_CHECKPOINTS.md) - 清理过拟合checkpoints

### 分析报告
- [logs/project_final_report.md](logs/project_final_report.md) - 详细项目总结（性能对比、关键发现、教训）
- [logs/extended_training_analysis.md](logs/extended_training_analysis.md) - 扩展训练实验分析

---

## 🎯 按场景查找

### 场景1: 我是新人，想了解项目
1. [PROJECT_COMPLETION_REPORT.md](PROJECT_COMPLETION_REPORT.md) - 项目概览
2. [logs/project_final_report.md](logs/project_final_report.md) - 详细分析
3. [README_v12.md](README_v12.md) - 快速上手

### 场景2: 我要部署v12模型
1. [PRODUCTION_CHECKLIST.md](PRODUCTION_CHECKLIST.md) - 检查依赖
2. [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) - 部署步骤
3. [README_v12.md](README_v12.md) - 运行命令

### 场景3: 我想了解为什么GRPO失败
1. [logs/project_final_report.md](logs/project_final_report.md) → "GRPO失败机制分析"
2. [memory/v9_failure_analysis.md](.claude/projects/D--tool-pycharm-workspace-Hephaestus-Forge/memory/v9_failure_analysis.md)
3. 运行分析脚本: `python -m recall.top10_exploration.training.analyze_v9_failure`

### 场景4: 我想了解过拟合实验
1. [logs/extended_training_analysis.md](logs/extended_training_analysis.md)
2. [memory/early_stopping_importance.md](.claude/projects/D--tool-pycharm-workspace-Hephaestus-Forge/memory/early_stopping_importance.md)
3. [PROJECT_COMPLETION_REPORT.md](PROJECT_COMPLETION_REPORT.md) → "Early Stopping的重要性"

### 场景5: 我要清理磁盘空间
→ [CLEANUP_EXTENDED_CHECKPOINTS.md](CLEANUP_EXTENDED_CHECKPOINTS.md)

### 场景6: 模型出问题了，我要排查
→ [DEPLOYMENT_GUIDE.md](DEPLOYMENT_GUIDE.md) → "故障排除"

---

## 📂 文件结构

```
Hephaestus-Forge/
├── README_v12.md                        # 快速开始
├── PROJECT_INDEX.md                     # 本文件
├── PROJECT_STATUS.md                    # 项目状态
├── PROJECT_COMPLETION_REPORT.md         # 完成报告
├── DEPLOYMENT_GUIDE.md                  # 部署指南
├── PRODUCTION_CHECKLIST.md              # 检查清单
├── NEXT_STEPS.md                        # 下一步计划
├── CLEANUP_EXTENDED_CHECKPOINTS.md      # 清理指南
│
├── checkpoints/
│   ├── mse_baseline_v12_full/
│   │   └── final_model.pt               # ✅ 生产模型
│   └── mse_baseline_v12_extended/       # ⚠️ 过拟合，建议删除
│
├── logs/
│   ├── project_final_report.md          # 详细项目总结
│   └── extended_training_analysis.md    # 训练实验分析
│
├── recall/top10_exploration/
│   ├── export/
│   │   └── run_v12_daily_picks.py       # 选股脚本
│   └── training/
│       ├── analyze_v9_failure.py        # v9分析脚本
│       └── train_mse_v12_extended.py    # 扩展训练脚本
│
└── .claude/projects/.../memory/
    ├── MEMORY.md                        # 记忆索引
    ├── mse_v12_final_model.md           # v12模型记忆
    ├── v9_failure_analysis.md           # GRPO失败记忆
    └── early_stopping_importance.md     # Early Stopping记忆
```

---

## 🔍 关键概念速查

### 模型版本
- **v12 (epoch 10)**: 当前最佳，Capture 13.11% ✅
- **v12 (epoch 15-30)**: 过拟合，性能崩溃 ❌
- **v9**: GRPO训练，排序逆转 ❌
- **GBDT baseline**: 旧基准，Capture 11.14%

### 性能指标
- **Capture**: 选中股票的平均收益率（越高越好）
- **Spearman**: 预测排序与真实收益的相关性（-1到1）
- **Top-10**: 选出收益最高的10只股票

### 关键发现
1. **MSE > GRPO**: 简单有效
2. **Early Stopping重要**: epoch 10最佳
3. **高波动是陷阱**: GRPO失败根因

---

## 📞 快速命令

```bash
# 运行选股
python -m recall.top10_exploration.export.run_v12_daily_picks --date 20260930

# v9失败分析
python -m recall.top10_exploration.training.analyze_v9_failure

# 清理过拟合checkpoints
rm -rf checkpoints/mse_baseline_v12_extended/

# 检查模型文件
ls -lh checkpoints/mse_baseline_v12_full/final_model.pt
```

---

## 🎯 项目状态速览

| 项 | 状态 |
|----|------|
| v12模型 | ✅ 生产就绪 (Capture 13.11%) |
| GRPO失败分析 | ✅ 完成 |
| 过拟合实验 | ✅ 完成 |
| 文档 | ✅ 完整 |
| 数据依赖 | ⚠️ 价格缓存缺失 |
| 推理测试 | ⏳ 待数据准备后测试 |

---

**最后更新**: 2026-10-02  
**项目路径**: `D:\tool\pycharm_workspace\Hephaestus-Forge`
