# v12 模型生产环境检查清单

> 部署前必查项目

## ✅ 模型文件验证

- [x] **模型存在**: `checkpoints/mse_baseline_v12_full/final_model.pt`
- [x] **文件大小**: 2.12 MB ✓
- [x] **参数量**: 549,796 ✓
- [x] **性能指标**:
  - Avg Capture: 13.1071% ✓
  - Avg Spearman: 0.0583 ✓
  - Overall Spearman: 0.0661 ✓

## ⚠️ 数据依赖（需要准备）

- [ ] **价格缓存**: `recall/top10_exploration/data/offline_price_cache.pkl` ❌ 缺失
- [ ] **股票池**: `recall/top10_exploration/data/offline_daily_universe.pkl` ❌ 缺失
- [x] **验证集缓存**: `recall/top10_exploration/data/binary_cache_val_v9/` ✓ (5 files)

**影响**：缺少价格缓存和股票池，无法运行每日选股推理。

**解决方案**：
```bash
# 需要从数据源重新生成或复制这些文件
# 或修改推理脚本使用其他数据源
```

## 📦 BERT模型（可选）

- [ ] **BERT模型**: `data_source/model_cache/bert-base-multilingual-cased/`

**当前状态**: 未检查
**影响**: 如果缺失，text embedding将使用零向量
**解决方案**: 
1. 下载BERT模型到指定路径，或
2. 预计算所有股票的text embedding并缓存

## 🗑️ 清理建议

扩展训练checkpoints（过拟合，应删除）：
```bash
# 这些文件不应该使用（性能严重退化）
checkpoints/mse_baseline_v12_extended/
  - epoch_11.pt 到 epoch_30.pt (共20个文件，45MB)
  - best_model.pt (实际是epoch 15，Capture仅1.21%)
```

**建议操作**：
```bash
# 备份后删除
rm -rf checkpoints/mse_baseline_v12_extended/
```

## 🚀 推理测试

**测试命令**：
```bash
python -m recall.top10_exploration.export.run_v12_daily_picks --date 20260828
```

**预期结果**：
- 输出10只股票
- 每只股票有stock_id、score、排名
- 分数分布合理（不全部相同）

## 📊 生产监控指标

部署后需要监控：

1. **每日运行状态**
   - [ ] 推理成功率 > 99%
   - [ ] 输出股票数 = 10
   - [ ] 运行时间 < 5分钟

2. **性能指标（周度统计）**
   - [ ] Capture: 10-15%
   - [ ] Spearman: 0.05-0.07
   - [ ] Top-10命中率

3. **异常检测**
   - [ ] 分数全部相同 → 模型坍缩
   - [ ] 推理失败 → 数据缺失
   - [ ] 性能突降 → 市场变化

## ✅ 文档完整性

- [x] `README_v12.md` - 快速开始 ✓
- [x] `DEPLOYMENT_GUIDE.md` - 部署手册 ✓
- [x] `PROJECT_STATUS.md` - 项目状态 ✓
- [x] `logs/project_final_report.md` - 项目总结 ✓
- [x] `.claude/projects/.../memory/` - 记忆文档 ✓

## 🎯 下一步行动

### 立即需要

1. **准备数据文件**
   - 生成或复制 `offline_price_cache.pkl`
   - 生成或复制 `offline_daily_universe.pkl`
   - 确保覆盖到2026年10月

2. **清理无用文件**（可选）
   - 删除 `checkpoints/mse_baseline_v12_extended/`
   - 释放45MB磁盘空间

3. **运行推理测试**
   - 在有数据的日期上测试（如20260828）
   - 验证输出格式和性能

### 后续改进

1. **解决BERT依赖**
2. **建立监控系统**
3. **集成到现有pipeline**

---

**当前状态**: ⚠️ 数据依赖缺失，模型文件就绪
**建议**: 先准备数据文件，再进行推理测试
**预计时间**: 数据准备1-2小时，测试30分钟
