# 下一步工作计划

> 基于当前项目状态的行动清单

## 🎯 当前状态

✅ **模型就绪**: v12 (epoch 10) Capture 13.11%  
⚠️ **数据缺失**: 价格缓存和股票池文件不存在  
✅ **文档完整**: 部署指南、分析报告、记忆文档  

---

## 🚀 立即行动（优先级P0）

### 1. 准备推理数据文件

**缺失文件**：
- `recall/top10_exploration/data/offline_price_cache.pkl`
- `recall/top10_exploration/data/offline_daily_universe.pkl`

**解决方案**：
```bash
# 选项A: 从数据源重新生成
python -m recall.top10_exploration.data.build_offline_cache --start 20170101 --end 20261002

# 选项B: 从备份位置复制
# （如果之前有备份）
```

**时间估计**: 1-2小时

### 2. 清理无用文件（可选）

删除过拟合的扩展训练checkpoints：
```bash
rm -rf checkpoints/mse_baseline_v12_extended/
```

**节省空间**: 45MB  
**风险**: 无（这些文件不应该被使用）

参考：[清理指南](CLEANUP_EXTENDED_CHECKPOINTS.md)

### 3. 运行推理测试

```bash
# 在有数据的日期上测试
python -m recall.top10_exploration.export.run_v12_daily_picks --date 20260828

# 检查输出
cat recall/top10_exploration/export/v12_picks_20260828.json
```

**验证**：
- 输出10只股票 ✓
- 分数分布合理 ✓
- 无报错 ✓

---

## 📊 短期优化（优先级P1）

### 1. 解决BERT依赖

**当前问题**: text embedding依赖BERT模型

**解决方案**：
```bash
# 选项A: 下载BERT模型
# 从 https://huggingface.co/bert-base-multilingual-cased
# 下载到 data_source/model_cache/

# 选项B: 预计算text embedding
python -m recall.top10_exploration.data.precompute_text_embeddings
```

**时间估计**: 2-3小时

### 2. 建立监控系统

创建监控脚本：
```python
# scripts/monitor_v12_performance.py
# 每周统计：
# - Capture ratio
# - Spearman correlation
# - Top-10命中率
```

**时间估计**: 4-6小时

### 3. 集成到生产pipeline

**选项A**: 替换现有daily_update.ps1中的模型
- 需要适配加载逻辑
- 风险较高

**选项B**: 独立运行（推荐）
- 保持现有系统不变
- v12作为独立选股服务
- 低风险

**时间估计**: 1天

---

## 🔧 中期改进（优先级P2）

### 1. 加载真实的行业/题材特征

**当前状态**: 行业/题材特征为空（padding）

**改进方案**：
```python
# 从local_sector_loader.py加载真实特征
# 可能提升1-2%性能
```

**时间估计**: 2-3天

### 2. 增强风险控制

添加过滤层：
- 停牌股
- ST/退市风险股
- 流动性不足股

**时间估计**: 2-3天

### 3. 模型集成实验（可选）

虽然集成评估失败了，但可以尝试：
- Epoch 8-10的简单平均
- 加权集成（根据验证集表现）

**预期提升**: 0.5-1% Capture  
**时间估计**: 3-4天

---

## 🌟 长期探索（优先级P3）

### 1. 在线学习/增量训练

适应市场变化：
- 每月增量更新模型
- 滑动窗口训练

**时间估计**: 1-2周

### 2. 多时间周期预测

扩展预测维度：
- 短期（5天）+ 中期（20天）
- 多目标优化

**时间估计**: 2-3周

### 3. 策略集成

与其他策略组合：
- 风险平价
- 行业轮动
- 因子中性化

**时间估计**: 3-4周

---

## 📅 时间线规划

### Week 1（本周）
- [x] 完成项目分析和文档 ✓
- [ ] 准备推理数据文件
- [ ] 运行推理测试
- [ ] 清理无用文件

### Week 2-3
- [ ] 解决BERT依赖
- [ ] 建立监控系统
- [ ] 集成到生产pipeline

### Month 2
- [ ] 加载真实特征
- [ ] 增强风险控制
- [ ] 模型集成实验（可选）

### Month 3+
- [ ] 在线学习
- [ ] 多时间周期预测
- [ ] 策略集成

---

## 🎯 成功标准

### 短期（1个月）
- ✅ v12模型成功部署到生产
- ✅ 监控系统正常运行
- ✅ 每日推理成功率 > 99%

### 中期（3个月）
- ✅ Capture稳定在12%以上
- ✅ 加载真实行业/题材特征
- ✅ 风险控制层完善

### 长期（6个月）
- ✅ 在线学习系统上线
- ✅ 多策略组合优化
- ✅ Capture提升到15%以上

---

## 📞 快速参考

**当前最佳模型**：
```
checkpoints/mse_baseline_v12_full/final_model.pt
```

**推理命令**：
```bash
python -m recall.top10_exploration.export.run_v12_daily_picks --date YYYYMMDD
```

**关键文档**：
- [生产检查清单](PRODUCTION_CHECKLIST.md)
- [部署指南](DEPLOYMENT_GUIDE.md)
- [项目状态](PROJECT_STATUS.md)

---

**最后更新**: 2026-10-02  
**状态**: 模型就绪，等待数据准备和部署测试
