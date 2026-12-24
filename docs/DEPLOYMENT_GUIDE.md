# Top-10 Ranker v12 生产部署指南

## 快速开始

### 推荐模型

✅ **MSE Baseline v12 (epoch 10)**
- 路径：`checkpoints/mse_baseline_v12_full/final_model.pt`
- Capture：13.11%（超GBDT baseline 18%）
- 文件大小：2.2MB
- 参数量：549,796

### 基本用法

```bash
# 1. 进入项目目录
cd D:/tool/pycharm_workspace/Hephaestus-Forge

# 2. 运行每日选股（指定日期）
python -m recall.top10_exploration.export.run_v12_daily_picks --date 20260930

# 3. 查看结果
cat recall/top10_exploration/export/v12_picks_20260930.json
```

---

## 性能指标

### 验证集表现（379天，96万样本）

- **Avg Capture**: 13.11%
- **Avg daily Spearman**: 0.0583
- **Overall Spearman**: 0.0661

### 对比

| 模型 | Capture | Spearman | 备注 |
|------|---------|----------|------|
| GBDT baseline | 11.14% | - | 旧基准 |
| **v12 MSE** | **13.11%** | **0.0583** | ✓ 当前最佳 |
| v9 GRPO | 9.13% | -0.0590 | ❌ 排序逆转 |

---

## 系统要求

### 硬件
- **GPU**：推荐（CUDA支持），CPU也可运行
- **内存**：2GB+
- **存储**：5GB+（包含数据缓存）

### 软件
- Python 3.9+
- PyTorch 2.0+
- CUDA 11.8+（如使用GPU）

### 数据依赖

**必需**：
1. 价格缓存：`recall/top10_exploration/data/offline_price_cache.pkl`
2. 股票池：`recall/top10_exploration/data/offline_daily_universe.pkl`
3. 特征缓存：`recall/top10_exploration/data/binary_cache_val_v9/`

**可选**：
- BERT模型：`data_source/model_cache/bert-base-multilingual-cased/`
  （如果缺失，需要预计算text embedding或使用零向量）

---

## 部署步骤

### 1. 验证模型文件

```bash
ls -lh checkpoints/mse_baseline_v12_full/final_model.pt
# 应该显示：2.2M
```

### 2. 检查数据缓存

```bash
# 检查价格缓存覆盖范围
python -c "
import pickle
with open('recall/top10_exploration/data/offline_price_cache.pkl', 'rb') as f:
    cache = pickle.load(f)
print(f'Price cache: {min(cache.keys())} to {max(cache.keys())}')
"
```

### 3. 测试推理

```bash
# 测试最近一个交易日
python -m recall.top10_exploration.export.run_v12_daily_picks --date 20260930

# 检查输出
cat recall/top10_exploration/export/v12_picks_20260930.json
```

### 4. 集成到现有系统

**方案A：替换daily_update.ps1的模型**

编辑 `daily_update.ps1`：
```powershell
# 修改模型路径
--model_path checkpoints/mse_v12_production.pt
```

**注意**：需要适配加载逻辑，v12模型格式与旧模型不同。

**方案B：独立运行（推荐）**

保持现有系统不变，v12作为独立选股服务：
```bash
# 每日20:00运行
python -m recall.top10_exploration.export.run_v12_daily_picks --date $(date +%Y%m%d)
```

---

## 已知限制

### 1. BERT依赖

**问题**：需要BERT模型或预计算的text embedding
**影响**：如果缺失，text特征为零向量
**解决方案**：
- 下载BERT模型到 `data_source/model_cache/`
- 或：预计算所有股票的text embedding并缓存

### 2. 数据覆盖范围

**问题**：价格缓存可能不包含最新日期
**影响**：无法对最新交易日选股
**解决方案**：
- 定期更新 `offline_price_cache.pkl`
- 确保覆盖到当前日期

### 3. 行业/题材特征

**当前状态**：训练时为空（padding），推理时也为空
**影响**：无（训练和推理保持一致）
**未来改进**：加载真实的行业/题材特征可能提升性能

---

## 监控和维护

### 每日检查

1. **推理成功率**：
   ```bash
   tail -20 logs/inference_v12.log
   ```

2. **选股数量**：应该输出10只股票

3. **分数分布**：检查是否合理（不应该全部饱和）

### 性能监控

**关键指标**：
- Capture ratio（周/月统计）
- Spearman相关性
- Top-10命中率

**预期**：
- Capture: 10-15%（长期平均）
- Spearman: 0.05-0.07
- 单日波动正常，关注趋势

### 异常处理

**场景1：分数全部相同**
- 原因：模型坍缩或特征异常
- 处理：检查输入特征，回退到上一个检查点

**场景2：推理失败**
- 原因：数据缺失或格式错误
- 处理：检查日志，修复数据管道

**场景3：性能突然下降**
- 原因：市场regime变化或数据质量问题
- 处理：重新评估模型，考虑重新训练

---

## 故障排除

### Q1：找不到BERT模型

```
FileNotFoundError: bert-base-multilingual-cased
```

**解决**：
```bash
# 方案1：下载BERT模型
# 从 https://huggingface.co/bert-base-multilingual-cased
# 下载到 data_source/model_cache/

# 方案2：使用零向量（临时）
# 修改代码，跳过BERT加载
```

### Q2：日期超出缓存范围

```
KeyError: 20261001
```

**解决**：
```bash
# 更新价格缓存到最新日期
python -m recall.top10_exploration.data.offline_price_cache_reader --update
```

### Q3：GPU内存不足

```
RuntimeError: CUDA out of memory
```

**解决**：
```bash
# 使用CPU推理
export CUDA_VISIBLE_DEVICES=""
python -m recall.top10_exploration.export.run_v12_daily_picks ...
```

---

## 下一步改进

### 短期
- [ ] 解决BERT依赖（预计算或下载）
- [ ] 更新价格缓存到2026年10月
- [ ] 添加监控脚本

### 中期
- [ ] 加载真实的行业/题材特征
- [ ] 实现模型集成（如果单模型不够稳定）
- [ ] 增加风险控制层（过滤停牌/ST股）

### 长期
- [ ] 在线学习/增量更新
- [ ] 多时间周期预测
- [ ] 与现有策略组合优化

---

## 联系和支持

**项目路径**：`D:\tool\pycharm_workspace\Hephaestus-Forge`

**关键文档**：
- `logs/project_final_report.md`：项目总结
- `logs/extended_training_analysis.md`：训练分析
- `MEMORY.md`：项目记忆索引

**模型文件**：
- ✅ `checkpoints/mse_baseline_v12_full/final_model.pt`（推荐）
- ❌ `checkpoints/mse_baseline_v12_extended/*`（过拟合，不要使用）
