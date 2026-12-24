# 目录清理计划

## 执行时间：2026-10-02

## 🎯 清理目标
释放D盘空间，删除冗余文件，保留必要的生产文件和最新模型。

## 📦 待删除文件清单

### 1. 过拟合的checkpoint（预计45MB）
```
checkpoints/mse_baseline_v12_extended/
├── epoch_11.pt  
├── epoch_12.pt
├── epoch_13.pt
├── epoch_14.pt
├── epoch_15.pt
├── epoch_16.pt
├── epoch_17.pt
├── epoch_18.pt
├── epoch_19.pt
├── epoch_20.pt
├── epoch_21.pt
├── epoch_22.pt
├── epoch_23.pt
├── epoch_24.pt
├── epoch_25.pt
├── epoch_26.pt
├── epoch_27.pt
├── epoch_28.pt
├── epoch_29.pt
├── epoch_30.pt
└── best_model.pt (epoch 15, Capture仅1.21%)
```
**原因**: 过拟合实验失败，所有extended checkpoints性能劣于epoch_10.pt

### 2. 临时调试文件（预计10-50MB）
```
diag9.txt
1.txt
2.txt
3.txt
4.txt
5.txt
debug_1.py
debug_config.py
debug_features.py
debug_training.py
generate_test_sample.py
fix_standardization.py
check_data_format.py
check_normalization.py
monitor_memory.py
```
**原因**: 临时诊断脚本，已完成调试

### 3. 旧版训练日志（预计200-500MB）
```
train.err
train_v10_full.log
train_v10_full_resume.log
train_v10_full_v2.log
train_mse_baseline_v12.log (保留这个，是成功的v12训练日志)
train_mse_v12_full.log
validate_v8_fix.log
validate_v8_fix2.log
validate_medium_scale_v11_v7.log
validate_medium_scale_v8.log
eval_v6_on_v7.log
eval_v8_fast_full.log
preprocess_train.log
preprocess_val.log
smallval_v2_run.log
smallval_v2_run2.log
experiment_rank_adv.log
perf_test1.log
perf_test2.log
perf_test3.log
inspect.log
gpu_monitor.log
gpu_monitor_stdout.log
```
**原因**: 旧版本训练日志，仅保留v12成功训练的日志

### 4. 中间输出目录（预计1-3GB）
```
output/
output_efficient/
output_efficient1/
output_efficient2/
output_predictor/
```
**原因**: 训练中间输出，不需要保留

### 5. 旧版checkpoint（预计500MB-2GB）
```
checkpoints/20260227/  # 2月的旧模型
```
**原因**: 已被v12替代

### 6. 冗余脚本（多个版本）
```
main_efficient.py
main_efficient1.py
main_efficient2.py
main_separate.py
main_separate_v1.py
train_lightweight.py
```
**原因**: 实验性脚本，已有最终版本

## ✅ 保留文件

### 关键模型文件
- `checkpoints/mse_baseline_v12_full/` - **保留**（v12最佳模型）
  - epoch_1.pt ~ epoch_10.pt
  - final_model.pt（就是epoch_10.pt）
- `checkpoints/best_predictor_model.pth` - **保留**（生产系统使用中）

### 关键日志
- `train_mse_baseline_v12.log` - **保留**（v12训练记录）
- `quick_check_v10*.log` - **保留**（验证记录）

### 数据和配置
- `data/` - **保留**（原始数据）
- `data_source/` - **保留**（数据源）
- `recall/top10_exploration/data/binary_cache_*_v9/` - **保留**（预处理缓存）
- `config*.yaml` - **保留**（配置文件）

### 生产脚本
- `inference/` - **保留**（推理服务）
- `recall/top10_exploration/export/` - **保留**（导出服务）
- `backtest/` - **保留**（回测工具）

### 文档
- 所有 `.md` 文件 - **保留**
- `README.md`, `V12_MODEL_REVIEW.md`, `PROJECT_*.md` 等

## 🔧 执行命令

```bash
# 1. 删除过拟合checkpoint
rm -rf checkpoints/mse_baseline_v12_extended/

# 2. 删除临时调试文件
rm -f diag9.txt 1.txt 2.txt 3.txt 4.txt 5.txt
rm -f debug_*.py fix_standardization.py check_*.py
rm -f monitor_memory.py generate_test_sample.py

# 3. 删除旧版日志（保留v12关键日志）
rm -f train.err train_v10_*.log train_mse_v12_full.log
rm -f validate_v8_*.log validate_medium_scale_*.log
rm -f eval_v6_on_v7.log eval_v8_fast_full.log
rm -f preprocess_*.log smallval_*.log experiment_*.log
rm -f perf_test*.log inspect.log gpu_monitor*.log

# 4. 删除中间输出
rm -rf output/ output_efficient/ output_efficient1/ output_efficient2/ output_predictor/

# 5. 删除旧版checkpoint
rm -rf checkpoints/20260227/

# 6. 删除冗余脚本
rm -f main_efficient*.py main_separate*.py train_lightweight.py
```

## 📊 预计释放空间

| 类别 | 预计大小 |
|-----|---------|
| 过拟合checkpoint | 45 MB |
| 临时调试文件 | 50 MB |
| 旧版训练日志 | 400 MB |
| 中间输出目录 | 2 GB |
| 旧版checkpoint | 1 GB |
| 冗余脚本 | 10 MB |
| **总计** | **~3.5 GB** |

## ⚠️ 注意事项

1. 删除前已确认保留关键文件：
   - ✅ `checkpoints/mse_baseline_v12_full/epoch_10.pt` (最佳模型)
   - ✅ `checkpoints/best_predictor_model.pth` (生产使用)
   - ✅ `train_mse_baseline_v12.log` (v12训练记录)

2. 数据缓存目录保留：
   - ✅ `recall/top10_exploration/data/binary_cache_train_v9/`
   - ✅ `recall/top10_exploration/data/binary_cache_val_v9/`

3. 生产服务文件完整保留：
   - ✅ `inference/` 目录
   - ✅ `recall/top10_exploration/export/` 目录

---
**执行后请验证**:
```bash
# 确认最佳模型仍存在
ls -lh checkpoints/mse_baseline_v12_full/epoch_10.pt
ls -lh checkpoints/mse_baseline_v12_full/final_model.pt

# 确认生产模型存在
ls -lh checkpoints/best_predictor_model.pth
```
