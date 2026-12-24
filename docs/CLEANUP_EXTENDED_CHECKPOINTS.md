# 清理扩展训练Checkpoints指南

## ⚠️ 为什么要删除

扩展训练实验（epoch 10 → 30）证明了严重过拟合：
- Epoch 10: Capture 13.11% ✓ **最佳**
- Epoch 15: Capture 1.21% ↓ 严重退化
- Epoch 30: Capture 0.07% ❌ 几乎失效

**这些checkpoints不应该被使用**，保留它们只会占用空间并可能导致误用。

## 📂 要删除的文件

目录：`checkpoints/mse_baseline_v12_extended/`

包含：
- `epoch_11.pt` 到 `epoch_30.pt`（20个文件）
- `best_model.pt`（实际是epoch 15，性能差）

总大小：约45MB

## ⚠️ 保留的文件

**不要删除**：
- `checkpoints/mse_baseline_v12_full/` 整个目录
  - 特别是 `final_model.pt`（生产模型）
  - 以及 `epoch_1.pt` 到 `epoch_10.pt`（原始训练）

## 🗑️ 删除命令

### Windows (PowerShell)
```powershell
# 进入项目目录
cd D:\tool\pycharm_workspace\Hephaestus-Forge

# 删除整个扩展训练目录
Remove-Item -Recurse -Force checkpoints\mse_baseline_v12_extended\

# 验证删除
ls checkpoints\
```

### Linux/Mac (Bash)
```bash
# 进入项目目录
cd D:/tool/pycharm_workspace/Hephaestus-Forge

# 删除整个扩展训练目录
rm -rf checkpoints/mse_baseline_v12_extended/

# 验证删除
ls -lh checkpoints/
```

## ✅ 验证

删除后应该只保留：
```
checkpoints/
├── mse_baseline_v12_full/        ✓ 保留
│   ├── epoch_1.pt 到 epoch_10.pt
│   └── final_model.pt            ✓ 生产模型
└── (其他旧版本checkpoints)
```

## 📝 备份建议

如果担心误删，可以先压缩备份：
```bash
# 压缩备份
tar -czf checkpoints_extended_backup.tar.gz checkpoints/mse_baseline_v12_extended/

# 然后再删除
rm -rf checkpoints/mse_baseline_v12_extended/
```

但是从实验结果看，**这些checkpoints没有任何价值**，不建议保留。

## 🎯 结论

删除扩展训练checkpoints是安全的，不会影响生产部署。

**推荐操作**：直接删除，不需要备份。
