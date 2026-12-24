# 跨项目职责边界

Hephaestus-Forge 是模型训练和部署产物项目。股票关联关系与 Word2Vec 的完整链路由 `quant_etl`、Hephaestus-Forge 和 Atropos 协作完成。后续开发必须遵守下面的边界。

| 项目 | 负责内容 | 输入 | 输出 |
| --- | --- | --- | --- |
| `quant_etl` | PIT 数据处理、成员审计、事件篮子和训练数据视图 | PIT 行情、题材成员、交易日历 | 数据集、manifest、审计报告 |
| `Hephaestus-Forge` | 数据加载、模型训练和部署格式导出 | `quant_etl` 数据集和 manifest | checkpoint、ONNX、TensorRT Engine、训练报告 |
| `Atropos` | Engine 推理、候选生成和回测报告 | Engine、推理输入、PIT 回测行情 | 推理结果、候选结果、回测报告 |

## Forge 负责的内容

- 读取 `quant_etl` 已发布且通过验收的数据集，不从原始行情重新拼接事件篮子。
- 负责训练数据切分、词表构建、Word2Vec 训练、训练验证、checkpoint 保存和模型版本管理。
- 负责将已验收模型导出为 ONNX 和 TensorRT Engine，并验证导出前后输出的一致性。
- 在 checkpoint、ONNX、Engine 和训练报告中记录数据集 fingerprint、源 fingerprint、代码版本、配置版本、随机种子、词表版本和导出校验结果。

## Forge 不负责的内容

- 不负责原始行情采集、题材成员历史修复、PIT 成员审计或事件篮子生成。
- 不修改 `quant_etl` 的数据集、manifest 或审计报告，不用当前成员名单回填历史。
- 不负责生产推理、候选发布、交易执行或回测报告。
- 不把训练 checkpoint 当作 Atropos 的推理输入。Atropos 只消费 Engine 和模型发布清单。

## 上游数据契约

Forge 只接受带有以下信息的数据集发布清单：

```text
dataset_version
dataset_fingerprint
source_fingerprints
membership_fingerprint
feature_schema_version
trigger_type
trigger_threshold_version
start_date
end_date
acceptance_status
```

`acceptance_status` 不是通过状态、fingerprint 缺失、输入文件哈希不匹配或版本冲突时，训练入口必须 fail closed。训练代码不能绕过数据审计重新读取外部数据。

## 模型发布契约

Forge 交付给 Atropos 的模型发布清单至少包含：

```text
model_family
model_version
checkpoint_path
onnx_path
engine_path
engine_sha256
dataset_version
dataset_fingerprint
feature_schema_version
vocabulary_version
export_config
validation_report
```

Engine 发布前必须完成 checkpoint、ONNX 和 Engine 的结构校验，以及固定 fixture 上的输出一致性检查。清单缺失或哈希不匹配时，不能交给 Atropos 推理。

## 开发规则

- 共享模型组件放在 `models/components/`，共享训练能力放在 `training/`，业务语义保留在对应业务域。
- 训练运行配置、checkpoint 和导出文件写入 `artifacts/`，不写入源码目录。
- 训练入口必须记录完整数据血缘和配置，不允许在训练脚本内隐式读取机器私有路径。
- 训练验证、checkpoint 选择和导出校验都必须使用固定的时间切分和明确版本，不能读取待评估区间的未来标签。
- Atropos 的回测结果不能被 Forge 当作训练验收，模型训练报告和回测报告必须分开。

项目结构和训练规范见 [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md)，当前交付状态见 [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md)。
