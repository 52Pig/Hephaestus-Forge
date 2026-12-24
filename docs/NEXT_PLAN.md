# Hephaestus-Forge 后续实施计划

## 当前定位

Hephaestus-Forge 负责加载 `quant_etl` 发布的训练数据，完成模型训练，并将模型导出为 ONNX 和 TensorRT Engine。它不负责原始行情清洗、涨停事件生成、回测或 Atropos 推理。

The Forge training boundary is strict. `quant_etl` owns all raw-data parsing, minute-level aggregation, sector membership handling, corpus generation, manifest generation, and dataset acceptance. Forge only consumes an accepted corpus and manifest. Existing data-source scripts under `data/sources/` are legacy compatibility code and are not part of the Word2Vec pipeline.

## 已完成

- 三项目职责边界已写入项目文档。
- `quant_etl` 已生成 2000–2025 的 Word2Vec 聚合语料。
- 训练入口目录确定为 `recall/word2vec_dataset/`。
- 本地运行产物统一放在 `output/`，不提交到 Git。

## 第一阶段：训练数据契约

1. 在 Forge 增加 `recall/word2vec_dataset/loader.py`。
2. 读取 `word2vec_corpus.txt` 和 `manifest.json`。
3. 校验数据集版本、文件哈希、行数和 token 数。
4. 将每行股票代码解析为一个 sentence，拒绝空行、非法代码和 manifest 不一致的数据。
5. 输出可复现的词表、训练/验证切分和数据审计报告。

验收结果应包含数据集 fingerprint、词表大小、句子数、token 数和低频 token 统计。

## 第二阶段：Word2Vec 基线

1. 实现 `recall/word2vec_dataset/train.py`。
2. 支持 skip-gram、负采样、`vector_size`、`window`、`min_count`、`epochs` 和随机种子配置。
3. 默认训练三组基线，`min_count=5`、`10`，并保留 ItemCF 共现基线的输入接口。
4. 保存 checkpoint、词表、训练配置和训练报告。
5. 在报告中记录数据集 fingerprint，禁止脱离 manifest 训练。

## 第三阶段：模型评估

1. 使用按时间切分的验证集，避免随机切分造成未来信息泄漏。
2. 比较 Word2Vec 与 ItemCF 的相似股票结果。
3. 检查不同随机种子下的近邻稳定性。
4. 评估未来交易日共同涨停、行业内命中率和候选覆盖率。
5. 记录低频股票、行业变化和早期数据覆盖不足对结果的影响。

## 第四阶段：ONNX 与 TensorRT 导出

1. 固定推理输入输出 schema。
2. 导出 ONNX，并执行 CPU 数值一致性检查。
3. 构建 TensorRT Engine，记录 CUDA、TensorRT、ONNX、设备和构建配置。
4. 发布模型清单，包含模型 fingerprint、训练数据 fingerprint、词表版本和导出校验结果。

## 第五阶段：Atropos 交接

Forge 交付：

```text
checkpoint/
model.onnx
model.engine
model_manifest.json
training_report.json
```

Atropos 只读取 Engine 和发布清单。Atropos 负责推理、候选生成和回测。任何 fingerprint 或 schema 校验失败都阻止加载。

## 暂停条件

- `quant_etl` manifest 无法校验。
- 训练 corpus 与 manifest 行数不一致。
- 词表或 checkpoint 未记录数据集 fingerprint。
- ONNX 与原模型数值误差超过配置阈值。
- Engine 无法复现固定输入输出 schema。

## 当前下一步

先实现数据 loader 和审计报告，再实现 Word2Vec 基线训练。完成基线和时间外评估后，才决定是否进入 ONNX、TensorRT 和 Atropos 集成。
