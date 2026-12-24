# 实验归档索引

## 2026-12-24

共用训练池位于 `out/2026-12-22/ink-representation-full/`。清书与行书分别归档在 `out/2026-12-23/ink-b3/` 和 `out/2026-12-23/ink-curve3/`。各目录下的 `cache/` 保存三轮训练缓存，`run/` 保存权重。清书目录下的 `raw/` 为两者共用的原始轨迹。平滑对照位于 `out/2026-12-24/b3-smoothing/`，本地发布包位于 `out/2026-12-24/release/`。[训练流程](training.md) · [发布流程](release.md)

## 2026-12-09

2026-12-09 基础模型的本地训练归档位于 `out/2026-12-09/inkzi-real-handwriting-from-scratch/`。表中的文件与目录均相对于该归档。数据处理、全量训练和逐题评估的脚本随归档保存。 [训练流程](training.md) · [研究日志](../progress.md)

| 内容 | 本地文件与目录 |
| --- | --- |
| 编码与来源 | `encoded-pot/` 保存 POT 编码分片，`encoded-real/` 保存 WPTT 和英文分片，`encoded-external-test/` 保存外测分片。编码后的非 POT 训练轨迹可在 `prepared/real-provenance.parquet` 追溯到原始行。 |
| 训练输入 | `prepared/cache/` 保存完整训练缓存，`prepared/sampling-plan.npz` 保存采样计划，`prepared/exposure.json` 与 `prepared/holdouts.json` 保存曝光和留出统计。 |
| 训练过程 | `launch.json` 记录启动配置，`train.log` 和 `train-resume.log` 记录训练与恢复，`run/metrics.jsonl` 记录训练指标。 |
| 模型 | `run/` 保存最终权重、词表、书写者表与完成记录，可以直接加载或打包。 |
| 评估 | `evaluation/results.json` 保存逐题识别结果，`evaluation/predictions.json` 保存生成轨迹，`evaluation/single-everyday/results.json` 保存常用中文短语的单条请求复测。 |

`out/` 和 `data/` 为本地 Git 忽略目录，原始数据放在 `data/raw/`。评估方法、实验记录与样张见研究日志。 [从零训练记录与同题样张](../progress.md#2026-12-09--真人单元短句与整行从零训练)

可复用实现位于 `src/inkzi/`，网页推理入口位于 `tools/inference_viewer/`，本地发布文件位于 `out/2026-12-09/release/`。 [发布流程](release.md)
