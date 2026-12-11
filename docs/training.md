# 训练 Inkzi

2026-12-09 基础模型从随机权重开始训练。中文单字、英文单词、短语、短句和原始整行共用文字条件、曲线词表和自回归解码器。 [模型结构](../README.md#模型结构)

## 数据来源与划分

| 来源 | 训练样本 | 划分 |
| --- | --- | --- |
| CASIA-OLHWDB 1.0 至 1.2 的 POT | 汉字、字母、数字和符号的独立笔迹 | 使用六个官方训练包和测试包。 [CASIA 数据说明](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) |
| CASIA-OLHWDB 2.0 至 2.2 的 WPTT | 原始行和从行内裁出的中文短段 | 保留官方测试行和原验证行。短段继承父行划分。 [CASIA 数据说明](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) |
| DeepWriting Extended | DeepWriting 和 IAM-OnDB 子集中的单词、相邻词短段及原始行 | 延用按书写者划分的训练、验证和测试集。由行派生的词和短段跟随父行。 [DeepWriting 数据](https://ait.ethz.ch/deepwriting) · [IAM-OnDB 数据](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database) |

中文短段裁自同一行中时间相邻的完整笔画，并用识别结果核对原转写。英文短段按词和笔迹点位的对应关系裁出连续的 2 至 4 词，保留完整笔画。每条样本保留书写者和原始笔画顺序。派生样本还记录父行 ID 和裁切范围。

WPTT 测试集含 10,061 条整行和由这些行裁出的 1,991 条短段。204 位 WPTT 测试书写者也出现在 POT 单字训练池。英文测试集按书写者留出 4,848 个单词、5,657 条短段和 1,025 条整行。ICDAR 2013、UJI Pen Characters 2 和 UNIPEN 整词子集另作外测。 [ICDAR 2013 联机单字](https://nlpr.ia.ac.cn/databases/handwriting/Download.html#download-competition-test-data) · [UJI Pen Characters 2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2) · [UNIPEN](https://zenodo.org/records/1195803)

## 采样与训练配置

曲线词表在训练集的 10,000 条独立书写样本上重新拟合。每条训练序列对应一段真实笔迹，模型在序列结束时预测收笔。曲线编码使用每 em 96 格的坐标网格和 0.012 em 的误差阈值。文本码点词表与书写者编号也从训练集建立。 [曲线编码](../src/inkzi/datasets/curve_tokens.py) · [文字条件](../src/inkzi/datasets/text_conditions.py)

采样计划按每组目标 token 的配额分配重复次数。每轮覆盖全部 4,070,048 条轨迹，含重复采样共 5,884,068 条序列和 483,926,840 个目标 token。

| 训练分组 | 独立轨迹 | 目标 token 配额 | 每轮曝光次数 |
| --- | ---: | ---: | ---: |
| 中文单字及 POT 其他字符 | 3,912,017 | 44% | 1 |
| 英文单词 | 47,662 | 14% | 25 至 26 |
| 中文短段 | 7,315 | 4% | 20 至 21 |
| 英文短段 | 56,939 | 10% | 6 至 7 |
| 中文整行 | 35,759 | 18% | 2 至 3 |
| 英文整行 | 10,356 | 10% | 16 至 17 |

全量训练三轮，共 19,737 次优化更新和 1,451,780,520 个目标 token。每次更新使用 73,728 个 token 的预算，学习率预热 100 步。Muon 参数组峰值学习率为 0.04，AdamW 参数组为 0.006。第 2 轮遇到显存不足后，从第 1 轮权重恢复并重新初始化优化器，微批预算从 24,576 调至 12,288 token。 [训练记录](../progess.md#2026-12-09--真人单元短句与整行从零训练)

## 训练流程

完整数据、准备脚本和训练入口位于本地归档 `out/2026-12-09/inkzi-real-handwriting-from-scratch/`。复跑需要归档中引用的本地数据和辅助脚本，以及 CUDA 环境。Windows x64 的 uv 配置使用 CUDA 12.8 版 PyTorch。 [安装依赖](../README.md#快速开始) · [数据许可](model-weights.md)

在仓库根目录运行以下命令，检查 WPTT 和英文编码分片及打包后的训练缓存。缓存通过校验后直接复用。

```powershell
$archive = 'out/2026-12-09/inkzi-real-handwriting-from-scratch'
uv run --no-sync python "$archive/corpus.py" wptt
uv run --no-sync python "$archive/corpus.py" english
uv run --no-sync python "$archive/pack_corpus.py"
```

`prepared/cache/` 包含笔迹 token、文本条件和书写者表。`prepared/sampling-plan.npz` 保存逐样本的曝光计划。用 `prepared/exposure.json` 和 `prepared/holdouts.json` 核对采样配额与留出划分。用 `prepared/real-provenance.parquet` 查询打包后的英文与 WPTT 样本对应的父行和裁切范围。POT 样本来源保存在六个编码分片中。 [归档索引](experiments.md)

使用已有缓存重新训练时，在同一日期下建立新实验目录，复制 `corpus.py`、`pack_corpus.py`、`train_from_scratch.py` 和 `prepared/`。将 `$archive` 设为新实验目录。训练脚本读取缓存和采样计划，创建 `run/` 并保存 `metrics.jsonl` 和模型权重。

```powershell
uv run --no-sync python "$archive/train_from_scratch.py"
```

训练完成后，将 `run/` 传给命令行的 `--run`，或按发布流程打包。 [命令行推理](../README.md#快速开始) · [发布流程](release.md)

## 评估

每题使用匿名书写者条件整段生成一次，以归一化后的 Windows Ink 首选转写与输入完整匹配计分。中文单字和英文单词题来自 ICDAR 2013 和 UNIPEN 外测集。短段和整行题来自原始留出轨迹。

| 评估组 | 完整识别 |
| --- | ---: |
| 中文单字 | 64/64 |
| 英文单词 | 55/64 |
| 中文短段（2 至 4 字） | 57/64 |
| 英文短段（2 至 4 词） | 54/64 |
| 中文整行 | 1/48 |
| 英文整行 | 26/48 |

中文整行的错误多出现在后半段，包括漏字、错字和重复。长段可在网页中切换到逐项生成。 [评估设计、同题比较和样张](../progess.md#2026-12-09--真人单元短句与整行从零训练) · [预览模式](inference-viewer.md#推理选项)
