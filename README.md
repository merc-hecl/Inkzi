# Inkzi

Inkzi 是一个在线手写生成研究项目，目标是根据文本生成中文、英文和中英混排的有序笔迹。

实验过程、样张和方案取舍见 [研究日记](progess.md)。

## 数据来源与划分

- **CASIA POT**。OLHWDB 1.0–1.2 的单字轨迹按官方训练包和测试包保存为六个 Parquet 分片，记录 Unicode 标签、书写者、原始文件与字节偏移。 [CASIA 数据说明](https://nlpr.ia.ac.cn/databases/handwriting/Online_database.html)
- **CASIA WPTT**。OLHWDB 2.0–2.2 的行轨迹保留页号、行号和原始笔画顺序。清理时跳过带有未转写字符标记的行，原始整数坐标按 0.1 的单位解释。 [CASIA 数据说明](https://nlpr.ia.ac.cn/databases/handwriting/Online_database.html)
- **DeepWriting Extended**。保留来源、书写者、转写及可用的词和字符标注。由整行派生的词样本保留父样本 ID，并使用归属明确的完整笔画。 [DeepWriting 项目和数据条款](https://ait.ethz.ch/deepwriting)

训练、验证和测试按书写者划分。CASIA POT 和 WPTT 保留官方测试组，在官方训练组内使用同一套书写者划分规则。DeepWriting 的派生词继承父样本所属的数据划分。

## 环境

项目使用 uv 管理依赖，开发环境使用 Python 3.13。Windows x64 的 PyTorch 使用 CUDA 12.8 源。

```sh
uv sync --locked
```

## 数据处理

数据处理分为原始格式转换、坐标归一化和缓存编码。下面的路径为调用示例，分别指向原始语料和各阶段的输出目录。`CODEC/stroke-bpe.json` 指向所选用的固定词表。

```sh
uv run python -m inkzi.datasets.convert pot INPUT/Pot1.0Train --out RAW/Pot1.0Train.parquet
uv run python -m inkzi.datasets.convert wptt INPUT --out RAW/wptt.parquet
uv run python -m inkzi.datasets.convert deepwriting INPUT/extended_dataset --out RAW/deepwriting.parquet
uv run python -m inkzi.datasets.normalization fit RAW --out CODEC/normalization.json
uv run python -m inkzi.datasets.normalization apply RAW --profile CODEC/normalization.json --out NORMALIZED
uv run python -m inkzi.datasets.stroke_tokens encode NORMALIZED --vocab CODEC/stroke-bpe.json --out ENCODED
```

转换保留原始坐标、笔画顺序、样本与书写者 ID。归一化 `fit` 只在训练切分上估计尺度，`apply` 用固定配置处理全部切分，并保存每条记录的逆变换参数。

中英文及真实混排共用同一份 Stroke BPE 词表。词表 JSON 固定网格、合并顺序和 token ID，编码缓存记录该文件的 SHA-256 指纹。转换产出 `.report.json`，汇总各切分的样本与书写者计数。

如需进行词表对比实验，可用 `python -m inkzi.datasets.stroke_tokens train` 生成候选词表。默认每 em 48 格、最多 1,024 条合并规则，采样仅来自训练切分，并按语料来源和样本类型限制样本数与基础指令数。

## 手写模型训练

整行训练直接读取编码后的 Parquet 和对应词表。

```sh
uv run python -m inkzi.train ENCODED/wptt.parquet ENCODED/deepwriting.parquet --vocab CODEC/stroke-bpe.json --out RUN
```

中文单字与英文单词联合训练先构建缓存，再用同一份词表训练和评估。

```sh
uv run python -m inkzi.datasets.unit_cache ENCODED/*.parquet --vocab CODEC/stroke-bpe.json --out UNIT_CACHE
uv run python -m inkzi.train_units UNIT_CACHE --vocab CODEC/stroke-bpe.json --out RUN
uv run python -m inkzi.evaluate_units UNIT_CACHE --checkpoint RUN/best.pt --vocab CODEC/stroke-bpe.json --out EVAL
```
