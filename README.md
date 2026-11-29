# Inkzi

Inkzi 是一个在线手写生成研究项目，目标是根据文本生成中文、英文和中英混排的有序笔迹。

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
