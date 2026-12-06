# Inkzi

Inkzi 根据文本生成按笔顺排列的二维手写轨迹。当前模型支持单个汉字、英文整词、数字和词表内的标点。网页可将中英文书写单元排在同一纸面，回放笔顺并导出 PNG。

## 快速开始

在源码目录用 uv 安装依赖。项目开发环境使用 Python 3.13。Windows x64 的锁定依赖从 PyTorch CUDA 12.8 源安装，推理默认使用 CPU。

```sh
uv sync --locked
```

将命令中的 `RUN` 替换为已有的模型运行目录，或解压后的推理包目录。命令行的每个位置参数是一条独立的文本条件，输出 JSON 包含笔画坐标及生成状态。

```sh
uv run --no-sync python -m inkzi.inference 中 Hello 2 。 --run RUN --out predictions.json
```

用同一个目录启动网页预览。打开本地页面，点击纸面输入，按 Enter 生成笔迹。 [Inkzi 预览](http://127.0.0.1:8765/)

```sh
uv run --no-sync python tools/inference_viewer/serve.py --option archive_dir=RUN
```

## 模型权重

当前全量书写单元模型的公开分发授权待确认。已有训练目录可直接用于推理。授权明确后，GitHub Releases 将提供包含模型与配套词表的推理包。 [GitHub Releases](https://github.com/merc-hecl/Inkzi/releases) · [模型文件与数据许可](docs/model-weights.md)

## 文档

- [训练流程](docs/training.md)覆盖数据转换、词表拟合、缓存和训练。
- [笔迹预览](docs/inference-viewer.md)说明交互操作、加载短段权重和接入自定义模型。

## 数据与参考

- 全量书写单元模型使用 CASIA-OLHWDB 1.0–1.2 的单字符轨迹，以及 DeepWriting Extended 的整词轨迹。DeepWriting Extended 包含 IAM-OnDB 数据。 [CASIA 数据库与论文](https://nlpr.ia.ac.cn/databases/handwriting/home.html) · [DeepWriting 项目与论文](https://ait.ethz.ch/deepwriting) · [IAM-OnDB 数据库与引用](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database)
- 短段实验从 CASIA-OLHWDB 2.0–2.2 和 DeepWriting Extended 的行轨迹中提取连续笔迹。 [数据来源与划分](docs/training.md#数据来源与划分)
- Make Me a Hanzi 的 `dictionary.txt` 用于构建 IDS 汉字结构条件，`graphics.txt` 用于标准字形实验。 [Make Me a Hanzi](https://github.com/skishore/makemeahanzi)
- 独立评估使用 ICDAR 2013 联机单字集、UNIPEN 英文整词子集和 UJI Pen Characters 2 的测试集。 [ICDAR 2013 数据](https://nlpr.ia.ac.cn/databases/handwriting/Download.html#download-competition-test-data) · [UNIPEN](https://zenodo.org/records/1195803) · [UJI Pen Characters 2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2)

PenGPT 是 Inkzi 笔迹建模的主要参考。Inkzi 将笔运动编码为离散 token，再用以文本为条件的自回归 Transformer 生成笔迹序列。当前模型用曲线片段、位移和常见 token 短语构建笔迹词表。权重发布方式也参考 PenGPT 的 GitHub Releases。 [PenGPT 论文](https://arxiv.org/abs/2611.38036) · [PenGPT Releases](https://github.com/greydanus/pengpt/releases)

短段微调参考 InkFormer 从单字模型迁移到连续笔迹的做法。 [InkFormer](https://github.com/awei669/InkFormer)

## License

Inkzi 的原创代码和配套文档采用 MIT 许可。模型推理包和训练数据按其来源条款与对应的分发许可处理。 [MIT License](LICENSE) · [模型权重与数据许可](docs/model-weights.md)
