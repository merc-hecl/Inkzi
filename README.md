# Inkzi

[English](docs/en/README.md)

Inkzi 根据文本生成二维手写轨迹，支持单个汉字、英文单词、数字和词表内的标点。网页可在同一页排版中英文，回放笔顺并导出 PNG。

## 推理样例

![同一张纸上分行书写的中文、英文、数字和符号](docs/samples/2026-12-07/readme-handwriting.png)

## 快速开始

用 uv 安装依赖。项目使用 Python 3.13，推理默认使用 CPU。

```sh
git clone https://github.com/merc-hecl/Inkzi.git
cd Inkzi
uv sync --locked
```

- `--run` 指定模型目录。将 `RUN` 换成包含 `model.pt`、`manifest.json` 和配套词表的目录。 [训练流程](docs/training.md)
- `--out` 指定输出文件。`.png` 和 `.svg` 将笔迹按输入顺序排成一行，`.json` 保存笔画坐标和生成状态。省略 `--out` 时，JSON 输出到终端。

两个参数都支持绝对路径和相对于当前目录的路径。给含空格的路径加引号。输出文件的上级目录需已存在。

```sh
uv run --no-sync python -m inkzi.inference 中 Hello 2 。 --run "RUN" --out "predictions.png"
uv run --no-sync python -m inkzi.inference 中 Hello 2 。 --run "RUN" --out "predictions.json"
```

用同一个模型目录启动网页预览。

```sh
uv run --no-sync python tools/inference_viewer/serve.py --option "archive_dir=RUN"
```

打开本地页面，在纸面输入文字，按 Enter 生成笔迹。 [Inkzi 预览](http://127.0.0.1:8765/) · [预览操作与模型接入](docs/inference-viewer.md)

## 工作原理

输入「春」后，Inkzi 会按书写顺序生成笔尖轨迹。训练样本把文字和写它时的轨迹配在一起，记录了笔尖经过的位置和每一笔的起止。

### 笔迹怎么变成编号

一笔可以拆成几小段。图中「春」的橙色小段用编号 `267` 记住弯曲的形状，箭头表示笔尖怎么移动。这样的编号叫 token。

![「春」字橙色笔迹对应的曲线形状、编号和移笔方向](docs/samples/2026-12-07/curve-tokens.png)

### 模型怎么练习写「春」

模型先看要写的字和样本已经写好的部分，再猜下一个编号。训练用样本里的正确编号来纠正它。 [训练流程](docs/training.md)

![模型看「春」字和已有笔迹，猜下一个编号，再对照样本答案 267](docs/samples/2026-12-07/next-token-training.png)

生成笔迹时，模型一次给出一个编号。Inkzi 再把这串编号还原成笔尖轨迹。

### 模型结构

已有笔迹的编号和由它们算出的笔尖位置一起进入 8 层 Transformer。每层先看之前的笔迹，再通过交叉注意力读取文字、汉字结构和书写者信息。输出层给各个编号打分，模型从中选出下一项。

![Inkzi 模型结构。已有笔迹进入 Transformer，文字和书写者通过交叉注意力参与下一 token 的预测](docs/samples/2026-12-07/model-architecture.png)

## 数据与参考

- 全量书写单元模型使用 CASIA-OLHWDB 1.0–1.2 的单字符轨迹，以及 DeepWriting Extended 的整词轨迹。DeepWriting Extended 包含 IAM-OnDB 数据。 [CASIA 数据库与论文](https://nlpr.ia.ac.cn/databases/handwriting/home.html) · [DeepWriting 项目与论文](https://ait.ethz.ch/deepwriting) · [IAM-OnDB 数据库与引用](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database)
- 短段实验从 CASIA-OLHWDB 2.0–2.2 和 DeepWriting Extended 的行轨迹中提取连续笔迹。 [数据来源与划分](docs/training.md#数据来源与划分)
- Make Me a Hanzi 的 `dictionary.txt` 用于构建 IDS 汉字结构条件，`graphics.txt` 用于标准字形实验。 [Make Me a Hanzi](https://github.com/skishore/makemeahanzi)
- 独立评估使用 ICDAR 2013 联机单字集、UNIPEN 英文整词子集和 UJI Pen Characters 2 的测试集。 [ICDAR 2013 数据](https://nlpr.ia.ac.cn/databases/handwriting/Download.html#download-competition-test-data) · [UNIPEN](https://zenodo.org/records/1195803) · [UJI Pen Characters 2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2)

Inkzi 的笔迹表示和模型训练主要参考 PenGPT。 [PenGPT 论文](https://arxiv.org/abs/2611.38036) · [PenGPT 代码](https://github.com/greydanus/pengpt) · [PenGPT 博客](https://greydanus.github.io/2026/11/12/pengpt/)

推理预览网页的界面设计参考了 Penna。 [Penna 网站](https://penna.luruke.com/)

训练过程、实验对照和评估结果按日期整理。 [研究日志](progess.md)

## License

Inkzi 的源代码采用 MIT 许可证。 [MIT License](LICENSE)

模型权重遵循所用训练数据集的许可证和使用条款，限非商业研究使用。 [模型权重与数据许可](docs/model-weights.md)
