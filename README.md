# Inkzi

[English](docs/en/README.md)

Inkzi 根据文本生成二维手写轨迹。当前基础模型于 2026-12-09 发布，从零训练，使用同一模型生成汉字、英文单词、短语和短句。文字词表包含数字和常见标点。网页预览支持流式书写、笔顺回放和 PNG 导出。 [模型发布页](https://github.com/merc-hecl/Inkzi/releases/tag/2026-12-09) · [训练与数据](docs/training.md) · [网页预览](docs/inference-viewer.md)

![2026-12-09 模型生成的「中」、Hello、「新年快乐」和 I can write](docs/samples/2026-12-09/readme-handwriting.png)

## 快速开始

用 uv 安装依赖。仓库的 `.python-version` 指定 Python 3.13。推理默认使用 CPU。

```sh
git clone https://github.com/merc-hecl/Inkzi.git
cd Inkzi
uv sync --locked
```

将发布 ZIP 解压到仓库根目录，确认 `model-2026-12-09/` 下有 `model.pt`、`manifest.json`、`complete.json` 和配套词表。 [下载 model-2026-12-09.zip](https://github.com/merc-hecl/Inkzi/releases/download/2026-12-09/model-2026-12-09.zip) · [模型文件与许可](docs/model-weights.md)

命令行按位置参数生成笔迹。每个参数对应一段文本，含空格的短句用引号包住。以下命令生成首页样张。

```sh
uv run --no-sync python -m inkzi.inference 中 Hello 新年快乐 "I can write" --run model-2026-12-09 --out handwriting.png
```

`--out` 支持 PNG、SVG 和 JSON。PNG 和 SVG 将各段按输入顺序排成一行。JSON 保存笔迹 token、按笔画排列的坐标和生成状态。省略 `--out` 时，JSON 输出到终端。给包含空格的路径加引号，输出文件的上级目录需已存在。

用同一模型目录启动网页预览。在纸面输入文字，按 Enter 生成笔迹。

```sh
uv run --no-sync python tools/inference_viewer/serve.py --option archive_dir=model-2026-12-09
```

[打开本地预览](http://127.0.0.1:8765/) · [预览操作与模型接入](docs/inference-viewer.md)

## 模型结构

模型是 8 层自回归 Transformer，隐藏维度为 128，注意力头数为 4。模型将由已有 token 累加出的笔尖坐标编码与笔迹 token 嵌入相加。每层依次执行因果自注意力、交叉注意力和前馈变换。交叉注意力读取文本和书写者条件，输出层预测下一个笔迹 token。 [模型代码](src/inkzi/model.py)

| 配置 | 数值 |
| --- | ---: |
| 参数量 | 3,863,056 |
| 笔迹词表 | 2,051 个 token |
| 笔迹窗口 | 3,072 个位置 |
| 文本词表 | 7,368 个 Unicode 码点 |
| 文本窗口 | 95 个码点及结束符 |
| 书写者 | 1,254 位，另有匿名条件 |

模型按 Unicode 码点读取文本，包含短句中的空格。可用的汉字 IDS（表意文字描述序列）取自 Make Me a Hanzi 字典。例如「安」的 IDS 为 `⿱宀女`。模型递归合成有序部件的结构向量，再与整字和文本位置嵌入相加。书写者向量放在文本前，默认使用匿名条件。 [文字条件代码](src/inkzi/datasets/text_conditions.py) · [Make Me a Hanzi 字典](https://github.com/skishore/makemeahanzi)

中英文各类样本共用一套曲线词表。每段笔迹由直线或曲线模板及首尾相对位移表示。词表包含 96 个曲线模板、640 个常见位移和由常见序列合并而成的 token。训练以真实笔迹的下一个 token 为目标。推理逐步生成 token，解码器把它们还原为按笔顺排列的二维坐标。 [曲线词表与编码](src/inkzi/datasets/curve_tokens.py)

## 训练数据与评估

训练池包含 4,070,048 条真人轨迹。中文使用 CASIA-OLHWDB 的 POT 独立字符、WPTT 原始行及从原始行裁出的短段。英文使用 DeepWriting Extended 及其收录的 IAM-OnDB 子集中的单词、相邻词短段和原始行。每条训练样本保留原始笔画顺序，短段继承父行的划分。六组数据按目标 token 配额联合训练三轮。 [数据划分、样本数量与采样配额](docs/training.md)

在 2 至 4 字或词的留出题上，Windows Ink 完整识别了 57/64 条中文短段和 54/64 条英文短段。中文整行整段生成的完整识别为 1/48。网页默认整段生成，可切换为逐项生成。 [评估设置和结果](docs/training.md#评估) · [研究日志](progess.md)

## 参考

笔迹表示与生成模型参考 PenGPT。 [PenGPT 论文](https://arxiv.org/abs/2611.38036) · [PenGPT 代码](https://github.com/greydanus/pengpt) · [PenGPT 博客](https://greydanus.github.io/2026/11/12/pengpt/)

网页预览界面参考 Penna。 [Penna 网站](https://penna.luruke.com/)

## 许可

Inkzi 源代码采用 MIT 许可证。模型权重遵循所用数据集的许可和使用条款，限非商业研究使用。 [MIT 许可证](LICENSE) · [模型与数据许可](docs/model-weights.md)
