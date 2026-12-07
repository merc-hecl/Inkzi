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

Inkzi 从带文字标注的手写轨迹里学习运笔。输入「春」后，模型读入文字条件，按笔顺生成一串笔迹编号。Inkzi 再把这些编号还原成笔尖走过的路线。

### 曲线笔迹 token

一小段笔迹用形状和位移来记。形状描述笔迹怎么弯，位移记录笔尖往横向和纵向各移多远。它们的编号叫 token，分笔和结束也有自己的编号。

![「春」的橙色曲线段用 267 记形状，用 74 和 123 记下左移 36 格和下移 60 格](docs/samples/2026-12-07/curve-tokens.png)

建立词表时，Inkzi 从训练笔迹里抽取长短不同的片段，沿每段走过的路线等距取 9 个点。把各段的起点对齐，再把首尾连线转成水平、缩放成同样长度，最后把相近的形状归成 96 个曲线模板。两个端点对齐到网格后，终点减起点得到带方向的横、纵位移。640 种常见的位移各用一个编号，其他位移分别编码横向和纵向的格数。

编码整笔时，程序尝试在不同位置切开。每段先试直线，需要时再试最接近的曲线模板。它在能把整笔还原到误差范围内的切法中，优先选择编号较少的切法。常见的一串相邻编号还可以合成一个 token。

训练模型时，输入是文字条件和样本里已经写过的 token。训练用样本的下一个 token 当作正确答案，让模型学会给它更高的分。生成时，模型把自己选出的编号加到序列末尾，再预测下一步。 [训练流程](docs/training.md)

回放时，Inkzi 把位移加到当前笔尖位置，用起点和终点给模板定方向和大小。抬笔后的位移决定下一笔从哪里落下。网页预览把生成好的单字或整词排到纸上，处理它们之间的间距和换行。

### 文本条件和 IDS 递归拆分

文字条件给出要写的内容。Inkzi 按 Unicode 码点从文字词表里查出各字符的编号，按原顺序排列，末尾加上文字结束标记。模型把各个字符及其所在位置转换成向量。书写者另用一个向量表示，放在文字向量前面。默认使用匿名书写者向量。

IDS（表意文字描述序列）用组合符描述汉字部件的摆放方式。Make Me a Hanzi 的字典把「安」写成 `⿱宀女`，表示「宀」在「女」上方。程序继续查「宀」，得到 `⿱丶冖`。遇到没有可用拆分的部件，或者这条路径上已经查过的部件，就停在这一层。

![「安」经上下组合符拆为「宀」和「女」，「宀」再经上下组合符拆为「丶」和「冖」](docs/samples/2026-12-07/text-conditioning.png)

模型从最底层的部件向上计算，每次用组合符和按顺序排列的子部件合出一个结构向量，最后把整棵树的向量加到整字和文字位置的向量上。IDS 项为空时，结构向量取零。

#### 模型结构

已有笔迹编号和由它们累加出的笔尖位置一起进入 8 层 Transformer。每层先看之前的笔迹，再通过交叉注意力读取文字、可用的 IDS 和书写者信息。输出层给下一个笔迹 token 的候选项打分。

![Inkzi 模型结构。已有笔迹进入 Transformer，文字和书写者通过交叉注意力参与下一 token 的预测](docs/samples/2026-12-07/model-architecture.png)

### 「春」的一次实际预测

用发布模型和标准字形书写者 `1312` 生成「春」。前三笔已经写完，第四笔刚写了一小段。下图从左到右依次是模型在这一时刻读到的内容、本步选出的曲线形状，以及随后两步确定的位移。

![「春」的输入包含书写者 1312 和截至坐标 (39, −76) 的笔迹，模型接着给出 267、74、123，笔尖到达 (3, −16)](docs/samples/2026-12-07/spring-prediction.png)

| 这一时刻 | 实际内容 |
| --- | --- |
| 文字条件 | 「春」的编号是 `2622`，后接文字结束标记 `257`。字典把「春」记作 `⿱？日`，因此这版模型用零结构向量。 |
| 书写者 | `1312`，对应标准字形。 |
| 已有笔迹 | 起始标记 `BOS` 加上已生成的 20 个笔迹 token，末尾是 `72, 282, 581`。根据这些编号算出的当前笔尖位置是 `(39, -76)` 格。 |
| 本步输出 | 模型为 2,051 个笔迹编号打分，在当前笔状态允许的编号中选出最高分的 `267`，表示橙色小段的形状。 |

随后两步分别输出 `74` 和 `123`，让笔尖向左 36 格、向下 60 格，到达 `(3, -16)`。两个端点确定了橙色曲线在字里的位置。

<details>
<summary>查看本步的完整输入编号</summary>

文字条件（含书写者和文字结束标记）为 `[1312, 2622, 257]`。

笔迹前缀为 `[2050, 1018, 1086, 365, 264, 747, 1229, 37, 264, 870, 1, 88, 41, 296, 121, 18, 358, 1250, 72, 282, 581]`，其中 `2050` 是 `BOS`。

</details>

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
