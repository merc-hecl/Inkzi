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

## 数据与参考

- 全量书写单元模型使用 CASIA-OLHWDB 1.0–1.2 的单字符轨迹，以及 DeepWriting Extended 的整词轨迹。DeepWriting Extended 包含 IAM-OnDB 数据。 [CASIA 数据库与论文](https://nlpr.ia.ac.cn/databases/handwriting/home.html) · [DeepWriting 项目与论文](https://ait.ethz.ch/deepwriting) · [IAM-OnDB 数据库与引用](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database)
- 短段实验从 CASIA-OLHWDB 2.0–2.2 和 DeepWriting Extended 的行轨迹中提取连续笔迹。 [数据来源与划分](docs/training.md#数据来源与划分)
- Make Me a Hanzi 的 `dictionary.txt` 用于构建 IDS 汉字结构条件，`graphics.txt` 用于标准字形实验。 [Make Me a Hanzi](https://github.com/skishore/makemeahanzi)
- 独立评估使用 ICDAR 2013 联机单字集、UNIPEN 英文整词子集和 UJI Pen Characters 2 的测试集。 [ICDAR 2013 数据](https://nlpr.ia.ac.cn/databases/handwriting/Download.html#download-competition-test-data) · [UNIPEN](https://zenodo.org/records/1195803) · [UJI Pen Characters 2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2)

Inkzi 的笔迹建模主要参考 PenGPT。Inkzi 将笔运动编码为离散 token，再用文本条件的自回归 Transformer 生成笔迹序列。笔迹词表由曲线片段、位移和常见 token 短语组成。 [PenGPT 论文](https://arxiv.org/abs/2611.38036) · [PenGPT 代码](https://github.com/greydanus/pengpt)

推理预览网页的界面设计参考了 Penna。 [Penna 网站](https://penna.luruke.com/)

## License

Inkzi 的源代码采用 MIT 许可证。 [MIT License](LICENSE)

模型权重遵循所用训练数据集的许可证和使用条款，限非商业研究使用。 [模型权重与数据许可](docs/model-weights.md)
