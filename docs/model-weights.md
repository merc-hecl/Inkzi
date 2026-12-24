# 模型权重与数据许可

## 模型

2026-12-24 发布包 `model-2026-12-24.zip` 包含 Inkzi Flow（行书，默认）与 Inkzi Clear（清书）。两者默认按整段生成。解压后保留根目录下的 `models.json`、`flow/` 和 `clear/`。每个模型目录均包含下列文件。

| 文件 | 内容 |
| --- | --- |
| `model.pt` | 模型权重 |
| `manifest.json`、`complete.json` | 模型配置、发布版本、产物校验和及训练完成记录 |
| `direct-curve.json` | 对应模型的笔迹词表 |
| `text-conditions.npz` | 文本码点词表和汉字 IDS 条件 |
| `writers.json` | 书写者编号表 |
| `MODEL-NOTICE.md`、`licenses/` | 数据许可说明及随包分发的许可文本 |

## 数据许可

模型权重遵循所用训练数据集的许可证和使用条款，限非商业研究使用。

| 来源 | 用途 | 许可证或使用条款 |
| --- | --- | --- |
| CASIA-OLHWDB | POT 独立字符、WPTT 短段与整行 | 学术研究使用协议。 [CASIA-OLHWDB 使用条款](https://nlpr.ia.ac.cn/databases/download/CASIA-OLHWDB-Chinese.pdf) |
| DeepWriting Extended | 英文单词、短段与整行 | CC BY-NC-SA 4.0 及 ETH Zürich 的附加条款。 [DeepWriting 数据许可](https://files.ait.ethz.ch/projects/deepwriting/license.pdf) |
| IAM-OnDB | DeepWriting Extended 收录的子集，提供英文单词、短段与整行 | 非商业研究使用。 [IAM-OnDB 使用条款](https://fki.tic.heia-fr.ch/databases/download-the-iam-on-line-handwriting-database) |
| Make Me a Hanzi `dictionary.txt` | 构建汉字 IDS 条件 | LGPL-3.0-or-later。 [Make Me a Hanzi 许可](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/COPYING) |
| Make Me a Hanzi `graphics.txt` | 标准书写者轨迹 | 文鼎公众授权书，见 `licenses/ArphicPL.txt` |

Inkzi Clear 的逐笔平滑代码提取自 [PenGPT](https://github.com/greydanus/pengpt/blob/3b611110c65ad7f21615b300d90c86b83c5ac494/strokes.py)，采用 Apache-2.0 许可证，见 `licenses/PenGPT-Apache-2.0.txt`。

模型包中的 `text-conditions.npz` 提取并展开 Make Me a Hanzi 字典中的 IDS，按 LGPL-3.0-or-later 分发。`licenses/` 随包提供上游版权声明和许可全文。 [原始字典](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/dictionary.txt) · [转换代码](https://github.com/merc-hecl/Inkzi/blob/main/src/inkzi/datasets/text_conditions.py)
