# 模型权重与数据许可

## 模型

2026-12-09 基础模型从零训练，使用真人单字、单词、短语、短句和整行。发布包为 `model-2026-12-09.zip`，网页预览默认按整段生成。 [下载模型](https://github.com/merc-hecl/Inkzi/releases/download/2026-12-09/model-2026-12-09.zip) · [发布页和校验和](https://github.com/merc-hecl/Inkzi/releases/tag/2026-12-09)

| 文件 | 内容 |
| --- | --- |
| `model.pt` | 模型权重 |
| `manifest.json`、`complete.json` | 模型配置、发布版本、产物校验和及训练完成记录 |
| `direct-curve.json` | 笔迹曲线词表 |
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

模型包中的 `text-conditions.npz` 提取并展开 Make Me a Hanzi 字典中的 IDS，按 LGPL-3.0-or-later 分发。`licenses/` 随包提供上游版权声明和许可全文。 [原始字典](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/dictionary.txt) · [转换代码](https://github.com/merc-hecl/Inkzi/blob/2026-12-09/src/inkzi/datasets/text_conditions.py)
