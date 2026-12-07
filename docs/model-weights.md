# 模型权重与数据许可

模型权重遵循所用训练数据集的许可证和使用条款，限非商业研究使用。

## 模型

- 基础模型使用 CASIA-OLHWDB 的单字符轨迹和 DeepWriting Extended 的整词轨迹训练。
- 正式模型在基础模型上微调，增加了标准字形书写者 `1312`。网页预览默认加载正式模型。

模型版本采用 `YYYY-MM-DD`。

## 数据来源

| 来源 | 用途 | 许可证或使用条款 |
| --- | --- | --- |
| CASIA-OLHWDB | 单字符训练、曲线词表拟合和短段实验 | 学术研究使用协议。 [CASIA-OLHWDB 使用条款](https://nlpr.ia.ac.cn/databases/download/CASIA-OLHWDB-Chinese.pdf) |
| DeepWriting Extended | 英文整词训练、曲线词表拟合和短段实验 | CC BY-NC-SA 4.0 及 ETH Zürich 的附加条款。 [DeepWriting 数据许可](https://files.ait.ethz.ch/projects/deepwriting/license.pdf) |
| IAM-OnDB | 随 DeepWriting Extended 收录的英文笔迹 | 非商业研究使用。 [IAM-OnDB 使用条款](https://fki.tic.heia-fr.ch/databases/download-the-iam-on-line-handwriting-database) |
| Make Me a Hanzi `dictionary.txt` | 构建 IDS 汉字结构条件 | LGPL-3.0-or-later。 [Make Me a Hanzi 许可](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/COPYING) |
| Make Me a Hanzi `graphics.txt` | 标准字形实验 | Arphic Public License。 [Make Me a Hanzi 许可](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/COPYING) |

模型包中的 `text-conditions.npz` 提取并展开了 Make Me a Hanzi 字典中的 IDS，按 LGPL-3.0-or-later 分发。`licenses/` 随包提供上游版权声明和许可全文。 [原始字典](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/dictionary.txt) · [转换代码](https://github.com/merc-hecl/Inkzi/blob/716a30d6fd393355d1d3893e29479d410f6e5681/src/inkzi/datasets/text_conditions.py)
