# 模型权重与数据许可

当前模型为 8 层、128 维的全量书写单元模型，使用第 3 轮权重。输入是单个汉字、英文整词、数字或词表内的单个符号。推理使用文字及对应的 IDS 汉字结构，可选用一个已训练的书写者编号。

现有权重和配套词表的公开分发授权待确认。Inkzi 的 MIT 许可适用于项目原创代码及其配套文档。数据集与从数据集编译的配套文件按各自来源的条款处理。

## 数据来源

| 来源 | 在当前模型中的用途 | 数据条款 |
| --- | --- | --- |
| CASIA-OLHWDB 1.0–1.2 | 六个 POT 包提供单字符训练轨迹，也用于拟合曲线词表 | 学术研究需签约授权，样本限申请人或其研究组使用。商业用途另行授权。 [CASIA-OLHWDB 使用条款](https://nlpr.ia.ac.cn/databases/download/CASIA-OLHWDB-Chinese.pdf) |
| DeepWriting Extended | 提供整词训练轨迹，也用于拟合曲线词表 | ETH Zürich 将 CC BY-NC-SA 4.0 与附加条款一并适用。附加条款禁止分发数据集，并允许保留一份归档副本。 [DeepWriting 完整数据许可](https://files.ait.ethz.ch/projects/deepwriting/license.pdf) |
| IAM-OnDB | 通过 DeepWriting Extended 使用其收录的 IAM-OnDB 样本 | 上游要求注册与引用，数据限非商业研究使用。 [IAM-OnDB 使用条款](https://fki.tic.heia-fr.ch/databases/download-the-iam-on-line-handwriting-database) |
| Make Me a Hanzi `dictionary.txt` | 为 `text-conditions.npz` 提供汉字拆分数据 | 字典按 LGPL-3.0-or-later 分发，来源包括 Unihan 与 CJKlib。 [所用版本的上游许可](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/COPYING) |

ICDAR 2013、UNIPEN 英文子集和 UJI Pen Characters 2 的原测试集用于独立评估。标准书写者微调使用 Make Me a Hanzi 的 `graphics.txt`，其字形数据采用 Arphic Public License。 [上游字形许可](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/COPYING)

## GitHub Release 推理包

拟用的 Release 资产名为 `inkzi-full-unit-8x128-epoch3.zip`。解压后的目录可直接传给命令行的 `--run` 或预览服务的 `--option archive_dir`。

| 文件 | 用途 |
| --- | --- |
| `epoch-3.pt` | 第 3 轮模型权重 |
| `direct-curve.json` | 解码笔迹所用的曲线词表 |
| `text-conditions.npz` | 码点词表和编译后的 IDS 数据 |
| `writers.json` | 书写者编号表 |
| `manifest.json`、`complete.json` | 模型配置、文件校验与完成轮次 |

公开提交 Release 资产前，需确认现有权重及配套文件的分发范围，并为随包分发的 IDS 数据提供上游许可要求的通知和对应源材料。
