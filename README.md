# Inkzi

Inkzi 是一个在线手写生成研究项目，目标是根据文本生成中文、英文和中英混排的有序笔迹。

实验过程、样张和方案取舍见 [研究日记](progess.md)。 按日期查历史脚本和本地工件见 [实验归档索引](docs/experiments.md)。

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

## 正式训练流程

当前模型按单个汉字或一个英文词生成笔迹。文字查训练集码点词表，汉字的有序 IDS 拆分与整字向量融合。中英文共用曲线词表和自回归解码器。

| 环节 | 代码 |
| --- | --- |
| 转换、清洗、归一化 | [datasets](src/inkzi/datasets/)，入口 `convert` 和 `normalization` |
| 曲线词表拟合、轨迹编码 | [curve_tokens.py](src/inkzi/datasets/curve_tokens.py) 和 [原生编码源码](src/inkzi/datasets/native/) |
| 笔迹缓存、文字词表及 IDS | [unit_cache.py](src/inkzi/datasets/unit_cache.py) 和 [text_conditions.py](src/inkzi/datasets/text_conditions.py) |
| 模型与训练 | [model.py](src/inkzi/model.py) 和 [train.py](src/inkzi/train.py) |
| 命令行推理与网页 | [inference.py](src/inkzi/inference.py) 和 [inference_viewer](tools/inference_viewer/) |

### 转换与归一化

`INPUT/CASIA` 保存官方解压目录，`INPUT/extended_dataset` 保存 DeepWriting 的两个集合。`RAW`、`NORMALIZED`、`CODEC` 和 `ENCODED` 是各阶段的输出路径。

```sh
uv run python -m inkzi.datasets.convert pot INPUT/CASIA --out RAW/pot.parquet
uv run python -m inkzi.datasets.convert wptt INPUT/CASIA --out RAW/wptt.parquet
uv run python -m inkzi.datasets.convert deepwriting INPUT/extended_dataset --out RAW/deepwriting.parquet
uv run python -m inkzi.datasets.normalization fit RAW --out CODEC/normalization.json
uv run python -m inkzi.datasets.normalization apply RAW --profile CODEC/normalization.json --out NORMALIZED
```

转换保留原始坐标、笔画顺序、转写、样本和书写者 ID。转换报告记录各切分的样本数和清洗原因。归一化 `fit` 从训练切分估计尺度，`apply` 用固定配置处理全部切分，并保存每条记录的逆变换参数。

### 拟合曲线词表与编码

曲线词表使用 96 格/em 网格和 0.012 em 误差阈值。`fit` 从训练切分的汉字和英文词中分组采样，拟合曲线模板、位移表和常见 token 短语。`encode` 对各切分使用同一词表，并记录其指纹。当前原子训练入口编码单个汉字及纯英文字母词。

Windows 上用 MinGW-w64 的 `g++` 编译。可用 `--cxx` 指定编译器路径。若 MinGW 运行库未在搜索路径中，给 `fit` 和 `encode` 传 `--dll-dir MINGW_BIN`。Linux 上将输出文件名改为 `curve-encoder.so`。

```sh
uv run python -m inkzi.datasets.curve_tokens build --out CODEC/curve-encoder.dll
uv run python -m inkzi.datasets.curve_tokens fit NORMALIZED --encoder CODEC/curve-encoder.dll --out CODEC/direct-curve.json
uv run python -m inkzi.datasets.curve_tokens encode NORMALIZED --encoder CODEC/curve-encoder.dll --vocab CODEC/direct-curve.json --out ENCODED
```

复用已训练权重时，用训练时的曲线词表直接编码。当前模型所用词表是 `out/2026-11-30/inkzi-direct-curve-full-codec/direct-curve.json`。正式 `fit` 会按给定输入和种子重新抽样，历史拟合的精确样本见归档。

### 训练与检查点

单字和英文词缓存使用训练切分。缓存的 `writer_id_to_name` 按轨迹使用的作者编号排序，`train_writers` 记录训练集成员。训练从缓存提取码点词表，并用 [Make Me a Hanzi](https://github.com/skishore/makemeahanzi) 的 `dictionary.txt` 构建有序 IDS 条件。

```sh
uv run python -m inkzi.datasets.unit_cache ENCODED --vocab CODEC/direct-curve.json --out UNIT_CACHE
uv run python -m inkzi.train --cache UNIT_CACHE --vocab CODEC/direct-curve.json --ids INPUT/dictionary.txt --out RUN --device cuda --epochs 3 --english-repeats 55
```

`RUN` 是新的输出目录，建议放在 `out/YYYY-MM-DD/`。它保存曲线词表、IDS 条件、作者表、运行配置、`metrics.jsonl` 和各轮权重。推理使用整份运行目录。`--conditions PATH` 可复用相同码点词表的完整 IDS 条件。`--init-from RUN` 可加载曲线词表、文字条件、作者编号和模型配置均一致的初始权重。

加 `--recovery-every 100` 可保存恢复点。恢复未结束的训练时，用相同输入与设置运行并加 `--resume`。正式入口默认从头训练。12 月 4 日使用匹配初值和固定留出字的实验配方在原归档。

### 命令行推理

每个位置参数是一个书写单元。输出含笔迹 token、归一化坐标和有效性状态。默认读取已完成运行的末轮，也可用 `--epoch` 指定已保存的轮次。

```sh
uv run python -m inkzi.inference 候 association --run RUN --out PREDICTIONS.json
```

## 笔迹推理预览

用项目现有的 Python 环境启动。

```powershell
uv run --no-sync python tools/inference_viewer/serve.py
```

打开 [Inkzi 笔迹预览](http://127.0.0.1:8765/)。点击纸面直接输入，按 Enter 提交草稿并逐笔书写。草稿为空时，按 Enter 移到下一行行首。按 Shift+Enter 在草稿中换行。已提交的文字随对应的字或词落笔而飘散。可以粘贴多行文字。空草稿时可用方向键移笔。纸面底部支持暂停、重播和拖动进度。

回放时，铅笔保持斜向右侧的握笔角度，落笔时贴着轨迹，抬笔时离开纸面。暂停和写完后，铅笔悬停在行末旁边的留白处。

「模型」默认使用不指定书写者和温度 0，也可手动指定编号、随机选择、调整温度和 Top K，或用当前参数重写整页。同一设备、同一份权重和同一段输入可用固定种子复现采样。

「纸张」可选纸型和纸色，「墨水」可选墨色和笔画宽度。浏览器会记住这三组设置，也可以恢复默认。右上角「导出 PNG」保存当前纸张和完整笔迹，适用于暂停在任意进度时。

默认适配器将连续的英文字母作为一个书写单元，汉字逐字生成，空格和换行参与排版。词表由训练集中的汉字和英文字母构成，数字、标点和未收录的汉字会提示超出词表。

网页和命令行共用同一加载器。网页默认加载中英文均衡采样后的第 3 轮权重，运行目录见 [实验归档索引](docs/experiments.md)。可传 `--option archive_dir=RUN` 指定运行目录，或传 `--option device=cuda` 在 GPU 上推理。原全递归 IDS 适配器可用 `--adapter recursive_ids:load` 启动。

### 接入新的推理模型

在 Python 模块中提供一个工厂函数。工厂接收 `--option` 传入的字符串参数，返回 `generate(text: str)`。该函数负责模型加载后的文本切分、推理和笔迹解码，返回按书写顺序排列的 JSON 书写项。把模块放在 `tools/inference_viewer/` 或 Python 模块搜索路径中，再指定工厂。

```powershell
uv run --no-sync python tools/inference_viewer/serve.py --adapter my_adapter:load --option weights=PATH
```

网页发送 `POST /api/generate`，请求体为 `{"text":"..."}`。服务将适配器返回的列表包装成 `{"items":[...]}`。书写项支持以下形状。

```json
[
  {"kind":"ink","text":"一","advance":1.0,"strokes":[[[0.10,-0.40],[0.90,-0.44]]]},
  {"kind":"literal","text":"，"},
  {"kind":"space","text":" "},
  {"kind":"break"}
]
```

`ink` 的每条笔画是按时间排列的二维点序列，笔画之间抬笔。坐标和 `advance` 以 em 为单位，`x` 向右，`y` 向下，`y=0` 为基线。`advance` 是当前书写项的排版宽度。一个书写项可以是单字、词或模型生成的完整内容片段。

适配器可以在返回的函数上挂载以下能力，网页通过 `GET /api/options` 按需显示控制项。

- `writers` 列表的每一项包含字符串 `id`、`label` 和可选的 `group`。选择书写者时，服务通过 `writer` 关键字参数传递编号。
- `sampling = True` 表示模型接受 `sampling={"temperature":0.5,"top_k":5,"seed":51}` 关键字参数。温度在 0 至 2 之间，Top K 是 1 至 64 的整数，种子是 0 至 2147483647 的整数。温度为 0 或 Top K 为 1 时用贪心解码。

只接收文本的适配器可以继续提供 `generate(text)`。纸面排版、动画和 PNG 导出使用适配器返回的书写项及当前纸墨设置。
