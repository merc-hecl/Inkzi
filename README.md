# Inkzi

Inkzi 是一个在线手写生成研究项目，目标是根据文本生成中文、英文和中英混排的有序笔迹。

实验过程、样张和方案取舍见 [研究日记](progess.md)。 按日期查历史脚本和本地工件见 [实验归档索引](docs/experiments.md)。

## 数据来源与划分

- **CASIA POT**。OLHWDB 1.0–1.2 的单字轨迹按官方训练包和测试包保存为六个 Parquet 分片，记录 Unicode 标签、书写者、原始文件与字节偏移。 [CASIA 数据说明](https://nlpr.ia.ac.cn/databases/handwriting/Online_database.html)
- **CASIA WPTT**。OLHWDB 2.0–2.2 的行轨迹保留页号、行号和原始笔画顺序。清理时跳过带有未转写字符标记的行，原始整数坐标按 0.1 的单位解释。 [CASIA 数据说明](https://nlpr.ia.ac.cn/databases/handwriting/Online_database.html)
- **DeepWriting Extended**。保留来源、书写者、转写及可用的词和字符标注。由整行派生的词样本保留父样本 ID，并使用归属明确的完整笔画。 [DeepWriting 项目和数据条款](https://ait.ethz.ch/deepwriting)

原始转换记录原有的作者划分。CASIA POT 和 WPTT 保留官方测试组，DeepWriting 的派生词继承父样本所属的划分。当前全量模型合并六个 CASIA POT 包和 DeepWriting 的原有切分，独立外测使用 ICDAR-2013、UNIPEN 英文子集和 UJI 原测试集。各来源的筛选和结果见 [研究日记](progess.md)。

## 环境

项目使用 uv 管理依赖，开发环境使用 Python 3.13。Windows x64 的 PyTorch 使用 CUDA 12.8 源。

```sh
uv sync --locked
```

## 正式训练流程

当前模型按单个汉字、英文整词、数字或词表内的独立符号生成笔迹。文字查训练集码点词表，汉字的有序 IDS 拆分与整字向量融合。各类书写单元共用曲线词表和自回归解码器。

| 环节 | 代码 |
| --- | --- |
| 转换、训练集准备、归一化 | [convert.py](src/inkzi/datasets/convert.py)、[training_pool.py](src/inkzi/datasets/training_pool.py) 和 [normalization.py](src/inkzi/datasets/normalization.py) |
| 曲线词表拟合、轨迹编码 | [curve_tokens.py](src/inkzi/datasets/curve_tokens.py) 和 [原生编码源码](src/inkzi/datasets/native/) |
| 笔迹缓存、文字词表及 IDS | [unit_cache.py](src/inkzi/datasets/unit_cache.py) 和 [text_conditions.py](src/inkzi/datasets/text_conditions.py) |
| 采样、模型与训练 | [sampling_plan.py](src/inkzi/sampling_plan.py)、[model.py](src/inkzi/model.py) 和 [train.py](src/inkzi/train.py) |
| 命令行推理与网页 | [inference.py](src/inkzi/inference.py) 和 [inference_viewer](tools/inference_viewer/) |

### 转换与归一化

将六个 POT 包和 DeepWriting Extended 解压到 `data/raw/`。把 `RAW`、`TRAIN_RAW`、`NORMALIZED` 等大写占位符替换成输出目录。`RAW` 只放下列训练来源的 Parquet，外测数据使用独立目录。

```powershell
foreach ($pack in 'Pot1.0Train', 'Pot1.0Test', 'Pot1.1Train', 'Pot1.1Test', 'Pot1.2Train', 'Pot1.2Test') {
    uv run python -m inkzi.datasets.convert pot "data/raw/$pack" --out "RAW/$pack.parquet"
}
uv run python -m inkzi.datasets.convert deepwriting data/raw/extended_dataset --out RAW/deepwriting.parquet
uv run python -m inkzi.datasets.training_pool RAW --out TRAIN_RAW
uv run python -m inkzi.datasets.normalization fit TRAIN_RAW --samples-per-writer 64 --seed 1729 --variant writer+line --out CODEC/normalization.json
uv run python -m inkzi.datasets.normalization apply TRAIN_RAW --profile CODEC/normalization.json --out NORMALIZED
```

`training_pool` 保留单字符和整词轨迹，将其合并到 `train`，并在 `source_split` 记录原划分。若要沿用原有作者划分，直接用 `RAW` 做归一化和后续编码。归一化 `fit` 从训练切分估计尺度，`apply` 保存每条轨迹的逆变换参数。行轨迹可通过 `convert wptt` 单独转换。

### 拟合曲线词表与编码

曲线词表使用 96 格/em 网格和 0.012 em 误差阈值。启用 `--all-units` 后，`fit` 从训练切分按汉字、英文整词、独立英文字母、数字和其他单字符分组采样，拟合曲线模板、位移表和常见 token 短语。`encode` 对各切分使用同一词表，保留所有有效单字符和整词，并记录词表指纹。

Windows 上用 MinGW-w64 的 `g++` 编译。可用 `--cxx` 指定编译器路径。若 MinGW 运行库未在搜索路径中，给 `fit` 和 `encode` 传 `--dll-dir MINGW_BIN`。Linux 上将输出文件名改为 `curve-encoder.so`。

```sh
uv run python -m inkzi.datasets.curve_tokens build --out CODEC/curve-encoder.dll
uv run python -m inkzi.datasets.curve_tokens fit NORMALIZED --all-units --samples-per-group 2000 --seed 871 --encoder CODEC/curve-encoder.dll --out CODEC/direct-curve.json
uv run python -m inkzi.datasets.curve_tokens encode NORMALIZED --all-units --encoder CODEC/curve-encoder.dll --vocab CODEC/direct-curve.json --out ENCODED
```

复用已训练权重时，用训练时的曲线词表直接编码。当前默认模型的运行目录包含配套的 `direct-curve.json`。正式 `fit` 会按给定输入和种子重新抽样，历史拟合的精确样本见归档。

### 训练与检查点

`unit_cache` 只打包训练轨迹。`text_conditions` 从同一缓存提取码点词表，并为汉字构建有序 IDS 条件。将 `DICTIONARY.txt` 替换为 Make Me a Hanzi 的 `dictionary.txt` 本地路径。 [Make Me a Hanzi](https://github.com/skishore/makemeahanzi)

```powershell
uv run python -m inkzi.datasets.unit_cache ENCODED --all-units --vocab CODEC/direct-curve.json --out UNIT_CACHE
uv run python -m inkzi.datasets.text_conditions --cache UNIT_CACHE --vocab CODEC/direct-curve.json --ids DICTIONARY.txt --out TEXT
uv run python -m inkzi.sampling_plan --cache UNIT_CACHE --vocab CODEC/direct-curve.json --word-exposures 2594625 --seed 0 --out TEXT/sampling-plan.npz
uv run python -m inkzi.train --cache UNIT_CACHE --vocab CODEC/direct-curve.json --conditions TEXT/text-conditions.npz --sampling-plan TEXT/sampling-plan.npz --out RUN --device cuda --epochs 3 --layers 8 --width 128 --heads 4 --optimizer muon --lr 0.006 --warmup 100 --seed 0 --update-tokens 73728 --microbatch-tokens 36864
```

采样计划让每条汉字轨迹每轮出现一次，其他书写单元的总曝光与汉字相同。`--word-exposures` 分配整词的曝光次数，剩余次数分配给其他独立字符。更换数据时，按各组样本数重新选择整词曝光量，确保每条轨迹至少出现一次。计划绑定原训练缓存和行索引。

将 `RUN` 指向 `out/YYYY-MM-DD/` 下尚未使用的运行目录。训练将曲线词表、文字词表与 IDS、作者表和各轮权重写入该目录。查看 `metrics.jsonl` 跟踪训练进度。`--init-from RUN` 可加载曲线词表、文字条件、作者编号和模型配置均一致的初始权重。

加 `--recovery-every 100` 可保存恢复点。恢复未结束的训练时，用相同输入与设置运行并加 `--resume`。评估数据转换、固定题集和历史配方见 [实验归档索引](docs/experiments.md)。

### 命令行推理

每个位置参数是一条文本条件。短段模型可把包含空格的文本用引号括起来，作为一段输入。输出含笔迹 token、归一化坐标和有效性状态。默认读取已完成运行的末轮，也可用 `--epoch` 指定已保存的轮次。

```sh
uv run python -m inkzi.inference 中 Hello 2 。 --run RUN --out PREDICTIONS.json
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

默认适配器将连续的英文字母作为一个书写单元，汉字、数字和标点逐个生成，空格和换行参与排版。在「设置 → 模型」下可展开查看所加载权重的完整字符词表。输入表外字符时，页面会指出超出词表的字符。

网页和命令行共用同一加载器。网页默认加载 8 层、128 维全量书写单元模型的第 3 轮权重。模型文件随运行目录保存在本地 `out/`。新环境请准备完整运行目录，并用 `--option archive_dir=RUN` 指定路径。可传 `--option device=cuda` 在 GPU 上推理。 [默认模型归档](docs/experiments.md)

加载短段权重时用 `--option mode=segment`，每次提交的文本会作为一条完整条件，笔迹按整段返回。用 `--option epoch=1` 可以加载指定轮次。历史全递归 IDS 模型使用 `--adapter recursive_ids:load`。

```powershell
uv run --no-sync python tools/inference_viewer/serve.py --port 8770 --option archive_dir=RUN --option mode=segment
```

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
- `text_characters` 是词表字符组成的字符串。网页用它展示当前模型的支持范围。
- `writer_scope` 标识书写者编号表。编号重新分配时，更新该值以清除浏览器保存的旧编号。

只接收文本的适配器可以继续提供 `generate(text)`。纸面排版、动画和 PNG 导出使用适配器返回的书写项及当前纸墨设置。
