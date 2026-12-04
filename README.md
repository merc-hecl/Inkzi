# Inkzi

Inkzi 是一个在线手写生成研究项目，目标是根据文本生成中文、英文和中英混排的有序笔迹。

实验过程、样张和方案取舍见 [研究日记](progess.md)。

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

## 数据处理

数据处理分为原始格式转换、坐标归一化和缓存编码。下面的路径为调用示例，分别指向原始语料和各阶段的输出目录。`CODEC/stroke-bpe.json` 指向所选用的固定词表。

```sh
uv run python -m inkzi.datasets.convert pot INPUT/Pot1.0Train --out RAW/Pot1.0Train.parquet
uv run python -m inkzi.datasets.convert wptt INPUT --out RAW/wptt.parquet
uv run python -m inkzi.datasets.convert deepwriting INPUT/extended_dataset --out RAW/deepwriting.parquet
uv run python -m inkzi.datasets.normalization fit RAW --out CODEC/normalization.json
uv run python -m inkzi.datasets.normalization apply RAW --profile CODEC/normalization.json --out NORMALIZED
uv run python -m inkzi.datasets.stroke_tokens encode NORMALIZED --vocab CODEC/stroke-bpe.json --out ENCODED
```

转换保留原始坐标、笔画顺序、样本与书写者 ID。归一化 `fit` 只在训练切分上估计尺度，`apply` 用固定配置处理全部切分，并保存每条记录的逆变换参数。

中英文及真实混排共用同一份 Stroke BPE 词表。词表 JSON 固定网格、合并顺序和 token ID，编码缓存记录该文件的 SHA-256 指纹。转换产出 `.report.json`，汇总各切分的样本与书写者计数。

如需进行词表对比实验，可用 `python -m inkzi.datasets.stroke_tokens train` 生成候选词表。默认每 em 48 格、最多 1,024 条合并规则，采样仅来自训练切分，并按语料来源和样本类型限制样本数与基础指令数。

## 手写模型训练

整行训练直接读取编码后的 Parquet 和对应词表。

```sh
uv run python -m inkzi.train ENCODED/wptt.parquet ENCODED/deepwriting.parquet --vocab CODEC/stroke-bpe.json --out RUN
```

中文单字与英文单词联合训练先构建缓存，再用同一份词表训练和评估。

```sh
uv run python -m inkzi.datasets.unit_cache ENCODED/*.parquet --vocab CODEC/stroke-bpe.json --out UNIT_CACHE
uv run python -m inkzi.train_units UNIT_CACHE --vocab CODEC/stroke-bpe.json --out RUN
uv run python -m inkzi.evaluate_units UNIT_CACHE --checkpoint RUN/best.pt --vocab CODEC/stroke-bpe.json --out EVAL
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

默认适配器读取 `out/2026-12-04/inkzi-compact-text-tree-ids-balanced-full-5x96-seed0/epoch-3.pt`，即中英文曝光接近 1:1 的统一编码版第 3 轮权重。可传 `--option archive_dir=PATH` 指定兼容的归档，或传 `--option device=cuda` 在 GPU 上推理。原全递归 IDS 适配器可用 `--adapter recursive_ids:load` 启动。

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
- `sampling = True` 表示模型接受 `sampling={"temperature":0.5,"top_k":5,"seed":51}` 关键字参数。温度在 0 至 2 之间，Top K 是 1 至 64 的整数，种子是 0 至 2147483647 的整数。当前全递归适配器在温度 0 或 Top K 为 1 时采用贪心解码。

只接收文本的适配器可以继续提供 `generate(text)`。纸面排版、动画和 PNG 导出使用适配器返回的书写项及当前纸墨设置。
