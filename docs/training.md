# 训练 Inkzi

先安装依赖，再按各来源的条款取得数据。Windows x64 的 uv 配置使用 CUDA 12.8 版 PyTorch。以下命令从仓库根目录运行。 [环境与快速开始](../README.md#快速开始) · [数据许可](model-weights.md)

## 数据来源与划分

- **CASIA POT**。OLHWDB 1.0–1.2 的单字轨迹按官方训练包和测试包保存为六个 Parquet 分片，记录 Unicode 标签、书写者、原始文件与字节偏移。 [CASIA 数据说明](https://nlpr.ia.ac.cn/databases/handwriting/Download.html)
- **CASIA WPTT**。OLHWDB 2.0–2.2 的行轨迹保留页号、行号和原始笔画顺序。清理时跳过带有未转写字符标记的行，原始整数坐标按 0.1 的单位解释。 [CASIA 数据说明](https://nlpr.ia.ac.cn/databases/handwriting/Download.html)
- **DeepWriting Extended**。保留来源、书写者、转写及可用的词和字符标注。由整行派生的词样本保留父样本 ID，并使用归属明确的完整笔画。 [DeepWriting 项目和数据条款](https://ait.ethz.ch/deepwriting)

转换保留原始的书写者和切分。2026-12-09 正式模型用全部六个 POT 包、WPTT 的训练行和裁切短句，以及 DeepWriting Extended 与 IAM-OnDB 的真人笔迹。WPTT 保留官方测试行，英文按书写者留出测试数据。训练缓存、采样计划和一次性脚本留在 `out/2026-12-09/inkzi-real-handwriting-from-scratch/`。 [训练与评估记录](../progess.md#2026-12-09--真人单元短句与整行从零训练)

## 训练流程

下列命令重建单元基线。单个汉字、英文整词、数字和词表内的符号共用曲线词表和自回归解码器。文字查训练集码点词表，汉字的有序 IDS 拆分与整字向量融合。

| 环节 | 代码 |
| --- | --- |
| 转换、训练集准备、归一化 | [convert.py](../src/inkzi/datasets/convert.py)、[training_pool.py](../src/inkzi/datasets/training_pool.py) 和 [normalization.py](../src/inkzi/datasets/normalization.py) |
| 曲线词表拟合、轨迹编码 | [curve_tokens.py](../src/inkzi/datasets/curve_tokens.py) 和 [原生编码源码](../src/inkzi/datasets/native/) |
| 笔迹缓存、文字词表及 IDS | [unit_cache.py](../src/inkzi/datasets/unit_cache.py) 和 [text_conditions.py](../src/inkzi/datasets/text_conditions.py) |
| 采样、模型与训练 | [sampling_plan.py](../src/inkzi/sampling_plan.py)、[model.py](../src/inkzi/model.py) 和 [train.py](../src/inkzi/train.py) |
| 命令行推理与网页 | [inference.py](../src/inkzi/inference.py) 和 [inference_viewer](../tools/inference_viewer/) |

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

复用已训练权重时，用模型目录里的 `direct-curve.json` 编码。`fit` 会按输入和种子抽样，并在拟合清单里记录样本 ID。

### 训练模型

`unit_cache` 只打包训练轨迹。`text_conditions` 从同一缓存提取码点词表，并为汉字构建有序 IDS 条件。将 `DICTIONARY.txt` 替换为 Make Me a Hanzi 的 `dictionary.txt` 本地路径。 [Make Me a Hanzi 字典](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/dictionary.txt)

```powershell
uv run python -m inkzi.datasets.unit_cache ENCODED --all-units --vocab CODEC/direct-curve.json --out UNIT_CACHE
uv run python -m inkzi.datasets.text_conditions --cache UNIT_CACHE --vocab CODEC/direct-curve.json --ids DICTIONARY.txt --out TEXT
uv run python -m inkzi.sampling_plan --cache UNIT_CACHE --vocab CODEC/direct-curve.json --word-exposures 2594625 --seed 0 --out TEXT/sampling-plan.npz
uv run python -m inkzi.train --cache UNIT_CACHE --vocab CODEC/direct-curve.json --conditions TEXT/text-conditions.npz --sampling-plan TEXT/sampling-plan.npz --out RUN --device cuda --epochs 3 --layers 8 --width 128 --heads 4 --optimizer muon --lr 0.006 --warmup 100 --seed 0 --update-tokens 73728 --microbatch-tokens 36864
```

采样计划让每条汉字轨迹每轮出现一次，其他书写单元的总曝光与汉字相同。`--word-exposures` 分配整词的曝光次数，剩余次数分配给其他独立字符。更换数据时，按各组样本数重新选择整词曝光量，确保每条轨迹至少出现一次。计划绑定原训练缓存和行索引。

将 `RUN` 指向 `out/YYYY-MM-DD/` 下的新目录。训练在 `metrics.jsonl` 记录进度，并在完成后保存 `model.pt`。命令行和网页预览都从 `RUN` 加载权重、曲线词表、文字条件和书写者表。 [运行模型](../README.md#快速开始)

`--init-from RUN` 可加载曲线词表、文字条件、书写者编号和模型配置均一致的初始权重。

加 `--recovery-every 100` 可保存恢复点。恢复未结束的训练时，用相同输入与训练计划运行并加 `--resume`。显存不足时可以调低 `--microbatch-tokens`，每次优化更新仍使用同一个 token 预算。
