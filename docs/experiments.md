# 实验归档索引

[研究日记](../progess.md)记录实验问题、对照结果和样张。下表按实验启动日期给出本地目录及入口。`out/` 由 Git 忽略，原始数据放在 `data/raw/`，用于说明结论的静态样张放在 `docs/samples/`。

可复用的数据、词表、模型与推理代码放在 `src/inkzi/`。网页服务放在 `tools/inference_viewer/`。各次实验的固定题集、初始化、配对和评估脚本与其权重一起留在日期归档下。

用归档里的模型目录构建发布包。 [本地发布流程](release.md)

| 日期 | 研究日记条目 | 本地目录和入口 |
| --- | --- | --- |
| 2026-11-28 | 原始数据转换、归一化和 Stroke BPE | `out/2026-11-28/ink-data/` 的转换统计，`out/2026-11-28/stroke-codec/` 的归一化配置、词表与缓存 |
| 2026-11-29 | 联合训练、锚点和单字生成瓶颈 | `out/2026-11-29/inkzi-joint-units-5x96-2epoch-seed0/compare_epochs.py`、`out/2026-11-29/inkzi-anchor-token-probe/probe.py`。锚点缓存入口在 `out/2026-11-29/inkzi-anchor-atomic-5x96-seed0/anchor_cache.py`。 |
| 2026-11-30 | 折线、直接曲线和字形条件 | `out/2026-11-30/inkzi-polyline-atomic-5x96-seed0/` 的 `compare_polyline.py`、`polyline_tokens.py` 和 `viewer-source/`。曲线拟合见 `out/2026-11-30/inkzi-direct-curve-codec/fit.py` 和 `high_fidelity.py`，原全量编码见 `out/2026-11-30/inkzi-direct-curve-full-codec/export.py`。标准字形预训练见 `out/2026-11-30/inkzi-glyph-pretraining-ab-5x96-seed0/pretrain.py`。 |
| 2026-12-01 | 字形网格、IDS 和书写者条件 | `out/2026-12-01/inkzi-glyph-grid-5x96-seed0/train_grid.py`、`out/2026-12-01/inkzi-ids-writer-full-5x96-seed0/train_full.py` 与 `writer_style.py` |
| 2026-12-02 | 全递归 IDS | `out/2026-12-02/inkzi-recursive-ids-full-5x96-seed0/prepare.py`、`train.py` 和 `evaluate.py` |
| 2026-12-03 | 整字 ID 消融 | `out/2026-12-03/inkzi-recursive-ids-no-character-full-5x96-seed0/train_ablation.py` 与 `evaluate_final.py` |
| 2026-12-04 | 冻结权重遮蔽 UTF-8 | `out/2026-12-04/inkzi-recursive-ids-mask-seen-utf8-epoch3/run_ablation.py` |
| 2026-12-04 | 封闭词表、每字一个 IDS 向量 | `out/2026-12-04/inkzi-compact-text-tree-ids-full-5x96-seed0/run_training.py`、`evaluate_final.py` 与 `investigate_english.py` |
| 2026-12-04 | 中英文采样接近 1:1 | `out/2026-12-04/inkzi-compact-text-tree-ids-balanced-full-5x96-seed0/run_training.py` 与 `evaluate_balanced.py` |
| 2026-12-04 | 下一阶段数据可行性和正式入口 | `out/2026-12-04/inkzi-next-stage-data-audit/` 的 `audit.py`、`audit.json`、`replay_symbols.py` 和 `symbol-replay.json`，以及 `out/2026-12-04/inkzi-pipeline-check/verify_pipeline.py` |
| 2026-12-04 | 短段微调 | `out/2026-12-04/inkzi-short-segment-finetune/` 保存原采样的短段配方和权重 |
| 2026-12-05 | 短段三类采样对照 | `out/2026-12-05/inkzi-short-segment-balanced/` 的 `train_balanced.py`、`sampling-plan.json` 和 `evaluation/` |
| 2026-12-05 | 全量书写单元数据和训练配方 | `out/2026-12-05/inkzi-full-unit-data/` 保存划分、数据处理脚本、缓存和词表。`out/2026-12-05/inkzi-full-unit-training-plan/` 保存逐行采样计划、显存复测和训练配方 |
| 2026-12-05 | 全量书写单元模型与三套独立外测 | `out/2026-12-05/inkzi-full-unit-8x128-seed0/` 下的 `run/` 保存模型权重和配套词表，`evaluation/` 保存外测协议、计分和笔迹 |

## 历史命令

以下是旧实验的运行记录。复跑时使用对应的本地实验代码、数据与词表。当前正式入口见 [训练流程](training.md)。

复查某个训练检查点时，命令行传 `--epoch N`，网页预览传 `--option epoch=N`。加载历史全递归 IDS 模型时，网页预览使用 `--adapter recursive_ids:load`。

### 单元实验复跑

11 月 29 日的联合训练与 11 月 30 日的折线、字形实验共用 `train_units.py`、`evaluate_units.py` 和 `unit_inference.py`。三份文件归档在 `out/2026-11-30/inkzi-unit-experiment-tools/inkzi/`。从仓库根目录使用同目录下的 `replay.py` 加载这些模块及仓库内的公共依赖。

```sh
uv run --no-sync python out/2026-11-30/inkzi-unit-experiment-tools/replay.py -m inkzi.train_units --help
uv run --no-sync python out/2026-11-30/inkzi-unit-experiment-tools/replay.py -m inkzi.evaluate_units --help
```

复跑 `compare_epochs.py`、`compare_polyline.py` 或 `pretrain.py` 时，把原脚本路径和参数传给 `replay.py`。

### 原始命令

Stroke BPE 实验使用 `python -m inkzi.datasets.stroke_tokens train` 生成候选词表。默认每 em 48 格、最多 1,024 条合并规则。采样只在训练切分中进行，并按语料来源和样本类型限制样本及基础指令数量。编码缓存记录固定词表的 SHA-256 指纹。

```sh
uv run python -m inkzi.datasets.stroke_tokens encode NORMALIZED --vocab CODEC/stroke-bpe.json --out ENCODED
uv run python -m inkzi.train ENCODED/wptt.parquet ENCODED/deepwriting.parquet --vocab CODEC/stroke-bpe.json --out RUN
uv run python -m inkzi.datasets.unit_cache ENCODED --vocab CODEC/stroke-bpe.json --out UNIT_CACHE
uv run python -m inkzi.train_units UNIT_CACHE --vocab CODEC/stroke-bpe.json --out RUN
uv run python -m inkzi.evaluate_units UNIT_CACHE --checkpoint RUN/best.pt --vocab CODEC/stroke-bpe.json --out EVAL
```

读取缺少 `writer_id_to_name` 的历史缓存时，可按编码 Parquet 的训练行顺序还原作者编号。

标准字形实验用固定版本的 Make Me a Hanzi `graphics.txt` 生成整字中心线缓存。字形按字符查表，英文词与缺字使用文本条件。字形缓存记录源数据和曲线词表指纹，评估使用权重记录的同一份缓存。

```sh
uv run python -m inkzi.datasets.glyph_cache INPUT/graphics.txt --revision REVISION --vocab CODEC/direct-curve.json --encoder CODEC/curve-encoder.dll --dll-dir MINGW_BIN --out GLYPHS.npz
uv run python -m inkzi.train_units CURVE_UNIT_CACHE --vocab CODEC/direct-curve.json --glyph-cache GLYPHS.npz --out RUN
uv run python -m inkzi.evaluate_units CURVE_UNIT_CACHE --checkpoint RUN/last.pt --vocab CODEC/direct-curve.json --glyph-cache GLYPHS.npz --out EVAL
```

从标准字形预训练权重启动新一轮真人笔迹训练时，给历史 `train_units` 传 `--init-from PRETRAIN/last.pt`。该入口核对模型配置与词表，并为新训练建立优化器和学习率计划。
