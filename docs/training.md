# 训练 Inkzi

2026-12-24 的两套模型共用 [InkModel](../src/inkzi/model.py)、[训练入口](../src/inkzi/train_model.py)、[采样策略](../src/inkzi/datasets/epoch_sampling.py)和[逐轮缓存构建](../src/inkzi/datasets/build_epochs.py)。两套模型各从零训练一次。[模型结构](../README.md#模型结构)

## 数据来源与划分

| 来源 | 训练样本 | 划分 |
| --- | --- | --- |
| CASIA-OLHWDB 1.0 至 1.2 的 POT | 汉字、字母、数字和符号的独立笔迹 | 使用六个官方训练包和测试包。 [CASIA 数据说明](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) |
| CASIA-OLHWDB 2.0 至 2.2 的 WPTT | 原始行和从行内裁出的中文短段 | 保留官方测试行和原验证行。短段继承父行划分。 [CASIA 数据说明](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) |
| DeepWriting Extended | DeepWriting 和 IAM-OnDB 子集中的单词、相邻词短段及原始行 | 延用按书写者划分的训练、验证和测试集。由行派生的词和短段跟随父行。 [DeepWriting 数据](https://ait.ethz.ch/deepwriting) · [IAM-OnDB 数据](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database) |

中文短段裁自同一行中时间相邻的完整笔画，并用识别结果核对原转写。英文短段按词和笔迹点位的对应关系裁出连续的 2 至 4 词，保留完整笔画。每条样本保留书写者和原始笔画顺序。派生样本还记录父行 ID 和裁切范围。

WPTT 测试集含 10,061 条整行和由这些行裁出的 1,991 条短段。204 位 WPTT 测试书写者也出现在 POT 单字训练池。英文测试集按书写者留出 4,848 个单词、5,657 条短段和 1,025 条整行。ICDAR 2013、UJI Pen Characters 2 和 UNIPEN 整词子集另作外测。 [ICDAR 2013 联机单字](https://nlpr.ia.ac.cn/databases/handwriting/Download.html#download-competition-test-data) · [UJI Pen Characters 2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2) · [UNIPEN](https://zenodo.org/records/1195803)

[Make Me a Hanzi](https://github.com/skishore/makemeahanzi) 字典提供 IDS，9,574 条标准轨迹归入书写者 1255。两套笔迹词表均使用全部 4,079,622 条基础训练序列拟合，排除后续增广和合成序列。共用训练池提供 10,077 个码点和 9,121 个 IDS 根。

## 采样与训练配置

每轮每条汉字单字曝光 1 次，英文单词 26 次，中文短段 42 次，英文短段 9 次，标准轨迹 40 次，拉丁字母 4 次，数字 12 次，符号 5 次。中英文整行分别沿用 2 至 3 次和 16 至 17 次。增广包括旋转、拉伸、剪切和平移，旋转上限为 2°，整行为 0.8°。两套模型采用相同的变换和同一书写者的混合序列，采样时不按连笔筛选。

| 配置 | 清书 | 行书 |
|---|---:|---:|
| 表示 | 48 格/em，八方向 BPE | 96 格/em，96 个曲线模板 |
| 三轮预测目标 | 2,065,500,000 | 1,774,942,051 |
| 微批填充后 token 上限 | 12,288 | 18,432 |

三轮共 22,744,125 次序列曝光。种子 0，书写者隐藏概率 20%，使用 BF16，梯度范数裁剪阈值为 1。每轮 16,200 步，共 48,600 步。AdamW 与 Muon 在第 200 步达到峰值学习率 0.004243 与 0.028284，第 14,580 步后开始衰减，第 45,198 步降至峰值的 10%。

## 从原始数据构建缓存

在仓库根目录使用 uv、Bash 和支持 C++17、OpenMP 的 g++。Windows 可使用 Git Bash 和 MinGW-w64，确保 `g++` 在 PATH 中。中文短段校验由 Windows PowerShell 5.1 调用 Windows Ink，需要安装简体中文手写识别组件。

将上表的原始包解压到 [data.yml](../data.yml) 指定的 `root`，保留官方目录名和子目录。[Make Me a Hanzi](https://github.com/skishore/makemeahanzi) 需要同一版本的两个原始文件。外测数据、已发布权重和实验归档均可省略。

```text
data/raw/
  Pot1.0Train/    Pot1.0Test/    Pot1.1Train/    Pot1.1Test/    Pot1.2Train/    Pot1.2Test/
  WPTT2.0-Train/  WPTT2.0-Test/  WPTT2.1-Train/  WPTT2.1-Test/  WPTT2.2-Train/  WPTT2.2-Test/
  extended_dataset/
    Deepwriting Dataset/<author>/<record>/*.json
    Iamondb Dataset/<author>/<record>/*.json
  makemeahanzi/
    dictionary.txt
    graphics.txt
```

```bash
uv sync --locked
bash tools/prepare.sh
bash tools/tokenizer.sh clear
bash tools/tokenizer.sh flow
bash tools/cache.sh
bash tools/cache.sh --check
```

1. `prepare.sh` 读取原始轨迹，按训练划分估计归一化参数，提取短段，加入标准书写者，并生成文字词表、IDS 树和书写者映射。`data/prepared/samples.parquet` 记录来源、父样本、划分和训练行号。连续短段的笔画范围为左闭右开，派生单词用 `parent_strokes` 记录父行笔画编号。验证和测试行的 `train_row` 为空，留出标签写入 `holdouts.json`。
2. `tokenizer.sh` 用 `data/prepared/raw` 中的基础训练轨迹分别拟合清书和行书词表，结果保存在 `data/vocab/{clear,flow}`。行书的模板聚类使用固定种子和 PyTorch 确定性算法，CUDA 可用时优先使用 GPU。复现实验时保留原始数据版本、识别组件版本、拟合设备、配置和 `fit.json` 中的摘要。`--set vocabulary.device=cpu` 可指定 CPU。
3. `cache.sh` 同时构建 `data/cache/clear` 和 `data/cache/flow`。两种编码共用采样、几何变换和合成样本。脚本核对训练池、轨迹和词表摘要。`--check` 重算采样计划、变换和混合序列，并按类别抽查笔迹编码。

[data.yml](../data.yml) 控制原始路径、归一化和中文裁切。修改后从预处理重新开始。可用 `bash tools/prepare.sh --set root=D:/datasets/inkzi` 指定数据根目录。`chinese.passes: []` 会跳过中文短段提取，保留整行，训练组成随之改变。

[cache.yml](../cache.yml) 控制词表拟合、采样与增广。`vocabulary` 改动需要重训相应词表。只改采样和增广时可以复用词表。`line_repeats` 指定整行平均曝光次数，小数部分按种子分配。`repeats` 中的整数覆盖该组次数，0 排除该组，`null` 沿用整行分配或基础样本的一次曝光。

默认混合候选数为基础样本按曝光次数展开后的 3.5%，过滤缺失笔画、重复单元和留出文本后保留合格候选。`mixed.candidates` 可以指定固定候选数，0 关闭合成。`mixed.clear_targets` 可指定清书每轮的预测目标总数，需要充足的候选。默认随数据规模变化。上文的样本数和预测目标数来自已发布模型，重建后的数量以各轮 `manifest.json` 为准。

各阶段支持 `--config` 和 `--set`，生成数据时使用新的输出目录。例如改用 `prepare.sh --out work/pool` 后，词表入口传 `--raw work/pool/raw`，缓存入口传 `--pool work/pool`。自定义词表目录用 `--clear`、`--flow` 传给缓存入口。缓存改用 `--out work/cache` 后，复核时使用相同配置和 `--out work/cache --check`，训练时指定 `--cache work/cache/clear` 或 `--cache work/cache/flow`。

## 训练流程

在仓库根目录执行。[train.yml](../train.yml) 保存正式配置。[small.yml](small.yml) 只列出小实验需要改的字段，从缓存抽取 64 条序列训练 4 步。训练默认读取上一步生成的缓存，可在 `profiles.clear.cache` 或 `profiles.flow.cache` 中填写对应路径。权重 ZIP 只包含推理文件。相对路径从工作目录解析，Bash 入口会切换到仓库根目录。

```bash
uv sync --locked
bash tools/train.sh clear --config docs/small.yml --print-config
bash tools/train.sh clear --config docs/small.yml --check
bash tools/train.sh clear --config docs/small.yml
```

`--print-config` 只校验并打印合并后的配置，无需缓存。`--check` 核对缓存摘要和样本覆盖，每轮对首批和包含最长序列的批次执行前向与反向传播，跳过参数更新。没有 Bash 时，用 `uv run --no-sync python -m inkzi.train_model` 替换 `bash tools/train.sh`。

可将下面的改动保存为 `trial.yml`。命令行 `--set` 可重复使用，优先于 YAML。未知字段、重复键和维度冲突会报错。

```yaml
model:
  width: 256
  layers: 10
  heads: 4
training:
  epochs: 2
  steps_per_epoch: 100
  samples_per_epoch: 4096
schedule:
  warmup_steps: 10
profiles:
  flow:
    microbatch_tokens: 8192
```

```bash
bash tools/train.sh flow --config trial.yml --check
bash tools/train.sh flow --config trial.yml --set optimizer.lr=0.003
```

- `model.width` 必须是 `model.heads` 的偶数倍。`ffn_multiplier` 控制前馈层扩展倍数。文本和笔迹窗口为 `null` 时沿用缓存上限。词表和书写者维度由缓存推导。
- 总更新次数为 `training.epochs × training.steps_per_epoch`。每轮覆盖选中样本一次。`samples_per_epoch: null` 使用全部序列，指定数量时按种子和缓存轮次无放回抽样。训练轮数超过增广版本数后循环使用已有版本，每轮重新打乱批次。
- `optimizer.name: muon` 对 Transformer 块内的矩阵使用 Muon，其余参数使用 AdamW。`adamw` 对全部参数使用 AdamW。两组学习率峰值均乘以 `peak_lr_scale`。`decay_fraction` 控制末段线性衰减所占比例，`min_lr_ratio` 控制下限。将衰减比例设为 0 可在预热后保持恒定学习率。
- `runtime.device` 可选 `auto`、`cpu`、`cuda` 或 `cuda:0`。精度可选 `auto`、`fp32` 或 CUDA `bf16`。自动模式优先使用 CUDA，支持 BF16 时启用。降低对应模型的 `microbatch_tokens` 可以减少显存占用，保持每次优化更新的样本不变。微批至少要能容纳完整的最长样本。`runtime.cuda_memory_mib` 限制 PyTorch 的 CUDA 内存分配，驱动和其他进程的显存另计。
- 全量训练运行 `bash tools/train.sh clear` 或 `bash tools/train.sh flow`。默认按北京时间写入 `out/YYYY-MM-DD/inkzi-<模型>[-<配置名>]/run/`。`run_dir` 和 `--out` 指定训练目录，`INKZI_OUT` 指定父目录。`INKZI_CACHE` 和 `--cache` 可覆盖缓存路径。显式路径参数优先于环境变量。
- 父目录保存 `train.log` 和 `preflight.log`。训练目录保存解析后的 `config.yml`、指标和权重。`--save` 请求保存恢复快照。跨日恢复时使用原模型和 `--config 路径/run/config.yml --resume`。按需将 `runtime.recovery_every` 设为定期保存的步数间隔。

## 评估

输入为匿名文字和可用 IDS。中英文各 64 条留出短语，长度为 2 至 4 字或词，温度 0.8，top-k 32，每题三个种子。Windows Ink 首选归一化全文匹配分别为清书完整平滑 181/192、191/192，行书 159/192、189/192。96 条整行单次贪心解码，清书 68 条、行书 95 条生成结束符。[研究日记](../progress.md) · [实验归档](experiments.md)
