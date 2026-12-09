# Train Inkzi

[Overview](README.md) · [Viewer](inference-viewer.md) · [Model and data licenses](model-weights.md) · [Experiment archives](experiments.md)

Install the dependencies and obtain the data under each source's terms. On Windows x64, the uv configuration installs the CUDA 12.8 build of PyTorch. Run the commands from the repository root. [Quick start](README.md#quick-start)

## Data sources and splits

- **CASIA POT**. Convert the official training and test packages for OLHWDB versions 1.0 to 1.2 into six Parquet shards. The shards record Unicode labels, writer IDs, original files, and byte offsets. [CASIA data](https://nlpr.ia.ac.cn/databases/handwriting/Download.html)
- **CASIA WPTT**. The conversion for OLHWDB versions 2.0 to 2.2 keeps page numbers, line numbers, and stroke order. It skips lines marked as untranscribed and reads the original integer coordinates in units of 0.1. [CASIA data](https://nlpr.ia.ac.cn/databases/handwriting/Download.html)
- **DeepWriting Extended**. The conversion keeps data sources, writer IDs, transcriptions, and available word and character annotations. Words extracted from lines retain the parent sample ID and use complete strokes assigned to the word. [DeepWriting project and data terms](https://ait.ethz.ch/deepwriting)

Conversion preserves the original writer IDs and splits. The 2026-12-09 model uses all six POT packages, WPTT training lines and phrases cut from those lines, and handwriting from DeepWriting Extended and IAM-OnDB. The run holds out the official WPTT test lines and splits the English data by writer. The training cache, sampling plan, and experiment scripts are in `out/2026-12-09/inkzi-real-handwriting-from-scratch/`. [Training and evaluation notes in Chinese](../../progess.md#2026-12-09--真人单元短句与整行从零训练)

## Training workflow

The commands below reproduce the single-unit baseline. Chinese characters, English words, digits, and supported symbols share a curve vocabulary and an autoregressive decoder. The model looks up text in the training set's Unicode code point vocabulary. For Chinese, it combines ordered ideographic description sequences (IDS) with whole-character embeddings.

| Stage | Source |
| --- | --- |
| Convert, prepare, and normalize the training data | [convert.py](../../src/inkzi/datasets/convert.py), [training_pool.py](../../src/inkzi/datasets/training_pool.py), and [normalization.py](../../src/inkzi/datasets/normalization.py) |
| Fit the curve vocabulary and encode trajectories | [curve_tokens.py](../../src/inkzi/datasets/curve_tokens.py) and [native encoder source](../../src/inkzi/datasets/native/) |
| Prepare the stroke cache, text vocabulary, and IDS | [unit_cache.py](../../src/inkzi/datasets/unit_cache.py) and [text_conditions.py](../../src/inkzi/datasets/text_conditions.py) |
| Set up sampling and train the model | [sampling_plan.py](../../src/inkzi/sampling_plan.py), [model.py](../../src/inkzi/model.py), and [train.py](../../src/inkzi/train.py) |
| Run inference from the command line or the web viewer | [inference.py](../../src/inkzi/inference.py) and [viewer source](../../tools/inference_viewer/) |

### Convert and normalize the data

Extract the six POT packages and DeepWriting Extended into `data/raw/`. Replace placeholders such as `RAW`, `TRAIN_RAW`, and `NORMALIZED` with output directories. Put the training sources below in `RAW` as Parquet files. Store external evaluation data in a separate directory.

```powershell
foreach ($pack in 'Pot1.0Train', 'Pot1.0Test', 'Pot1.1Train', 'Pot1.1Test', 'Pot1.2Train', 'Pot1.2Test') {
    uv run python -m inkzi.datasets.convert pot "data/raw/$pack" --out "RAW/$pack.parquet"
}
uv run python -m inkzi.datasets.convert deepwriting data/raw/extended_dataset --out RAW/deepwriting.parquet
uv run python -m inkzi.datasets.training_pool RAW --out TRAIN_RAW
uv run python -m inkzi.datasets.normalization fit TRAIN_RAW --samples-per-writer 64 --seed 1729 --variant writer+line --out CODEC/normalization.json
uv run python -m inkzi.datasets.normalization apply TRAIN_RAW --profile CODEC/normalization.json --out NORMALIZED
```

`training_pool` keeps isolated characters and whole words. It merges them into `train` and records the original split in `source_split`. To keep the original writer splits, use `RAW` directly for normalization and encoding. The normalization command `fit` estimates scale from the training split. The `apply` command saves each trajectory's inverse transform parameters. Use `convert wptt` to convert line trajectories separately.

### Fit the curve vocabulary and encode strokes

The curve vocabulary uses a grid with 96 steps per em and a tolerance of 0.012 em. With `--all-units`, `fit` samples Chinese characters, whole English words, single English letters, digits, and other single characters from the training split. It fits curve templates, a displacement table, and common token sequences. The `encode` command uses the same vocabulary for each split, keeps valid characters and words, and records the vocabulary fingerprint.

On Windows, build the encoder with the MinGW-w64 version of `g++`. Use `--cxx` to specify the compiler. If the MinGW runtime DLLs are outside the search path, pass `--dll-dir MINGW_BIN` to `fit` and `encode`. On Linux, use `curve-encoder.so` in place of `curve-encoder.dll`.

```sh
uv run python -m inkzi.datasets.curve_tokens build --out CODEC/curve-encoder.dll
uv run python -m inkzi.datasets.curve_tokens fit NORMALIZED --all-units --samples-per-group 2000 --seed 871 --encoder CODEC/curve-encoder.dll --out CODEC/direct-curve.json
uv run python -m inkzi.datasets.curve_tokens encode NORMALIZED --all-units --encoder CODEC/curve-encoder.dll --vocab CODEC/direct-curve.json --out ENCODED
```

When encoding for an existing model, reuse the `direct-curve.json` in its model directory. The `fit` command uses the input and seed to draw its sample. It records the sample IDs in the fitting manifest.

### Train the model

`unit_cache` stores training trajectories only. The `text_conditions` command extracts a code point vocabulary from the same cache and builds ordered IDS conditions for Chinese characters. Replace `DICTIONARY.txt` with the path to Make Me a Hanzi's `dictionary.txt`. [Make Me a Hanzi dictionary](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/dictionary.txt)

```powershell
uv run python -m inkzi.datasets.unit_cache ENCODED --all-units --vocab CODEC/direct-curve.json --out UNIT_CACHE
uv run python -m inkzi.datasets.text_conditions --cache UNIT_CACHE --vocab CODEC/direct-curve.json --ids DICTIONARY.txt --out TEXT
uv run python -m inkzi.sampling_plan --cache UNIT_CACHE --vocab CODEC/direct-curve.json --word-exposures 2594625 --seed 0 --out TEXT/sampling-plan.npz
uv run python -m inkzi.train --cache UNIT_CACHE --vocab CODEC/direct-curve.json --conditions TEXT/text-conditions.npz --sampling-plan TEXT/sampling-plan.npz --out RUN --device cuda --epochs 3 --layers 8 --width 128 --heads 4 --optimizer muon --lr 0.006 --warmup 100 --seed 0 --update-tokens 73728 --microbatch-tokens 36864
```

The sampling plan uses each Chinese character trajectory once per epoch. All other writing units together appear the same number of times. The `--word-exposures` option sets how many of those occurrences are whole words. Other isolated characters fill the remaining places. If you change the training data, choose a word exposure count that includes every trajectory at least once per epoch. Use the plan with the same training cache and row indices.

Set `RUN` to a new directory under `out/YYYY-MM-DD/`. Training records progress in `metrics.jsonl` and writes `model.pt` when it finishes. The command line and web viewer load the weights, curve vocabulary, text conditions, and writer table from `RUN`. [Run the model](README.md#quick-start)

Use `--init-from RUN` to load initial weights. The curve vocabulary, text conditions, writer IDs, and model configuration must match.

Use `--recovery-every 100` to save recovery checkpoints. To resume a run, pass `--resume` with the same inputs and training schedule. If GPU memory is limited, lower `--microbatch-tokens`. The token budget per optimizer update stays the same.
