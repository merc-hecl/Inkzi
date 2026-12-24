# Train Inkzi

[简体中文](../training.md)

The 2026-12-24 models share [InkModel](../../src/inkzi/model.py), [training](../../src/inkzi/train_model.py), [sampling](../../src/inkzi/datasets/epoch_sampling.py) and [epoch caches](../../src/inkzi/datasets/build_epochs.py). Each trained once from scratch. [Architecture](README.md#model-architecture)

## Data sources and splits

| Source | Training samples | Split |
| --- | --- | --- |
| CASIA-OLHWDB 1.0 to 1.2 POT | Isolated characters, including letters, digits, and symbols | Includes all six official training and test packages. [CASIA data](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) |
| CASIA-OLHWDB 2.0 to 2.2 WPTT | Original lines and Chinese crops from those lines | Retains the official test lines and the existing validation lines. Crops inherit the parent split. [CASIA data](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) |
| DeepWriting Extended | Words, adjacent-word crops, and original lines from the DeepWriting and IAM-OnDB collections | Retains the existing writer-level train, validation, and test splits. Words and crops inherit the parent split. [DeepWriting data](https://ait.ethz.ch/deepwriting) · [IAM-OnDB data](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database) |

Chinese crops contain consecutive complete strokes from the same line and pass a recognition check against the source transcription. English crops use word-to-point annotations to extract two to four adjacent words with complete strokes. Each sample retains the writer and the original stroke order. Derived samples also record the parent line ID and crop boundaries.

The WPTT test set has 10,061 lines and 1,991 crops from those lines. The POT character training pool also contains 204 WPTT test writers. The English writer holdout contains 4,848 words, 5,657 short segments, and 1,025 lines. External test sets include ICDAR 2013, UJI Pen Characters 2, and the UNIPEN whole-word subset. [ICDAR 2013 online characters](https://nlpr.ia.ac.cn/databases/handwriting/Download.html#download-competition-test-data) · [UJI Pen Characters 2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2) · [UNIPEN](https://zenodo.org/records/1195803)

The [Make Me a Hanzi](https://github.com/skishore/makemeahanzi) dictionary provides IDS structure. Its 9,574 standard trajectories form writer 1255. Both stroke vocabularies use all 4,079,622 base training sequences before augmentation and synthesis. The prepared pool supplies the common 10,077 code points and 9,121 IDS roots.

## Sampling and training

Each epoch uses one exposure per Han character sample, 26 per English word, 42 per Chinese short segment, 9 per English short segment, 40 per standard trajectory, 4 per Latin letter, 12 per digit and 5 per symbol. Chinese and English lines retain 2–3 and 16–17 exposures respectively. Augmentation includes rotation up to 2° (0.8° for lines), stretch, shear and translation. Both models see identical transforms and mixed sequences assembled from one writer per sequence. Sampling never selects for joins.

| Setting | Clear | Flow |
|---|---:|---:|
| Representation | 48 cells/em, eight directions and BPE | 96 cells/em, 96 templates |
| Targets over three epochs | 2,065,500,000 | 1,774,942,051 |
| Padded tokens per microbatch, maximum | 12,288 | 18,432 |

Both runs use 22,744,125 sequence exposures, seed 0, 20% writer dropout, BF16 and gradient clipping at 1. The 48,600 updates span three epochs of 16,200 steps. AdamW and Muon reach 0.004243 and 0.028284 at step 200. Decay starts after step 14,580 and reaches 10% at step 45,198.

## Building caches from raw data

Run from the repository root with uv, Bash and g++ with C++17 and OpenMP support. On Windows, Git Bash and MinGW-w64 work with `g++` on PATH. Chinese crop verification uses Windows PowerShell 5.1, Windows Ink and the Simplified Chinese handwriting component.

Extract the packages listed above under `root` from [data.yml](../../data.yml). Preserve the directory names and subdirectories. Use both files from the same revision of [Make Me a Hanzi](https://github.com/skishore/makemeahanzi). External evaluation data, released weights and old experiment outputs are optional.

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

1. `prepare.sh` reads trajectories, fits normalization on training rows, extracts segments, adds the standard writer and builds the text vocabulary, IDS trees and writer mapping. `data/prepared/samples.parquet` records the source, parent, split and training row. Contiguous segments have half-open stroke ranges. Derived words list the parent stroke indices in `parent_strokes`. Validation and test rows have a null `train_row`. Their labels go into `holdouts.json`.
2. `tokenizer.sh` fits each stroke vocabulary on the base training trajectories in `data/prepared/raw` and writes to `data/vocab/{clear,flow}`. Flow clustering uses a fixed seed and deterministic PyTorch algorithms, preferring CUDA when available. Record data and recognizer versions, the fitting device, configuration and hashes in `fit.json` when comparing builds. To use the CPU, pass `--set vocabulary.device=cpu`.
3. `cache.sh` builds `data/cache/clear` and `data/cache/flow` together. Both use the same sampling plan, geometric transforms and synthetic samples. The builder verifies the pool, coordinates and vocabulary hashes. `--check` regenerates the plan, transforms and mixed samples and re-encodes examples from each group.

[data.yml](../../data.yml) covers raw paths, normalization and Chinese crop selection. Restart from preparation after changing it. To point to a different dataset root, run `bash tools/prepare.sh --set root=D:/datasets/inkzi`. Setting `chinese.passes: []` skips Chinese crops and keeps full lines, changing the training mix.

[cache.yml](../../cache.yml) controls vocabulary fitting, sampling and augmentation. Refit the affected vocabulary after changing `vocabulary`. Sampling and augmentation changes only require rebuilding the caches. `line_repeats` sets the average exposures per line, with a seeded allocation for the fractional part. In `repeats`, integers override a group, zero excludes it and `null` keeps the line allocation or one exposure per base sample.

By default the number of mixed candidates is 3.5% of the expanded base sample count. The builder keeps valid candidates after excluding incomplete combinations, repeated units and held-out texts. Set `mixed.candidates` for a fixed count or use 0 to disable synthesis. An optional `mixed.clear_targets` fixes the Clear target count per epoch and requires enough candidates. The default adapts to dataset size. The figures above describe the released models. Use each epoch's `manifest.json` for rebuilt counts.

Each stage accepts `--config` and `--set`. Choose fresh output directories when rebuilding. For example, after `prepare.sh --out work/pool`, pass `--raw work/pool/raw` to both vocabulary commands and `--pool work/pool` to the cache builder. Use `--clear` and `--flow` to supply custom vocabulary directories. After building with `--out work/cache`, verify with the same configuration and `--out work/cache --check`, then train with `--cache work/cache/clear` or `--cache work/cache/flow`.

## Workflow

Run from the repository root. [train.yml](../../train.yml) holds the release defaults. [small.yml](../small.yml) overrides a few fields for a four-step run on 64 cached sequences. The weights ZIP contains inference assets only. Training uses the caches above by default. To override their paths, set `profiles.clear.cache` or `profiles.flow.cache` to the corresponding prepared cache. Paths are relative to the working directory, which the shell script sets to the project root.

```bash
uv sync --locked
bash tools/train.sh clear --config docs/small.yml --print-config
bash tools/train.sh clear --config docs/small.yml --check
bash tools/train.sh clear --config docs/small.yml
```

`--print-config` validates the merged settings without opening the cache. `--check` verifies cache hashes and coverage and runs forward and backward passes on the first batch and a batch with the longest sequence in each epoch, without optimizer updates. Without Bash use `uv run --no-sync python -m inkzi.train_model` in place of `bash tools/train.sh`.

Save just your changes as `trial.yml`. A repeated `--set key=value` takes precedence over the YAML. Unknown fields, duplicate YAML keys and incompatible dimensions produce errors.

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

- `model.width / model.heads` must be an even integer. `ffn_multiplier` sets the feed-forward expansion. Null context lengths use cache limits. Vocabulary and writer dimensions come from the cache.
- `training.epochs × training.steps_per_epoch` gives the number of updates. Each epoch covers its selected samples once. `samples_per_epoch: null` uses all sequences. A smaller value samples without replacement using the seed and cache variant. Extra epochs cycle through cached variants and reshuffle batches.
- `optimizer.name: muon` uses Muon for block matrices and AdamW elsewhere. `adamw` uses AdamW throughout. Both peak rates include `peak_lr_scale`. After warmup the rate decays linearly over the final `decay_fraction` of the run to a lower bound of `min_lr_ratio`. Set `decay_fraction: 0` for a constant rate after warmup.
- `runtime.device` accepts `auto`, `cpu`, `cuda` or `cuda:0`. Precision can be `auto`, `fp32` or CUDA `bf16`. Automatic selection prefers CUDA and uses BF16 when supported. Reduce `microbatch_tokens` to save memory while preserving optimizer update boundaries. Each microbatch must fit one full sample. `runtime.cuda_memory_mib` limits the PyTorch CUDA allocator. Driver and other process allocations are separate.
- For full training, run `bash tools/train.sh clear` or `bash tools/train.sh flow`. The default output is `out/YYYY-MM-DD/inkzi-<model>[-<config>]/run/` in Beijing time. `run_dir` or `--out` selects the run directory. `INKZI_OUT` selects its parent. `INKZI_CACHE` and `--cache` override the YAML cache path. Explicit path flags take priority over environment variables.
- The parent directory holds `train.log` and `preflight.log`. Each run saves resolved `config.yml`, metrics and model files. Use `--save` to request a recovery snapshot. To resume across dates use the original model and `--config path/to/run/config.yml --resume`. Periodic snapshots are opt-in via `runtime.recovery_every`.

## Evaluation

Use anonymous text and available IDS. Each language has 64 held-out prompts of two to four characters or words. Sample three seeds at temperature 0.8 and top-k 32. Windows Ink's normalized first choice matched the entire prompt in 181/192 Chinese and 191/192 English samples for Clear with PenGPT smoothing, and 159/192 and 189/192 for Flow. On 96 lines decoded greedily without retries, 68 Clear and 95 Flow outputs reached EOS. [Research journal](../../progress.md) · [Archive](experiments.md)
