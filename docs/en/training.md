# Train Inkzi

[简体中文](../training.md)

The 2026-12-09 base model starts from random weights. Chinese characters, English words, phrases, short sentences, and original lines share the text conditioning, curve vocabulary, and autoregressive decoder. [Model architecture](README.md#model-architecture)

## Data sources and splits

| Source | Training samples | Split |
| --- | --- | --- |
| CASIA-OLHWDB 1.0 to 1.2 POT | Isolated characters, including letters, digits, and symbols | Includes all six official training and test packages. [CASIA data](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) |
| CASIA-OLHWDB 2.0 to 2.2 WPTT | Original lines and Chinese crops from those lines | Retains the official test lines and the existing validation lines. Crops inherit the parent split. [CASIA data](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) |
| DeepWriting Extended | Words, adjacent-word crops, and original lines from the DeepWriting and IAM-OnDB collections | Retains the existing writer-level train, validation, and test splits. Words and crops inherit the parent split. [DeepWriting data](https://ait.ethz.ch/deepwriting) · [IAM-OnDB data](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database) |

Chinese crops contain consecutive complete strokes from the same line and pass a recognition check against the source transcription. English crops use word-to-point annotations to extract two to four adjacent words with complete strokes. Each sample retains the writer and the original stroke order. Derived samples also record the parent line ID and crop boundaries.

The WPTT test set has 10,061 lines and 1,991 crops from those lines. The POT character training pool also contains 204 WPTT test writers. The English writer holdout contains 4,848 words, 5,657 short segments, and 1,025 lines. External test sets include ICDAR 2013, UJI Pen Characters 2, and the UNIPEN whole-word subset. [ICDAR 2013 online characters](https://nlpr.ia.ac.cn/databases/handwriting/Download.html#download-competition-test-data) · [UJI Pen Characters 2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2) · [UNIPEN](https://zenodo.org/records/1195803)

## Sampling and training settings

Inkzi fits a new curve vocabulary on 10,000 isolated writing samples from the training split. Each training sequence represents one recorded trajectory. The model predicts the end token at the end of that sequence. The curve encoder uses a grid of 96 steps per em and an error tolerance of 0.012 em. The text vocabulary and writer IDs also come from the training split. [Curve encoding](../../src/inkzi/datasets/curve_tokens.py) · [Text conditioning](../../src/inkzi/datasets/text_conditions.py)

The sampling plan assigns repetitions to each group by its share of target tokens. Each epoch covers all 4,070,048 trajectories. With repetitions, each epoch includes 5,884,068 sequences and 483,926,840 target tokens.

| Training group | Distinct trajectories | Target token share | Repetitions per sample per epoch |
| --- | ---: | ---: | ---: |
| Chinese characters and other POT characters | 3,912,017 | 44% | 1 |
| English words | 47,662 | 14% | 25 to 26 |
| Short Chinese segments | 7,315 | 4% | 20 to 21 |
| Short English segments | 56,939 | 10% | 6 to 7 |
| Chinese lines | 35,759 | 18% | 2 to 3 |
| English lines | 10,356 | 10% | 16 to 17 |

The run completed three epochs with 19,737 optimizer updates and 1,451,780,520 target tokens. The update budget was 73,728 tokens, with 100 warmup steps. The peak learning rate was 0.04 for the Muon parameters and 0.006 for the AdamW parameters. After a CUDA out-of-memory error in epoch 2, the run restarted from the epoch 1 weights with a fresh optimizer and a microbatch budget of 12,288 tokens, down from 24,576. [Training record in Chinese](../../progess.md#2026-12-09--真人单元短句与整行从零训练)

## Training workflow

The data, preparation scripts, and training entry point are in the local archive at `out/2026-12-09/inkzi-real-handwriting-from-scratch/`. Reproducing the run requires the local data and helper scripts referenced by the archive and a CUDA environment. On Windows x64, uv installs the CUDA 12.8 build of PyTorch. [Install dependencies](README.md#quick-start) · [Data licenses](model-weights.md)

Run these commands from the repository root to check the WPTT and English encoded shards and the packed cache. The scripts reuse the verified cache.

```powershell
$archive = 'out/2026-12-09/inkzi-real-handwriting-from-scratch'
uv run --no-sync python "$archive/corpus.py" wptt
uv run --no-sync python "$archive/corpus.py" english
uv run --no-sync python "$archive/pack_corpus.py"
```

The `prepared/cache/` directory contains stroke tokens, text conditions, and writer IDs. The file `prepared/sampling-plan.npz` records the number of repetitions for each sample. Check the sampling budget and holdout membership in `prepared/exposure.json` and `prepared/holdouts.json`. The file `prepared/real-provenance.parquet` maps packed English and WPTT samples to their parent lines and crop boundaries. The six encoded POT shards retain the POT sample origins. [Archive index](experiments.md)

To train again with the prepared cache, create a new experiment directory under the same date. Copy `corpus.py`, `pack_corpus.py`, `train_from_scratch.py`, and `prepared/` there. Set `$archive` to the new directory. The training script reads the cache and sampling plan, creates `run/`, and saves `metrics.jsonl` and model weights.

```powershell
uv run --no-sync python "$archive/train_from_scratch.py"
```

After training, pass `run/` to inference with `--run` or package the run for release. [Command-line inference](README.md#quick-start) · [Release workflow](release.md)

## Evaluation

The model generates each prompt as one sequence with the anonymous writer condition. A result counts as a full match when the normalized top Windows Ink transcription matches the normalized prompt. Chinese character and English word prompts come from the ICDAR 2013 and UNIPEN external sets. Short segments and lines come from the corpus holdouts.

| Evaluation group | Full matches |
| --- | ---: |
| Chinese characters | 64/64 |
| English words | 55/64 |
| Short Chinese segments of two to four characters | 57/64 |
| Short English segments of two to four words | 54/64 |
| Chinese lines | 1/48 |
| English lines | 26/48 |

Chinese line errors tend to occur near the end and include missing, incorrect, and repeated characters. The viewer offers unit mode for longer inputs. [Evaluation design, comparisons, and samples in Chinese](../../progess.md#2026-12-09--真人单元短句与整行从零训练) · [Viewer modes](inference-viewer.md#inference-options)
