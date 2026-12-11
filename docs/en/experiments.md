# Experiment archives

[简体中文](../experiments.md)

The local archive for training the 2026-12-09 base model is `out/2026-12-09/inkzi-real-handwriting-from-scratch/`. The files and directories in the table are relative to that archive. The data preparation, training, and evaluation scripts are stored with the run. [Training workflow](training.md) · [Research journal in Chinese](../../progess.md)

| Contents | Local files and directories |
| --- | --- |
| Encoding and sample origins | `encoded-pot/` contains the POT shards, `encoded-real/` contains the WPTT and English shards, and `encoded-external-test/` contains the external test shards. Use `prepared/real-provenance.parquet` to trace encoded WPTT and English training samples to their original lines. |
| Training inputs | `prepared/cache/` contains the full training cache, `prepared/sampling-plan.npz` contains the sampling plan, and `prepared/exposure.json` and `prepared/holdouts.json` record sample exposure and holdout counts. |
| Training progress | `launch.json` records the launch settings. `train.log` and `train-resume.log` record training and recovery. `run/metrics.jsonl` contains the training metrics. |
| Model | `run/` contains the final weights, vocabularies, writer ID table, and completion record for inference and packaging. |
| Evaluation | `evaluation/results.json` contains recognition results by prompt, `evaluation/predictions.json` contains generated trajectories, and `evaluation/single-everyday/results.json` contains single-request checks for common Chinese phrases. |

Git ignores the local `out/` and `data/` directories. Raw data lives in `data/raw/`. The research journal records the evaluation setup and links to handwriting samples in the repository. [Training record and comparisons in Chinese](../../progess.md#2026-12-09--真人单元短句与整行从零训练)

Reusable code lives in `src/inkzi/`. The web viewer entry point is in `tools/inference_viewer/`. The local release files are in `out/2026-12-09/release/`. [Release workflow](release.md)
