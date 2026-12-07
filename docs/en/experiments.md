# Experiment archives

[Overview](README.md) · [Training](training.md) · [Viewer](inference-viewer.md) · [Model and data licenses](model-weights.md) · [Build a release](release.md)

The research journal, `progess.md`, records experiment questions, comparisons, and handwriting samples. The table lists local directories and entry points by experiment start date. Git ignores `out/`. Raw data lives in `data/raw/`, and sample images live in `docs/samples/`.

Reusable code for data, vocabularies, models, and inference lives in `src/inkzi/`. The web viewer lives in `tools/inference_viewer/`. Each dated archive keeps the prompts, initialization settings, pairings, and evaluation scripts with the model weights.

| Date | Experiment | Local files and entry points |
| --- | --- | --- |
| 2026-11-28 | Raw data conversion, normalization, and Stroke BPE | `out/2026-11-28/ink-data/` contains conversion statistics. `out/2026-11-28/stroke-codec/` contains the normalization settings, vocabulary, and cache. |
| 2026-11-29 | Joint training, anchors, and bottlenecks in single-character generation | `out/2026-11-29/inkzi-joint-units-5x96-2epoch-seed0/compare_epochs.py` and `out/2026-11-29/inkzi-anchor-token-probe/probe.py`. The anchor cache entry point is `out/2026-11-29/inkzi-anchor-atomic-5x96-seed0/anchor_cache.py`. |
| 2026-11-30 | Polylines, direct curves, and glyph conditioning | `out/2026-11-30/inkzi-polyline-atomic-5x96-seed0/` contains `compare_polyline.py`, `polyline_tokens.py`, and `viewer-source/`. Curve fitting uses `out/2026-11-30/inkzi-direct-curve-codec/fit.py` and `high_fidelity.py`. The original full encoding uses `out/2026-11-30/inkzi-direct-curve-full-codec/export.py`. Standard glyph pretraining uses `out/2026-11-30/inkzi-glyph-pretraining-ab-5x96-seed0/pretrain.py`. |
| 2026-12-01 | Glyph grids, IDS, and writer conditioning | Glyph-grid training uses `out/2026-12-01/inkzi-glyph-grid-5x96-seed0/train_grid.py`. IDS and writer conditioning use `out/2026-12-01/inkzi-ids-writer-full-5x96-seed0/train_full.py` and `writer_style.py`. |
| 2026-12-02 | Fully recursive IDS | `out/2026-12-02/inkzi-recursive-ids-full-5x96-seed0/prepare.py`, `train.py`, and `evaluate.py`. |
| 2026-12-03 | Whole-character ID ablation | `out/2026-12-03/inkzi-recursive-ids-no-character-full-5x96-seed0/train_ablation.py` and `evaluate_final.py`. |
| 2026-12-04 | UTF-8 masking with frozen weights | `out/2026-12-04/inkzi-recursive-ids-mask-seen-utf8-epoch3/run_ablation.py`. |
| 2026-12-04 | Closed vocabulary with one IDS vector per character | `out/2026-12-04/inkzi-compact-text-tree-ids-full-5x96-seed0/run_training.py`, `evaluate_final.py`, and `investigate_english.py`. |
| 2026-12-04 | Chinese and English sampling near 1:1 | `out/2026-12-04/inkzi-compact-text-tree-ids-balanced-full-5x96-seed0/run_training.py` and `evaluate_balanced.py`. |
| 2026-12-04 | Data feasibility and training entry points | `out/2026-12-04/inkzi-next-stage-data-audit/` contains `audit.py`, `audit.json`, `replay_symbols.py`, and `symbol-replay.json`. The end-to-end check is `out/2026-12-04/inkzi-pipeline-check/verify_pipeline.py`. |
| 2026-12-04 | Fine-tuning on short sequences | `out/2026-12-04/inkzi-short-segment-finetune/` contains the original sampling recipe and weights. |
| 2026-12-05 | Comparison of sampling across three short-sequence categories | `out/2026-12-05/inkzi-short-segment-balanced/` contains `train_balanced.py`, `sampling-plan.json`, and `evaluation/`. |
| 2026-12-05 | Full training data and recipe for writing units | `out/2026-12-05/inkzi-full-unit-data/` contains the splits, data preparation scripts, cache, and vocabularies. `out/2026-12-05/inkzi-full-unit-training-plan/` contains the per-row sampling plan, GPU memory checks, and training recipe. |
| 2026-12-05 | Full writing-unit model and three independent evaluations | In `out/2026-12-05/inkzi-full-unit-8x128-seed0/`, `run/` contains the model weights and vocabularies. `evaluation/` contains the evaluation protocols, scores, and handwriting. |

## Historical commands

Use these commands with the corresponding archived code, data, and vocabularies. For the current workflow, see the [training guide](training.md).

To inspect a training checkpoint, pass `--epoch N` on the command line or `--option epoch=N` in the viewer. To load an older model with fully recursive IDS, start the viewer with `--adapter recursive_ids:load`.

### Replay the writing-unit experiments

The November 29 joint training run and the November 30 polyline and glyph experiments share `train_units.py`, `evaluate_units.py`, and `unit_inference.py`. The modules live in `out/2026-11-30/inkzi-unit-experiment-tools/inkzi/`. From the repository root, run `replay.py` in the experiment tools directory to load these modules and the shared repository code.

```sh
uv run --no-sync python out/2026-11-30/inkzi-unit-experiment-tools/replay.py -m inkzi.train_units --help
uv run --no-sync python out/2026-11-30/inkzi-unit-experiment-tools/replay.py -m inkzi.evaluate_units --help
```

To replay `compare_epochs.py`, `compare_polyline.py`, or `pretrain.py`, pass the archived script path and its arguments to `replay.py`.

### Original commands

The Stroke BPE experiments used `python -m inkzi.datasets.stroke_tokens train` to build a candidate vocabulary. The defaults are 48 grid steps per em and up to 1,024 merge rules. The command samples from the training split and caps the number of samples and base instructions by source and sample type. The encoded cache records the vocabulary's SHA-256 fingerprint.

```sh
uv run python -m inkzi.datasets.stroke_tokens encode NORMALIZED --vocab CODEC/stroke-bpe.json --out ENCODED
uv run python -m inkzi.train ENCODED/wptt.parquet ENCODED/deepwriting.parquet --vocab CODEC/stroke-bpe.json --out RUN
uv run python -m inkzi.datasets.unit_cache ENCODED --vocab CODEC/stroke-bpe.json --out UNIT_CACHE
uv run python -m inkzi.train_units UNIT_CACHE --vocab CODEC/stroke-bpe.json --out RUN
uv run python -m inkzi.evaluate_units UNIT_CACHE --checkpoint RUN/best.pt --vocab CODEC/stroke-bpe.json --out EVAL
```

To recover writer IDs from an older cache without `writer_id_to_name`, use the training row order in the encoded Parquet files.

The standard glyph experiments used a pinned revision of Make Me a Hanzi's `graphics.txt` to build a cache of full-character centerlines. The model looks up glyphs by character. English words and characters without a cached glyph use text conditions. The glyph cache records fingerprints for the source data and curve vocabulary. Evaluation uses the cache recorded by the model weights.

```sh
uv run python -m inkzi.datasets.glyph_cache INPUT/graphics.txt --revision REVISION --vocab CODEC/direct-curve.json --encoder CODEC/curve-encoder.dll --dll-dir MINGW_BIN --out GLYPHS.npz
uv run python -m inkzi.train_units CURVE_UNIT_CACHE --vocab CODEC/direct-curve.json --glyph-cache GLYPHS.npz --out RUN
uv run python -m inkzi.evaluate_units CURVE_UNIT_CACHE --checkpoint RUN/last.pt --vocab CODEC/direct-curve.json --glyph-cache GLYPHS.npz --out EVAL
```

To start a new run on human handwriting from standard glyph pretraining, pass `--init-from PRETRAIN/last.pt` to the archived `train_units` command. It checks the model configuration and vocabulary, then sets up a new optimizer and learning rate schedule.
