# Inkzi

[简体中文](../../README.md)

Inkzi generates two-dimensional handwriting from text. It supports individual Chinese characters, English words, digits, and punctuation in the model's vocabulary. The web viewer lays out Chinese and English on the same page, replays the strokes in order, and exports PNG images.

[Training](training.md) · [Viewer](inference-viewer.md) · [Model and data licenses](model-weights.md) · [Experiment archives](experiments.md)

## Inference sample

![Chinese, English, digits, and symbols handwritten across five lines on one page](../samples/2026-12-07/readme-handwriting.png)

## Quick start

Install the dependencies with uv. The repository uses Python 3.13. Inference runs on the CPU by default.

```sh
git clone https://github.com/merc-hecl/Inkzi.git
cd Inkzi
uv sync --locked
```

- `--run` takes a model directory. Replace `RUN` with the path to a directory containing `manifest.json`, the model weights, and the accompanying vocabularies. [Training guide](training.md)
- `--out` takes an output file. PNG and SVG files render the handwriting on one line in input order. JSON records the stroke coordinates and generation status. Omit `--out` to write JSON to standard output.

Both options accept absolute paths or paths relative to the current directory. Quote paths that contain spaces. The output file's parent directory must exist.

```sh
uv run --no-sync python -m inkzi.inference 中 Hello 2 。 --run "RUN" --out "predictions.png"
uv run --no-sync python -m inkzi.inference 中 Hello 2 。 --run "RUN" --out "predictions.json"
```

Start the web viewer with the same model directory.

```sh
uv run --no-sync python tools/inference_viewer/serve.py --option "archive_dir=RUN"
```

Open the local viewer, type on the page, and press Enter to generate handwriting. [Inkzi viewer](http://127.0.0.1:8765/) · [Viewer guide](inference-viewer.md)

## Data and references

- The main model trains on isolated character trajectories from CASIA-OLHWDB versions 1.0 to 1.2 and whole-word trajectories from DeepWriting Extended, which includes IAM-OnDB data. [CASIA database and papers](https://nlpr.ia.ac.cn/databases/handwriting/home.html) · [DeepWriting project and paper](https://ait.ethz.ch/deepwriting) · [IAM-OnDB database and citation](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database)
- Experiments on short sequences use continuous strokes extracted from lines in CASIA-OLHWDB versions 2.0 to 2.2 and DeepWriting Extended. [Data sources and splits](training.md#data-sources-and-splits)
- Make Me a Hanzi's `dictionary.txt` supplies ideographic description sequences (IDS) for Chinese character structure. Its `graphics.txt` supplies glyphs for the standard glyph experiments. [Make Me a Hanzi](https://github.com/skishore/makemeahanzi)
- External evaluation uses the ICDAR 2013 online character set, the English word subset of UNIPEN, and the UJI Pen Characters 2 test set. [ICDAR 2013 data](https://nlpr.ia.ac.cn/databases/handwriting/Download.html#download-competition-test-data) · [UNIPEN](https://zenodo.org/records/1195803) · [UJI Pen Characters 2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2)

PenGPT is the main reference for Inkzi's handwriting model. Inkzi encodes pen motion as discrete tokens. A text-conditioned autoregressive Transformer generates the token sequence. The vocabulary contains curve segments, displacements, and common token sequences. [PenGPT paper](https://arxiv.org/abs/2611.38036) · [PenGPT code](https://github.com/greydanus/pengpt)

The web viewer uses Penna as a reference for its interface design. [Penna website](https://penna.luruke.com/)

## License

Inkzi's source code uses the MIT License. [MIT License](../../LICENSE)

The model weights follow the licenses and terms of the training datasets and are for non-commercial research only. [Model weights and data licenses](model-weights.md)
