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

- `--run` takes a model directory. Replace `RUN` with the path to a directory containing `model.pt`, `manifest.json`, and the accompanying vocabularies. [Training guide](training.md)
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

## How it works

When you type 春, Inkzi generates its pen path in stroke order. Each training example pairs text with a recorded pen path, including where each stroke starts and ends.

### How a stroke becomes tokens

Inkzi breaks each stroke into small parts. In the handwritten 春 below, code `267` records the shape of the orange curve, and the arrow shows where the pen moves. These codes are called tokens.

![The shape, code, and direction of the orange stroke segment in a handwritten 春](../samples/2026-12-07/curve-tokens.png)

### How Inkzi learns to write

To practice writing 春, the model sees the character and the part of the example already drawn. It guesses the next code and learns from the correct answer. [Training workflow](training.md)

![The model sees 春 and the ink so far, guesses the next code, and checks it against code 267 in the example](../samples/2026-12-07/next-token-training.png)

To write, the model adds one code at a time. Inkzi turns the codes back into a pen path.

### Model architecture

The decoder takes the earlier ink tokens and the pen position they imply. Each of its eight Transformer blocks looks back at the ink, then uses cross-attention to read the text, Chinese character structure, and writer information. The output scores the possible next tokens.

![Inkzi model architecture. Earlier ink passes through the Transformer, while text and writer information enter through cross-attention](../samples/2026-12-07/model-architecture.png)

## Data and references

- The main model trains on isolated character trajectories from CASIA-OLHWDB versions 1.0 to 1.2 and whole-word trajectories from DeepWriting Extended, which includes IAM-OnDB data. [CASIA database and papers](https://nlpr.ia.ac.cn/databases/handwriting/home.html) · [DeepWriting project and paper](https://ait.ethz.ch/deepwriting) · [IAM-OnDB database and citation](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database)
- Experiments on short sequences use continuous strokes extracted from lines in CASIA-OLHWDB versions 2.0 to 2.2 and DeepWriting Extended. [Data sources and splits](training.md#data-sources-and-splits)
- Make Me a Hanzi's `dictionary.txt` supplies ideographic description sequences (IDS) for Chinese character structure. Its `graphics.txt` supplies glyphs for the standard glyph experiments. [Make Me a Hanzi](https://github.com/skishore/makemeahanzi)
- External evaluation uses the ICDAR 2013 online character set, the English word subset of UNIPEN, and the UJI Pen Characters 2 test set. [ICDAR 2013 data](https://nlpr.ia.ac.cn/databases/handwriting/Download.html#download-competition-test-data) · [UNIPEN](https://zenodo.org/records/1195803) · [UJI Pen Characters 2](https://archive.ics.uci.edu/dataset/177/uji+pen+characters+version+2)

PenGPT is the main reference for how Inkzi encodes pen motion and trains the model. [PenGPT paper](https://arxiv.org/abs/2611.38036) · [PenGPT code](https://github.com/greydanus/pengpt) · [PenGPT blog](https://greydanus.github.io/2026/11/12/pengpt/)

The web viewer uses Penna as a reference for its interface design. [Penna website](https://penna.luruke.com/)

Training runs, comparisons, and evaluation results are organized by date. [Research journal (Chinese)](../../progess.md)

## License

Inkzi's source code uses the MIT License. [MIT License](../../LICENSE)

The model weights follow the licenses and terms of the training datasets and are for non-commercial research only. [Model weights and data licenses](model-weights.md)
