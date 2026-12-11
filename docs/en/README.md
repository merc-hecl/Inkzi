# Inkzi

[简体中文](../../README.md)

Inkzi generates two-dimensional pen trajectories from text. The current base model was trained from scratch and released on 2026-12-09. One model writes Chinese characters, English words, phrases, and short sentences. The text vocabulary includes digits and common punctuation. The web viewer draws strokes as they arrive, replays the stroke order, and exports PNG images. [Model release](https://github.com/merc-hecl/Inkzi/releases/tag/2026-12-09) · [Training and data](training.md) · [Web viewer](inference-viewer.md)

![Pen trajectories for 中, Hello, 新年快乐, and I can write from the 2026-12-09 model](../samples/2026-12-09/readme-handwriting.png)

## Quick start

Install the dependencies with uv. The repository selects Python 3.13 in `.python-version`. Inference uses the CPU by default.

```sh
git clone https://github.com/merc-hecl/Inkzi.git
cd Inkzi
uv sync --locked
```

Extract the release ZIP into the repository root. The `model-2026-12-09/` directory contains `model.pt`, `manifest.json`, `complete.json`, and the accompanying vocabularies. [Download model-2026-12-09.zip](https://github.com/merc-hecl/Inkzi/releases/download/2026-12-09/model-2026-12-09.zip) · [Model files and licenses](model-weights.md)

The command line generates one sequence per positional argument. Quote prompts that contain spaces. This command generates the sample above.

```sh
uv run --no-sync python -m inkzi.inference 中 Hello 新年快乐 "I can write" --run model-2026-12-09 --out handwriting.png
```

`--out` accepts PNG, SVG, or JSON output. PNG and SVG arrange the generated sequences on one line in input order. JSON records the stroke tokens, coordinates by stroke, and generation status. Omit `--out` to print JSON to the terminal. Quote paths that contain spaces. The output file's parent directory must exist.

Start the web viewer with the same model. Type on the page and press Enter to generate handwriting.

```sh
uv run --no-sync python tools/inference_viewer/serve.py --option archive_dir=model-2026-12-09
```

[Open the local viewer](http://127.0.0.1:8765/) · [Viewer controls and model integration](inference-viewer.md)

## Model architecture

The model is an autoregressive Transformer with eight layers, a hidden width of 128, and four attention heads. The model derives the pen coordinates from the earlier tokens, encodes the coordinates, and adds them to the stroke token embeddings. Each layer applies causal self-attention, cross-attention to the text and writer conditions, and a feed-forward network. The output layer predicts the next stroke token. [Model code](../../src/inkzi/model.py)

| Setting | Value |
| --- | ---: |
| Parameters | 3,863,056 |
| Stroke vocabulary | 2,051 tokens |
| Stroke context | 3,072 positions |
| Text vocabulary | 7,368 Unicode code points |
| Text context | 95 code points plus an end marker |
| Writers | 1,254, plus an anonymous condition |

The model reads Unicode code points, including spaces within a phrase. Available ideographic description sequences (IDS) come from the Make Me a Hanzi dictionary. For example, the IDS for 安 is `⿱宀女`. The model recursively combines ordered components and adds the resulting structure embedding to the character and text position embeddings. A writer embedding precedes the text. Inference uses the anonymous writer condition by default. [Text conditioning code](../../src/inkzi/datasets/text_conditions.py) · [Make Me a Hanzi dictionary](https://github.com/skishore/makemeahanzi)

Chinese and English samples of all lengths share one curve vocabulary. Each short stroke segment uses a straight line or curve template and the relative displacement between its endpoints. The vocabulary contains 96 curve templates, 640 common displacements, and tokens that merge frequent sequences. Training predicts the next token in the recorded handwriting. At inference, the model generates the tokens one at a time, and the decoder reconstructs the two-dimensional coordinates in stroke order. [Curve vocabulary and encoding](../../src/inkzi/datasets/curve_tokens.py)

## Training data and evaluation

The training pool contains 4,070,048 sequences of real handwriting. The Chinese data includes isolated POT characters and original WPTT lines and crops from CASIA-OLHWDB. The English data includes words, adjacent-word crops, and original lines from DeepWriting Extended and its IAM-OnDB subset. Each training sample retains the original stroke order. Each crop inherits its parent line's split. Training runs for three epochs with target token budgets for six data groups. [Data splits, sample counts, and sampling budgets](training.md)

On held-out prompts of two to four characters or words, Windows Ink recognized 57 of 64 Chinese segments and 54 of 64 English segments in full. It recognized 1 of 48 Chinese lines generated in one pass. The viewer defaults to segment mode and also supports unit mode. [Evaluation setup and results](training.md#evaluation) · [Research journal in Chinese](../../progess.md)

## References

PenGPT informs the stroke representation and generation model. [PenGPT paper](https://arxiv.org/abs/2611.38036) · [PenGPT code](https://github.com/greydanus/pengpt) · [PenGPT blog](https://greydanus.github.io/2026/11/12/pengpt/)

Penna informs the design of the web viewer. [Penna website](https://penna.luruke.com/)

## License

The Inkzi source code uses the MIT License. The model weights follow the training datasets' licenses and terms for non-commercial research use. [MIT License](../../LICENSE) · [Model and data licenses](model-weights.md)
