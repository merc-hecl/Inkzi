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

Inkzi learns pen motion from recorded handwriting paired with text. When you type 春, the model reads the text and generates a sequence of pen codes in stroke order. Inkzi turns that sequence back into the path of the pen.

### Curve-based stroke tokens

Each short segment has a shape and a displacement. The shape describes how it bends. The displacement tells how far the pen moves horizontally and vertically. Inkzi calls these codes tokens and also uses tokens for events such as starting a new stroke and ending the sequence.

![The orange segment of 春 uses token 267 for its shape and tokens 74 and 123 to move 36 grid steps left and 60 down](../samples/2026-12-07/curve-tokens.png)

To build the vocabulary, Inkzi samples segments of different lengths from training strokes and takes nine equally spaced points along each path. It aligns their starting points, then rotates and scales the segments so the lines joining their endpoints are horizontal and equally long. Grouping similar shapes gives 96 curve templates. Snapping both endpoints to a grid gives signed horizontal and vertical displacements. The 640 common displacements each have a code, and other moves encode the horizontal and vertical offsets separately.

To encode a stroke, Inkzi tries several places to split it. For each proposed segment it tries a straight line, then the closest curve template if needed. It favors splits that use fewer codes within the reconstruction error limit. A common sequence of codes can also become a single token.

During training, the model sees the text condition and the earlier tokens from the recorded strokes. Training uses the next recorded token as the target and teaches the model to give it a higher score. During generation it adds its own chosen token to the sequence before predicting again. [Training workflow](training.md)

To replay the tokens, Inkzi adds each displacement to the current pen position. The two endpoints set the direction and size of the template. A move after a pen lift sets the start of the next stroke. The web viewer handles spacing and line breaks between generated characters or whole words.

### Text conditioning and recursive IDS

The text condition tells the model what to write. Inkzi looks up each Unicode character in the text vocabulary, keeps the IDs in their original order, and adds an end-of-text marker. The model turns each character and its position into vectors. A separate writer vector comes before the text vectors, with an anonymous writer used by default.

An ideographic description sequence (IDS) uses operators for arrangements such as top to bottom and left to right. The Make Me a Hanzi dictionary gives `⿱宀女` for 安, placing 宀 above 女. Inkzi looks up 宀 in turn and finds `⿱丶冖`. The recursion stops at components with no usable split or at components already visited on that branch.

![The IDS tree for 安, with 宀 above 女 and 宀 split again into 丶 above 冖](../samples/2026-12-07/text-conditioning.png)

The model builds a vector for the tree from the leaves up. At each node, it combines the operator and its children in order. The resulting structure vector is added to the character and text-position vectors. An empty IDS entry supplies a zero structure vector.

#### Model architecture

The decoder takes the earlier ink tokens and the pen position they imply. Each of its eight Transformer blocks looks back at the ink, then uses cross-attention to read the text, available IDS structure, and writer information. The output scores the candidates for the next stroke token.

![Inkzi model architecture. Earlier ink passes through the Transformer, while text and writer information enter through cross-attention](../samples/2026-12-07/model-architecture.png)

### One prediction while writing 春

This example comes from the released model using writer `1312`, the standard-glyph writer. The model has finished the first three strokes and drawn the start of the fourth. From left to right, the diagram shows what the model sees, the shape it picks at this step, and the displacement it predicts over the following two steps.

![The inputs for 春 include writer 1312 and ink up to (39, −76). The model then emits 267, 74, and 123, and the pen reaches (3, −16)](../samples/2026-12-07/spring-prediction.png)

| At this step | Actual value |
| --- | --- |
| Text condition | 春 has ID `2622`, followed by the end-of-text marker `257`. The dictionary records 春 as `⿱？日`, so this model uses a zero structure vector. |
| Writer | `1312`, the standard-glyph writer. |
| Earlier ink | The start marker `BOS` and 20 generated stroke tokens, ending in `72, 282, 581`. These tokens place the pen at `(39, -76)` in grid units. |
| Output | The model scores 2,051 stroke vocabulary entries. The highest-scoring token allowed at this point is `267`, the shape of the orange segment. |

The next two predictions are `74` and `123`. They move the pen 36 grid steps left and 60 down to `(3, -16)`. The endpoints place the orange curve within the character.

<details>
<summary>Full input IDs for this step</summary>

The condition IDs are `[1312, 2622, 257]`, including the writer and end-of-text marker.

The stroke prefix is `[2050, 1018, 1086, 365, 264, 747, 1229, 37, 264, 870, 1, 88, 41, 296, 121, 18, 358, 1250, 72, 282, 581]`. Here `2050` is `BOS`.

</details>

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
