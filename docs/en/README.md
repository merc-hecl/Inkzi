# Inkzi

[简体中文](../../README.md) · [Quick start](#quick-start) · [Stroke tokenization](#stroke-tokenization) · [Model architecture](#model-architecture) · [Training and evaluation](#training-data-and-evaluation)

Inkzi turns Chinese and English text, digits and common symbols into ordered sequences of pen strokes. Replay the writing in the browser or export it as SVG, PNG or JSON.

## Per-character and full-sentence generation

The two models from the 2026-12-24 release write the same [40 prompts](../samples/2026-12-24/prompts.txt). The left column shows **Inkzi Flow**, the default model. The right column shows **Inkzi Clear**. The gallery preserves the original order of both batches, including omissions, repetitions and unfinished trajectories.

- **Per character** · The model sees a single character at a time, including individual English letters. Repeated characters reuse their trajectories. Spaces are added during layout.
- **Full sentence** · The model sees the entire prompt and generates one trajectory, deciding where to place each stroke and when to lift the pen.

![Per-character and sentence outputs from Flow and Clear, examples 1 to 4](../samples/2026-12-24/sentences-01-en.png)

Each model ran once on the CPU with greedy decoding and an anonymous writer, covering 88 distinct non-space characters and 40 full sentences. Clear uses its default per-stroke smoothing. The four outputs for each prompt share a scale and are centered individually.

**Flow emitted an end token for 40/40 sentences and Clear for 38/40.** Clear reached the 3,072-token limit on prompts 13 and 27. The gallery shows both partial trajectories. A model can also stop early with a valid end token. Clear drops the final `见!` in 09, while Flow stops at `第` in 39. In 29, repeated loops after `Python` make the remainder of Flow’s sentence hard to read.

<details>
<summary>05–20 · Remaining prompts from the first batch</summary>

![Per-character and sentence outputs from Flow and Clear, examples 5 to 8](../samples/2026-12-24/sentences-02-en.png)

![Per-character and sentence outputs from Flow and Clear, examples 9 to 12](../samples/2026-12-24/sentences-03-en.png)

![Per-character and sentence outputs from Flow and Clear, examples 13 to 16](../samples/2026-12-24/sentences-04-en.png)

![Per-character and sentence outputs from Flow and Clear, examples 17 to 20](../samples/2026-12-24/sentences-05-en.png)

</details>

<details>
<summary>21–40 · All prompts from the second batch</summary>

![Per-character and sentence outputs from Flow and Clear, examples 21 to 24](../samples/2026-12-24/sentences-06-en.png)

![Per-character and sentence outputs from Flow and Clear, examples 25 to 28](../samples/2026-12-24/sentences-07-en.png)

![Per-character and sentence outputs from Flow and Clear, examples 29 to 32](../samples/2026-12-24/sentences-08-en.png)

![Per-character and sentence outputs from Flow and Clear, examples 33 to 36](../samples/2026-12-24/sentences-09-en.png)

![Per-character and sentence outputs from Flow and Clear, examples 37 to 40](../samples/2026-12-24/sentences-10-en.png)

</details>

## Quick start

Download [`model-2026-12-24.zip`](https://github.com/merc-hecl/Inkzi/releases/download/2026-12-24/model-2026-12-24.zip) and extract it under `out/2026-12-24/release/`. Keep `models.json`, `flow/` and `clear/` together inside `model-2026-12-24/`. From the repository root, install dependencies with uv and start the CPU viewer.

```sh
uv sync --locked
uv run --no-sync python tools/inference_viewer/serve.py
```

[Open the viewer](http://127.0.0.1:8765/). Choose a model under **设置 → 生成 → 模型** and press Enter on the page. Select **重写整页** to rewrite existing text. [Viewer and API](inference-viewer.md) · [Packaging](release.md)

### Reproduce the trajectories

<details>
<summary>Export the complete batch as JSON in Bash</summary>

Run the following commands in Bash. Each positional argument is an independent prompt. The JSON files contain the generated tokens, display coordinates and completion flags. The gallery uses one batch of individual characters and one batch of sentences per model.

```bash
dest=out/$(TZ=Asia/Shanghai date +%F)/readme-samples
mkdir -p "$dest"
python=.venv/Scripts/python.exe
[[ -x "$python" ]] || python=.venv/bin/python
run=out/2026-12-24/release/model-2026-12-24
mapfile -t texts < <(tr -d '\r' < docs/samples/2026-12-24/prompts.txt)
mapfile -t chars < <("$python" -X utf8 -c 'import sys; print(*dict.fromkeys("".join(sys.argv[1:]).replace(" ", "")), sep="\n")' "${texts[@]}" | tr -d '\r')
for model in flow clear; do
  "$python" -X utf8 -m inkzi.inference "${chars[@]}" \
    --run "$run" --model "$model" --out "$dest/$model-characters.json"
  "$python" -X utf8 -m inkzi.inference "${texts[@]}" \
    --run "$run" --model "$model" --out "$dest/$model-sentences.json"
done
```

</details>

## Stroke tokenization

A token can represent a movement or a pen action such as lowering or lifting the pen. Both models use the same text vocabulary and separate ink vocabularies. The diagrams trace **the same arc sampled at 25 points** through both released tokenizers. They show only the motion within a stroke. The unit `em` measures normalized writing size.

### Flow · Curve templates

![Flow encodes a 32-cell displacement and seven internal offsets from a learned template.](../samples/2026-12-24/flow-codec-en.png)

The [Flow tokenizer](../../src/inkzi/datasets/native/curve_encoder.cpp) divides a stroke into segments. **Endpoint displacement** tells the decoder where the segment ends. A **curve template** describes how it bends along the way. Straight segments need only a displacement. For a curved segment the encoder chooses from 96 templates learned from training trajectories. Each template has seven interior knots relative to the chord between the endpoints.

Here the pen ends 32 cells to the right at the same height. Rotating and scaling template 21 to match that displacement reconstructs the arc. The tokenizer can also [pack frequent sequences](../../src/inkzi/datasets/native/flow_encode.cpp) of two to four base symbols into a single token.

### Clear · Eight directions and BPE

![Clear turns the same arc into 18 grid steps, groups them into six tokens and smooths the stroke.](../samples/2026-12-24/clear-codec-en.png)

The [Clear tokenizer](../../src/inkzi/datasets/native/clear_encode.cpp) turns pen motion into horizontal, vertical and diagonal steps on a grid. **Byte pair encoding (BPE)** repeatedly merges frequent adjacent sequences of directions in the training data. A merge cannot cross a pen-down or pen-up marker.

The arc takes 18 steps, grouped into six motion tokens. Each color marks the path of one token. The blue token `22`, for instance, expands to four steps to the right. The grid can introduce a visible staircase effect along diagonal and curved strokes. After decoding, Clear applies [PenGPT smoothing](../../src/inkzi/pengpt.py) to each stroke separately, preserving pen lifts.

## Model architecture

Both models use the same [autoregressive Transformer architecture](../../src/inkzi/model.py) as PenGPT and were trained independently from scratch. Read the diagram from the bottom up. The right side encodes the prompt from example 30. The left side predicts the next ink token from the trajectory so far.

![The decoder attends to character embeddings, available IDS structure and a writer vector while generating the strokes for 用Python画3朵花。](../samples/2026-12-24/architecture-en.png)

**Text conditioning.** The [text encoder](../../src/inkzi/datasets/text_conditions.py) reads one Unicode code point per position. Every character receives an identity embedding and a position embedding. The highlighted characters also receive a structure vector computed recursively from their Ideographic Description Sequences (IDS).

| Input | Encoding |
| --- | --- |
| `P y t h o n`, `3`, `。` | Eight separate positions, each with character identity and position |
| 用 | The released dictionary has an unknown component, so only identity and position are used |
| 画, 朵, 花 | Add the arrangement of the components. For example, 花 has 艹 above 化 (`⿱艹化`), and 化 has 亻 to the left of 匕 (`⿰亻匕`). |

**Ink generation.** The model accumulates displacements to track the pen tip, projects sine and cosine features of its coordinates, and adds them to the current ink token embedding. Causal self-attention reads the ink history. Cross-attention queries the text and writer context. The decoder masks invalid actions before choosing the next token. Generation stops at the end token or the context limit.

| Released configuration | Flow and Clear |
| --- | --- |
| Decoder | 8 layers, width 192, 4 heads, 7,957,264 parameters per model |
| Text | 10,077 code points in the vocabulary, up to 95 per prompt plus an end marker |
| Ink | 2,051 tokens per vocabulary including special tokens, a 3,072-token window |
| Writer | Anonymous or one of 1,255 writer identities |

[Make Me a Hanzi](https://github.com/skishore/makemeahanzi) supplies the IDS dictionary and trajectories for one standard writer. Inference requires text only, with no reference glyph.

## Training data and evaluation

Each model trained from scratch on 4,070,048 human sequences and 9,574 standard trajectories, with augmentation and mixed samples over 48,600 updates. Windows Ink matched 159/192 Chinese and 189/192 English phrase samples for Flow, and 181/192 and 191/192 for Clear. Full lines can contain omissions and repetitions. [Splits and results](training.md) · [Research journal in Chinese](../../progress.md)

[Build caches from raw data](training.md#building-caches-from-raw-data) · [Training configuration](../../train.yml) · [Four-step example](../small.yml) · [Run an experiment](training.md#workflow)

## References

PenGPT informs the stroke representation and generation model. [PenGPT paper](https://arxiv.org/abs/2611.38036) · [PenGPT code](https://github.com/greydanus/pengpt) · [PenGPT blog](https://greydanus.github.io/2026/11/12/pengpt/)

Penna informs the design of the web viewer. [Penna website](https://penna.luruke.com/)

## License

Inkzi uses the MIT License. The adapted PenGPT smoothing code retains its [Apache-2.0 license](../licenses/PenGPT-Apache-2.0.txt). The model weights follow the training datasets' licenses and terms for non-commercial research use. [MIT License](../../LICENSE) · [Model and data licenses](model-weights.md)
