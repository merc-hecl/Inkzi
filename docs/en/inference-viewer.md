# Handwriting viewer

[Overview](README.md) · [Training](training.md) · [Model and data licenses](model-weights.md) · [Experiment archives](experiments.md)

After installing the dependencies, start the viewer from the repository root. Replace `RUN` with the absolute or relative path to your model directory. [Quick start](README.md#quick-start)

```sh
uv run --no-sync python tools/inference_viewer/serve.py --option "archive_dir=RUN"
```

Omit `archive_dir` to load the local 2026-12-09 model. Extract its ZIP into `out/2026-12-09/release/` or keep the original training archive in place. Use the 2026-12-07 model to generate standard glyphs with writer `1312`. [Model descriptions](model-weights.md#models)

## Use the viewer

Type or paste text on the page. Press Enter to generate handwriting or Shift+Enter to add a line break to the draft. The released models start drawing as soon as the first points arrive for a character or a longer passage. If the draft is empty, Enter moves the pen to the start of the next line and the arrow keys move the pen. Use the controls at the bottom to pause or replay. Drag the slider to move through the recording. [Open the viewer](http://127.0.0.1:8765/)

In **模型** (Model), you can select a writer, choose one at random, adjust the temperature and Top K, or regenerate the page. By default, the viewer leaves the writer unspecified and uses a temperature of 0. Use a fixed seed to reproduce sampling with the same input, weights, and device.

Use **纸张** (Paper) to choose a paper type and color. Use **墨水** (Ink) to choose an ink color and stroke width. The browser saves the model, paper, and ink settings and lets you restore their defaults. **导出 PNG** (Export PNG) saves the current paper and the complete handwriting, including when playback is paused.

The 2026-12-09 model generates a segment at a time by default. In unit mode, the viewer treats consecutive English letters as one writing unit. Chinese characters, digits, and punctuation each form a separate unit. Both modes use spaces and line breaks for layout. Expand the vocabulary under **设置** (Settings), then **模型** (Model) to see the supported characters. The viewer lists any unsupported characters in the input.

## Inference options

Pass `--option device=cuda` to run inference on a GPU. The model archive sets the default mode. Pass `--option mode=segment` or `--option mode=units` to override it. Segment mode generates one segment per line and splits lines that exceed the text window. If a segment reaches the stroke limit, the service retries with shorter segments when a unit boundary is available. It keeps English words together where possible.

```powershell
uv run --no-sync python tools/inference_viewer/serve.py --port 8770 --option "archive_dir=RUN" --option mode=segment
```

## Connect another model

Provide a factory function in a Python module. The factory accepts string arguments from `--option` and returns `generate(text: str)`. That function splits the text, runs inference, decodes the strokes, and returns JSON writing items in order. Put the module in `tools/inference_viewer/` or on the Python module search path, then select the factory.

```powershell
uv run --no-sync python tools/inference_viewer/serve.py --adapter my_adapter:load --option weights=PATH
```

The viewer sends `POST /api/generate` with the body `{"text":"..."}`. The server wraps the adapter's list in `{"items":[...]}`. The adapter can return the following writing items.

```json
[
  {"kind":"ink","text":"一","advance":1.0,"strokes":[[[0.10,-0.40],[0.90,-0.44]]]},
  {"kind":"literal","text":"，"},
  {"kind":"space","text":" "},
  {"kind":"break"}
]
```

Each stroke in an `ink` item is an ordered sequence of two-dimensional points. The pen lifts between strokes. The coordinates and `advance` use em units. The `x` axis points right, the `y` axis points down, and the baseline is `y=0`. The `advance` value gives the item's width in the layout. An item can contain a character, a word, or a generated segment.

The viewer sends `Accept: application/x-ndjson` to request streaming. Adapters can provide `stream(text, emit, **options)` as `generate.stream`. The server sends one JSON object per line. Each event has a `type` field.

- `start` opens a writing item with its `text` and segmentation type `fit`.
- `points` appends `points` in the model's em coordinates to a zero-based `stroke`. The stream sends points once their coordinates are complete.
- `item` carries the finished writing item in `item`. The viewer fits it to the layout using its final dimensions. Spaces and line breaks arrive as `item` events.
- `discard` removes the unfinished preview before a retry with shorter segments.
- `done` ends the request. After the response starts, a failure arrives as an `error` event with an `error` field.

The server sends a complete JSON response when the caller omits the streaming header or the adapter only provides `generate(text)`. For reproducible sampling with a fixed seed, use the same response mode. Streaming generates items in writing order, while complete JSON responses use batches.

The adapter can set attributes on the returned function. The viewer reads them through `GET /api/options` to decide which controls to show.

- Each entry in `writers` has a string `id`, a string `label`, and an optional `group`. When a reader selects a writer, the server passes the ID with the `writer` keyword argument.
- Set `sampling = True` if the function accepts `sampling={"temperature":0.5,"top_k":5,"seed":51}`. Temperature ranges from 0 to 2. Top K is an integer from 1 to 64. The seed is an integer from 0 to 2147483647. The model uses greedy decoding when temperature is 0 or Top K is 1.
- Set `text_characters` to a string of all supported characters. The viewer uses it to display the supported characters.
- Set `writer_scope` to identify the writer table. Change this value when writer IDs change so the browser drops the old selection.

Adapters that accept text alone can continue to provide `generate(text)`. The viewer uses the returned writing items and the current paper and ink settings for layout, playback, and PNG export.
