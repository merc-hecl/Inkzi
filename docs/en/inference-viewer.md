# Handwriting viewer

[简体中文](../inference-viewer.md)

Extract the 2026-12-24 release ZIP into the repository root and start the viewer. The `archive_dir` option takes an absolute or relative model directory. Quote the entire `archive_dir=PATH` argument if the path contains spaces. [Install dependencies and load the models](README.md#quick-start)

```sh
uv run --no-sync python tools/inference_viewer/serve.py --option archive_dir=model-2026-12-24
```

The default lookup checks `out/2026-12-24/release/model-2026-12-24/` and then the two local training runs. You can also pass an individual run directory. Select a model in Settings. The selection applies to new text. Rewrite the page to apply it to existing text.

`GET /api/models` returns model IDs and the default. Use `GET /api/models/{id}/options` and `POST /api/models/{id}/generate` with `flow` or `clear`. The original routes remain available. `POST /api/generate` accepts an optional `"model":"clear"`. Streaming Clear displays incoming points immediately. When the pen lifts, a points event with `"replace":true` replaces that stroke with the smoothed path. The final item includes the same smoothing as JSON and PNG.

## Use the viewer

Type or paste text on the page. Press Enter to generate handwriting or Shift+Enter to add a line break to the draft. The viewer draws as soon as the first stroke points arrive. If the draft is empty, Enter moves the pen to the start of the next line and the arrow keys move the pen. Use the controls at the bottom to pause or replay. Drag the slider to move through the recording. [Open the viewer](http://127.0.0.1:8765/)

In **生成** (Generation), you can select a writer, choose one at random, adjust the temperature and Top K, or regenerate the page. The viewer defaults to the anonymous writer condition and a temperature of 0. Use a fixed seed to reproduce sampling with the same input, weights, and device.

Use **纸张** (Paper) to choose a paper type and color. Use **墨水** (Ink) to choose an ink color and stroke width. The browser saves the model, paper, and ink settings and lets you restore their defaults. **导出 PNG** (Export PNG) saves the current paper and the complete handwriting, including when playback is paused.

Expand the vocabulary under **设置** (Settings), then **生成** (Generation) to see the supported characters. The viewer lists any unsupported characters in the input.

## Inference options

The 2026-12-24 release defaults to `segment` mode. The service uses line breaks to divide the input, includes ordinary spaces in each prompt, and splits lines longer than 95 code points. If a segment reaches the stroke limit, the service retries with shorter segments when a unit boundary is available. It keeps English words together where possible.

In `units` mode, consecutive English letters form one writing unit. Chinese characters, digits, and punctuation each form a separate unit. The viewer uses spaces and line breaks for layout. Pass `--option mode=units` to select unit mode or `--option mode=segment` to select segment mode. Pass `--option device=cuda` to use a CUDA device.

```powershell
uv run --no-sync python tools/inference_viewer/serve.py --port 8770 --option archive_dir=model-2026-12-24 --option mode=units
```

## Connect another model

Provide a factory function in a Python module. The factory accepts string arguments from `--option` and returns `generate(text: str)`. That function splits the text, runs inference, decodes the strokes, and returns JSON writing items in order. Put the module in `tools/inference_viewer/` or on the Python module search path, then select the factory.

```powershell
uv run --no-sync python tools/inference_viewer/serve.py --adapter my_adapter:load --option weights=PATH
```

The original API accepts `POST /api/generate` with the body `{"text":"..."}`. The server wraps the adapter's list in `{"items":[...]}`. The adapter can return the following writing items.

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
