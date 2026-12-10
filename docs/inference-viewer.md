# 笔迹预览

安装依赖后，在仓库根目录启动服务。将 `RUN` 换成模型目录，可以使用绝对路径或相对路径。 [环境与快速开始](../README.md#快速开始)

```sh
uv run --no-sync python tools/inference_viewer/serve.py --option "archive_dir=RUN"
```

省略 `archive_dir` 时，服务加载本地 2026-12-09 正式模型。可将 ZIP 解压到 `out/2026-12-09/release/`，也可保留原训练归档供服务加载。使用标准字形书写者 `1312` 时，请加载 2026-12-07 版。 [模型说明](model-weights.md#模型)

## 操作

在纸面输入或粘贴文字，按 Enter 生成笔迹。正式模型会边生成边播放，单字和多字都能在首批笔迹到达后开始书写。按 Shift+Enter 在草稿中换行。草稿为空时，按 Enter 移到下一行行首，按方向键移笔。纸面底部可暂停、重播和拖动进度。 [Inkzi 笔迹预览](http://127.0.0.1:8765/)

「模型」默认使用不指定书写者和温度 0，也可手动指定编号、随机选择、调整温度和 Top K，或用当前参数重写整页。同一设备、同一份权重和同一段输入可用固定种子复现采样。

「纸张」可选纸型和纸色，「墨水」可选墨色和笔画宽度。浏览器会记住这三组设置，也可以恢复默认。右上角「导出 PNG」保存当前纸张和完整笔迹，适用于暂停在任意进度时。

2026-12-09 版默认整段生成。逐项模式将连续英文字母作为一个单元，汉字、数字和标点逐个生成。两种模式都按空格和换行排版。在「设置 → 模型」下可展开查看当前词表。页面会指出输入中超出词表的字符。

## 推理选项

在 GPU 上推理时加 `--option device=cuda`。发布包会指定默认模式。可用 `--option mode=segment` 或 `--option mode=units` 显式切换。整段模式按行生成，超过文本窗口时自动拆段。若某段用完笔迹窗口仍未结束，服务会在可用的字词边界拆短后重试。拆分时优先保留完整英文词。

```powershell
uv run --no-sync python tools/inference_viewer/serve.py --port 8770 --option "archive_dir=RUN" --option mode=segment
```

## 接入新的推理模型

在 Python 模块中提供一个工厂函数。工厂接收 `--option` 传入的字符串参数，返回 `generate(text: str)`。该函数负责模型加载后的文本切分、推理和笔迹解码，返回按书写顺序排列的 JSON 书写项。把模块放在 `tools/inference_viewer/` 或 Python 模块搜索路径中，再指定工厂。

```powershell
uv run --no-sync python tools/inference_viewer/serve.py --adapter my_adapter:load --option weights=PATH
```

网页发送 `POST /api/generate`，请求体为 `{"text":"..."}`。服务将适配器返回的列表包装成 `{"items":[...]}`。书写项支持以下形状。

```json
[
  {"kind":"ink","text":"一","advance":1.0,"strokes":[[[0.10,-0.40],[0.90,-0.44]]]},
  {"kind":"literal","text":"，"},
  {"kind":"space","text":" "},
  {"kind":"break"}
]
```

`ink` 的每条笔画是按时间排列的二维点序列，笔画之间抬笔。坐标和 `advance` 以 em 为单位，`x` 向右，`y` 向下，`y=0` 为基线。`advance` 是当前书写项的排版宽度。一个书写项可以是单字、词或模型生成的完整内容片段。

网页发送 `Accept: application/x-ndjson` 请求流式响应。支持流式传输的适配器在 `generate.stream` 上提供 `stream(text, emit, **options)`。服务每行发送一个 JSON 对象，`type` 表示事件。

- `start` 带 `text` 和 `fit`，开始生成一个书写项。`fit` 是模型的切分类型。
- `points` 将 `points` 追加到从零起算的 `stroke`。坐标片段齐全后才发送可绘制的点，坐标使用模型的 em 单位。
- `item` 的 `item` 字段给出最终书写项。生成结束后按实际尺寸排版。空格和换行直接发送 `item`。
- `discard` 撤下当前书写项的临时笔迹，然后分段重试。
- `done` 结束请求。响应开始后的失败通过带 `error` 字段的 `error` 事件返回。

未请求流式传输或适配器只提供 `generate(text)` 时，服务返回完整 JSON。配合固定种子复现时请沿用同一种响应模式，流式模式按书写顺序推理，完整 JSON 模式会批量推理。

适配器可以在返回的函数上挂载以下能力，网页通过 `GET /api/options` 按需显示控制项。

- `writers` 列表的每一项包含字符串 `id`、`label` 和可选的 `group`。选择书写者时，服务通过 `writer` 关键字参数传递编号。
- `sampling = True` 表示模型接受 `sampling={"temperature":0.5,"top_k":5,"seed":51}` 关键字参数。温度在 0 至 2 之间，Top K 是 1 至 64 的整数，种子是 0 至 2147483647 的整数。温度为 0 或 Top K 为 1 时用贪心解码。
- `text_characters` 是词表字符组成的字符串。网页用它展示当前模型的支持范围。
- `writer_scope` 标识书写者编号表。编号重新分配时，更新该值以清除浏览器保存的旧编号。

只接收文本的适配器可以继续提供 `generate(text)`。纸面排版、动画和 PNG 导出使用适配器返回的书写项及当前纸墨设置。
