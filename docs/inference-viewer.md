# 笔迹预览

将 2026-12-24 发布包解压到仓库根目录，再启动服务。`archive_dir` 接受模型目录的绝对路径或相对路径。给包含空格的 `archive_dir=路径` 参数加引号。 [安装依赖与加载模型](../README.md#快速开始)

```sh
uv run --no-sync python tools/inference_viewer/serve.py --option archive_dir=model-2026-12-24
```

默认依次查找 `out/2026-12-24/release/model-2026-12-24/` 和本地两套训练结果。可单独指定旧模型目录。在设置里切换模型，选择对下一次书写生效，点击“重写整页”可应用到已有内容。

`GET /api/models` 返回模型列表和默认值。使用 `GET /api/models/{id}/options` 查询设置，`POST /api/models/{id}/generate` 生成轨迹。双模型包支持 `flow` 与 `clear`。原有接口继续可用，`POST /api/generate` 还接受可选字段 `"model":"clear"`。清书流式返回临时点列，抬笔时通过带 `"replace":true` 的 points 事件替换该笔。最终 item、普通 JSON 和导出图使用相同的完整平滑。

## 操作

在纸面输入或粘贴文字，按 Enter 生成笔迹。预览在收到首批笔迹点后开始播放。按 Shift+Enter 在草稿中换行。草稿为空时，按 Enter 移到下一行行首，按方向键移笔。纸面底部可暂停、重播和拖动进度。 [Inkzi 笔迹预览](http://127.0.0.1:8765/)

「生成」默认使用匿名书写者条件和温度 0。可以手动指定书写者编号、随机选择、调整温度和 Top K，或用当前参数重写整页。同一设备、同一份权重和同一段输入可用固定种子复现采样。

「纸张」可选纸型和纸色，「墨水」可选墨色和笔画宽度。浏览器会记住这三组设置，也可以恢复默认。右上角「导出 PNG」保存当前纸张和完整笔迹，适用于暂停在任意进度时。

在「设置」的「生成」中可展开查看当前词表。页面会指出输入中超出词表的字符。

## 推理选项

2026-12-24 发布包默认使用 `segment` 整段模式。服务以换行划分文本，保留段内的普通空格，超过 95 个码点时自动拆段。若生成用完笔迹窗口仍未结束，服务会在可用的字词边界拆短后重试。拆分时优先保留完整英文词。

`units` 逐项模式将连续英文字母作为一个单元，汉字、数字和标点逐个生成。空格和换行由网页排版。用 `--option mode=units` 切换逐项生成，用 `--option mode=segment` 指定整段生成。在 CUDA 设备上推理时加 `--option device=cuda`。

```powershell
uv run --no-sync python tools/inference_viewer/serve.py --port 8770 --option archive_dir=model-2026-12-24 --option mode=units
```

## 接入新的推理模型

在 Python 模块中提供一个工厂函数。工厂接收 `--option` 传入的字符串参数，返回 `generate(text: str)`。该函数负责模型加载后的文本切分、推理和笔迹解码，返回按书写顺序排列的 JSON 书写项。把模块放在 `tools/inference_viewer/` 或 Python 模块搜索路径中，再指定工厂。

```powershell
uv run --no-sync python tools/inference_viewer/serve.py --adapter my_adapter:load --option weights=PATH
```

兼容接口接受 `POST /api/generate`，请求体为 `{"text":"..."}`。服务将适配器返回的列表包装成 `{"items":[...]}`。书写项支持以下形状。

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
