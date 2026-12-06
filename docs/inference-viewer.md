# 笔迹预览

安装依赖并准备模型运行目录后，从仓库根目录启动服务。将 `RUN` 替换为模型目录。 [环境与快速开始](../README.md#快速开始)

```sh
uv run --no-sync python tools/inference_viewer/serve.py --option archive_dir=RUN
```

## 操作

打开 [Inkzi 笔迹预览](http://127.0.0.1:8765/)。点击纸面直接输入，按 Enter 提交草稿并逐笔书写。草稿为空时，按 Enter 移到下一行行首。按 Shift+Enter 在草稿中换行。已提交的文字随对应的字或词落笔而飘散。可以粘贴多行文字。空草稿时可用方向键移笔。纸面底部支持暂停、重播和拖动进度。

回放时，铅笔保持斜向右侧的握笔角度，落笔时贴着轨迹，抬笔时离开纸面。暂停和写完后，铅笔悬停在行末旁边的留白处。

「模型」默认使用不指定书写者和温度 0，也可手动指定编号、随机选择、调整温度和 Top K，或用当前参数重写整页。同一设备、同一份权重和同一段输入可用固定种子复现采样。

「纸张」可选纸型和纸色，「墨水」可选墨色和笔画宽度。浏览器会记住这三组设置，也可以恢复默认。右上角「导出 PNG」保存当前纸张和完整笔迹，适用于暂停在任意进度时。

默认适配器将连续的英文字母作为一个书写单元，汉字、数字和标点逐个生成，空格和换行参与排版。在「设置 → 模型」下可展开查看所加载权重的完整字符词表。输入表外字符时，页面会指出超出词表的字符。

## 加载其他权重

网页和命令行共用同一个模型加载器。未传 `--option archive_dir` 时，网页使用默认的全量书写单元模型归档。文件在 `out/2026-12-05/inkzi-full-unit-8x128-seed0/run/`。可传 `--option device=cuda` 在 GPU 上推理。

加载短段权重时用 `--option mode=segment`，每次提交的文本会作为一条完整条件，笔迹按整段返回。用 `--option epoch=1` 可以加载指定轮次。历史全递归 IDS 模型使用 `--adapter recursive_ids:load`。

```powershell
uv run --no-sync python tools/inference_viewer/serve.py --port 8770 --option archive_dir=RUN --option mode=segment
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

适配器可以在返回的函数上挂载以下能力，网页通过 `GET /api/options` 按需显示控制项。

- `writers` 列表的每一项包含字符串 `id`、`label` 和可选的 `group`。选择书写者时，服务通过 `writer` 关键字参数传递编号。
- `sampling = True` 表示模型接受 `sampling={"temperature":0.5,"top_k":5,"seed":51}` 关键字参数。温度在 0 至 2 之间，Top K 是 1 至 64 的整数，种子是 0 至 2147483647 的整数。温度为 0 或 Top K 为 1 时用贪心解码。
- `text_characters` 是词表字符组成的字符串。网页用它展示当前模型的支持范围。
- `writer_scope` 标识书写者编号表。编号重新分配时，更新该值以清除浏览器保存的旧编号。

只接收文本的适配器可以继续提供 `generate(text)`。纸面排版、动画和 PNG 导出使用适配器返回的书写项及当前纸墨设置。
