# Inkzi

[English](docs/en/README.md) · [快速开始](#快速开始) · [笔迹分词](#笔迹分词) · [模型结构](#模型结构) · [训练与评估](#训练数据与评估)

Inkzi 根据中文、英文、数字和常用符号生成按书写顺序排列的二维笔迹。每一笔都保留点的先后顺序，可以在网页上回放，也可以导出为 SVG、PNG 或 JSON。

## 逐字生成与整句生成

两套模型均来自 2026-12-24 发布包。左列为默认模型 **Inkzi Flow · 行书**，右列为 **Inkzi Clear · 清书**。两轮试写共 [40 条输入](docs/samples/2026-12-24/prompts.txt)，以下按原顺序展示全部结果，保留漏写、重复和未写完的笔迹。

- **逐字**　模型每次只看到一个字符，英文字母也单独生成。相同字符复用同一份笔迹，空格通过排版留出。
- **整句**　模型一次看到完整文字，根据已经写出的笔迹继续生成，自行决定字距、连笔和换笔位置。

![行书和清书的逐字与整句对照，编号 1 至 4](docs/samples/2026-12-24/sentences-01-zh.png)

两套模型都在 CPU 上使用匿名书写者和贪心解码。每个模型对 88 个不同的非空白字符和 40 条整句输入各生成一次。清书使用默认的逐笔平滑。同一句的四组笔迹按相同比例缩放，分别居中。

**40 条整句输入中，行书有 40 条生成了结束符，清书有 38 条。** 清书在第 13、27 条达到 3,072 个 token 的上限，图中保留了中断前的笔迹。即使模型正常结束，也可能漏写。例如第 09 条清书漏掉了「见!」，第 39 条行书写到「第」就停了。第 29 条行书在 `Python` 后连续绕圈，后半句难以辨认。

<details>
<summary>05–20　展开第一轮其余短句</summary>

![行书和清书的逐字与整句对照，编号 5 至 8](docs/samples/2026-12-24/sentences-02-zh.png)

![行书和清书的逐字与整句对照，编号 9 至 12](docs/samples/2026-12-24/sentences-03-zh.png)

![行书和清书的逐字与整句对照，编号 13 至 16](docs/samples/2026-12-24/sentences-04-zh.png)

![行书和清书的逐字与整句对照，编号 17 至 20](docs/samples/2026-12-24/sentences-05-zh.png)

</details>

<details>
<summary>21–40　展开第二轮全部短句</summary>

![行书和清书的逐字与整句对照，编号 21 至 24](docs/samples/2026-12-24/sentences-06-zh.png)

![行书和清书的逐字与整句对照，编号 25 至 28](docs/samples/2026-12-24/sentences-07-zh.png)

![行书和清书的逐字与整句对照，编号 29 至 32](docs/samples/2026-12-24/sentences-08-zh.png)

![行书和清书的逐字与整句对照，编号 33 至 36](docs/samples/2026-12-24/sentences-09-zh.png)

![行书和清书的逐字与整句对照，编号 37 至 40](docs/samples/2026-12-24/sentences-10-zh.png)

</details>

## 快速开始

下载 [`model-2026-12-24.zip`](https://github.com/merc-hecl/Inkzi/releases/download/2026-12-24/model-2026-12-24.zip) 并解压到 `out/2026-12-24/release/`，保留 `model-2026-12-24/` 下的 `models.json`、`flow/` 和 `clear/`。在仓库根目录用 uv 安装依赖并启动网页服务，默认使用 CPU。

```sh
uv sync --locked
uv run --no-sync python tools/inference_viewer/serve.py
```

[打开本地预览](http://127.0.0.1:8765/)，在**设置 → 生成 → 模型**中切换，回到纸面输入文字并按 Enter。点击“重写整页”可将当前模型应用到已有内容。[网页预览与 API](docs/inference-viewer.md) · [本地打包](docs/release.md)

### 复现 40 句笔迹

<details>
<summary>在 Bash 中批量导出笔迹 JSON</summary>

在仓库根目录执行。每个位置参数对应一段独立的文字输入。输出的 JSON 包含笔迹 token、显示坐标和结束状态。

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

## 笔迹分词

一个笔迹 token 可以表示一段运动，也可以表示落笔、抬笔等动作。两套模型共用文字词表，各有一套笔迹词表。下面把**同一条由 25 个采样点组成的弧线**交给两个发布版分词器。图中只展开落笔后的运动部分，`em` 是归一化后的书写尺度。

### 行书 · 曲线模板

![行书将原始弧线分解为端点位移和曲线模板，按七个内部节点重建](docs/samples/2026-12-24/flow-codec-zh.png)

[行书分词器](src/inkzi/datasets/native/curve_encoder.cpp)把笔画分段，用**端点位移**记录一段笔迹写到哪里，用**曲线模板**记录途中怎样弯曲。直线段只需位移。弯曲的部分从训练数据学到的 96 个模板中选择，每个模板用 7 个内部节点描述相对端点连线的偏移。

图中两个端点等高，终点在起点右侧 32 格。解码器用这段位移确定模板的方向和尺度，再用编号为 21 的模板还原出弧线。分词器还会把常见的 2 至 4 个基础符号[合并编码](src/inkzi/datasets/native/flow_encode.cpp)。

### 清书 · 八方向编码与 BPE

![清书把同一条弧线量化为十八步，按颜色合并为六个运动 token，再逐笔平滑](docs/samples/2026-12-24/clear-codec-zh.png)

[清书分词器](src/inkzi/datasets/native/clear_encode.cpp)把笔尖的移动拆成水平、垂直和对角线八个方向的网格步，再用**字节对编码（BPE）**反复合并训练集中常相邻的方向序列。合并不会跨过落笔或抬笔标记。

图中 18 步合并成了 6 个运动 token。颜色标出每个 token 覆盖的路径，例如蓝色的 `22` 表示连续向右走 4 步。直接画出网格路径时，斜线和弧线容易出现细小的阶梯状抖动。清书在解码后用 [PenGPT 的平滑方法](src/inkzi/pengpt.py)逐笔处理，保留笔画之间的抬笔边界。

## 模型结构

两套模型均采用和 PenGPT 相同的[自回归 Transformer 架构](src/inkzi/model.py)，分别从零训练。下图从底部向上读。右侧编码第 30 条输入「用Python画3朵花。」，左侧根据已有笔迹预测下一个 token。

![以「用Python画3朵花。」为条件，字符与可用的 IDS 结构通过交叉注意力引导八层 Transformer 逐步生成笔迹](docs/samples/2026-12-24/architecture-zh.png)

**文字条件。** [文字编码器](src/inkzi/datasets/text_conditions.py)按 Unicode 码点读取输入。每个字符都有一个身份嵌入和一个位置嵌入。图中紫色标出的汉字还会加上由表意文字描述序列（IDS）递归计算的结构向量。

| 输入 | 编码方式 |
| --- | --- |
| `P y t h o n`、`3`、`。` | 8 个独立位置，分别编码字符身份和位置 |
| 用 | 发布版字典中的拆分含未知部件，保留整字身份和位置 |
| 画、朵、花 | 额外编码部件及其相对位置。例如「花」拆为上下结构 `⿱艹化`，「化」继续拆为左右结构 `⿰亻匕` |

**笔迹生成。** 每一步，模型把当前笔迹 token 的嵌入与累计笔尖坐标的正弦、余弦位置编码相加。因果自注意力读取已经写出的笔迹，交叉注意力用笔迹状态查询整句文字和书写者条件。输出层按照当前笔迹状态过滤无效动作，选出下一个 token，直到生成结束符或达到窗口上限。

| 发布版参数 | 行书与清书 |
| --- | --- |
| 解码器 | 8 层，宽度 192，4 个注意力头，每个模型 7,957,264 个参数 |
| 文字词表与窗口 | 10,077 个码点，每次最多 95 个码点加一个结束符 |
| 笔迹词表与窗口 | 各 2,051 个 token，含特殊符号，窗口长度 3,072 |
| 书写者 | 可匿名生成，也可从 1,255 位书写者中指定一位 |

[Make Me a Hanzi](https://github.com/skishore/makemeahanzi) 提供 IDS 字典和一位标准书写者的轨迹。推理时只需输入文字，无需参考字形。

## 训练数据与评估

两套模型各从零训练 48,600 步，使用 4,070,048 条真人序列、9,574 条标准轨迹及增广和混合样本。Windows Ink 对中文和英文短语的全文匹配分别为行书 159/192、189/192，清书 181/192、191/192。整行生成仍会漏写或重复。[数据划分与评估](docs/training.md) · [研究日记](progress.md)

[从原始数据构建缓存](docs/training.md#从原始数据构建缓存) · [训练配置](train.yml) · [四步小实验](docs/small.yml) · [实验操作](docs/training.md#训练流程)

## 参考

笔迹表示与生成模型参考 PenGPT。 [PenGPT 论文](https://arxiv.org/abs/2611.38036) · [PenGPT 代码](https://github.com/greydanus/pengpt) · [PenGPT 博客](https://greydanus.github.io/2026/11/12/pengpt/)

网页预览界面参考 Penna。 [Penna 网站](https://penna.luruke.com/)

## 许可

Inkzi 源代码采用 MIT 许可证。改编自 PenGPT 的平滑代码沿用 [Apache-2.0 许可证](docs/licenses/PenGPT-Apache-2.0.txt)。模型权重遵循所用数据集的许可和使用条款，限非商业研究使用。 [MIT 许可证](LICENSE) · [模型与数据许可](docs/model-weights.md)
