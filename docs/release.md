# 打包模型权重

在仓库根目录运行。用 `YYYY-MM-DD` 指定版本，将 `--model-run` 指向已完成的训练目录。2026-12-09 基础模型以整段模式发布。

```sh
uv run --no-sync python tools/release.py 2026-12-09 --model-run out/2026-12-09/inkzi-real-handwriting-from-scratch/run --model-mode segment
```

发布文件保存在 `out/2026-12-09/release/`。

| 文件 | 内容 |
| --- | --- |
| `model-2026-12-09.zip` | 基础模型权重、曲线词表、文本条件、书写者表和许可说明 |
| `SHA256SUMS.txt` | 本次打包生成的 ZIP 的 SHA-256 |

包内的 `manifest.json` 记录版本、代码提交、工作区状态和默认预览模式。用 `release.source_commit` 查找打包时使用的代码。若一次发布包含独立的基础权重，可用 `--base-run RUN` 另外打包为 `model-base-YYYY-MM-DD.zip`。

将 ZIP 解压后，把 `model-2026-12-09/` 传给推理命令的 `--run` 或预览服务的 `archive_dir`。 [运行模型](../README.md#快速开始) · [模型文件与数据许可](model-weights.md)
