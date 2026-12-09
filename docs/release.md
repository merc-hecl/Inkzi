# 打包模型权重

在仓库根目录运行。用 `YYYY-MM-DD` 指定版本，将 `--model-run` 指向已完成的训练目录。2026-12-09 正式模型按整段生成。

```sh
uv run --no-sync python tools/release.py 2026-12-09 --model-run "out/2026-12-09/inkzi-real-handwriting-from-scratch/run" --model-mode segment
```

发布文件保存在 `out/2026-12-09/release/`。

| 文件 | 内容 |
| --- | --- |
| `model-2026-12-09.zip` | 正式模型权重和推理文件 |
| `SHA256SUMS.txt` | 本次打包生成的 ZIP 的 SHA-256 |

每个 ZIP 包含 `model.pt`、推理配置、词表、书写者表和许可说明。`manifest.json` 的 `release` 记录版本、代码提交、工作区是否有未提交改动以及默认预览模式。提交代码后再打包，便可用 `release.source_commit` 找到对应代码。

需要同时发布基础模型时传 `--base-run RUN`，生成 `model-base-YYYY-MM-DD.zip`。

解压模型 ZIP 后，把其中的目录传给推理命令的 `--run` 或预览服务的 `archive_dir`。 [运行模型](../README.md#快速开始) · [模型与数据许可](model-weights.md)
