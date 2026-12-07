# 构建发布包

在仓库根目录运行。用 `YYYY-MM-DD` 指定版本，并提供两个已完成的模型运行目录。以下命令使用当前的 Base model 和正式模型。

```sh
uv run --no-sync python tools/release.py 2026-12-07 --base-run "out/2026-12-05/inkzi-full-unit-8x128-seed0/run" --model-run "out/2026-12-05/inkzi-standard-writer-vector-8x128-seed0/run"
```

发布文件保存在 `out/2026-12-07/release/`。

| 文件 | 内容 |
| --- | --- |
| `model-2026-12-07.zip` | 正式模型权重和推理文件 |
| `model-base-2026-12-07.zip` | Base model 权重和推理文件 |
| `inkzi-source-2026-12-07.zip` | 当前工作区的源码、文档和项目配置 |
| `SHA256SUMS.txt` | 三个 ZIP 的 SHA-256 |

解压模型 ZIP 后，把其中的目录传给推理命令的 `--run` 或预览服务的 `archive_dir`。 [运行模型](../README.md#快速开始) · [模型与数据许可](model-weights.md)
