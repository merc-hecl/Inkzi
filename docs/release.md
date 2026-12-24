# 打包模型权重

在仓库根目录执行以下命令，将两个已完成的训练结果打包。

```sh
uv run --no-sync python tools/release.py 2026-12-24 --clear-run out/2026-12-23/ink-b3/run --flow-run out/2026-12-23/ink-curve3/run
```

产物为 `out/2026-12-24/release/` 中的 `model-2026-12-24.zip` 和 `SHA256SUMS.txt`，在原地解压即可自动发现两套模型。各清单记录打包时的提交和工作树状态。单模型仍支持 `--model-run RUN --model-mode segment`，需要单独基础模型时追加 `--base-run RUN`。[模型文件与许可](model-weights.md)
