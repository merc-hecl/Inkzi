# Package model weights

Run from the repository root to package the two completed runs.

```sh
uv run --no-sync python tools/release.py 2026-12-24 --clear-run out/2026-12-23/ink-b3/run --flow-run out/2026-12-23/ink-curve3/run
```

The command creates `model-2026-12-24.zip` and `SHA256SUMS.txt` under `out/2026-12-24/release/`. Extract the ZIP there to enable automatic discovery. Each manifest records the source commit and dirty state. Use `--model-run RUN --model-mode segment` for a standalone model and optionally `--base-run RUN` for separate base weights. [Weights and licenses](model-weights.md)
