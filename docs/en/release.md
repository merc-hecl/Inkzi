# Package model weights

[简体中文](../release.md)

Run this command from the repository root. Use `YYYY-MM-DD` for the version and point `--model-run` at a completed run. The 2026-12-09 base model release uses segment mode.

```sh
uv run --no-sync python tools/release.py 2026-12-09 --model-run out/2026-12-09/inkzi-real-handwriting-from-scratch/run --model-mode segment
```

The command writes the release files to `out/2026-12-09/release/`.

| File | Contents |
| --- | --- |
| `model-2026-12-09.zip` | Base model weights, curve vocabulary, text conditions, writer ID table, and license notices |
| `SHA256SUMS.txt` | SHA-256 checksums for the ZIP files created by the command |

The packaged `manifest.json` records the release version, source commit, working tree status, and default viewer mode. Use `release.source_commit` to locate the code used for packaging. For a release with separate base weights, pass `--base-run RUN` to add `model-base-YYYY-MM-DD.zip`.

Extract the ZIP and pass `model-2026-12-09/` to the inference command with `--run` or to the web viewer with `archive_dir`. [Run the model](README.md#quick-start) · [Model files and data licenses](model-weights.md)
