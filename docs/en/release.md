# Package model weights

[Overview](README.md) · [Model and data licenses](model-weights.md) · [Experiment archives](experiments.md)

Run the release command from the repository root. Use `YYYY-MM-DD` for the version and point `--model-run` at a completed run. The 2026-12-09 model uses segment mode.

```sh
uv run --no-sync python tools/release.py 2026-12-09 --model-run "out/2026-12-09/inkzi-real-handwriting-from-scratch/run" --model-mode segment
```

The command saves the release files in `out/2026-12-09/release/`.

| File | Contents |
| --- | --- |
| `model-2026-12-09.zip` | Default model weights and inference files |
| `SHA256SUMS.txt` | SHA-256 checksums for the ZIP files created by the command |

Each ZIP contains `model.pt`, the inference configuration, vocabulary, writer table, and license notice. The `release` entry in `manifest.json` records the version, Git commit, whether the working tree had changes, and the default viewer mode. Commit the code before packaging so `release.source_commit` identifies the corresponding revision.

To include a base model in the same release, pass `--base-run RUN`. This adds `model-base-YYYY-MM-DD.zip`.

Extract the model ZIP and pass its directory to `--run` on the command line or `archive_dir` in the viewer. [Run a model](README.md#quick-start)
