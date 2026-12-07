# Build a release

[Overview](README.md) · [Model and data licenses](model-weights.md) · [Experiment archives](experiments.md)

Run the release command from the repository root. Use `YYYY-MM-DD` for the version and supply two completed model directories. This example uses the current default model and its base model.

```sh
uv run --no-sync python tools/release.py 2026-12-07 --base-run "out/2026-12-05/inkzi-full-unit-8x128-seed0/run" --model-run "out/2026-12-05/inkzi-standard-writer-vector-8x128-seed0/run"
```

The release files are saved in `out/2026-12-07/release/`.

| File | Contents |
| --- | --- |
| `model-2026-12-07.zip` | Default model weights and inference files |
| `model-base-2026-12-07.zip` | Base model weights and inference files |
| `inkzi-source-2026-12-07.zip` | Source code, documentation, and project configuration from the working tree |
| `SHA256SUMS.txt` | SHA-256 checksums for the three ZIP archives |

Extract either model ZIP and pass its directory to `--run` on the command line or `archive_dir` in the viewer. [Run a model](README.md#quick-start)
