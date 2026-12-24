"""Load the default handwriting model for the viewer."""

from pathlib import Path

from text_adapter import build_text_generator

from inkzi.catalog import DEFAULT, MODELS, VERSION, model_paths
from inkzi.inference import load_run

REPO = Path(__file__).resolve().parents[2]

DEFAULT_RELEASE = REPO / f"out/{VERSION}/release/model-{VERSION}"


def load_models(archive_dir=None, device="cpu", mode=None):
    if archive_dir or (DEFAULT_RELEASE / "models.json").is_file():
        paths, default = model_paths(archive_dir or DEFAULT_RELEASE)
    else:
        paths = {k: REPO / "out/2026-12-23" / name / "run" for k, (_, _, name) in MODELS.items()}
        default = DEFAULT
        if not all((run / "complete.json").is_file() for run in paths.values()):
            raise FileNotFoundError(f"Extract model-{VERSION}.zip or use --option archive_dir=RUN.")
    return default, {key: load(run, device, mode or ("segment" if key in MODELS else None))
                     for key, run in paths.items()}


def load(archive_dir=None, device="cpu", mode=None):
    if archive_dir is None:
        default, models = load_models(device=device, mode=mode)
        return models[default]
    run = Path(archive_dir).resolve()
    generator = load_run(run, device=device, repo_root=REPO)
    if mode is None:
        mode = generator.viewer_mode or "units"
    if mode not in ("units", "segment"):
        raise ValueError("mode must be units or segment")
    max_segment_length = generator.model.config.max_text - 1 if mode == "segment" else None
    generate = build_text_generator(generator.vocabulary, generator.writer_ids, generator.generate_batch,
                                    generator.validate_prompt, device, max_segment_length=max_segment_length,
                                    streaming=True)
    generate.text_characters = "".join(map(chr, generator.text_vocab.codepoints))
    return generate
