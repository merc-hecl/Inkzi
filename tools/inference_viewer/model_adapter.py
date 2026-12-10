"""Load the default handwriting model for the viewer."""

from pathlib import Path

from inkzi.inference import load_run
from text_adapter import build_text_generator


REPO = Path(__file__).resolve().parents[2]
DEFAULT_VERSION = "2026-12-09"
DEFAULT_RELEASE = REPO / f"out/{DEFAULT_VERSION}/release/model-{DEFAULT_VERSION}"
DEFAULT_RUN = REPO / f"out/{DEFAULT_VERSION}/inkzi-real-handwriting-from-scratch/run"


def load(archive_dir=None, device="cpu", mode=None):
    if archive_dir:
        run = Path(archive_dir).resolve()
    else:
        run = DEFAULT_RELEASE if (DEFAULT_RELEASE / "manifest.json").is_file() else DEFAULT_RUN
        if not (run / "manifest.json").is_file():
            raise FileNotFoundError(f"Extract model-{DEFAULT_VERSION}.zip or use --option archive_dir=RUN.")
    generator = load_run(run, device=device, repo_root=REPO)
    if mode is None:
        mode = generator.viewer_mode or ("segment" if run == DEFAULT_RUN else "units")
    if mode not in ("units", "segment"):
        raise ValueError("mode must be units or segment")
    max_segment_length = generator.model.config.max_text - 1 if mode == "segment" else None
    generate = build_text_generator(generator.vocabulary, generator.writer_ids, generator.generate_batch,
                                    generator.validate_prompt, device, max_segment_length=max_segment_length,
                                    streaming=True)
    generate.text_characters = "".join(map(chr, generator.text_vocab.codepoints))
    return generate
