"""Load the default handwriting model for the viewer."""

from pathlib import Path

from inkzi.inference import load_run
from text_adapter import build_text_generator


REPO = Path(__file__).resolve().parents[2]
DEFAULT_RUN = REPO / "out/2026-12-05/inkzi-standard-writer-vector-8x128-seed0/run"


def load(archive_dir=None, device="cpu", mode="units", epoch=None):
    if mode not in ("units", "segment"):
        raise ValueError("mode must be units or segment")
    run = Path(archive_dir).resolve() if archive_dir else DEFAULT_RUN
    if archive_dir is None and not (run / "manifest.json").is_file():
        raise FileNotFoundError(f"Default run not found at {run}. Use --option archive_dir=RUN for a trained run.")
    generator = load_run(run, device=device, epoch=int(epoch) if epoch is not None else None, repo_root=REPO)
    generate = build_text_generator(generator.vocabulary, generator.writer_ids, generator.generate_batch,
                                    generator.validate_prompt, device, whole_segment=mode == "segment")
    generate.text_characters = "".join(map(chr, generator.text_vocab.codepoints))
    return generate
