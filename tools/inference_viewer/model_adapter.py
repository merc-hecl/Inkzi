"""Load the default handwriting model for the viewer."""

from pathlib import Path

from inkzi.inference import load_run
from text_adapter import build_text_generator


REPO = Path(__file__).resolve().parents[2]
DEFAULT_RUN = REPO / "out/2026-12-04/inkzi-compact-text-tree-ids-balanced-full-5x96-seed0"


def load(archive_dir=None, device="cpu"):
    run = Path(archive_dir).resolve() if archive_dir else DEFAULT_RUN
    generator = load_run(run, device=device, repo_root=REPO)
    return build_text_generator(generator.vocabulary, generator.writer_ids, generator.generate_batch,
                                generator.validate_prompt, device)
