"""Adapt the archived recursive IDS model to the viewer's text-to-ink contract."""

import importlib
from pathlib import Path
import sys

from text_adapter import build_text_generator


REPO = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = REPO / "out/2026-12-02/inkzi-recursive-ids-full-5x96-seed0"


def load(archive_dir=None, device="cpu"):
    archive = Path(archive_dir).resolve() if archive_dir else DEFAULT_ARCHIVE
    required = ("model_runtime.py", "recursive/epoch-3.pt")
    for relative in required:
        if not (archive / relative).is_file():
            raise FileNotFoundError(f"Missing recursive IDS artifact: {archive / relative}")

    import torch

    if device == "cpu":
        torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    sys.path.insert(0, str(archive))
    try:
        runtime = importlib.import_module("model_runtime")
    finally:
        sys.path.pop(0)
    if Path(runtime.__file__).resolve().parent != archive:
        raise ImportError(f"Loaded model_runtime from {runtime.__file__}, expected {archive}")
    model, vocabulary = runtime.load_group("recursive", 3, device)

    def validate_prompt(label):
        if len(label.encode("utf-8")) + 1 > model.config.max_text:
            raise ValueError(f"单个书写单元超过模型的输入长度上限（{model.config.max_text - 1} 字节）。")

    def generate_batch(labels, writer, sample):
        writers = [writer] * len(labels) if writer is not None else None
        return runtime.generate(model, vocabulary, labels, device, writers=writers, sample=sample)

    return build_text_generator(vocabulary, model.writer_names, generate_batch, validate_prompt, device,
                                literal_fallback=True)
