"""Adapt the archived recursive IDS model to the viewer's text-to-ink contract."""

import importlib
import math
from pathlib import Path
import re
import sys


REPO = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = REPO / "out/2026-12-02/inkzi-recursive-ids-full-5x96-seed0"
HAN = r"[\u3005\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U000323af]"
WORD = r"[A-Za-z]+"
INPUT = re.compile(
    rf"(?P<han>{HAN})|(?P<word>{WORD})|(?P<break>\r\n|\r|\n)|(?P<space>[^\S\r\n]+)|(?P<character>.)",
    re.DOTALL,
)
LAYOUT_KINDS = {"break", "space"}


def format_ink(label, paths, kind):
    """Place a generated unit in local em coordinates relative to its baseline."""
    x_min = min(float(chunk[:, 0].min()) for chunk in paths)
    x_max = max(float(chunk[:, 0].max()) for chunk in paths)
    y_min = min(float(chunk[:, 1].min()) for chunk in paths)
    y_max = max(float(chunk[:, 1].max()) for chunk in paths)
    if not all(math.isfinite(value) for value in (x_min, x_max, y_min, y_max)):
        raise ValueError(f"「{label}」的笔迹坐标无效。")
    height = 0.82 if kind == "han" else 0.65
    width = x_max - x_min
    scale = height / max(y_max - y_min, 0.26, width / (2.0 if kind == "han" else 12.0))
    advance = max(0.8 if kind == "han" else 0.34, width * scale + 0.20)
    left = (advance - width * scale) / 2
    formatted = [
        [[round((float(x) - x_min) * scale + left, 5), round((float(y) - y_max) * scale, 5)]
         for x, y in path]
        for path in paths
    ]
    return {"kind": "ink", "text": label, "strokes": formatted, "advance": round(advance, 5)}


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
    writer_names = {str(index + 1): name for name, index in model.writer_names.items()}
    writer_groups = {"casia": "中文（CASIA）", "deepwriting": "英文（DeepWriting）"}

    def generate_text(text, *, writer=None, sampling=None):
        name = writer_names[writer] if writer is not None else None
        items = [(match.lastgroup, match.group()) for match in INPUT.finditer(text)]
        prompts = [(kind, label) for kind, label in items if kind not in LAYOUT_KINDS]
        if not prompts:
            raise ValueError("请输入要生成的文字。")
        for _, label in prompts:
            if len(label.encode("utf-8")) + 1 > model.config.max_text:
                raise ValueError(f"单个书写单元超过模型的输入长度上限（{model.config.max_text - 1} 字节）。")
        sample = None
        if sampling and sampling["temperature"] > 0 and sampling["top_k"] > 1:
            generator = torch.Generator(device=device).manual_seed(sampling["seed"])
            sample = (sampling["temperature"], sampling["top_k"], generator)
        batches = prompts if sample else list(dict.fromkeys(prompts))
        generated = []
        for start in range(0, len(batches), 32):
            batch = batches[start:start + 32]
            writers = [name] * len(batch) if name is not None else None
            streams = runtime.generate(
                model, vocabulary, [label for _, label in batch], device, writers=writers, sample=sample
            )
            for (kind, label), stream in zip(batch, streams):
                try:
                    if vocabulary.eos not in stream:
                        raise ValueError(f"「{label}」未生成完整笔迹。")
                    paths, valid = vocabulary.strokes(stream[:stream.index(vocabulary.eos)])
                    paths = [path for path in paths if len(path)]
                    if not valid or not paths:
                        raise ValueError(f"未能生成「{label}」的有效笔迹。")
                    item = format_ink(label, paths, kind)
                except ValueError:
                    if kind in ("han", "word"):
                        raise
                    item = {"kind": "literal", "text": label}
                generated.append(item)
        if not sample:
            unique = dict(zip(batches, generated))
            generated = [unique[prompt] for prompt in prompts]
        written = iter(generated)
        return [
            {"kind": kind, "text": label} if kind in LAYOUT_KINDS else next(written)
            for kind, label in items
        ]

    generate_text.writers = [
        {"id": writer, "label": writer, "group": writer_groups.get(name.split(":", 1)[0], "")}
        for writer, name in writer_names.items()
    ]
    generate_text.sampling = True
    return generate_text
