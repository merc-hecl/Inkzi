"""Turn generated stroke tokens into the viewer's ordered writing items."""

from hashlib import sha256

import torch

from inkzi.rendering import INPUT, format_ink

LAYOUT_KINDS = {"break", "space"}
WRITER_GROUPS = {"casia": "中文（CASIA）", "deepwriting": "英文（DeepWriting）"}


def build_text_generator(vocabulary, writer_ids, generate_batch, validate_prompt, device, *,
                         literal_fallback=False, whole_segment=False):
    writer_names = {str(index + 1): name for name, index in writer_ids.items()}

    def generate_text(text, *, writer=None, sampling=None):
        name = writer_names[writer] if writer is not None else None
        if whole_segment:
            items = [("segment", text.strip())]
        else:
            items = [(match.lastgroup, match.group()) for match in INPUT.finditer(text)]
        prompts = [(kind, label) for kind, label in items if kind not in LAYOUT_KINDS]
        if not prompts:
            raise ValueError("请输入要生成的文字。")
        for _, label in prompts:
            validate_prompt(label)
        sample = None
        if sampling and sampling["temperature"] > 0 and sampling["top_k"] > 1:
            generator = torch.Generator(device=device).manual_seed(sampling["seed"])
            sample = (sampling["temperature"], sampling["top_k"], generator)
        batches = prompts if sample else list(dict.fromkeys(prompts))
        generated = []
        for start in range(0, len(batches), 32):
            batch = batches[start:start + 32]
            streams = generate_batch([label for _, label in batch], name, sample)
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
                    if not literal_fallback or kind != "character":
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
        {"id": writer, "label": writer, "group": WRITER_GROUPS.get(name.split(":", 1)[0], "")}
        for writer, name in writer_names.items()
    ]
    ordered_writers = sorted(writer_ids, key=writer_ids.get)
    generate_text.writer_scope = sha256("\0".join(ordered_writers).encode("utf-8")).hexdigest()
    generate_text.sampling = True
    return generate_text
