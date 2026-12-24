"""Turn generated stroke tokens into the viewer's ordered writing items."""

from hashlib import sha256

import torch

from inkzi.datasets.direct_curve import CurveDecoder
from inkzi.inference import display_paths
from inkzi.rendering import INPUT, format_ink

LAYOUT_KINDS = {"break", "space"}
WRITER_GROUPS = {"casia": "中文（CASIA）", "deepwriting": "英文（DeepWriting）", "standard": "标准字形"}


def segment_with_spaces(line):
    label = line.strip()
    if not label:
        if line:
            yield "space", line
        return
    start = len(line) - len(line.lstrip())
    stop = start + len(label)
    if start:
        yield "space", line[:start]
    yield "segment", label
    if stop < len(line):
        yield "space", line[stop:]


def segment_items(text, limit):
    parts, length = [], 0
    for match in INPUT.finditer(text):
        kind, value = match.lastgroup, match.group()
        if kind == "break" or (kind == "space" and (len(value) > limit or value.strip(" "))):
            yield from segment_with_spaces("".join(parts))
            parts, length = [], 0
            yield kind, value
            continue
        for start in range(0, len(value), limit):
            part = value[start:start + limit]
            if length + len(part) > limit:
                yield from segment_with_spaces("".join(parts))
                parts, length = [], 0
            parts.append(part)
            length += len(part)
    yield from segment_with_spaces("".join(parts))


def split_unfinished_segment(label):
    middle = len(label) / 2
    boundaries = (match.end() for match in INPUT.finditer(label) if match.end() < len(label))
    cut = min(boundaries, key=lambda index: abs(index - middle), default=0)
    if not cut:
        return []
    return [*segment_with_spaces(label[:cut]), *segment_with_spaces(label[cut:])]


def layout_items(items, generated):
    def flatten(ink):
        for item in ink:
            if isinstance(item, list):
                yield from flatten(item)
            else:
                yield item

    written = iter(generated)
    result = []
    for kind, label in items:
        if kind in LAYOUT_KINDS:
            result.append({"kind": kind, "text": label})
        else:
            result.extend(flatten(next(written)))
    return result


def build_text_generator(vocabulary, writer_ids, generate_batch, validate_prompt, device, *,
                         literal_fallback=False, max_segment_length=None, streaming=False):
    writer_names = {str(index + 1): name for name, index in writer_ids.items()}

    def prepare_text(text, writer, sampling):
        name = writer_names[writer] if writer is not None else None
        if max_segment_length is not None:
            items = list(segment_items(text, max_segment_length))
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
        return items, prompts, name, sample

    def generate_text(text, *, writer=None, sampling=None):
        items, prompts, name, sample = prepare_text(text, writer, sampling)
        pending = []
        by_prompt = {}

        def queue(kind, label):
            key = kind, label
            if sample is None and key in by_prompt:
                return by_prompt[key]
            result = []
            pending.append((kind, label, result))
            if sample is None:
                by_prompt[key] = result
            return result

        generated = [queue(kind, label) for kind, label in prompts]
        start = 0
        while start < len(pending):
            batch = pending[start:start + 32]
            start += len(batch)
            streams = generate_batch([label for _, label, _ in batch], name, sample)
            for (kind, label, result), stream in zip(batch, streams, strict=True):
                try:
                    if vocabulary.eos not in stream:
                        if kind == "segment":
                            parts = split_unfinished_segment(label)
                            if parts:
                                # Queue shorter retries and keep their places in the original segment.
                                result.extend({"kind": part_kind, "text": part} if part_kind in LAYOUT_KINDS
                                              else queue(part_kind, part) for part_kind, part in parts)
                                continue
                        raise ValueError(f"「{label}」未生成完整笔迹。")
                    paths, valid = vocabulary.strokes(stream[:stream.index(vocabulary.eos)])
                    paths = [path for path in paths if len(path)]
                    if not valid or not paths:
                        raise ValueError(f"未能生成「{label}」的有效笔迹。")
                    item = format_ink(label, display_paths(vocabulary, paths), kind)
                except ValueError:
                    if not literal_fallback or kind != "character":
                        raise
                    item = {"kind": "literal", "text": label}
                result.append(item)
        return layout_items(items, generated)

    def stream_text(text, emit, *, writer=None, sampling=None):
        items, _, name, sample = prepare_text(text, writer, sampling)
        completed = {}

        def write_item(kind, label):
            if kind in LAYOUT_KINDS:
                emit({"type": "item", "item": {"kind": kind, "text": label}})
                return
            key = kind, label
            if key in completed:
                emit({"type": "item", "item": completed[key]})
                return

            decoder = CurveDecoder(vocabulary.direct)
            emit({"type": "start", "text": label, "fit": kind})

            def on_tokens(tokens):
                token, = tokens
                if token in (vocabulary.eos, vocabulary.pad):
                    return
                count = len(decoder.paths)
                last_length = len(decoder.paths[-1]) if count else 0
                decoder.push(token)
                if decoder.state is None:
                    raise ValueError(f"未能生成「{label}」的有效笔迹。")
                if vocabulary.direct.smooth and decoder.state == "up" and count:
                    path = decoder.points(decoder.paths[-1])
                    smooth, = display_paths(vocabulary, [path])
                    emit({"type": "points", "stroke": count - 1, "replace": True,
                          "points": smooth.round(5).tolist()})
                    return
                for stroke in range(max(0, count - 1), len(decoder.paths)):
                    start = last_length if stroke == count - 1 else 0
                    points = decoder.paths[stroke][start:]
                    if points:
                        emit({"type": "points", "stroke": stroke, "points": decoder.points(points).round(5).tolist()})

            sequence, = generate_batch([label], name, sample, on_tokens=on_tokens)
            if vocabulary.eos not in sequence:
                parts = split_unfinished_segment(label) if kind == "segment" else []
                if not parts:
                    raise ValueError(f"「{label}」未生成完整笔迹。")
                emit({"type": "discard"})
                for part_kind, part in parts:
                    write_item(part_kind, part)
                return

            paths, valid = decoder.strokes()
            if not valid:
                raise ValueError(f"未能生成「{label}」的有效笔迹。")
            item = format_ink(label, display_paths(vocabulary, paths), kind)
            if sample is None:
                completed[key] = item
            emit({"type": "item", "item": item})

        for kind, label in items:
            write_item(kind, label)

    generate_text.writers = [
        {"id": writer, "label": "Make Me a Hanzi" if name == "standard:make-me-a-hanzi" else writer, "group": WRITER_GROUPS.get(name.split(":", 1)[0], "")}
        for writer, name in writer_names.items()
    ]
    ordered_writers = sorted(writer_ids, key=writer_ids.get)
    generate_text.writer_scope = sha256("\0".join(ordered_writers).encode("utf-8")).hexdigest()
    generate_text.sampling = True
    if streaming:
        generate_text.stream = stream_text
    return generate_text
