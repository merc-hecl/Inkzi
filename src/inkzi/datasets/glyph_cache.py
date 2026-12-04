"""Encode Make Me a Hanzi stroke medians with the direct-curve encoder."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from .curve_encoder import CurveEncoder
from .token_cache import Vocabulary


class GlyphCache:
    def __init__(self, path, vocabulary):
        raw = path.read_bytes()
        self.digest = sha256(raw).hexdigest()
        with np.load(BytesIO(raw), allow_pickle=False) as archive:
            self.metadata = json.loads(archive["metadata"].item())
            codepoints = archive["codepoints"]
            self.tokens = archive["tokens"]
            self.xy = archive["xy"]
            self.lengths = archive["lengths"]
        if self.metadata["format"] != "inkzi-glyph-cache-v1" or vocabulary.direct is None:
            raise ValueError("the glyph cache requires the direct-curve vocabulary")
        if self.metadata["codec_sha256"] != vocabulary.digest:
            raise ValueError("glyph cache and vocabulary fingerprints differ")
        self.index = np.zeros(0x110000, dtype=np.int32)
        self.index[codepoints] = np.arange(1, len(codepoints) + 1)
        self.max_tokens = self.tokens.shape[1]

    def batch(self, indices, device):
        length = int(self.lengths[indices].max())
        if not length:
            return None
        return (torch.as_tensor(self.tokens[indices, :length], dtype=torch.long, device=device),
                torch.as_tensor(self.xy[indices, :length], device=device))

    def labels(self, labels):
        return self.index[[ord(label) if len(label) == 1 else 0 for label in labels]]

    def for_labels(self, labels, device):
        return self.batch(self.labels(labels), device)

    def get(self, label):
        index = self.labels([label])[0]
        return self.tokens[index, :self.lengths[index]].tolist()


def read_glyphs(raw):
    glyphs = {}
    for line in raw.splitlines():
        entry = json.loads(line)
        if not entry["medians"] or not all(entry["medians"]):
            continue
        strokes = [np.asarray(stroke, dtype=np.float64) for stroke in entry["medians"]]
        origin = np.concatenate(strokes).min(axis=0)
        glyphs[ord(entry["character"])] = [(stroke - origin) * [1, -1] / 1024 for stroke in strokes]
    return glyphs


def encode_glyphs(glyphs, config, encoder, dll_dir):
    strokes = [stroke for glyph in glyphs for stroke in glyph]
    glyph_to_stroke = np.r_[0, np.cumsum([len(glyph) for glyph in glyphs])]
    stroke_to_point = np.r_[0, np.cumsum([len(stroke) for stroke in strokes])]
    return CurveEncoder(config, encoder, dll_dir).encode(np.concatenate(strokes), glyph_to_stroke, stroke_to_point)


def build(args):
    raw_graphics = args.graphics.read_bytes()
    raw_vocabulary = args.vocab.read_bytes()
    vocabulary = Vocabulary(raw_vocabulary)
    glyphs = read_glyphs(raw_graphics)
    codepoints = np.array(sorted(glyphs), dtype=np.int32)
    strokes = [glyphs[cp] for cp in codepoints]
    ids, lengths, offsets = encode_glyphs(strokes, json.loads(raw_vocabulary), args.encoder, args.dll_dir)
    tokens = np.full((len(codepoints) + 1, lengths.max()), vocabulary.pad, dtype=np.uint16)
    xy = np.zeros((*tokens.shape, 2), dtype=np.int16)
    max_endpoint_error = 0.0
    curve = vocabulary.direct
    for row, (cp, expected, length, offset) in enumerate(zip(codepoints, strokes, lengths, offsets), 1):
        stream = ids[offset:offset + length]
        decoded, valid = curve.strokes(stream)
        if not valid or len(decoded) != len(expected):
            raise ValueError(f"standard glyph {chr(cp)} did not round-trip")
        for before, after in zip(expected, decoded):
            error = np.linalg.norm(before[[0, -1]] - after[[0, -1]], axis=1).max()
            max_endpoint_error = max(max_endpoint_error, float(error))
        tokens[row, :length] = stream
        state, position = 0, np.zeros(2, dtype=np.int64)
        for i, token in enumerate(stream):
            position += curve.delta[state, token]
            state = curve.next[state, token]
            xy[row, i] = position
    if max_endpoint_error > np.sqrt(2) / (2 * curve.grid) + 1e-7:
        raise ValueError("decoded glyph endpoints exceed the coordinate quantization error")

    metadata = {"format": "inkzi-glyph-cache-v1", "source": "https://github.com/skishore/makemeahanzi",
                "revision": args.revision, "graphics_sha256": sha256(raw_graphics).hexdigest(),
                "codec_sha256": vocabulary.digest, "encoder_sha256": sha256(args.encoder.read_bytes()).hexdigest(),
                "coordinates": "whole-glyph left/bottom origin, y down, 1024 source units/em",
                "glyphs": len(codepoints), "token_length_median_p95_max": np.quantile(lengths, [0.5, 0.95, 1]).tolist(),
                "max_endpoint_error_em": max_endpoint_error}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.out.parent, suffix=".part", delete=False) as temporary:
        path = Path(temporary.name)
    try:
        with path.open("wb") as file:
            np.savez_compressed(file, metadata=json.dumps(metadata), codepoints=codepoints,
                                tokens=tokens, xy=xy, lengths=np.r_[0, lengths])
        os.replace(path, args.out)
    finally:
        path.unlink(missing_ok=True)
    print(json.dumps({**metadata, "cache_sha256": sha256(args.out.read_bytes()).hexdigest()}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Cache standard glyph medians with the fixed Inkzi curve vocabulary.")
    parser.add_argument("graphics", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--vocab", required=True, type=Path)
    parser.add_argument("--encoder", required=True, type=Path)
    parser.add_argument("--dll-dir", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
