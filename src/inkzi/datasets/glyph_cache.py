"""Encode Make Me a Hanzi stroke medians with an archived direct-curve encoder."""

import argparse
import ctypes
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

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
    if config["format"] != "inkzi-direct-curve-v1" or (config["grid"], config["tolerance"]) != (96, 0.012):
        raise ValueError("the archived native encoder uses the 96-cell, 0.012 em curve configuration")
    shapes = np.array(config["curves"], dtype="<f8")
    moves = np.array(config["moves"], dtype="<i4")
    if shapes.shape != (96, 9, 2) or moves.shape != (640, 2):
        raise ValueError("the native encoder expects 96 shape templates and 640 move tokens")
    phrases = np.full((len(config["phrases"]), 4), -1, dtype="<i4")
    for i, phrase in enumerate(config["phrases"]):
        phrases[i, :len(phrase)] = phrase

    strokes = [stroke for glyph in glyphs for stroke in glyph]
    points = np.concatenate(strokes).astype(np.float32).astype("<f8")
    glyph_to_stroke = np.r_[0, np.cumsum([len(glyph) for glyph in glyphs])].astype("<i4")
    stroke_to_point = np.r_[0, np.cumsum([len(stroke) for stroke in strokes])].astype("<i4")
    capacity = 12 * np.diff(stroke_to_point[glyph_to_stroke]) + 2 * np.diff(glyph_to_stroke) + 4
    offset = np.r_[0, np.cumsum(capacity)].astype("<i4")
    ids = np.empty(offset[-1], dtype="<u2")
    lengths = np.empty(len(glyphs), dtype="<i4")

    dll_search = os.add_dll_directory(str(dll_dir.resolve())) if dll_dir else None
    try:
        dll = ctypes.CDLL(str(encoder.resolve()))
        pointer = ctypes.c_void_p
        dll.init.argtypes = [pointer, pointer, pointer, ctypes.c_int]
        dll.init.restype = None
        dll.encode.argtypes = [ctypes.c_int, pointer, pointer, pointer, pointer, pointer, pointer, ctypes.c_int]
        dll.encode.restype = ctypes.c_int
        dll.init(shapes.ctypes.data, moves.ctypes.data, phrases.ctypes.data, len(phrases))
        if dll.encode(len(glyphs), points.ctypes.data, glyph_to_stroke.ctypes.data, stroke_to_point.ctypes.data,
                      offset.ctypes.data, ids.ctypes.data, lengths.ctypes.data, 4):
            raise ValueError("glyph encoding exceeded the stream buffer")
    finally:
        if dll_search:
            dll_search.close()
    return ids, lengths, offset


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
