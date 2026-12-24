import json
import re
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .anchor_codec import anchor_strokes, encode_anchors
from .direct_curve import DirectCurve, DirectionBPE, DisplacementBPE
from .polyline import GRID, RADIX, TOLERANCE, VECTOR_FIRST
from .stroke_bpe import DIRECTION_IDS, DOWN, N_BASE, UP, validate_vocabulary
from .stroke_tokens import HAN, LATIN

IGNORE = -100
LANGUAGES = ("Chinese", "English", "Mixed")
COLUMNS = ("id", "writer", "label", "split", "token_count", "tokens")


class Vocabulary:
    def __init__(self, data):
        config = json.loads(data)
        self.digest = sha256(data).hexdigest()
        self.polyline = config.get("format") == "inkzi-polyline-v1"
        codecs = {
            "inkzi-direct-curve-v1": DirectCurve,
            "inkzi-displacement-bpe-v1": DisplacementBPE,
            "inkzi-direction-bpe-v1": DirectionBPE,
        }
        codec = codecs.get(config.get("format"))
        self.direct = codec(config) if codec else None
        if self.direct is not None:
            self.pad, self.eos, self.bos = self.direct.pad, self.direct.eos, self.direct.bos
            self.size = self.bos + 1
            self.word, self.anchor_radix, self.grid = None, 0, 1 / self.direct.grid
            self.deltas = np.zeros((self.size, 2), dtype=np.int64)
            self.arc_lengths = np.zeros(self.size)
            return
        if self.polyline:
            vectors = np.asarray(config["vectors"], dtype=np.int64)
            self.pad = config["size"]
            if (config["grid_per_em"], config["tolerance_em"], config["radix"], config["down"], config["up"],
                config["x_first"], config["y_first"], config["vector_first"]) != (
                    GRID, TOLERANCE, RADIX, 0, 1, 2, 2 + RADIX, VECTOR_FIRST) or vectors.shape != (
                        self.pad - VECTOR_FIRST, 2):
                raise ValueError("invalid polyline dictionary")
            self.grid = 1 / GRID
            self.eos, self.bos, self.size = self.pad + 1, self.pad + 2, self.pad + 3
            self.word, self.anchor_radix = None, 0
            self.deltas = np.zeros((self.size, 2), dtype=np.int64)
            self.deltas[VECTOR_FIRST:self.pad] = vectors
            self.arc_lengths = np.linalg.norm(self.deltas, axis=1) * self.grid
            return
        validate_vocabulary(config)
        self.grid = config["grid"]
        self.pad = N_BASE + len(config["merges"])
        self.eos = self.pad + 1
        self.word = self.pad + 2
        self.bos = self.pad + 3
        self.size = self.bos + 1
        coordinates = config.get("coordinates", {})
        self.anchor_radix = coordinates.get("radix", 0)
        self.anchor_x_first = self.size
        self.anchor_y_first = self.size + self.anchor_radix
        if coordinates:
            self.size += 2 * self.anchor_radix
            if (self.anchor_radix not in (128, 256) or self.size > 65536
                    or config.get("vocab_size") != self.size
                    or coordinates.get("x_first") != self.anchor_x_first
                    or coordinates.get("y_first") != self.anchor_y_first
                    or coordinates.get("integer_encoding") != "zigzag"
                    or coordinates.get("digit_order") != "least-significant-first"
                    or config.get("reserved") != {"pad": self.pad, "eos": self.eos, "word": self.word, "bos": self.bos}):
                raise ValueError("invalid anchor vocabulary")
        self.base_codec_sha256 = config.get("base_codec_sha256")
        self.deltas = np.zeros((self.size, 2), dtype=np.int64)
        for x, y in np.argwhere(DIRECTION_IDS >= 0):
            self.deltas[DIRECTION_IDS[x, y]] = (x - 1, y - 1)
        self.instructions = [np.array([i], dtype=np.int16) for i in range(N_BASE)]
        for left, right, token in config["merges"]:
            self.deltas[token] = self.deltas[left] + self.deltas[right]
            self.instructions.append(np.concatenate((self.instructions[left], self.instructions[right])))
        if self.anchor_radix and any(DOWN in item or UP in item for item in self.instructions[N_BASE:]):
            raise ValueError("anchor encoding requires standalone pen-state tokens")
        base_lengths = np.linalg.norm(self.deltas[:N_BASE], axis=1) * self.grid
        self.arc_lengths = np.zeros(self.size, dtype=np.float32)
        self.arc_lengths[:self.pad] = [base_lengths[sequence].sum() for sequence in self.instructions]

    def anchors(self, tokens):
        if not self.anchor_radix:
            raise ValueError("this vocabulary does not define X/Y anchor tokens")
        packed, _, _ = encode_anchors(np.asarray(tokens)[None, :], self)
        return packed.astype(np.int64)

    def strokes(self, tokens, *, segmented=False):
        if self.direct is not None:
            return self.direct.strokes(tokens)
        if self.polyline:
            return self.polyline_strokes(tokens)
        if segmented and self.word in tokens:
            array = np.asarray(tokens)
            parts = np.split(array, np.flatnonzero(array == self.word))
            pieces = [self.strokes(part[1:] if index else part) for index, part in enumerate(parts)]
            strokes, x = [], 0.0
            for paths, _ in pieces:
                if paths:
                    points = np.concatenate(paths)
                    offset = np.array([x - points[:, 0].min(), 0])
                    strokes.extend(path + offset for path in paths)
                    x += np.ptp(points[:, 0]) + 0.15
            return strokes, all(valid for _, valid in pieces)
        if self.anchor_radix:
            return anchor_strokes(tokens, self)
        valid = all(0 <= token < self.pad for token in tokens)
        sequences = [self.instructions[token] for token in tokens if 0 <= token < self.pad]
        if not sequences:
            return [], False
        base = np.concatenate(sequences)
        points = np.cumsum(self.deltas[base], axis=0) * self.grid
        strokes, start = [], None
        for i, instruction in enumerate(base):
            if instruction == DOWN:
                valid &= start is None
                if start is not None:
                    strokes.append(points[start:i])
                start = i
            elif instruction == UP:
                valid &= start is not None
                if start is not None:
                    strokes.append(points[start:i])
                start = None
        if start is not None:
            strokes.append(points[start:])
            valid = False
        return strokes, bool(strokes) and valid

    def polyline_strokes(self, tokens):
        paths, path = [], None
        i = 0
        while i < len(tokens):
            t = int(tokens[i])
            if t == 1 and path is not None:
                paths.append(np.array(path) * self.grid)
                path = None
            elif VECTOR_FIRST <= t < self.pad and path is not None:
                path.append(path[-1] + self.deltas[t])
            elif 2 <= t < 2 + RADIX:
                pair = []
                for start in (2, 2 + RADIX):
                    value, place = 0, 1
                    while i < len(tokens) and start <= tokens[i] < start + RADIX and place < RADIX**5:
                        value += (int(tokens[i]) - start) * place
                        place *= RADIX
                        i += 1
                    if place == 1:
                        return paths, False
                    pair.append(value // 2 if value % 2 == 0 else -(value // 2) - 1)
                if path is None:
                    if i >= len(tokens) or tokens[i] != 0:
                        return paths, False
                    path = [np.array(pair)]
                else:
                    path.append(path[-1] + pair)
                    continue
            else:
                return paths, False
            i += 1
        if path is not None:
            paths.append(np.array(path) * self.grid)
            return paths, False
        return paths, bool(paths)


@dataclass(frozen=True)
class InkRow:
    id: str
    writer: str
    label: str
    split: str
    language: str
    tokens: np.ndarray

    @property
    def length(self):
        return len(self.tokens) + 1


def language_of(text):
    if HAN.search(text):
        return "Mixed" if LATIN.search(text) else "Chinese"
    return "English" if LATIN.search(text) else "Other"


def sample_indices(indices, lengths, count, rng):
    """Sample across the observed length range, including its long tail."""
    if len(indices) < count:
        raise ValueError(f"requested {count} rows, with only {len(indices)} eligible")
    if not count:
        return []
    order = sorted(indices, key=lengths.__getitem__)
    return [int(rng.choice(bucket)) for bucket in np.array_split(order, count)]


def load_rows(paths, vocabulary, split, max_strokes, max_text, seed, quotas=None, *, level=None):
    tables = []
    for path in map(Path, paths):
        schema = pq.read_schema(path)
        if (schema.metadata or {}).get(b"codec_sha256") != vocabulary.digest.encode():
            raise ValueError(f"cache vocabulary fingerprint mismatch: {path}")
        filters = [("split", "=", split), ("token_count", "<", max_strokes)]
        if level is not None:
            if "level" not in schema.names:
                raise ValueError(f"cache has no sample level: {path}")
            filters.append(("level", "=", level))
        tables.append(pq.read_table(path, columns=list(COLUMNS), filters=filters))
    table = pa.concat_tables(tables)
    labels = table["label"].to_pylist()
    codes = [language_of(label) for label in labels]
    lengths = table["token_count"].to_numpy()
    eligible = [i for i, label in enumerate(labels) if label and len(label.encode()) <= max_text and lengths[i] > 0]
    if level == "word":
        eligible = [i for i in eligible if re.fullmatch(r"[A-Za-z]+", labels[i])]
    if quotas is not None:
        rng = np.random.default_rng(seed)
        grouped = {kind: [i for i in eligible if codes[i] == kind] for kind in quotas}
        eligible = [i for kind, count in quotas.items() for i in sample_indices(grouped[kind], lengths, count, rng)]
    if not eligible:
        raise ValueError(f"no usable {split} data found")

    picked = table.take(eligible)
    rows = []
    for i, (sample_id, writer, label, split_name) in enumerate(zip(*(picked[c].to_pylist() for c in COLUMNS[:4]))):
        tokens = picked["tokens"][i].values.to_numpy().astype(np.int64)
        if len(tokens) != lengths[eligible[i]] or tokens.min() < 0 or tokens.max() >= vocabulary.pad:
            raise ValueError(f"invalid cached stroke tokens for {sample_id}")
        rows.append(InkRow(sample_id, writer, label, split_name, codes[eligible[i]], tokens))
    if any(count > 1 for count in Counter(row.id for row in rows).values()):
        raise ValueError("the selected cache rows contain duplicate sample IDs")
    return rows


def text_tensor(rows, device):
    byte_text = [row.label.encode("utf-8") for row in rows]
    text = np.zeros((len(rows), max(map(len, byte_text)) + 1), dtype=np.int64)
    for dst, value in zip(text, byte_text):
        dst[:len(value)] = np.frombuffer(value, dtype=np.uint8).astype(np.int64) + 1
        dst[len(value)] = 257
    return torch.from_numpy(text).to(device)


def model_batch(rows, vocabulary, device):
    width = max(row.length for row in rows)
    inputs = np.full((len(rows), width), vocabulary.pad, dtype=np.int64)
    targets = np.full((len(rows), width), IGNORE, dtype=np.int64)
    inputs[:, 0] = vocabulary.bos
    for i, row in enumerate(rows):
        inputs[i, 1:row.length] = row.tokens
        targets[i, :row.length - 1] = row.tokens
        targets[i, row.length - 1] = vocabulary.eos
    return torch.from_numpy(inputs).to(device), text_tensor(rows, device), torch.from_numpy(targets).to(device)


def batches(rows, row_limit, token_budget, rng=None):
    order = list(rows) if rng is None else [rows[i] for i in rng.permutation(len(rows))]
    result, batch = [], []
    for row in sorted(order, key=lambda item: item.length):
        if row.length > token_budget:
            raise ValueError(f"sample {row.id} exceeds the batch token budget")
        if batch and (len(batch) >= row_limit or row.length * (len(batch) + 1) > token_budget):
            result.append(batch)
            batch = []
        batch.append(row)
    if batch:
        result.append(batch)
    return result if rng is None else [result[i] for i in rng.permutation(len(result))]
