"""Codepoint prompts and ordered IDS trees for the handwriting model."""

import argparse
from functools import cache
from io import BytesIO
import json
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import torch

from .parquet import save_json
from .token_cache import Vocabulary
from .unit_cache import ATOMIC, OTHER_CHARACTER, UnitCache, han_codepoints


TEXT_PAD = 0
TEXT_EOS = 257
ASCII_WORD = re.compile(r"[A-Za-z]+")
ARITY = dict.fromkeys("⿰⿱⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽㇯", 2) | dict.fromkeys("⿲⿳", 3) | dict.fromkeys("⿾⿿", 1)
UNKNOWN = frozenset("？?")


class TextVocabulary:
    def __init__(self, codepoints):
        self.codepoints = np.asarray(codepoints, dtype=np.int32)
        if not len(self.codepoints) or not np.all(np.diff(self.codepoints) > 0):
            raise ValueError("text conditions require sorted, unique training codepoints")
        ids = np.arange(1, len(self.codepoints) + 1, dtype=np.int64)
        ids += ids >= TEXT_EOS
        self.size = int(max(TEXT_EOS, ids[-1]) + 1)
        self.lookup = dict(zip(self.codepoints.tolist(), ids.tolist(), strict=True))

    def encode(self, label):
        if not label:
            raise ValueError("请输入要生成的文字。")
        result = []
        for char in label:
            token = self.lookup.get(ord(char))
            if token is None:
                raise ValueError(f"「{char}」超出当前模型的词表。")
            result.append(token)
        return result

    def batch(self, labels, device):
        encoded = [self.encode(label) for label in labels]
        text = np.zeros((len(labels), max(map(len, encoded)) + 1), dtype=np.int64)
        for row, ids in zip(text, encoded, strict=True):
            row[:len(ids)] = ids
            row[len(ids)] = TEXT_EOS
        return torch.from_numpy(text).to(device)


def remap_training_text(cache):
    """Use the existing batch packer with zero-based codepoint IDs in its payload."""
    rows = cache.rows.copy()
    categories = rows["kind"]
    if not cache.manifest.get("atomic_only") or not np.isin(categories, ATOMIC).all():
        raise ValueError("training expects an atomic cache of single characters and words")
    han = categories == 0
    words = categories == 1
    other = categories == OTHER_CHARACTER
    han_unique, han_inverse = np.unique(han_codepoints(cache, rows[han]), return_inverse=True)

    def labels_at(mask):
        for offset, length in zip(rows["text"][mask], rows["bytes"][mask], strict=True):
            start = int(offset)
            yield bytes(cache.text[start:start + int(length)]).decode("utf-8")

    other_points = np.fromiter(map(ord, labels_at(other)), dtype=np.int32)
    word_labels = list(labels_at(words))
    if not word_labels or any(not word or any(char.isspace() for char in word) for word in word_labels):
        raise ValueError("training requires nonempty single-word labels")
    word_points = np.fromiter((ord(char) for word in word_labels for char in word), dtype=np.int32)
    text_vocab = TextVocabulary(np.union1d(han_unique, np.union1d(other_points, word_points)))
    if text_vocab.size > 65536:
        raise ValueError("training codepoint IDs exceed the cache payload width")
    word_ids = [text_vocab.encode(word) for word in word_labels]
    rows["bytes"][~words] = 1
    rows["bytes"][words] = [len(ids) for ids in word_ids]
    ends = np.cumsum(rows["bytes"], dtype=np.uint64)
    rows["text"] = ends - rows["bytes"]
    payload = np.empty(int(ends[-1]), dtype=np.uint16)
    han_ids = np.array([text_vocab.lookup[int(cp)] for cp in han_unique], dtype=np.uint16)
    payload[rows["text"][han]] = han_ids[han_inverse] - 1
    payload[rows["text"][other]] = np.fromiter((text_vocab.lookup[int(cp)] - 1 for cp in other_points), dtype=np.uint16)
    for start, ids in zip(rows["text"][words], word_ids, strict=True):
        payload[int(start):int(start) + len(ids)] = np.asarray(ids, dtype=np.uint16) - 1
    return SimpleNamespace(rows=rows, ink=cache.ink, text=payload, manifest=cache.manifest), text_vocab, han_unique


def parse_ids(description):
    if not description or description[0] not in ARITY or any(symbol in UNKNOWN for symbol in description):
        return None
    symbols = iter(description)

    def subtree():
        symbol = next(symbols)
        return symbol, tuple(subtree() for _ in range(ARITY.get(symbol, 0)))

    try:
        tree = subtree()
    except (RuntimeError, StopIteration):
        return None
    return tree if next(symbols, None) is None else None


def build_conditions(text_vocab, han_points, dictionary_path):
    parsed = {}
    with dictionary_path.open(encoding="utf-8") as source:
        for line in source:
            entry = json.loads(line)
            tree = parse_ids(entry.get("decomposition"))
            if tree:
                parsed[entry["character"]] = tree

    @cache
    def expand(tree, ancestors):
        symbol, children = tree
        if children:
            return symbol, tuple(expand(child, ancestors) for child in children)
        if symbol in parsed and symbol not in ancestors:
            return expand(parsed[symbol], ancestors | {symbol})
        return tree

    nodes = [("", ())]
    heights = [0]
    index = {nodes[0]: 0}

    @cache
    def intern(tree):
        symbol, children = tree
        key = symbol, tuple(intern(child) for child in children)
        if key not in index:
            index[key] = len(nodes)
            nodes.append(key)
            heights.append(1 + max(heights[child] for child in key[1]) if children else 0)
        return index[key]

    roots = np.zeros(text_vocab.size, dtype=np.int64)
    for cp in han_points:
        label = chr(int(cp))
        if label in parsed:
            roots[text_vocab.lookup[int(cp)]] = intern(expand(parsed[label], frozenset({label})))
    order = sorted(range(len(nodes)), key=heights.__getitem__)
    rank = np.empty(len(nodes), dtype=np.int64)
    rank[order] = np.arange(len(nodes))
    symbol_ids = {symbol: i for i, symbol in enumerate(sorted({symbol for symbol, _ in nodes}))}
    return {
        "codepoints": text_vocab.codepoints,
        "roots": rank[roots],
        "symbols": np.asarray([symbol_ids[nodes[i][0]] for i in order], dtype=np.int64),
        "children": np.asarray([[rank[child] for child in nodes[i][1]] + [0] * (3 - len(nodes[i][1]))
                                for i in order], dtype=np.int64),
        "level_ends": np.cumsum(np.bincount(heights)),
    }


def load_conditions(raw):
    with np.load(BytesIO(raw), allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def main():
    parser = argparse.ArgumentParser(description="Build the training text vocabulary and compiled Han IDS conditions.")
    parser.add_argument("--cache", required=True, type=Path, help="Packed single-unit training cache")
    parser.add_argument("--vocab", required=True, type=Path, help="Direct-curve vocabulary used by the cache")
    parser.add_argument("--ids", required=True, type=Path, help="Make Me a Hanzi dictionary.txt")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    units = UnitCache(args.cache, Vocabulary(args.vocab.read_bytes()))
    _, text_vocab, han = remap_training_text(units)
    forest = build_conditions(text_vocab, han, args.ids)
    args.out.mkdir(parents=True, exist_ok=True)
    buffer = BytesIO()
    np.savez_compressed(buffer, **forest)
    (args.out / "text-conditions.npz").write_bytes(buffer.getvalue())
    save_json(args.out / "text-vocab.json", {
        "format": "inkzi-text-codepoints-v1",
        "codepoints": text_vocab.codepoints.tolist(),
        "size": text_vocab.size,
        "pad": TEXT_PAD,
        "eos": TEXT_EOS,
        "han": len(han),
        "han_with_ids": int(np.count_nonzero(forest["roots"])),
    })
    print(f"{len(text_vocab.codepoints):,} codepoints, {np.count_nonzero(forest['roots']):,} Han IDS roots")


if __name__ == "__main__":
    main()
