import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .parquet import parquet_paths, save_json
from .token_cache import InkRow, Vocabulary, language_of


KINDS = ("Chinese character", "English word", "Chinese phrase", "English phrase", "Mixed phrase", "Other character")
OTHER_CHARACTER = 5
ATOMIC = (0, 1, OTHER_CHARACTER)
SCRIPT_UNIT = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*|[\u3400-\u9fff]")
CHAR_PATTERN = r"^\p{Han}$"
WORD_PATTERN = r"^[A-Za-z]+(?:['’\-][A-Za-z]+)*$"
ROW = np.dtype([("ink", "<u8"), ("text", "<u8"), ("strokes", "<u2"), ("bytes", "u1"),
                ("writer", "<u2"), ("kind", "u1")])


def unit_kind(level, label):
    if level == "character":
        return 0 if len(label) == 1 and language_of(label) == "Chinese" else None
    if level == "word":
        return 1 if re.fullmatch(WORD_PATTERN, label) else None
    if level == "line":
        language = language_of(label)
        units = len(SCRIPT_UNIT.findall(label))
        upper = 8 if language == "English" else 12
        if 2 <= units <= upper:
            return {"Chinese": 2, "English": 3, "Mixed": 4}.get(language)
    return None


def atomic_label_mask(labels, level):
    nonspace = pc.match_substring_regex(labels, r"^[^\s\p{Z}]+$")
    if level == "character":
        return pc.and_(nonspace, pc.equal(pc.utf8_length(labels), 1))
    return nonspace


def select_batch(batch, level, max_strokes, max_text, *, all_units=False):
    labels = batch["label"]
    sizes = pc.binary_length(labels)
    ink = batch["token_count"]
    eligible = pc.and_(pc.and_(pc.greater(ink, 0), pc.less(ink, max_strokes)),
                       pc.and_(pc.greater(sizes, 0), pc.less_equal(sizes, max_text)))
    if level in ("character", "word"):
        if all_units:
            selected = batch.filter(pc.and_(eligible, atomic_label_mask(labels, level)))
            if level == "character":
                han = pc.match_substring_regex(selected["label"], CHAR_PATTERN).to_numpy(zero_copy_only=False)
                return selected, np.where(han, 0, OTHER_CHARACTER).astype(np.uint8)
            return selected, np.full(len(selected), 1, dtype=np.uint8)
        kind = 0 if level == "character" else 1
        selected = batch.filter(pc.and_(eligible, pc.match_substring_regex(labels, CHAR_PATTERN if kind == 0 else WORD_PATTERN)))
        return selected, np.full(len(selected), kind, dtype=np.uint8)
    selected = batch.filter(eligible)
    kinds = np.array([(-1 if (kind := unit_kind(level, label)) is None else kind)
                      for label in selected["label"].to_pylist()], dtype=np.int8)
    keep = kinds >= 0
    return selected.filter(pa.array(keep)), kinds[keep]


def build_unit_cache(paths, vocab_path, out, max_strokes, max_text, *, all_units=False):
    vocabulary = Vocabulary(vocab_path.read_bytes())
    sources = []
    writer_ids = {}
    writers_by_split = {split: set() for split in ("train", "val", "test")}
    counts, tokens = Counter(), Counter()
    ink_offset, text_offset = 0, 0
    out.mkdir(parents=True, exist_ok=False)
    with (out / "ink.bin").open("wb") as ink_file, (out / "text.bin").open("wb") as text_file, (
            out / "rows.bin").open("wb") as row_file:
        for path in paths:
            parquet = pq.ParquetFile(path)
            if (parquet.schema_arrow.metadata or {}).get(b"codec_sha256") != vocabulary.digest.encode():
                raise ValueError(f"cache vocabulary fingerprint mismatch: {path}")
            metadata = pq.read_table(path, columns=["level", "split", "writer"])
            levels = pc.unique(metadata["level"]).to_pylist()
            for split, writers in writers_by_split.items():
                writers.update(pc.unique(metadata.filter(pc.equal(metadata["split"], split))["writer"]).to_pylist())
            del metadata
            dataset = ds.dataset(path, format="parquet")
            for level in levels:
                scan = dataset.scanner(
                    columns=["label", "writer", "token_count", "tokens"],
                    filter=(pc.field("split") == "train") & (pc.field("level") == level),
                    batch_size=32768,
                )
                for batch in scan.to_batches():
                    selected, kinds = select_batch(batch, level, max_strokes, max_text, all_units=all_units)
                    if not len(selected):
                        continue
                    labels = selected["label"]
                    starts = np.frombuffer(labels.buffers()[1], dtype="<i4", count=len(labels) + 1,
                                           offset=labels.offset * 4)
                    text = memoryview(labels.buffers()[2])[int(starts[0]):int(starts[-1])]
                    strokes = selected["token_count"].to_numpy()
                    ink = selected["tokens"].flatten().to_numpy()
                    if len(ink) != strokes.sum() or ink.max() >= vocabulary.pad:
                        raise ValueError(f"invalid encoded strokes: {path}")
                    rows = np.zeros(len(selected), dtype=ROW)
                    rows["ink"] = ink_offset + np.r_[0, np.cumsum(strokes[:-1], dtype=np.int64)]
                    rows["text"] = text_offset + (starts[:-1] - starts[0])
                    rows["strokes"] = strokes
                    rows["bytes"] = np.diff(starts)
                    rows["kind"] = kinds
                    rows["writer"] = [writer_ids.setdefault(w, len(writer_ids)) for w in selected["writer"].to_pylist()]
                    rows.tofile(row_file)
                    ink.astype("<u2", copy=False).tofile(ink_file)
                    text_file.write(text)
                    ink_offset += len(ink)
                    text_offset += len(text)
                    for kind in np.unique(kinds):
                        counts[KINDS[kind]] += int((kinds == kind).sum())
                        tokens[KINDS[kind]] += int(strokes[kinds == kind].sum())
            sources.append(str(path.resolve()))
            print(path.name, dict(counts), flush=True)
    if writers_by_split["train"] & (writers_by_split["val"] | writers_by_split["test"]):
        raise ValueError("training has writers in common with a held-out split")
    save_json(out / "manifest.json", {"codec_sha256": vocabulary.digest, "inputs": sources, "counts": dict(counts),
                                     "stroke_tokens": dict(tokens), "train_writers": sorted(writer_ids),
                                     "writer_id_to_name": list(writer_ids),
                                     "max_strokes": max_strokes, "max_text": max_text,
                                     **({"atomic_only": True} if vocabulary.polyline or vocabulary.direct else {}),
                                     **({"all_units": True} if all_units else {})})


class UnitCache:
    def __init__(self, directory, vocabulary):
        self.manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["codec_sha256"] != vocabulary.digest:
            raise ValueError("unit cache vocabulary fingerprint mismatch")
        self.vocabulary = vocabulary
        self.rows = np.memmap(directory / "rows.bin", dtype=ROW, mode="r")
        self.ink = np.memmap(directory / "ink.bin", dtype="<u2", mode="r")
        self.text = np.memmap(directory / "text.bin", dtype=np.uint8, mode="r")


def han_codepoints(cache, rows):
    if not len(rows) or not np.isin(rows["bytes"], (3, 4)).all():
        raise ValueError("character lookup requires UTF-8 Han character rows")
    start = rows["text"].astype(np.int64)
    a, b, c = (cache.text[start + i].astype(np.int32) for i in range(3))
    d = cache.text[np.minimum(start + 3, len(cache.text) - 1)].astype(np.int32)
    three = ((a & 15) << 12) | ((b & 63) << 6) | (c & 63)
    four = ((a & 7) << 18) | ((b & 63) << 12) | ((c & 63) << 6) | (d & 63)
    return np.where(rows["bytes"] == 3, three, four)


def validation_units(cache, split, seed, atom_count=192, phrase_count=64, *, sample_ids=None):
    groups = [[] for _ in KINDS]
    rng = np.random.default_rng(seed)
    manifest = cache.manifest
    seen = set(manifest["train_writers"])
    atomic_only = manifest.get("atomic_only", False)
    all_units = manifest.get("all_units", False)
    excluded = manifest.get("excluded_characters", ()) if split == "val" else ()
    if sample_ids is not None and not atomic_only:
        raise ValueError("fixed held-out IDs are supported on character and word caches")
    for path in manifest["inputs"]:
        dataset = ds.dataset(path, format="parquet")
        if atomic_only and (dataset.schema.metadata or {}).get(b"codec_sha256") != manifest.get(
                "base_codec_sha256", manifest["codec_sha256"]).encode():
            raise ValueError(f"held-out rows use a different base vocabulary: {path}")
        if atomic_only:
            levels = ("character", "word")
        else:
            metadata = dataset.to_table(columns=["level"], filter=pc.field("split") == split)
            levels = pc.unique(metadata["level"]).to_pylist()
        for level in levels:
            include = (pc.field("split") == split) & (pc.field("level") == level)
            if level == "character" and excluded:
                include &= ~pc.field("label").isin(excluded)
            size = atom_count
            if sample_ids is not None:
                if level == "character":
                    sampled_kinds = (0, OTHER_CHARACTER) if all_units else (0,)
                else:
                    sampled_kinds = (1,)
                ids = [sample for kind in sampled_kinds for sample in sample_ids.get(KINDS[kind], ())]
                if not ids:
                    continue
                include &= pc.field("id").isin(list(ids))
                size = len(ids)
            scanner = dataset.scanner(
                filter=include,
                columns=["id", "label", "writer", "token_count", "tokens"], batch_size=16384,
            )
            for batch in scanner.to_batches():
                selected, kinds = select_batch(batch, level, manifest.get("source_max_strokes", manifest["max_strokes"]),
                                               manifest["max_text"], all_units=all_units)
                priorities = rng.random(len(selected))
                for kind in np.unique(kinds):
                    limit = size if kind in ATOMIC else phrase_count
                    if not limit:
                        continue
                    indices = np.flatnonzero(kinds == kind)
                    candidates = groups[kind]
                    boundary = candidates[-1][0] if len(candidates) >= limit else 1
                    indices = indices[priorities[indices] < boundary]
                    for index in indices[priorities[indices].argsort()[:limit]]:
                        index = int(index)
                        writer = selected["writer"][index].as_py()
                        if writer in seen:
                            raise ValueError(f"{split} writer also occurs in training: {writer}")
                        label = selected["label"][index].as_py()
                        tokens = selected["tokens"][index].values.to_numpy().astype(np.int64)
                        if cache.vocabulary.anchor_radix:
                            tokens = cache.vocabulary.anchors(tokens)
                            if len(tokens) >= manifest["max_strokes"]:
                                raise ValueError(f"{split} anchor sequence exceeds the context limit")
                        row = InkRow(selected["id"][index].as_py(), writer, label, split, language_of(label),
                                     tokens)
                        candidates.append((priorities[index], row))
                    groups[kind] = sorted(candidates, key=lambda item: item[0])[:limit]
    result = {key: [row for _, row in rows] for key, rows in zip(KINDS, groups) if rows}
    if sample_ids is not None and {key: {row.id for row in rows} for key, rows in result.items()} != sample_ids:
        raise ValueError("the requested held-out examples did not all match")
    return result


def main():
    parser = argparse.ArgumentParser(description="Pack encoded single characters, words and recorded short phrases for joint training.")
    parser.add_argument("inputs", nargs="+", type=Path, help="Encoded Parquet files or directories")
    parser.add_argument("--vocab", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-strokes", type=int, default=768)
    parser.add_argument("--max-text", type=int, default=96)
    parser.add_argument("--all-units", action="store_true", help="Include independent letters, digits and symbols")
    args = parser.parse_args()
    if not 2 <= args.max_strokes <= 65535 or not 1 <= args.max_text <= 255:
        parser.error("stroke or text length is outside the cache format range")
    paths = [path for source in args.inputs for path in (parquet_paths([source]) if source.is_dir() else [source])]
    build_unit_cache(paths, args.vocab, args.out, args.max_strokes, args.max_text, all_units=args.all_units)


if __name__ == "__main__":
    main()
