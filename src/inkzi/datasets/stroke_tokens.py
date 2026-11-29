import argparse
import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .normalization import group
from .parquet import LABEL_COLUMNS, STROKES, coordinate_unit, decode_batch, parquet_paths, save_json, write_batches
from .sampling import training_batches
from .stroke_bpe import N_BASE, ROW_END, learn_merges, non_overlapping, packed_moves, validate_vocabulary


HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U0003134f]")
LATIN = re.compile(r"[A-Za-z]")


def merge_packed(sequence, merges):
    """Apply ranked merges by visiting positions where the left token was created."""
    dead = -2
    values = np.r_[sequence.astype(np.int16), np.int16(dead)]
    following = np.arange(1, len(values), dtype=np.int32)
    positions = {token: np.flatnonzero(values == token).astype(np.int32) for token in range(N_BASE)}
    empty = np.empty(0, dtype=np.int32)
    for left, right, merged in merges:
        candidates = positions.get(left, empty)
        if not len(candidates):
            continue
        neighbors = following[candidates]
        matches = candidates[(values[candidates] == left) & (values[neighbors] == right)]
        if not len(matches):
            continue
        if left == right and len(matches) > 1:
            matches = non_overlapping(matches, following[matches[:-1]] == matches[1:])
        consumed = following[matches]
        following[matches] = following[consumed]
        values[matches] = merged
        values[consumed] = dead
        positions[merged] = matches
    return values[values != dead]


def encode_table(table, unit, config, digest):
    points, _, strokes, offsets = decode_batch(table, unit)
    grid, merges = config["grid"], config["merges"]
    base, boundaries = packed_moves(points, strokes, offsets, grid)
    lengths = (np.diff(boundaries) - 1).astype(np.int32)
    encoded = merge_packed(base, merges)
    breaks = np.flatnonzero(encoded == ROW_END).astype(np.int32)
    boundaries = np.r_[np.int32(0), breaks - np.arange(len(lengths), dtype=np.int32)]
    tokens = pa.ListArray.from_arrays(boundaries, pa.array(encoded[encoded != ROW_END].astype(np.uint16)))
    result = table.drop(STROKES).append_column("base_count", pa.array(lengths))
    result = result.append_column("token_count", pa.array(np.diff(boundaries))).append_column("tokens", tokens)
    return result.replace_schema_metadata({"grid": str(grid), "merges": str(len(merges)), "codec_sha256": digest})


def require_normalized(parquet, path):
    if "norm_scale" not in parquet.schema_arrow.names:
        raise ValueError(f"Stroke BPE expects normalized coordinates: {path}")


def export_tokens(source, out, config, digest):
    with pq.ParquetFile(source) as input_file:
        require_normalized(input_file, source)
        unit = coordinate_unit(input_file)
        columns = [*LABEL_COLUMNS, *STROKES]
        if "collection" in input_file.schema_arrow.names:
            columns.append("collection")
        batches = input_file.iter_batches(batch_size=512, columns=columns)
        write_batches(out, (encode_table(pa.Table.from_batches([batch]), unit, config, digest) for batch in batches))
        return input_file.metadata.num_rows


def bpe_stratum(row):
    category = group(row)
    if category == "zh-line" and HAN.search(row["label"]) and LATIN.search(row["label"]):
        category = "mixed-line"
    return row["source"], category


def train_vocabulary(paths, steps_per_em, limit, min_count, sample_limit, budget, seed):
    if steps_per_em < 1 or budget < 1:
        raise ValueError("steps per em and the instruction budget must be positive")
    for path in paths:
        with pq.ParquetFile(path) as parquet:
            require_normalized(parquet, path)

    grid = 1 / steps_per_em
    candidates = defaultdict(list)
    for table, unit in training_batches(paths, bpe_stratum, sample_limit, seed):
        points, _, strokes, offsets = decode_batch(table, unit)
        packed, boundaries = packed_moves(points, strokes, offsets, grid)
        rows = table.select([name for name in table.column_names if name not in STROKES]).to_pylist()
        for row, start, end in zip(rows, boundaries[:-1], boundaries[1:]):
            candidates[bpe_stratum(row)].append(packed[start:end - 1].copy())

    rng = np.random.default_rng(seed)
    sequences, sources, strata = [], set(), {}
    for (source, category), examples in sorted(candidates.items()):
        used, count = 0, 0
        for index in rng.permutation(len(examples)):
            row = examples[index]
            if used + len(row) <= budget:
                sequences.append(row)
                used += len(row)
                count += 1
        if count:
            sources.add(source)
            strata[f"{source}/{category}"] = {"rows": count, "base_count": used}

    merges, encoded_count = learn_merges(sequences, limit, min_count)
    config = {"grid": grid, "steps_per_em": steps_per_em, "n_merges": len(merges), "merges": merges,
              "sources": sorted(sources)}
    report = {"split": "train", "seed": seed, "steps_per_em": steps_per_em, "merge_limit": limit,
              "min_count": min_count, "samples_per_stratum": sample_limit, "budget_per_stratum": budget,
              "strata": strata, "base_count": sum(stat["base_count"] for stat in strata.values()),
              "token_count": encoded_count, "n_merges": len(merges)}
    return config, report


def main():
    parser = argparse.ArgumentParser(description="Train or apply Inkzi's shared Stroke BPE vocabulary.")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="fit ranked merges on a stratified sample of training rows")
    encode = commands.add_parser("encode", help="export normalized rows as cached token sequences")
    for command in (train, encode):
        command.add_argument("inputs", nargs="+", type=Path, help="normalized Parquet files or directories")
        command.add_argument("--out", required=True, type=Path)
    train.add_argument("--steps-per-em", type=int, default=48)
    train.add_argument("--merges", type=int, default=1024)
    train.add_argument("--min-count", type=int, default=20)
    train.add_argument("--samples-per-stratum", type=int, default=256)
    train.add_argument("--budget-per-stratum", type=int, default=45000, help="maximum base instructions per stratum")
    train.add_argument("--seed", type=int, default=1729)
    encode.add_argument("--vocab", required=True, type=Path)
    args = parser.parse_args()
    try:
        paths = parquet_paths(args.inputs)
        if args.command == "train":
            config, report = train_vocabulary(paths, args.steps_per_em, args.merges, args.min_count,
                                              args.samples_per_stratum, args.budget_per_stratum, args.seed)
            save_json(args.out, config)
            save_json(args.out.with_suffix(".report.json"), report)
            print(f"Learned {config['n_merges']:,} merges from {report['base_count']:,} instructions into {args.out}")
        else:
            vocab = args.vocab.read_bytes()
            config = json.loads(vocab)
            validate_vocabulary(config)
            digest = sha256(vocab).hexdigest()
            outputs = [args.out / path.name for path in paths]
            if len(set(outputs)) != len(outputs) or set(paths).intersection(path.resolve() for path in outputs):
                raise ValueError("token export requires distinct output paths outside the input files")
            for path, out in zip(paths, outputs):
                count = export_tokens(path, out, config, digest)
                print(f"Encoded {count:,} records to {out}")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
