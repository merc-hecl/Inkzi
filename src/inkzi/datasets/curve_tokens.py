"""Fit the shared direct-curve vocabulary and encode atomic training samples."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from .curve_encoder import BASE_TOKENS, GRID, MAX_PHRASES, TOLERANCE, CurveEncoder, build_encoder
from .parquet import LABEL_COLUMNS, STROKES, coordinate_unit, decode_batch, parquet_paths, save_json, write_batches
from .sampling import training_batches
from .text_conditions import ASCII_WORD
from .unit_cache import CHAR_PATTERN, unit_kind


SPANS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96)
KNOTS = np.linspace(0, 1, 9)


def stratum(row):
    kind = unit_kind(row["level"], row["label"])
    if kind == 0 or (kind == 1 and ASCII_WORD.fullmatch(row["label"])):
        return kind
    return None


def require_normalized(parquet, path):
    if "norm_scale" not in parquet.schema_arrow.names:
        raise ValueError(f"curve encoding requires normalized coordinates: {path}")


def sample_windows(points, rng, moves):
    points = points[np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]].astype(float)
    if len(points) < 2:
        return []
    arc = np.r_[0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    lengths = np.minimum(rng.choice(SPANS, min(12, len(points) + 1)), len(points) - 1)
    starts = rng.integers(0, len(points) - lengths)
    ends = starts + lengths
    positions = arc[starts, None] + (arc[ends] - arc[starts])[:, None] * KNOTS
    sampled = np.stack([np.interp(positions, arc, axis) for axis in points.T], axis=-1)
    grid = np.rint(points * GRID).astype(int)
    moves.update(map(tuple, grid[ends] - grid[starts]))
    chord = points[ends] - points[starts]
    distance = np.linalg.norm(chord, axis=1)
    keep = (distance > .025) & (arc[ends] - arc[starts] < distance * 3.5)
    if not keep.any():
        return []
    direction = chord[keep] / distance[keep, None]
    perpendicular = np.stack([-direction[:, 1], direction[:, 0]], axis=-1)
    residual = (sampled[keep] - points[starts[keep], None]) / distance[keep, None, None]
    curves = np.stack([(residual * direction[:, None]).sum(-1) - KNOTS,
                       (residual * perpendicular[:, None]).sum(-1)], axis=-1)
    return curves[np.linalg.norm(curves, axis=2).max(1) > .035]


def cluster_curves(windows, rng, device):
    each = min(40000, *map(len, windows))
    if each * 2 < 96:
        raise ValueError("not enough curve windows in both languages; sample more training rows")
    balanced = np.concatenate([np.asarray(group)[rng.choice(len(group), each, replace=False)] for group in windows])
    features = torch.from_numpy(balanced[:, 1:-1].reshape(len(balanced), -1).astype(np.float32)).to(device)
    centers = features[rng.choice(len(features), 96, replace=False)].clone()
    for _ in range(32):
        labels = torch.cat([torch.cdist(chunk, centers).argmin(1) for chunk in features.split(2048)])
        sums = torch.zeros_like(centers).index_add_(0, labels, features)
        counts = torch.bincount(labels, minlength=96)[:, None]
        centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
    curves = np.zeros((96, len(KNOTS), 2))
    curves[:, 1:-1] = centers.cpu().numpy().reshape(96, len(KNOTS) - 2, 2)
    return curves.round(6).tolist(), each


def fit(paths, args):
    for path in paths:
        with pq.ParquetFile(path) as parquet:
            require_normalized(parquet, path)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    windows = [[], []]
    moves = [Counter(), Counter()]
    selected = [[], []]
    samples = []
    for table, unit in training_batches(paths, stratum, args.samples_per_language, args.seed):
        points, _, rows, strokes = decode_batch(table, unit)
        samples.append((points, rows, strokes))
        for row, item in enumerate(table.select(["id", "level", "label"]).to_pylist()):
            kind = stratum(item)
            selected[kind].append(item["id"])
            for index in range(rows[row], rows[row + 1]):
                windows[kind].extend(sample_windows(points[strokes[index]:strokes[index + 1]], rng, moves[kind]))
    curves, each = cluster_curves(windows, rng, device)
    totals = [count.total() for count in moves]
    ranked = sorted(set(moves[0]) | set(moves[1]), key=lambda item: (
        -sum(count[item] / total for count, total in zip(moves, totals, strict=True)), item,
    ))
    if len(ranked) < 640:
        raise ValueError("need at least 640 distinct movements; sample more training rows")
    config = {
        "format": "inkzi-direct-curve-v1", "grid": GRID, "spans": SPANS, "knots": len(KNOTS),
        "curves": curves, "moves": np.asarray(ranked[:640], dtype=np.int64).tolist(), "phrases": [],
        "tolerance": TOLERANCE, "shape_train_windows_each": each,
    }
    encoder = CurveEncoder(config, args.encoder, args.dll_dir, args.threads)
    phrases = Counter()
    for points, rows, strokes in samples:
        tokens, lengths, offsets = encoder.encode(points, rows, strokes)
        for length, offset in zip(lengths, offsets[:-1], strict=True):
            stream = tokens[offset:offset + length].tolist()
            for width in (2, 3, 4):
                phrases.update(zip(*(stream[i:] for i in range(width))))
    best = sorted(phrases, key=lambda phrase: (-(len(phrase) - 1) * phrases[phrase], phrase))
    config["phrases"] = [list(phrase) for phrase in best[:MAX_PHRASES]]
    save_json(args.out, config)
    save_json(args.out.with_suffix(".fit.json"), {
        "inputs": [str(path) for path in paths], "seed": args.seed, "training_sample_ids": selected,
        "sample_limit_per_language": args.samples_per_language, "shape_windows_per_language": each,
        "encoder_sha256": sha256(args.encoder.read_bytes()).hexdigest(),
    })
    print(f"{args.out}: {len(selected[0]):,} Han, {len(selected[1]):,} English, "
          f"{BASE_TOKENS + len(config['phrases']):,} curve tokens before controls")


def encoded_batches(path, encoder, fingerprint, batch_size):
    with pq.ParquetFile(path) as parquet:
        require_normalized(parquet, path)
        unit = coordinate_unit(parquet)
        for batch in parquet.iter_batches(batch_size=batch_size, columns=[*LABEL_COLUMNS, *STROKES]):
            labels = batch["label"]
            characters = pc.and_(pc.equal(batch["level"], "character"), pc.match_substring_regex(labels, CHAR_PATTERN))
            words = pc.and_(pc.equal(batch["level"], "word"), pc.match_substring_regex(labels, r"^[A-Za-z]+$"))
            selected = batch.filter(pc.or_(characters, words))
            if not len(selected):
                continue
            table = pa.Table.from_batches([selected])
            points, _, rows, strokes = decode_batch(table, unit)
            tokens, lengths, offsets = encoder.encode(points, rows, strokes)
            starts = np.r_[0, np.cumsum(lengths)]
            take = np.repeat(offsets[:-1] - starts[:-1], lengths) + np.arange(starts[-1])
            ink = pa.ListArray.from_arrays(pa.array(starts.astype(np.int32)), pa.array(tokens[take]))
            yield (table.select(LABEL_COLUMNS).append_column("token_count", pa.array(lengths))
                   .append_column("tokens", ink).replace_schema_metadata({"codec_sha256": fingerprint}))


def encode(paths, args):
    if len({path.name for path in paths}) != len(paths):
        raise ValueError("curve input files must have distinct basenames")
    vocabulary = args.vocab.read_bytes()
    fingerprint = sha256(vocabulary).hexdigest()
    encoder = CurveEncoder(json.loads(vocabulary), args.encoder, args.dll_dir, args.threads)
    exported = 0
    for path in paths:
        destination = args.out / path.name
        if destination.resolve() == path:
            raise ValueError("the encoded output must differ from the normalized input")
        batches = encoded_batches(path, encoder, fingerprint, args.batch_size)
        first = next(batches, None)
        if first is None:
            print(f"{path.name}: no eligible single Han characters or ASCII words")
            continue
        write_batches(destination, chain((first,), batches))
        count = pq.ParquetFile(destination).metadata.num_rows
        print(f"{destination}: {count:,} rows")
        exported += count
    if not exported:
        raise ValueError("no eligible atomic trajectories in the selected inputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Build the native curve encoder with a C++ compiler")
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--cxx", default="g++")
    fitting = commands.add_parser("fit", help="Fit curve shapes, movements and phrases from training rows")
    encoding = commands.add_parser("encode", help="Write curve-token Parquet for Han characters and ASCII words")
    for command in (fitting, encoding):
        command.add_argument("inputs", nargs="+", type=Path)
        command.add_argument("--encoder", type=Path, required=True)
        command.add_argument("--dll-dir", type=Path)
        command.add_argument("--threads", type=int, default=4)
        command.add_argument("--out", type=Path, required=True)
    fitting.add_argument("--samples-per-language", type=int, default=2000)
    fitting.add_argument("--seed", type=int, default=871)
    fitting.add_argument("--device", default="cpu")
    encoding.add_argument("--vocab", type=Path, required=True)
    encoding.add_argument("--batch-size", type=int, default=8192)
    args = parser.parse_args()
    if args.command == "build":
        build_encoder(args.out, args.cxx)
    elif args.command == "fit":
        fit(parquet_paths(args.inputs), args)
    else:
        encode(parquet_paths(args.inputs), args)


if __name__ == "__main__":
    main()
