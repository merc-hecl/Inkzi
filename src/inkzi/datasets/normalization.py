import argparse
import json
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .parquet import STROKES, add_strokes, coordinate_unit, decode_batch, parquet_paths, save_json, write_batches
from .sampling import training_batches


UNIT = 0.0001
SHORT = set("acemnorsuvwxz")
DESCENDERS = set("gjpqy")
ASCENDERS = set("bdfhklt")
VARIANTS = ("source", "writer", "writer+line")


@lru_cache(maxsize=16384)
def kind(label, level, collection):
    if collection:
        return "en-line" if level == "line" else "en-word"
    if level == "line":
        return "zh-line"
    if len(label) == 1 and 0x3400 <= ord(label) <= 0x9FFF:
        return "han"
    char = unicodedata.normalize("NFKC", label)
    if len(char) == 1 and char.isascii() and char.isalnum():
        return "digit" if char.isdigit() else "letter"
    return "mark"


def group(row):
    collection = row.get("collection")
    role = kind(row["label"], row["level"], collection)
    return (f"{collection}/{role}" if collection else role)


@lru_cache(maxsize=16384)
def geometry_role(source, collection, level, label):
    role = kind(label, level, collection)
    text = unicodedata.normalize("NFKC", label)
    desc = any(c in DESCENDERS for c in text)
    if role in ("letter", "digit", "en-line", "en-word"):
        tall = any(c.isupper() or c.isdigit() or c in ASCENDERS for c in text)
        target = (0.74 if tall else 0.53) + (0.20 if desc else 0)
        group_key = f"{collection or source}/latin"
        return role, group_key, target, desc, len(text)
    return role, f"{source}/han", 0.92, False, len(text)


def latin_baseline(points, label, bottom, desc):
    if not desc:
        return bottom
    if not any(c.isascii() and c.isalpha() and c not in DESCENDERS for c in label):
        return None
    x, y = points.T
    left, right = x.min(), x.max()
    if right == left:
        return None
    bins = int(np.clip(len(label), 5, 32))
    index = np.minimum(bins - 1, ((x - left) * bins / (right - left)).astype(np.intp))
    edge = np.full(bins, -np.inf)
    np.maximum.at(edge, index, y)
    return float(np.quantile(edge[np.isfinite(edge)], 0.52))


def measure(row, points, lo, hi):
    label, level = row["label"], row["level"]
    role, key, target, desc, chars = geometry_role(row["source"], row.get("collection"), level, label)
    x, y = float(lo[0]), float(hi[1])
    width, height = hi - lo
    anchor = 0.0
    if role == "zh-line":
        top, baseline = np.quantile(points[:, 1], (0.02, 0.96))
        advance = width / max(1, chars - 0.2)
        fit = float(np.sqrt(max(0, (baseline - top) / 1.06) * max(0, advance / 0.92)))
        y = float(baseline)
    elif role in ("en-line", "en-word"):
        top, bottom = np.quantile(points[:, 1], (0.015, 0.985))
        fit = float((bottom - top) / target)
        baseline = latin_baseline(points, label, float(bottom), desc)
        if baseline is None:
            anchor = 0.20
        else:
            y = baseline
    elif role == "han":
        fit = float(max(width, height) / target)
    elif role in ("letter", "digit"):
        char = unicodedata.normalize("NFKC", label)
        fit = float(height / target) if char in SHORT or char.isupper() or char.isdigit() else 0.0
        if desc:
            anchor = 0.20
    else:
        fit = 0.0
        char = unicodedata.normalize("NFKC", label)
        if char in (",", ";", "、"):
            anchor = 0.12
        elif char in ("‘", "’", "“", "”", "'", "\"", "`", "^", "*", "°"):
            anchor = -0.50
        elif char in ("-", "–", "—", "·", "•", "~", "=", "+", ":"):
            anchor = -0.23
    return key, fit, x, y, anchor, level == "line"


def transform(profile, writer, metric, variant=None):
    key, observed, x, y, anchor, is_line = metric
    variant = variant or profile["variant"]
    fallback = key.rsplit("/", 1)[0] + "/han"
    units = profile["source"].get(key) or profile["source"].get(fallback)
    if units is None:
        raise ValueError(f"normalization profile lacks training scale for {key}")
    if variant != "source":
        units = profile["writer"].get(key, {}).get(writer, units)
    if variant == "writer+line" and is_line and observed > 0:
        units *= np.clip(observed / units, 0.55, 1.80) ** 0.5
    scale = 1 / units
    return x, y - anchor / scale, scale


def fit_profile(evidence):
    sources = defaultdict(list)
    for (key, writer), values in sorted(evidence.items()):
        sources[key].append(float(np.median(values)))
    source = {key: float(np.median(values)) for key, values in sources.items()}
    writers = defaultdict(dict)
    for (key, writer), values in sorted(evidence.items()):
        global_value = source[key]
        local = np.clip(np.median(values) / global_value, 0.45, 2.20)
        weight = len(values) / (len(values) + 12)
        writers[key][writer] = float(global_value * local ** weight)
    return {"unit": UNIT, "variant": "writer+line", "source": source, "writer": dict(writers)}


def rows_with_ink(table, unit):
    points, _, strokes, offsets = decode_batch(table, unit)
    rows = table.drop(STROKES).to_pylist()
    for i, row in enumerate(rows):
        stops = offsets[strokes[i]:strokes[i + 1] + 1]
        ink = points[stops[0]:stops[-1]]
        yield row, ink, stops[1:-1] - stops[0]


def normalized_table(table, source_unit, profile, *, transform_row=transform):
    points, lens, strokes, offsets = decode_batch(table, source_unit)
    starts = offsets[strokes[:-1]]
    lows = np.minimum.reduceat(points, starts, axis=0)
    highs = np.maximum.reduceat(points, starts, axis=0)
    names = ["source", "writer", "label", "level"]
    if "collection" in table.column_names:
        names.append("collection")
    transforms = []
    for i, row in enumerate(table.select(names).to_pylist()):
        sample = points[starts[i]:offsets[strokes[i + 1]]]
        metric = measure(row, sample, lows[i], highs[i])
        transforms.append(transform_row(profile, row["writer"], metric))
    affine = np.asarray(transforms)
    lengths = np.diff(offsets[strokes])
    points -= np.repeat(affine[:, :2], lengths, axis=0)
    points *= np.repeat(affine[:, 2] / UNIT, lengths)[:, None]
    encoded = np.rint(points).astype(np.int64)
    if np.max(np.abs(encoded)) > np.iinfo(np.int32).max // 2:
        raise ValueError("normalized geometry exceeds the Parquet coordinate range")
    result = table.drop([*STROKES, "coordinate_space"])
    result = result.append_column("coordinate_space", pa.array(["em"] * len(table)))
    for name, values in zip(("norm_origin_x", "norm_origin_y", "norm_scale"), affine.T):
        result = result.append_column(name, pa.array(values))
    result = add_strokes(result, encoded.astype(np.int32), lens, np.diff(strokes))
    return result.replace_schema_metadata({"unit": str(UNIT), "about": "Inkzi em coordinates, y down; inverse affine = em / norm_scale + norm_origin."})


def fit_from_parquet(paths, samples_per_writer, seed, variant):
    for path in paths:
        with pq.ParquetFile(path) as source:
            if "norm_scale" in source.schema_arrow.names:
                raise ValueError(f"fit expects raw coordinates: {path}")

    def writer_group(row):
        role, key, *_ = geometry_role(row["source"], row.get("collection"), row["level"], row["label"])
        return None if role == "mark" else (key, row["writer"])

    evidence = defaultdict(list)
    for table, unit in training_batches(paths, writer_group, samples_per_writer, seed):
        for row, points, _ in rows_with_ink(table, unit):
            key, units, *_ = measure(row, points, points.min(0), points.max(0))
            if units > 0 and np.isfinite(units):
                evidence[key, row["writer"]].append(units)
    if not evidence:
        raise ValueError("no usable handwriting scales in the train split")
    profile = fit_profile(evidence)
    profile["variant"] = variant
    return profile


def export_normalized(source, out, profile, *, transform_row=transform):
    with pq.ParquetFile(source) as input_file:
        if "norm_scale" in input_file.schema_arrow.names:
            raise ValueError(f"normalization expects raw coordinates: {source}")
        unit = coordinate_unit(input_file)
        batches = input_file.iter_batches(batch_size=512)
        write_batches(out, (normalized_table(pa.Table.from_batches([batch]), unit, profile, transform_row=transform_row)
                            for batch in batches))
        return input_file.metadata.num_rows


def main():
    parser = argparse.ArgumentParser(description="Fit and apply Inkzi coordinate normalization.")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="estimate scales on training writers")
    apply = commands.add_parser("apply", help="normalize raw Parquet files using a fitted profile")
    for command in (fit, apply):
        command.add_argument("inputs", nargs="+", type=Path, help="input Parquet files or directories")
        command.add_argument("--out", required=True, type=Path)
    fit.add_argument("--samples-per-writer", type=int, default=64)
    fit.add_argument("--seed", type=int, default=1729)
    fit.add_argument("--variant", choices=VARIANTS, default="writer+line")
    apply.add_argument("--profile", required=True, type=Path)
    args = parser.parse_args()
    try:
        paths = parquet_paths(args.inputs)
        if args.command == "fit":
            profile = fit_from_parquet(paths, args.samples_per_writer, args.seed, args.variant)
            save_json(args.out, profile)
            print(f"Fitted {len(profile['source'])} normalization groups to {args.out}")
        else:
            profile = json.loads(args.profile.read_text(encoding="utf-8"))
            outputs = [args.out / path.name for path in paths]
            if len(set(outputs)) != len(outputs) or set(paths).intersection(path.resolve() for path in outputs):
                raise ValueError("normalization requires distinct output paths outside the input files")
            for path, out in zip(paths, outputs):
                count = export_normalized(path, out, profile)
                print(f"Normalized {count:,} records to {out}")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
