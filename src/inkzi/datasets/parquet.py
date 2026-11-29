import json
import os
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


STROKES = ("x0", "y0", "stroke_len", "dx", "dy")
LABEL_COLUMNS = ("id", "source", "writer", "level", "label", "split")


def add_strokes(table, points, lengths, counts):
    """Append per-row stroke origins, point counts, and within-stroke deltas."""
    if len(counts) != len(table) or (counts <= 0).any() or counts.sum() != len(lengths):
        raise ValueError("each ink row must contain at least one stroke")
    if (lengths <= 0).any() or lengths.max() > np.iinfo(np.uint16).max or lengths.sum() != len(points):
        raise ValueError("invalid number of points per stroke")
    stroke_offsets = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    point_offsets = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    origins = points[point_offsets[:-1]]
    step_mask = np.ones(len(points), dtype=bool)
    step_mask[point_offsets[:-1]] = False
    wide = points.astype(np.int64)
    steps = np.diff(wide, axis=0, prepend=wide[:1])[step_mask]
    limit = np.iinfo(np.int32)
    if (steps < limit.min).any() or (steps > limit.max).any() or len(points) > limit.max:
        raise ValueError("stroke batch exceeds the Parquet coordinate or offset limit")
    step_offsets = point_offsets[stroke_offsets] - stroke_offsets
    arrays = (origins[:, 0], origins[:, 1], lengths.astype(np.uint16),
              steps[:, 0].astype(np.int32), steps[:, 1].astype(np.int32))
    for name, values in zip(STROKES, arrays):
        offsets = step_offsets if name in ("dx", "dy") else stroke_offsets
        table = table.append_column(name, pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), pa.array(values)))
    return table


def decode_batch(table, unit):
    lists = {name: table[name].combine_chunks() for name in STROKES}
    lens = lists["stroke_len"].flatten().to_numpy().astype(np.int64)
    stroke_offsets = lists["stroke_len"].offsets.to_numpy().astype(np.int64)
    stroke_offsets -= stroke_offsets[0]
    point_offsets = np.r_[0, np.cumsum(lens)]
    starts = point_offsets[:-1]
    is_step = np.ones(point_offsets[-1], dtype=bool)
    is_step[starts] = False
    points = np.empty((len(is_step), 2), dtype=np.int64)
    for dim, (first, step) in enumerate((("x0", "dx"), ("y0", "dy"))):
        delta = points[:, dim]
        delta[starts] = lists[first].flatten().to_numpy()
        delta[is_step] = lists[step].flatten().to_numpy()
        np.cumsum(delta, out=delta)
        offsets = np.r_[0, delta][starts]
        delta -= np.repeat(offsets, lens)
    return points * unit, lens, stroke_offsets, point_offsets


def coordinate_unit(parquet):
    unit = float((parquet.schema_arrow.metadata or {}).get(b"unit", "nan"))
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("coordinate Parquet must declare a positive coordinate unit")
    return unit


def parquet_paths(inputs):
    paths = set()
    for path in map(Path, inputs):
        if path.is_dir():
            paths.update(p.resolve() for p in path.glob("*.parquet") if p.is_file())
        elif path.is_file() and path.suffix.lower() == ".parquet":
            paths.add(path.resolve())
        else:
            raise ValueError(f"expected an input Parquet file or directory: {path}")
    if not paths:
        raise ValueError("no input Parquet files found")
    return sorted(paths)


def write_batches(out, tables):
    out = Path(out)
    tables = iter(tables)
    first = next(tables, None)
    if first is None:
        raise ValueError("no ink rows to write")
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, prefix=out.name + ".", suffix=".part", delete=False) as temporary:
        part = Path(temporary.name)
    try:
        with pq.ParquetWriter(part, first.schema, compression="zstd", compression_level=4) as writer:
            for table in chain((first,), tables):
                writer.write_table(table)
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)


def save_json(out, data):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=out.parent, prefix=out.name + ".", suffix=".part", delete=False) as temporary:
        part = Path(temporary.name)
    try:
        part.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
