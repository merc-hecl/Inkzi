"""Learn a shared vocabulary of straight pen movements from normalized online ink."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .parquet import STROKES, coordinate_unit, decode_batch, parquet_paths, save_json
from .stroke_tokens import require_normalized

PATTERNS = {"character": r"^\p{Han}$", "word": r"^[A-Za-z]+(?:['’\-][A-Za-z]+)*$"}
GRID, TOLERANCE = 48, 0.025
RADIX, VECTOR_FIRST = 128, 258


def vertices(points, offsets):
    """Keep stroke endpoints and split at the largest arc-synchronized linear error."""
    first, last = offsets[:-1], offsets[1:] - 1
    keep = np.zeros(len(points), dtype=bool)
    keep[first] = keep[last] = True
    distances = np.linalg.norm(np.diff(points, axis=0, prepend=points[:1]), axis=1)
    distances[first] = 0
    # Sum each contact from zero. A corpus-wide prefix sum can change which of
    # two nearly equidistant samples becomes the pivot, depending on batch order.
    sizes = np.diff(offsets)
    buckets = np.ceil(np.log2(sizes)).astype(int)
    arc = np.empty_like(distances)
    for bucket in np.unique(buckets):
        rows = buckets == bucket
        positions = np.arange(sizes[rows].max())
        valid = positions < sizes[rows, None]
        indices = first[rows, None] + positions
        slots = np.minimum(indices, last[rows, None])
        arc[indices[valid]] = distances[slots].cumsum(axis=1)[valid]
    a, b = first, last
    while len(a):
        valid = (b > a+1) & (arc[b] > arc[a])
        a, b = a[valid], b[valid]
        if not len(a):
            break
        lengths = b-a-1
        groups = np.repeat(np.arange(len(a)), lengths)
        starts = np.cumsum(lengths)-lengths
        inside = np.arange(len(groups)) + (a+1-starts)[groups]
        t = (arc[inside]-arc[a][groups]) / (arc[b]-arc[a])[groups]
        error = points[inside] - (points[a][groups] + t[:, None] * (points[b]-points[a])[groups])
        deviation = np.linalg.norm(error, axis=1)
        maximum = np.maximum.reduceat(deviation, starts)
        pivots = np.minimum.reduceat(np.where(deviation == maximum[groups], inside, len(points)), starts)
        split = maximum > TOLERANCE
        m, a, b = pivots[split], a[split], b[split]
        keep[m] = True
        a, b = np.r_[a, m], np.r_[m, b]
    cells = np.rint(points[keep]*GRID).astype(np.int64)
    starts = np.r_[0,keep.cumsum()[last][:-1]]
    keep_cell = np.any(np.diff(cells, axis=0, prepend=cells[:1]), axis=1)
    keep_cell[starts] = True
    counts = np.add.reduceat(keep_cell.astype(np.int64), starts)
    return cells[keep_cell], np.r_[0,counts.cumsum()]


def select(batch, level, split):
    return batch.filter(pc.and_(pc.equal(batch["split"],split), pc.and_(
        pc.equal(batch["level"],level), pc.match_substring_regex(batch["label"],PATTERNS[level]))))


def encode(paths, lookup):
    tokens = []
    def axes(xy):
        for first, value in zip((2,2+RADIX),xy):
            n = 2*int(value) if value >= 0 else -2*int(value)-1
            while n >= RADIX:
                tokens.append(first+n%RADIX)
                n //= RADIX
            tokens.append(first+n)
    for path in paths:
        axes(path[0])
        tokens.append(0)
        for vector in np.diff(path,axis=0):
            token = lookup.get(tuple(vector))
            if token is None:
                axes(vector)
            else:
                tokens.append(token)
        tokens.append(1)
    return tokens


def train(inputs, out):
    counts = {k:Counter() for k in PATTERNS}
    rows, files = Counter(), []
    for path in parquet_paths(inputs):
        with pq.ParquetFile(path) as p:
            require_normalized(p,path)
            level = "word" if "collection" in p.schema_arrow.names else "character"
            unit = coordinate_unit(p)
            filters = p.read(columns=["level","split"])
            if not pc.any(pc.and_(pc.equal(filters["level"],level),pc.equal(filters["split"],"train"))).as_py():
                continue
            for batch in p.iter_batches(batch_size=2048,columns=["level","split","label",*STROKES]):
                batch = select(batch,level,"train")
                if not len(batch):
                    continue
                points,_,_,offsets = decode_batch(pa.Table.from_batches([batch]),unit)
                cells, boundaries = vertices(points,offsets)
                steps = np.diff(cells,axis=0)
                moving = np.ones(len(steps),dtype=bool)
                moving[boundaries[1:-1]-1] = False
                dx,dy = steps[moving].T
                # Pack signed 32-bit axes into sortable 64-bit keys for fast batch counting.
                keys, freq = np.unique((dx << 32) | (dy & 0xffffffff),return_counts=True)
                counts[level].update(dict(zip(keys.tolist(),freq.tolist())))
                rows[level] += len(batch)
        files.append(path.name)
        print(path.name,dict(rows),flush=True)
    totals = {k:sum(c.values()) for k,c in counts.items()}
    if not all(totals.values()):
        raise ValueError("both Chinese characters and English words are required")
    han, en = counts.values()
    def rank(key):
        return (-(han[key]*totals["word"]+en[key]*totals["character"]),key)
    keys = sorted(han.keys() | en.keys(),key=rank)[:1024]
    xy = [[k >> 32, ((k & 0xffffffff) ^ 0x80000000)-0x80000000] for k in keys]
    config = {"format":"inkzi-polyline-v1","grid_per_em":GRID,"tolerance_em":TOLERANCE,
              "radix":RADIX,"down":0,"up":1,"x_first":2,"y_first":130,"vector_first":VECTOR_FIRST,
              "axis_encoding":"signed-zigzag-little-endian","vectors":xy,"size":VECTOR_FIRST+len(keys)}
    save_json(out,config)
    save_json(out.with_suffix(".report.json"),{"split":"train","sources":list(files),"rows":dict(rows),
              "moves":totals,"ranking":"mean of within-language relative movement frequencies",
              "shared_vectors":sum(k in han and k in en for k in keys),
              "coverage":{name:sum(c[k] for k in keys)/totals[name] for name,c in counts.items()}})
    print(out,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",type=Path,nargs="+")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    train(args.inputs,args.out)
