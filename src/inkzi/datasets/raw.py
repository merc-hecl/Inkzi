from hashlib import sha256
from itertools import islice

import numpy as np
import pyarrow as pa

from .parquet import add_strokes, write_batches


RANGES = pa.list_(pa.list_(pa.int64()))
CHARACTERS = pa.list_(pa.struct([("label", pa.string()), ("ranges", RANGES)]))
SEGMENTS = pa.list_(pa.struct([("label", pa.string()), ("recognized_label", pa.string()),
                               ("ranges", RANGES), ("characters", CHARACTERS)]))
CASIA_FIELDS = [(name, pa.string()) for name in (
    "id", "source", "writer", "level", "label", "coordinate_space", "official_split", "split", "raw_file"
)] + [("byte_offset", pa.int64())]
RAW_SCHEMAS = {
    "pot": pa.schema(CASIA_FIELDS),
    "external": pa.schema(CASIA_FIELDS + [("collection", pa.string())]),
    "wptt": pa.schema(CASIA_FIELDS + [("page_id", pa.int64()), ("line_id", pa.int64()),
                                      ("stroke_indices", pa.list_(pa.int64()))]),
    "deepwriting": pa.schema([(name, pa.string()) for name in (
        "id", "source", "collection", "writer", "level", "label", "coordinate_space", "split",
        "raw_file", "sample_key", "parent_id"
    )] + [("word_index", pa.int64()), ("word_segmentation_valid", pa.bool_()),
          ("char_segmentation_valid", pa.bool_()), ("source_point_ranges", RANGES), ("segments", SEGMENTS)]),
}


def writer_split(writer, official_split=None):
    bucket = int.from_bytes(sha256(writer.encode()).digest()[:4], "big") % 10
    if official_split == "test" or (official_split is None and bucket == 0):
        return "test"
    return "val" if bucket == 1 else "train"


def raw_table(records, schema):
    strokes = [stroke for record in records for stroke in record["strokes"]]
    lengths = np.array([len(stroke) for stroke in strokes])
    counts = np.array([len(record["strokes"]) for record in records])
    return add_strokes(pa.Table.from_pylist(records, schema=schema), np.concatenate(strokes), lengths, counts)


def write_raw(records, out, dataset_format, unit, about):
    """Write raw integer point sequences in bounded batches, applying unit on readback."""
    batches = iter(records)
    schema = RAW_SCHEMAS[dataset_format].with_metadata({"unit": str(unit), "about": about})
    ids = set()

    def tables():
        while batch := list(islice(batches, 512)):
            for record in batch:
                if record["id"] in ids:
                    raise ValueError(f"duplicate ink sample ID: {record['id']}")
                ids.add(record["id"])
            yield raw_table(batch, schema)

    write_batches(out, tables())
    return len(ids)
