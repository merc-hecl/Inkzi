from collections import defaultdict
from heapq import heappush, heapreplace

import numpy as np
import pyarrow.parquet as pq

from .parquet import LABEL_COLUMNS, STROKES, coordinate_unit


def training_batches(paths, stratum, limit, seed):
    """Keep a seeded, bounded reservoir per stratum and decode only selected rows."""
    if limit < 1:
        raise ValueError("training sample limit must be positive")
    rng = np.random.default_rng(seed)
    reservoirs = defaultdict(list)
    for file_id, path in enumerate(paths):
        with pq.ParquetFile(path) as parquet:
            columns = (*LABEL_COLUMNS, "collection") if "collection" in parquet.schema_arrow.names else LABEL_COLUMNS
            start = 0
            for batch in parquet.iter_batches(batch_size=16384, columns=list(columns)):
                for row_id, row in enumerate(batch.to_pylist(), start):
                    if row["split"] != "train":
                        continue
                    key = stratum(row)
                    if key is None:
                        continue
                    item = (rng.random(), file_id, row_id)
                    sample = reservoirs[key]
                    if len(sample) < limit:
                        heappush(sample, item)
                    elif item > sample[0]:
                        heapreplace(sample, item)
                start += len(batch)

    if not reservoirs:
        raise ValueError("no eligible samples from the train split")
    selected = defaultdict(list)
    for sample in reservoirs.values():
        for _, file_id, row_id in sample:
            selected[file_id].append(row_id)
    for file_id, indices in sorted(selected.items()):
        with pq.ParquetFile(paths[file_id]) as parquet:
            columns = [*LABEL_COLUMNS, *STROKES]
            if "collection" in parquet.schema_arrow.names:
                columns.append("collection")
            unit = coordinate_unit(parquet)
            indices = np.sort(indices)
            starts = np.r_[0, np.cumsum([parquet.metadata.row_group(i).num_rows
                                         for i in range(parquet.num_row_groups)], dtype=np.int64)]
            groups = np.searchsorted(starts[1:], indices, side="right")
            for group, selected_rows in zip(np.unique(groups), np.split(indices, np.flatnonzero(np.diff(groups)) + 1)):
                offsets = selected_rows - starts[group]
                yield parquet.read_row_group(int(group), columns=columns).take(offsets), unit
