"""Combine converted character and word samples when evaluation uses separate sources."""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .parquet import coordinate_unit, parquet_paths, write_batches


def training_tables(parquet):
    levels = pa.array(["character", "word"])
    for batch in parquet.iter_batches(batch_size=4096):
        table = pa.Table.from_batches([batch])
        units = table.filter(pc.is_in(table["level"], value_set=levels))
        if len(units):
            original = units["split"]
            train = pa.repeat(pa.scalar("train"), len(units))
            yield units.set_column(units.schema.get_field_index("split"), "split", train).append_column(
                "source_split", original
            )


def prepare_training_pool(inputs, out):
    paths = parquet_paths(inputs)
    destinations = [(out / path.name).resolve() for path in paths]
    if len(set(destinations)) != len(paths) or set(destinations).intersection(paths):
        raise ValueError("training pool outputs must be distinct from each other and the inputs")

    for path, destination in zip(paths, destinations, strict=True):
        with pq.ParquetFile(path) as parquet:
            if {"source_split", "norm_scale"}.intersection(parquet.schema_arrow.names):
                raise ValueError(f"expected original raw conversion output: {path}")
            coordinate_unit(parquet)
            write_batches(destination, training_tables(parquet))
        with pq.ParquetFile(destination) as prepared:
            print(f"{destination}: {prepared.metadata.num_rows:,} training units", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="Raw Parquet files or directories reserved for training")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        prepare_training_pool(args.inputs, args.out)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
