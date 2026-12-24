import argparse
from collections import Counter, defaultdict
from pathlib import Path

from .casia import read_pot, read_wptt
from .deepwriting import COLLECTIONS, COORDINATE_UNIT, read_deepwriting
from .parquet import save_json
from .raw import write_raw


def input_files(path, suffix):
    if path.is_file():
        files = [path] if path.suffix.lower() == suffix else []
    else:
        files = sorted(file for file in path.rglob("*") if file.suffix.lower() == suffix and file.is_file())
    if not files:
        raise ValueError(f"no {suffix} inputs found at {path}")
    return files


def convert(dataset_format, source, out):
    return convert_sources(dataset_format, [Path(source)], Path(out), train_all_pot=False)


def convert_sources(dataset_format, sources, out, *, train_all_pot):
    report = Counter()
    if dataset_format == "pot":
        files = [f for source in sources for f in input_files(source, ".pot")]
        records = (record for file in files for record in read_pot(file))
        unit, about = 1, "Raw CASIA POT coordinates, y down."
    elif dataset_format == "wptt":
        files = [f for source in sources for f in input_files(source, ".wptt")]
        records = (record for file in files for record in read_wptt(file, report))
        unit, about = 0.1, "Raw CASIA WPTT coordinates, y down; units are tenths of a source unit."
    else:
        source, = sources
        if source.is_file():
            files = input_files(source, ".json")
            if len(source.parents) < 4 or source.parents[2].name not in COLLECTIONS:
                raise ValueError("expected an annotated DeepWriting JSON inside a known collection")
            root = source.parents[3]
        else:
            root = source
            files = sorted(file for collection in COLLECTIONS for file in (root / collection).glob("*/*/*.json"))
            if not files:
                raise ValueError(f"no DeepWriting samples found in known collections at {root}")
        records = (record for file in files for record in read_deepwriting(file, root, report))
        unit, about = COORDINATE_UNIT, "Raw DeepWriting coordinates, y down; point ranges are half open."

    rows, writers = Counter(), defaultdict(set)

    def counted():
        for record in records:
            if dataset_format == "pot" and train_all_pot:
                record["split"] = "train"
            split = record["split"]
            rows[split] += 1
            writers[split].add(record["writer"])
            yield record

    count = write_raw(counted(), out, dataset_format, unit, about)
    save_json(out.with_suffix(".report.json"), {"format": dataset_format, "input_files": len(files), "rows": count,
              "rows_by_split": dict(rows), "writers_by_split": {split: len(ids) for split, ids in writers.items()},
              "source_counts": dict(report)})
    return count


def main():
    parser = argparse.ArgumentParser(description="Convert an online handwriting dataset to raw Inkzi Parquet.")
    parser.add_argument("format", choices=("pot", "wptt", "deepwriting"))
    parser.add_argument("source", type=Path, help="dataset directory or individual source file")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = convert(args.format, args.source, args.out)
    except ValueError as error:
        parser.error(str(error))
    print(f"Converted {count:,} records to {args.out}")


if __name__ == "__main__":
    main()
