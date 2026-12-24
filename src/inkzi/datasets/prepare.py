import argparse
import tempfile
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from inkzi.config import Sources, read_config, yaml_text
from inkzi.sampling_plan import fingerprint

from .casia import POT_DIRECTORY, WPTT_DIRECTORY
from .convert import convert_sources
from .glyph_cache import read_glyphs
from .normalization import UNIT, fit_from_parquet, normalized_table
from .parquet import STROKES, coordinate_unit, decode_batch, save_json
from .segments import english_windows
from .text_conditions import TEXT_EOS, TextVocabulary, build_conditions
from .unit_cache import CHAR_PATTERN, ROW
from .windows_ink import chinese_crops

STANDARD = "standard:make-me-a-hanzi"
COHORTS = (
    "character",
    "en_word",
    "zh_short",
    "en_short",
    "zh_line",
    "en_line",
    "standard",
)
INDEX = pa.schema(
    [
        (key, pa.string())
        for key in (
            "id",
            "parent_id",
            "writer",
            "label",
            "split",
            "raw_file",
            "recognized",
        )
    ]
    + [
        ("cohort", pa.uint8()),
        ("stroke_start", pa.int32()),
        ("stroke_end", pa.int32()),
        ("parent_strokes", pa.list_(pa.int32())),
        ("train_row", pa.int64()),
    ]
)


def inputs(cfg):
    root = Path(cfg.root)

    def packages(pattern, regex):
        found = sorted(
            p for p in root.glob(pattern) if p.is_dir() and regex.fullmatch(p.name)
        )
        if not found:
            raise ValueError(f"Missing source directories: {root / pattern}")
        return found

    pot = packages(cfg.pot, POT_DIRECTORY)
    wptt = packages(cfg.wptt, WPTT_DIRECTORY)
    english = root / cfg.deepwriting
    hanzi = root / cfg.hanzi
    for p in [english, hanzi / "graphics.txt", hanzi / "dictionary.txt"]:
        if not p.exists():
            raise ValueError(f"Missing source: {p}")
    return pot, wptt, english, hanzi


def convert_pool(cfg, temp):
    pot, wptt, english, hanzi = inputs(cfg)
    sources = [("pot", [p], p.name) for p in pot] + [
        ("wptt", wptt, "wptt"),
        ("deepwriting", [english], "deepwriting"),
    ]
    paths = []
    for kind, dirs, name in sources:
        path = temp / (name + ".parquet")
        count = convert_sources(kind, dirs, path, train_all_pot=True)
        paths.append(path)
        print(name, count, flush=True)
    norm = cfg.normalization
    profile = fit_from_parquet(
        sorted(paths), norm.samples_per_writer, norm.seed, norm.variant
    )
    return paths, hanzi, profile


def real_rows(path, profile, crops):
    chinese = path.stem == "wptt"
    with pq.ParquetFile(path) as reader:
        unit = coordinate_unit(reader)
        offset = 0
        parent_id, positions = None, {}
        for batch in reader.iter_batches(batch_size=256):
            t = normalized_table(pa.Table.from_batches([batch]), unit, profile)
            xy, _, ro, so = decode_batch(t, UNIT)
            for i, row in enumerate(t.drop(STROKES).to_pylist()):
                paths = [xy[so[k] : so[k + 1]] for k in range(ro[i], ro[i + 1])]
                cohort = 4 if chinese else (1 if row["level"] == "word" else 5)
                if cohort == 5:
                    parent_id = row["id"]
                    positions = {
                        tuple(span): n
                        for n, span in enumerate(row["source_point_ranges"])
                    }
                if cohort == 1 and row["parent_id"]:
                    if row["parent_id"] != parent_id:
                        raise ValueError(f"Word precedes its line: {row['id']}")
                    row["parent_strokes"] = [
                        positions[tuple(span)] for span in row["source_point_ranges"]
                    ]
                    yield row, paths, cohort, None, None, ""
                    continue
                yield row, paths, cohort, 0, len(paths), ""
                if cohort == 1:
                    continue
                if chinese:
                    spans = [
                        (a, b, *item)
                        for (a, b), item in sorted(crops.get(offset + i, {}).items())
                    ]
                else:
                    spans = [(*s, "") for s in english_windows(row, paths)]
                for a, b, start, end, recognized in spans:
                    label = row["label"][a:b].strip()
                    if label == row["label"].strip():
                        continue
                    if not label or not 0 <= start < end <= len(paths):
                        raise ValueError(row["id"])
                    piece = [p.copy() for p in paths[start:end]]
                    shift = min(p[:, 0].min() for p in piece)
                    for p in piece:
                        p[:, 0] -= shift
                    child = {
                        **row,
                        "id": f"{row['id']}/segment_{a:03d}_{b:03d}",
                        "label": label,
                        "parent_id": row["id"],
                    }
                    yield child, piece, 2 if chinese else 3, start, end, recognized
            offset += len(t)


class PoolWriter:
    def __init__(self, root, stack):
        self.root = root
        self.raw = root / "raw"
        self.raw.mkdir()
        self.files = {
            name: stack.enter_context((self.raw / name).open("wb"))
            for name in ("xy", "so", "ro")
        }
        self.index = stack.enter_context(
            pq.ParquetWriter(root / "samples.parquet", INDEX, compression="zstd")
        )
        self.points = self.strokes = self.rows = 0
        self.counts = Counter()
        self.characters = set()
        self.writers = set()
        self.splits = {}
        self.ids = set()
        self.pending = []

    def coordinates(self, points, so, ro):
        if (
            len(points) != so[-1]
            or len(so) - 1 != ro[-1]
            or not np.isfinite(points).all()
            or (np.diff(so) <= 0).any()
            or (np.diff(ro) <= 0).any()
        ):
            raise ValueError("Invalid stroke boundaries or coordinates")
        points.astype("<f4", copy=False).tofile(self.files["xy"])
        (so[:-1] + self.points).astype("<i8").tofile(self.files["so"])
        (ro[:-1] + self.strokes).astype("<i8").tofile(self.files["ro"])
        self.points += len(points)
        self.strokes += len(so) - 1
        self.rows += len(ro) - 1

    def pot(self, path, profile):
        with pq.ParquetFile(path) as reader:
            for batch in reader.iter_batches(batch_size=4096):
                t = normalized_table(
                    pa.Table.from_batches([batch]), coordinate_unit(reader), profile
                )
                xy, _, ro, so = decode_batch(t, UNIT)
                labels = pc.unique(t["label"]).to_pylist()
                if any(len(x) != 1 or x.isspace() for x in labels):
                    raise ValueError(f"Invalid POT character in {path.name}")
                self.characters.update(labels)
                self.writers.update(pc.unique(t["writer"]).to_pylist())
                self.counts["train/character"] += len(t)
                self.index.write_table(
                    pa.Table.from_arrays(
                        [
                            t["id"],
                            t["id"],
                            t["writer"],
                            t["label"],
                            pa.repeat("train", len(t)),
                            t["raw_file"],
                            pa.repeat("", len(t)),
                            np.zeros(len(t), "u1"),
                            np.zeros(len(t), "i4"),
                            np.diff(ro),
                            pa.nulls(len(t), type=INDEX.field("parent_strokes").type),
                            np.arange(self.rows, self.rows + len(t)),
                        ],
                        schema=INDEX,
                    )
                )
                self.coordinates(xy, so, ro)

    def add(self, row, paths, cohort, start, end, recognized):
        uid = row["id"]
        label = row["label"].strip()
        split = row["split"]
        writer = row["writer"]
        parent = row.get("parent_id") or uid
        if uid in self.ids or not label or split not in ("train", "val", "test"):
            raise ValueError(f"Invalid sample {uid}")
        self.ids.add(uid)
        if parent != uid and parent not in self.ids:
            raise ValueError(f"Missing parent {parent}")
        if self.splits.setdefault(writer, split) != split:
            raise ValueError(f"Conflicting split for {writer}")
        training = split == "train"
        self.counts[f"{split}/{COHORTS[cohort]}"] += 1
        self.pending.append(
            (
                {
                    "id": uid,
                    "parent_id": parent,
                    "writer": writer,
                    "label": label,
                    "split": split,
                    "raw_file": row["raw_file"],
                    "recognized": recognized,
                    "cohort": cohort,
                    "stroke_start": start,
                    "stroke_end": end,
                    "parent_strokes": row.get("parent_strokes"),
                    "train_row": None,
                },
                paths if training else None,
            )
        )
        if training:
            self.characters.update(label)
            self.writers.add(writer)
        if len(self.pending) >= 1024:
            self.flush()

    def flush(self):
        if not self.pending:
            return
        strokes = []
        counts = []
        for item, paths in self.pending:
            if paths:
                item["train_row"] = self.rows + len(counts)
                strokes.extend(paths)
                counts.append(len(paths))
        if strokes:
            self.coordinates(
                np.concatenate(strokes),
                np.r_[0, np.cumsum(list(map(len, strokes)))],
                np.r_[0, np.cumsum(counts)],
            )
        self.index.write_table(
            pa.Table.from_pylist([entry for entry, _ in self.pending], schema=INDEX)
        )
        self.pending.clear()

    def finish(self):
        self.flush()
        np.array([self.points], "<i8").tofile(self.files["so"])
        np.array([self.strokes], "<i8").tofile(self.files["ro"])


def write_text(root, pool, dictionary):
    cache = root / "cache"
    cache.mkdir()
    writers = sorted(pool.writers - {STANDARD}) + [STANDARD]
    cps = sorted(map(ord, pool.characters))
    vocab = TextVocabulary(cps)
    if len(writers) > 65536 or vocab.size > 65536:
        raise ValueError("Text or writer vocabulary exceeds uint16")
    han = pc.match_substring_regex(
        pa.array(list(map(chr, cps))), CHAR_PATTERN
    ).to_pylist()
    forest = build_conditions(
        vocab, [cp for cp, h in zip(cps, han, strict=True) if h], dictionary
    )
    np.savez_compressed(cache / "text-conditions.npz", **forest)
    save_json(
        cache / "text-vocab.json",
        {
            "format": "inkzi-text-codepoints-v1",
            "codepoints": cps,
            "size": vocab.size,
            "pad": 0,
            "eos": TEXT_EOS,
        },
    )
    save_json(cache / "writers.json", writers)
    lookup = {w: i for i, w in enumerate(writers)}
    pos = count = 0
    held = set()
    with (
        (cache / "text.bin").open("wb") as text,
        (cache / "rows.bin").open("wb") as rows,
        (cache / "cohorts.bin").open("wb") as cohorts,
        pq.ParquetFile(root / "samples.parquet") as index,
    ):
        for batch in index.iter_batches(
            columns=["label", "writer", "cohort", "train_row"]
        ):
            selected = pc.is_valid(batch["train_row"])
            held.update(batch.filter(pc.invert(selected))["label"].to_pylist())
            group = batch.filter(selected)
            if not len(group):
                continue
            if not np.array_equal(
                group["train_row"].to_numpy(), np.arange(count, count + len(group))
            ):
                raise ValueError("Training sample order mismatch")
            labels = group["label"].to_pylist()
            sizes = np.fromiter(map(len, labels), np.int32)
            if sizes.max() > 255:
                raise ValueError("Training label exceeds 255 code points")
            records = np.zeros(len(group), dtype=ROW)
            codes = group["cohort"].to_numpy()
            records["text"] = pos + np.cumsum(sizes) - sizes
            records["bytes"] = sizes
            records["writer"] = [lookup[w] for w in group["writer"].to_pylist()]
            records["kind"] = np.take([0, 1, 2, 3, 2, 3, 0], codes)
            mask = pc.match_substring_regex(group["label"], CHAR_PATTERN).to_numpy(
                zero_copy_only=False
            )
            records["kind"][(codes == 0) & ~mask] = 5
            data = np.fromiter(
                (vocab.lookup[ord(c)] - 1 for label in labels for c in label),
                dtype="<u2",
            )
            data.tofile(text)
            codes.tofile(cohorts)
            records.tofile(rows)
            pos += len(data)
            count += len(group)
    if count != pool.rows:
        raise ValueError("Training table and coordinates differ")
    save_json(
        root / "holdouts.json", {"labels": sorted(held), "counts": dict(pool.counts)}
    )
    return {
        "writers": len(writers),
        "codepoints": len(cps),
        "ids_roots": int((forest["roots"] != 0).sum()),
    }


def prepare(root, temp, cfg):
    paths, hanzi, profile = convert_pool(cfg, temp)
    save_json(root / "normalization.json", profile)
    (root / "data.yml").write_text(yaml_text(cfg.model_dump()), encoding="utf8")
    crops = chinese_crops(paths[-2], cfg.chinese)
    with ExitStack() as stack:
        pool = PoolWriter(root, stack)
        for path in paths[:-2]:
            pool.pot(path, profile)
        pot_rows = pool.rows
        for path in paths[-2:]:
            for entry in real_rows(path, profile, crops):
                pool.add(*entry)
            pool.flush()
            print(path.stem, pool.counts, flush=True)
        glyphs = read_glyphs((hanzi / "graphics.txt").read_bytes())
        if not glyphs:
            raise ValueError("No standard trajectories")
        new = sorted(set(glyphs) - set(map(ord, pool.characters)))
        save_json(
            root / "standard.json",
            {
                "new": new,
                "total": len(glyphs),
                "writer": STANDARD,
                "dictionary_sha256": fingerprint(hanzi / "dictionary.txt"),
                "graphics_sha256": fingerprint(hanzi / "graphics.txt"),
            },
        )
        for cp, paths_for_char in sorted(glyphs.items()):
            row = {
                "id": f"standard/{cp}",
                "writer": STANDARD,
                "label": chr(cp),
                "split": "train",
                "raw_file": "graphics.txt",
            }
            pool.add(row, paths_for_char, 6, 0, len(paths_for_char), "")
        pool.finish()
    info = write_text(root, pool, hanzi / "dictionary.txt")
    cache = root / "cache"
    files = {p.name: {"sha256": fingerprint(p)} for p in cache.iterdir()}
    meta = {
        "format": "inkzi-pool-v1",
        "rows": pool.rows,
        "pot_rows": pot_rows,
        "files": files,
        "counts": dict(pool.counts),
        **info,
        "inputs": {
            name: fingerprint(root / name)
            for name in (
                "holdouts.json",
                "samples.parquet",
                "data.yml",
                "standard.json",
                "normalization.json",
            )
        },
    }
    save_json(cache / "manifest.json", meta)
    save_json(
        pool.raw / "index.json",
        {
            "rows": pool.rows,
            "points": pool.points,
            "strokes": pool.strokes,
            "files": {k: fingerprint(pool.raw / k) for k in pool.files},
            "source": fingerprint(cache / "manifest.json"),
        },
    )
    print(pool.rows, "training sequences", info, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--out", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()
    dest = args.out.resolve()
    if dest.exists():
        parser.error(f"Choose a new destination: {dest}")
    try:
        cfg = read_config(Sources, "data.yml", args.config, args.set)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
            stage = Path(folder) / "prepared"
            stage.mkdir()
            prepare(stage, Path(folder), cfg)
            stage.rename(dest)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
