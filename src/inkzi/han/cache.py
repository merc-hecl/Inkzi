import ctypes as ct
import json
from contextlib import ExitStack

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from inkzi.datasets.casia import POT_DIRECTORY
from inkzi.datasets.parquet import STROKES, coordinate_unit, decode_batch, save_json
from inkzi.datasets.raw import writer_split
from inkzi.datasets.trajectory_encoder import build
from inkzi.sampling_plan import fingerprint

FORMAT = "han-xy256-state-v1"
SPLITS = ("train", "val", "test")
fields = ["id", "writer", "label", "split", "official_split", "raw_file", "byte_offset"]
pattern = r"^[\x{3400}-\x{4DBF}\x{4E00}-\x{9FFF}]$"


def native(folder):
    lib = build(folder, "han_recovery")
    for func, count in [(lib.render, 3), (lib.score, 5), (lib.order, 5)]:
        func.argtypes = [ct.c_int] + [ct.c_void_p] * count
        func.restype = None
    return lib


class Split:
    def __init__(self, cache, split):
        path = cache / "manifest.json"
        manifest = json.loads(path.read_bytes())
        if manifest["format"] != FORMAT:
            raise ValueError(f"Unsupported trajectory cache: {path}")
        self.digest = fingerprint(path)
        self.source = cache / split
        info = manifest["splits"][split]
        for name in ("points.bin", "lengths.bin", "images.bin", "index.parquet"):
            if fingerprint(self.source / name) != info["sha256"][name]:
                raise ValueError(f"Cache checksum mismatch: {self.source / name}")
        self.lengths = np.fromfile(self.source / "lengths.bin", "<u2").astype(np.int32)
        self.images = np.memmap(self.source / "images.bin", "u1", "r").reshape(-1, 2048)
        self.points = np.memmap(self.source / "points.bin", "u1", "r").reshape(-1, 3)
        self.start = np.r_[0, self.lengths.cumsum()]
        self.n = len(self.lengths)
        self.total = len(self.points) + self.n
        if not (
            len(self.images) == self.n == info["rows"]
            and self.start[-1] == len(self.points)
            and self.total == info["targets"]
        ):
            raise ValueError(f"Inconsistent trajectory cache: {self.source}")


def tokenize(t, unit):
    points, lens, ro, so = decode_batch(t, unit)
    offset = so[ro]
    n = np.diff(offset)
    assert len(n) == len(t) and n.min() > 0 and n.max() < 65535 and lens.min() > 0
    lo = np.minimum.reduceat(points, offset[:-1], axis=0)
    hi = np.maximum.reduceat(points, offset[:-1], axis=0)
    scale = 215 / np.maximum((hi - lo).max(1), unit)
    xy = (points - np.repeat((lo + hi) * 0.5, n, axis=0)) * np.repeat(scale, n)[
        :, None
    ] + 127.5
    assert np.isfinite(xy).all() and xy.min() > 19 and xy.max() < 236
    tokens = np.zeros((len(points), 3), dtype=np.uint8)
    tokens[:, :2] = np.rint(xy)
    tokens[so[:-1], 2] = 1
    return tokens, offset, n.astype("<u2"), np.diff(ro)


def prepare(source, folder):
    folder.mkdir(exist_ok=True)
    if any((folder / name).exists() for name in (*SPLITS, "manifest.json")):
        raise FileExistsError("cache exists")
    files = sorted(
        p for p in source.glob("*.parquet") if POT_DIRECTORY.fullmatch(p.stem)
    )
    if not files:
        raise ValueError(f"No CASIA POT Parquet files found in {source}")
    lib = native(folder / "native")
    manifest = {
        "format": FORMAT,
        "image": [128, 128],
        "bits": "little",
        "margin": 20,
        "filter": pattern,
        "sources": {},
        "splits": {},
    }
    writers = {k: set() for k in SPLITS}
    counts = {k: 0 for k in SPLITS}
    seen = set()
    with ExitStack() as stack:
        handles = {}
        indexes = {}
        for split in SPLITS:
            dest = folder / split
            dest.mkdir(exist_ok=True)
            handles[split] = [
                stack.enter_context((dest / name).open("wb"))
                for name in ("points.bin", "lengths.bin", "images.bin")
            ]
        for file in files:
            version, official = POT_DIRECTORY.fullmatch(file.stem).groups()
            official = official.lower()
            pf = pq.ParquetFile(file)
            unit = coordinate_unit(pf)
            manifest["sources"][file.name] = fingerprint(file)
            for batch in pf.iter_batches(
                batch_size=32768, columns=fields + list(STROKES)
            ):
                han = batch.filter(pc.match_substring_regex(batch["label"], pattern))
                for split in pc.unique(han["split"]).to_pylist():
                    data = han.filter(pc.equal(han["split"], split))
                    t = pa.Table.from_batches([data])
                    if pc.unique(t["official_split"]).to_pylist() != [official]:
                        raise ValueError(f"Incorrect official split: {file}")
                    for writer in pc.unique(t["writer"]).to_pylist():
                        if writer_split(writer, official) != split:
                            raise ValueError(f"Incorrect split for {writer} in {file}")
                        writers[split].add(writer)
                    assert pc.all(
                        pc.starts_with(t["id"], "casia/" + version + "/writer_")
                    ).as_py()
                    assert pc.all(
                        pc.starts_with(t["raw_file"], file.stem + "/")
                    ).as_py()
                    tok, offset, lens, strokes = tokenize(t, unit)
                    images = np.zeros((len(t), 2048), dtype="u1")
                    lib.render(
                        len(t), offset.ctypes.data, tok.ctypes.data, images.ctypes.data
                    )
                    assert images.any(1).all()
                    for h, values in zip(
                        handles[split], (tok, lens, images), strict=True
                    ):
                        values.tofile(h)
                    index = (
                        t.select(fields)
                        .replace_schema_metadata(None)
                        .append_column("strokes", pa.array(strokes))
                        .append_column("points", pa.array(lens))
                    )
                    if split not in indexes:
                        indexes[split] = stack.enter_context(
                            pq.ParquetWriter(
                                folder / split / "index.parquet", index.schema
                            )
                        )
                    indexes[split].write_table(index)
                    counts[split] += len(t)
            print(file.name, counts)
    for split, n in counts.items():
        nw = len(writers[split])
        if not n or not seen.isdisjoint(writers[split]):
            raise ValueError(f"Empty split or overlapping writers: {split}")
        seen.update(writers[split])
        manifest["splits"][split] = verify(folder / split, n, nw)
        print("verified", split, n, nw)
    save_json(folder / "manifest.json", manifest)


def verify(dest, n, nw):
    idx = pq.ParquetFile(dest / "index.parquet")
    lens = np.fromfile(dest / "lengths.bin", "<u2")
    points = np.memmap(dest / "points.bin", "u1", "r").reshape(-1, 3)
    images = np.memmap(dest / "images.bin", "u1", "r").reshape(-1, 2048)
    assert len(images) == len(lens) == idx.metadata.num_rows == n and lens.sum() == len(
        points
    )
    labels = set()
    ids = set()
    row = pos = 0
    for b in idx.iter_batches(batch_size=32768):
        labels.update(pc.unique(b["label"]).to_pylist())
        key = pc.extract_regex(
            b["id"],
            r"^casia/(?P<v>1\.[012])/writer_(?P<w>[0-9]+)/sample_(?P<i>[0-9]+)$",
        )
        assert key.null_count == 0
        assert pc.all(
            pc.equal(
                pc.binary_join_element_wise("casia:", key.field("w"), ""),
                b["writer"],
            )
        ).as_py()
        key64 = (
            pc.cast(pc.utf8_slice_codeunits(key.field("v"), 2), pa.int64()).to_numpy()
            * 10**12
            + pc.cast(key.field("w"), pa.int64()).to_numpy() * 10**6
            + pc.cast(key.field("i"), pa.int64()).to_numpy()
        )
        ids.update(key64.tolist())
        sizes = lens[row : row + len(b)]
        assert np.array_equal(sizes, b["points"].to_numpy())
        offsets = np.r_[0, sizes.astype("i8").cumsum()]
        tokens = points[pos : pos + offsets[-1]]
        assert np.array_equal(
            np.add.reduceat(tokens[:, 2], offsets[:-1]), b["strokes"].to_numpy()
        )
        assert tokens[offsets[:-1], 2].all()
        k = np.arange(0, len(b), 127)
        for j in k:
            xy = tokens[offsets[j] : offsets[j + 1], :2].astype(int) // 2
            pix = xy[:, 1] * 128 + xy[:, 0]
            assert np.unpackbits(images[row + j], bitorder="little")[pix].all()
        pos += offsets[-1]
        row += len(b)
    assert len(ids) == n
    del ids
    return {
        "rows": n,
        "writers": nw,
        "classes": len(labels),
        "points": len(points),
        "targets": len(points) + n,
        "longest": int(lens.max()),
        "sha256": {f.name: fingerprint(f) for f in sorted(dest.iterdir())},
    }
