import re
from collections import Counter
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from struct import Struct

import numpy as np

from .raw import writer_split


POT_HEADER = Struct("<HIH")
POT_DIRECTORY = re.compile(r"Pot(1\.[012])(Train|Test)", re.IGNORECASE)
WPTT_DIRECTORY = re.compile(r"WPTT(2\.[012])-(Train|Test)", re.IGNORECASE)
WPTT_NAME = re.compile(r"([0-9]+)-P([0-9]+)", re.IGNORECASE)
WPTT_TYPES = Struct("<20sH20s")
UINT = Struct("<I")
USHORT = Struct("<H")


@lru_cache(maxsize=8192)
def decode_gb_label(raw):
    label = raw.strip(b"\0").decode("gbk")
    if len(label) != 1 or not label.isprintable():
        raise ValueError(f"invalid GB label: {raw.hex()}")
    return label


def pot_records(stream, source):
    """Read labeled stroke boundaries from a plain or archived POT stream."""
    while header := stream.read(POT_HEADER.size):
        offset = stream.tell() - len(header)
        location = f"{source} at byte {offset}"
        if len(header) != POT_HEADER.size:
            raise ValueError(f"{location}: truncated POT header")
        size, tag, count = POT_HEADER.unpack(header)
        byte_count = size - POT_HEADER.size
        if byte_count < 12 or byte_count % 4 or not count:
            raise ValueError(f"{location}: invalid POT record size or stroke count")
        data = stream.read(byte_count)
        if len(data) != byte_count:
            raise ValueError(f"{location}: truncated POT coordinates")
        try:
            label = decode_gb_label(tag.to_bytes(2, "big"))
        except (OverflowError, ValueError) as error:
            raise ValueError(f"{location}: invalid POT label 0x{tag:08X}") from error

        points = np.frombuffer(data, dtype="<i2").reshape(-1, 2)
        ends = np.flatnonzero(points[:-1, 0] == -1)
        starts = np.r_[0, ends[:-1] + 1]
        if (not (points[-1] == (-1, -1)).all() or len(ends) != count
                or ends[-1] != len(points) - 2 or (points[ends, 1] != 0).any()
                or (ends <= starts).any()):
            raise ValueError(f"{location}: invalid POT stroke or character terminators")
        yield offset, label, [points[start:end] for start, end in zip(starts, ends)]


def read_pot(path):
    """Yield labeled character trajectories from one writer's official POT file."""
    path = Path(path)
    package = POT_DIRECTORY.fullmatch(path.parent.name)
    if not package or path.suffix.lower() != ".pot" or not re.fullmatch(r"[0-9]+", path.stem):
        raise ValueError(f"{path}: expected an official layout such as Pot1.1Train/1001.pot")
    version, split = package.groups()
    writer = path.stem
    identity = f"casia:{writer}"
    split = split.lower()
    assigned_split = writer_split(identity, split)
    with path.open("rb") as stream:
        for index, (offset, label, strokes) in enumerate(pot_records(stream, path), 1):
            yield {
                "id": f"casia/{version}/writer_{writer}/sample_{index:04d}",
                "source": f"CASIA-OLHWDB{version}",
                "writer": identity,
                "level": "character",
                "label": label,
                "coordinate_space": "raw",
                "official_split": split,
                "split": assigned_split,
                "raw_file": f"{path.parent.name}/{path.name}",
                "byte_offset": offset,
                "strokes": strokes,
            }


def read_wptt(path, report=None):
    """Yield transcribed lines in page order, with points in encoded tenths of a source unit."""
    path = Path(path)
    package = WPTT_DIRECTORY.fullmatch(path.parent.name)
    name = WPTT_NAME.fullmatch(path.stem)
    if not package or not name or path.suffix.lower() != ".wptt":
        raise ValueError(f"{path}: expected an official layout such as WPTT2.1-Train/1001-P16.wptt")
    version, official_split = package.groups()
    official_split = official_split.lower()
    writer, page_number = name.groups()
    identity = f"casia:{writer}"
    assigned_split = writer_split(identity, official_split)
    report = Counter() if report is None else report
    data = path.read_bytes()
    stream = BytesIO(data)

    def read(size):
        offset = stream.tell()
        chunk = stream.read(size)
        if len(chunk) != size:
            raise ValueError(f"{path} at byte {offset}: truncated WPTT data")
        return chunk

    header_size, = UINT.unpack(read(4))
    if not 55 <= header_size <= len(data) or read(8).rstrip(b"\0") != b"WPTT":
        raise ValueError(f"{path}: invalid WPTT header")
    stream.seek(header_size - WPTT_TYPES.size)
    code, code_length, coordinate_type = WPTT_TYPES.unpack(read(WPTT_TYPES.size))
    if code.split(b"\0", 1)[0] != b"GB" or code_length != 2 or coordinate_type.split(b"\0", 1)[0] != b"short":
        raise ValueError(f"{path}: unsupported WPTT label or coordinate format")
    page_size, = UINT.unpack(read(4))
    page, = UINT.unpack(read(4))
    count, = UINT.unpack(read(4))
    if header_size + page_size != len(data) or page != int(page_number) or count > 65536:
        raise ValueError(f"{path}: invalid WPTT page length, page ID or stroke count")
    page_strokes = []
    for _ in range(count):
        points, = USHORT.unpack(read(2))
        page_strokes.append(np.frombuffer(read(4 * points), dtype="<u2").reshape(-1, 2))

    lines, = USHORT.unpack(read(2))
    report["pages"] += 1
    for line in range(1, lines + 1):
        offset = stream.tell()
        size, = USHORT.unpack(read(2))
        indices = np.frombuffer(read(2 * size), dtype="<u2").tolist()
        size, = USHORT.unpack(read(2))
        tags = read(2 * size)
        report["source_lines"] += 1

        if not indices or not tags:
            report["skipped_empty_line"] += 1
            continue
        if max(indices) >= count or len(set(indices)) != len(indices) or any(not len(page_strokes[i]) for i in indices):
            report["skipped_invalid_stroke_reference"] += 1
            continue
        codes = [tags[i:i + 2] for i in range(0, len(tags), 2)]
        if b"\xff\xff" in codes:
            report["skipped_untranscribed_line"] += 1
            continue
        try:
            label = "".join(decode_gb_label(code) for code in codes)
        except ValueError:
            report["skipped_invalid_label"] += 1
            continue

        ordered = sorted(indices)
        if ordered != indices:
            report["reordered_lines"] += 1
        yield {
            "id": f"casia/{version}/writer_{writer}/page_{page_number}/line_{line:03d}",
            "source": f"CASIA-OLHWDB{version}",
            "writer": identity,
            "level": "line",
            "label": label,
            "coordinate_space": "raw",
            "official_split": official_split,
            "split": assigned_split,
            "raw_file": f"{path.parent.name}/{path.name}",
            "byte_offset": offset,
            "page_id": page,
            "line_id": line,
            "stroke_indices": ordered,
            "strokes": [page_strokes[i] for i in ordered],
        }
    if stream.tell() != len(data):
        raise ValueError(f"{path} at byte {stream.tell()}: data after the last WPTT line")
