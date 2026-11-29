import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .raw import writer_split


COLLECTIONS = {"Deepwriting Dataset": "deepwriting", "Iamondb Dataset": "iamondb"}
COORDINATE_UNIT = 0.001


def marked(value):
    return value is True or isinstance(value, str) and value.lower() == "true"


def decode_strokes(events):
    points = np.asarray([(p["x"], p["y"]) for p in events], dtype=np.float64)
    scaled = points / COORDINATE_UNIT
    encoded = np.rint(scaled)
    if (not np.isfinite(encoded).all() or np.abs(encoded).max() > np.iinfo(np.int32).max // 2
            or not np.allclose(encoded, scaled, rtol=0, atol=1e-5)):
        raise ValueError("invalid DeepWriting coordinates")
    points = encoded.astype(np.int32)

    ranges = []
    start = None
    for i, point in enumerate(events):
        event = int(point["ev"])
        if event == 0:
            if start is not None:
                ranges.append([start, i])
            start = i
        elif event == 1:
            if start is None:
                start = i
        elif event == 2:
            if start is not None:
                ranges.append([start, i + 1])
                start = None
        else:
            raise ValueError(f"invalid DeepWriting pen event: {event}")
    if start is not None:
        ranges.append([start, len(events)])
    return [points[a:b] for a, b in ranges], ranges


def annotation(word):
    return {
        "label": word.get("ocr_label"),
        "recognized_label": word.get("recognized_label"),
        "ranges": word.get("ranges", []),
        "characters": [{"label": char.get("char"), "ranges": char.get("ranges", [])} for char in word.get("chars") or []],
    }


def whole_words(words, ranges, events, report):
    point_strokes = [-1] * len(events)
    ink_ends = []
    for stroke, (a, b) in enumerate(ranges):
        point_strokes[a:b] = [stroke] * (b - a)
        ink_ends.append(b - 2 if int(events[b - 1]["ev"]) == 2 else b - 1)
    word_points = []
    memberships = []
    for word in words:
        points = {i for group in word.get("ranges") or [] for i in group}
        if points and min(points) >= 0 and max(points) < len(events):
            indices = {point_strokes[i] for i in points}
            indices.discard(-1)
        else:
            indices = set()
        word_points.append(points)
        memberships.append(indices)
    use_count = Counter(stroke for indices in memberships for stroke in indices)

    for index, (word, points, indices) in enumerate(zip(words, word_points, memberships)):
        label = word.get("ocr_label")
        if not label or len(label.split()) != 1 or label != word.get("recognized_label"):
            report["skipped_unconfirmed_word"] += 1
            continue
        if not indices or any(use_count[s] > 1 or ranges[s][0] not in points or ink_ends[s] not in points for s in indices):
            report["skipped_unsafe_word_boundary"] += 1
            continue
        yield index, label, sorted(indices)


def read_deepwriting(path, root, report=None):
    """Yield continuous samples and words that can be recovered using complete strokes."""
    path = Path(path)
    relative = path.relative_to(root)
    report = Counter() if report is None else report
    if len(relative.parts) != 4 or relative.parts[0] not in COLLECTIONS or not relative.parts[1].isdigit():
        raise ValueError(f"{path}: expected DeepWriting collection/author/record/sample.json")
    collection = COLLECTIONS[relative.parts[0]]
    author = relative.parts[1]
    writer = f"deepwriting:{author}"
    split = writer_split(writer)
    with path.open(encoding="utf-8") as file:
        samples = json.load(file)
    report["files"] += 1
    for key, sample in samples.items():
        if not re.fullmatch(r"sample[0-9]+", key):
            continue
        report["source_samples"] += 1
        declared_author = sample.get("user_id")
        if declared_author and str(declared_author) != author:
            report["skipped_conflicting_writer"] += 1
            continue
        label = sample.get("word_ascii", "").strip()
        events = sample.get("word_stroke")
        if not label or not events:
            report["skipped_missing_text_or_ink"] += 1
            continue
        if marked(sample.get("is_sentence_misspelled")):
            report["skipped_misspelled_sample"] += 1
            continue
        try:
            strokes, ranges = decode_strokes(events)
        except (ValueError, TypeError, KeyError, OverflowError):
            report["skipped_invalid_ink"] += 1
            continue
        if not strokes:
            report["skipped_missing_text_or_ink"] += 1
            continue

        words = sample.get("wholeword_segments") or []
        valid_words = marked(sample.get("is_word_segmentation_valid"))
        sample_id = f"deepwriting/{collection}/{relative.with_suffix('').as_posix().split('/', 1)[1]}/{key}"
        record = {
            "id": sample_id,
            "source": "DeepWriting-Extended",
            "collection": collection,
            "writer": writer,
            "level": "line" if len(label.split()) > 1 else "word",
            "label": label,
            "coordinate_space": "raw",
            "split": split,
            "raw_file": relative.as_posix(),
            "sample_key": key,
            "parent_id": "",
            "word_index": -1,
            "word_segmentation_valid": valid_words,
            "char_segmentation_valid": marked(sample.get("is_char_segmentation_valid")),
            "source_point_ranges": ranges,
            "segments": [annotation(word) for word in words],
            "strokes": strokes,
        }
        yield record
        if record["level"] != "line" or not valid_words:
            continue
        for index, word, members in whole_words(words, ranges, events, report):
            yield {
                **record,
                "id": f"{sample_id}/word_{index:03d}",
                "level": "word",
                "label": word,
                "parent_id": sample_id,
                "word_index": index,
                "source_point_ranges": [ranges[i] for i in members],
                "segments": [annotation(words[index])],
                "strokes": [strokes[i] for i in members],
            }
