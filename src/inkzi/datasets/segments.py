import itertools
import random
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from inkzi.datasets.parquet import decode_batch

HAN = r"[\u3005\u3007\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]"
LETTER = r"[A-Za-zＡ-Ｚａ-ｚ]"
DIGIT = r"[0-9０-９]"
WORD = rf"{LETTER}+(?:['’\-]{LETTER}+)*"
NUMBER = rf"{DIGIT}+(?:[.．]{DIGIT}+)*"
UNITS = re.compile(
    rf"(?P<han>{HAN})|(?P<word>{WORD})|(?P<number>{NUMBER})|(?P<other>\S)"
)
OPENING = frozenset('([{（［｛《〈「『【〔〖“‘"')
QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})


@dataclass(frozen=True)
class Text:
    language: str
    han: int
    words: int
    numbers: int
    punctuation: str


def features(label):
    han = words = numbers = 0
    punctuation = []
    for match in UNITS.finditer(label):
        if match.lastgroup == "han":
            han += 1
        elif match.lastgroup == "word":
            words += 1
        elif match.lastgroup == "number":
            numbers += 1
        elif not unicodedata.category(match.group()).startswith(("P", "S")):
            return None
    for char in label:
        if unicodedata.category(char).startswith("P") and char not in punctuation:
            punctuation.append(char)
    count = han + words + numbers
    if han and words and 2 <= count <= 4:
        language = "mixed"
    elif not words and 2 <= han <= count <= 4:
        language = "zh"
    elif not han and 2 <= words <= count <= 3:
        language = "en"
    else:
        return None
    return Text(language, han, words, numbers, "".join(punctuation))


def recognition_key(label):
    return "".join(
        unicodedata.normalize("NFKC", label).translate(QUOTES).casefold().split()
    )


def spans(label):
    units = [match for match in UNITS.finditer(label) if match.lastgroup != "other"]
    for i, unit in enumerate(units):
        a = unit.start()
        lead = a
        while lead and label[lead - 1] in OPENING:
            lead -= 1
        for last in units[i + 1 : i + 4]:
            b = last.end()
            tail = b
            while (
                tail < len(label)
                and label[tail] not in OPENING
                and unicodedata.category(label[tail]).startswith("P")
            ):
                tail += 1
            for start in dict.fromkeys((a, lead)):
                for end in dict.fromkeys((b, tail)):
                    text = features(label[start:end])
                    if text is not None:
                        yield start, end, text


def row_strokes(table):
    points, _, strokes, offsets = decode_batch(table, 1)
    for i in range(len(table)):
        first, last = strokes[i : i + 2]
        yield [
            points[a:b]
            for a, b in zip(
                offsets[first:last], offsets[first + 1 : last + 1], strict=True
            )
        ]


def chinese_advance(char):
    if re.fullmatch(HAN, char):
        return 1.0
    if re.fullmatch(LETTER, char):
        return 0.29 if char in "iIl" else 0.58
    if re.fullmatch(DIGIT, char):
        return 0.55
    return 0.36 if char.isspace() else 0.55


def stroke_boxes(paths):
    return np.asarray(
        [(int(path[:, 0].min()), int(path[:, 0].max())) for path in paths]
    )


def stroke_groups(paths):
    boxes = stroke_boxes(paths)
    groups = []
    for stroke in np.argsort(boxes[:, 0], kind="stable"):
        a, b = boxes[stroke].tolist()
        if groups and a <= groups[-1][1]:
            groups[-1][1] = max(groups[-1][1], b)
            groups[-1][2].append(int(stroke))
        else:
            groups.append([a, b, [int(stroke)]])
    edges = np.array(
        [
            groups[0][0],
            *[(left[1] + right[0]) / 2 for left, right in itertools.pairwise(groups)],
            groups[-1][1],
        ]
    )
    gaps = np.array(
        [1, *[right[0] - left[1] for left, right in itertools.pairwise(groups)], 1]
    )
    return groups, edges, gaps


def propose(label, paths, mixed, rng, limit):
    groups, edges, gaps = stroke_groups(paths)
    if edges[0] >= edges[-1]:
        return
    advance = np.r_[0.0, np.cumsum([chinese_advance(c) for c in label])]
    pitch = (edges[-1] - edges[0]) / advance[-1]
    x = edges[0] + pitch * advance
    intervals = [
        (a, b, data)
        for a, b, data in spans(label)
        if data.language == ("mixed" if mixed else "zh")
    ]
    proposals = defaultdict(dict)
    focus = rng.uniform(0.13, 0.87)
    preferred_length = rng.choice((2, 3, 4))
    for a, b, data in intervals:
        width = (x[b] - x[a]) / pitch
        left_error = abs(edges - x[a]) / pitch
        right_error = abs(edges - x[b]) / pitch
        left_options = np.argsort(left_error - 0.18 * np.minimum(gaps / pitch, 0.35))[
            :4
        ]
        right_options = np.argsort(right_error - 0.18 * np.minimum(gaps / pitch, 0.35))[
            :4
        ]
        emphasis = (
            0
            if mixed
            else 0.85 * abs((a + b) / (2 * len(label)) - focus)
            + 0.19 * abs(data.han - preferred_length)
        )
        for left in left_options:
            for right in right_options:
                if right <= left or max(left_error[left], right_error[right]) > 1.75:
                    continue
                actual = (groups[right - 1][1] - groups[left][0]) / pitch
                if not 0.50 * width <= actual <= 1.56 * width:
                    continue
                score = (
                    left_error[left]
                    + right_error[right]
                    + 0.22 * abs(actual - width)
                    + emphasis
                )
                score -= 0.8 * min(0.35, (gaps[left] + gaps[right]) / pitch)
                proposals[int(left), int(right)][a, b] = score

    def best(item):
        return min(item[1].values())

    for (left, right), texts in sorted(proposals.items(), key=best)[:limit]:
        indices = sorted(s for group in groups[left:right] for s in group[2])
        by_key = defaultdict(list)
        # The recognition input carries just the cropped ink, not these proposed labels.
        for a, b, data in intervals:
            if max(abs(edges[left] - x[a]), abs(edges[right] - x[b])) <= 1.55 * pitch:
                by_key[recognition_key(label[a:b])].append([a, b])
        yield (
            indices,
            {key: ranges[0] for key, ranges in by_key.items() if len(ranges) == 1},
        )


def choose_ordinary(groups, limit, rng):
    writers = sorted(w for w in groups if groups[w])
    rng.shuffle(writers)
    for rows in groups.values():
        rng.shuffle(rows)
    chosen = []
    while writers and len(chosen) < limit:
        for writer in writers:
            chosen.append(groups[writer].pop())
            if len(chosen) == limit:
                break
        writers = [writer for writer in writers if groups[writer]]
    return chosen


def lexical(label):
    return re.sub(r"[^a-z0-9]", "", recognition_key(label or ""))


def word_owners(source, paths):
    parts = [
        part for part in re.finditer(r"\S+", source["label"]) if lexical(part.group())
    ]
    annotations = source["segments"] or []
    ranges = source["source_point_ranges"]
    if (
        not source["word_segmentation_valid"]
        or len(parts) != len(annotations)
        or not ranges
        or len(ranges) != len(paths)
    ):
        return None
    owners = np.full(ranges[-1][1], -1, dtype=np.int32)
    for i, (part, annotation) in enumerate(zip(parts, annotations, strict=True)):
        expected = lexical(part.group())
        if (
            lexical(annotation["label"]) != expected
            or lexical(annotation["recognized_label"]) != expected
        ):
            return None
        points = np.asarray(
            [p for group in annotation["ranges"] or [] for p in group], dtype=np.int64
        )
        if (
            not len(points)
            or points.min() < 0
            or points.max() >= len(owners)
            or np.any(owners[points] >= 0)
        ):
            return None
        owners[points] = i
    if any(
        b - a != len(path) or a < 0 or b > len(owners)
        for (a, b), path in zip(ranges, paths, strict=True)
    ):
        return None
    # Treat the final event as ambiguous. Keep it in the delivered stroke, but exclude it from join evidence.
    assignments = [owners[a : max(a + 1, b - 1)] for a, b in ranges]
    return parts, assignments


def english_windows(row, paths):
    result = word_owners(row, paths)
    if result is None:
        return
    words, assignments = result
    owners = [set(seq[seq >= 0].tolist()) for seq in assignments]
    full = [
        len(values) > 0 and np.all(seq >= 0)
        for values, seq in zip(owners, assignments, strict=True)
    ]
    by_word = defaultdict(list)
    for index, values in enumerate(owners):
        for owner in values:
            by_word[owner].append(index)
    boxes = stroke_boxes(paths)
    unowned = np.asarray([not values for values in owners])
    centers = boxes[unowned].mean(axis=1)
    for first in range(len(words) - 1):
        for last in range(first + 2, min(len(words), first + 4) + 1):
            left, right = words[first].start(), words[last - 1].end()
            label = row["label"][left:right]
            if label == row["label"].strip() or label.split() != [
                word.group() for word in words[first:last]
            ]:
                continue
            spans = [by_word[i] for i in range(first, last)]
            if not all(spans):
                continue
            a, b = min(s[0] for s in spans), max(s[-1] for s in spans) + 1
            xmin, xmax = boxes[a:b, 0].min(), boxes[a:b, 1].max()
            if (
                not all(full[a:b])
                or any(
                    min(members) < first or max(members) >= last
                    for members in owners[a:b]
                )
                or np.any((xmin <= centers) & (centers <= xmax))
            ):
                continue
            yield left, right, a, b


def proposals(source, settings):
    labels = source.read(columns=["label", "writer"]).to_pylist()
    ordinary = defaultdict(list)
    mixed = []
    for index, row in enumerate(labels):
        label = row["label"]
        if features(label.strip()) is not None or not re.search(HAN, label):
            continue
        if re.search(LETTER, label):
            mixed.append(index)
        elif any(data.language == "zh" for _, _, data in spans(label)):
            ordinary[row["writer"]].append(index)
    for spec in settings.passes:
        rng = random.Random(spec.seed)
        selected_mixed = (
            mixed
            if spec.mixed_lines is None
            else rng.sample(mixed, min(spec.mixed_lines, len(mixed)))
        )
        selected = dict.fromkeys(choose_ordinary(ordinary, spec.lines, rng), False)
        selected.update(dict.fromkeys(selected_mixed, True))
        start = 0
        for group in range(source.num_row_groups):
            size = source.metadata.row_group(group).num_rows
            indices = [i for i in range(start, start + size) if i in selected]
            if indices:
                table = source.read_row_group(group).take([i - start for i in indices])
                for i, paths in zip(indices, row_strokes(table), strict=True):
                    limit = spec.mixed_proposals if selected[i] else 2
                    for members, matches in propose(
                        labels[i]["label"], paths, selected[i], rng, limit
                    ):
                        if matches and members[-1] - members[0] + 1 == len(members):
                            yield i, members, matches, [paths[j] for j in members]
            start += size
